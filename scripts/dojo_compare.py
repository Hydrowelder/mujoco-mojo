# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""A page, served to this machine only, that compares two sets of the Dojo screenshots, Before and After. A set is the pictures in the docs, the pictures in any commit, or a run saved under a name, so a change to the Dojo can be checked without committing anything: save a run, make the change, take another and compare the two.

From the page a shot can be taken again into a set, the picture of a set can be put into the docs, and new runs can be taken or saved. Runs are kept with the screenshot script's other cached files, outside the repository.

    python scripts/dojo_compare.py              # then open the address it prints
    python scripts/dojo_compare.py --port 9000

Pictures are matched across commits by the docs page that shows them, their alt text and their theme, so a picture that was since renamed or moved is still compared with the one that took its place. Taking shots uses the built Dojo (`npm run build` in `frontend/`), like the screenshot script.
"""

import argparse
import hashlib
import importlib
import io
import json
import os
import re
import shutil
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Literal

import gen_dojo_screenshots as shots
import uvicorn
from dojo_screenshots_report import picture_path
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

PAGE = Path(__file__).with_name("dojo_compare.html")

DOCS_SET = "docs"

LINK = re.compile(r"!\[([^\]]*)\]\(([^)\s#]+)#only-(light|dark)\)")
"""A docs page's themed figure: its alt text, the picture it links to and the theme it is shown in."""

RUN_NAME = re.compile(r"[\w-][\w.-]*")

JPEG_QUALITY = 88
"""What the screenshots were saved at when they were JPEGs."""

Reader = Callable[[str, str], bytes | None]
"""Gives the picture a set has of a shot in a theme, or None when it has none."""

Take = Callable[[str | None, Path], list[str]]
"""Takes one shot, or every one when given None, into a folder, and returns what failed."""


class SetError(ValueError):
    """A set of pictures that was asked for is not there, or cannot be used that way."""


class Library(BaseModel):
    """Where the sets of pictures are."""

    root: Path
    """The repository, whose `docs` pages say which pictures are which."""
    assets: Path
    """The folder of the docs' own pictures."""
    runs: Path
    """The folder of the saved runs."""


class Pair(BaseModel):
    """How a shot's picture in one theme compares between A and B."""

    shot: str
    """The name of the shot."""
    theme: str
    """The theme the picture is in."""
    missing: Literal["", "a", "b"] = ""
    """The side that has no picture, when one does not."""
    levels: list[int] = []
    """How many pixels are each number of color levels apart, from 0 to 255. Empty when the two files are the same."""
    seen: str = ""
    """A fingerprint of the two pictures, by which the page tells whether either changed since the shot was accepted or rejected."""


class Job(BaseModel):
    """The shots being taken or last taken."""

    label: str = ""
    """What is being taken."""
    running: bool = False
    """Whether shots are being taken now."""
    done: int = 0
    """How many pictures have been written."""
    total: int = 0
    """How many pictures the job writes, or 0 when that cannot be counted as it goes."""
    failures: list[str] = []
    """What went wrong with each shot that failed."""


class TakeRequest(BaseModel):
    """A request to take shots."""

    into: str
    """The run to write the pictures into."""
    shot: str | None = None
    """The one shot to take, or all of them."""


class SaveRequest(BaseModel):
    """A request to save the docs' pictures as a run."""

    run: str
    """The name of the run."""


class UseRequest(BaseModel):
    """A request to put a run's picture into the docs."""

    source: str
    """The run to take the picture from."""
    shot: str
    """The shot whose picture is used."""


def figures(text: str) -> dict[tuple[str, str], str]:
    """The screenshots a docs page shows, as their links by alt text and theme."""
    return {
        (alt, theme): link
        for alt, link, theme in LINK.findall(text)
        if "assets/user-guides/" in link
    }


def commit_files(library: Library, rev: str) -> dict[tuple[str, str], Path]:
    """Where the picture of each shot and theme was in the commit `rev`, going by the figures that the pages of the docs had then."""
    found: dict[tuple[str, str], Path] = {}
    for page in sorted((library.root / "docs").rglob("*.md")):
        now = figures(page.read_text(encoding="utf-8"))
        old = shots.committed(page, rev) if now else None
        if old is None:
            continue
        then = figures(old.decode("utf-8"))
        for (alt, theme), link in now.items():
            if (alt, theme) in then:
                guide, _, name = Path(link).parts[-3:]
                was = os.path.normpath(page.parent / then[alt, theme])
                found[f"{guide}/{Path(name).stem}", theme] = Path(was)
    return found


def run_folder(library: Library, name: str) -> Path:
    """The folder of the run `name`."""
    if not RUN_NAME.fullmatch(name):
        raise SetError(f"a run's name is letters, digits, - _ and . (not {name!r})")
    return library.runs / name


def saved_runs(library: Library) -> list[str]:
    """The names of the runs there are, the newest first."""
    if not library.runs.is_dir():
        return []
    folders = [f for f in library.runs.iterdir() if f.is_dir()]
    return [f.name for f in sorted(folders, key=lambda f: -f.stat().st_mtime)]


def set_folder(library: Library, name: str) -> Path:
    """The folder of a set whose pictures are files: the docs or a saved run."""
    if name == DOCS_SET:
        return library.assets
    kind, _, value = name.partition(":")
    if kind != "run":
        raise SetError(f"no pictures can be taken into {name!r}")
    return run_folder(library, value)


def reader(library: Library, name: str) -> Reader:
    """How to read the pictures of the set `name`: `docs`, `run:<name>` or `commit:<rev>`."""
    kind, _, value = name.partition(":")
    if kind == "commit" and value:
        files = commit_files(library, value)
        if not files:
            raise SetError(f"no pictures are in a commit named {value!r}")

        def from_commit(shot: str, theme: str) -> bytes | None:
            file = files.get((shot, theme))
            return None if file is None else shots.committed(file, value)

        return from_commit

    folder = set_folder(library, name)
    if not folder.is_dir():
        raise SetError(f"there is no set named {name!r}")

    def from_folder(shot: str, theme: str) -> bytes | None:
        file = folder / picture_path(shot, theme)
        return file.read_bytes() if file.is_file() else None

    return from_folder


def is_jpeg(picture: bytes) -> bool:
    """Whether the picture's bytes are a JPEG."""
    return picture.startswith(b"\xff\xd8")


def as_jpeg(picture: bytes) -> bytes:
    """The picture as it comes out of being saved as a JPEG."""
    out = io.BytesIO()
    with Image.open(io.BytesIO(picture)) as image:
        image.convert("RGB").save(out, "JPEG", quality=JPEG_QUALITY)
    return out.getvalue()


def comparable(a: bytes, b: bytes) -> tuple[io.BytesIO, io.BytesIO]:
    """The two pictures ready to compare. A JPEG lost detail when it was saved, so a picture compared with one goes through the same loss first, or that loss would count as a change."""
    if is_jpeg(a) != is_jpeg(b):
        a, b = (a, as_jpeg(b)) if is_jpeg(a) else (as_jpeg(a), b)
    return io.BytesIO(a), io.BytesIO(b)


def compare_pair(a: Reader, b: Reader, shot: str, theme: str) -> Pair | None:
    """How the picture of `shot` in `theme` compares, or None when neither set has it."""
    first, second = a(shot, theme), b(shot, theme)
    if first is None and second is None:
        return None
    pictures = hashlib.sha256(first or b"")
    pictures.update(hashlib.sha256(second or b"").digest())
    pair = Pair(shot=shot, theme=theme, seen=pictures.hexdigest()[:16])
    if first is None or second is None:
        pair.missing = "a" if first is None else "b"
    elif first != second:
        old, new = comparable(first, second)
        pair.levels = shots.change_levels(new, old).histogram()
    return pair


def use_in_docs(library: Library, source: str, shot: str) -> None:
    """Puts the pictures that the set `source` has of `shot` in the docs."""
    if source == DOCS_SET:
        raise SetError("the docs already have their own pictures")
    read = reader(library, source)
    found = {theme: read(shot, theme) for theme in shots.THEMES}
    if not any(found.values()):
        raise SetError(f"{source!r} has no picture of {shot}")
    for theme, picture in found.items():
        if picture is None:
            continue
        target = library.assets / picture_path(shot, theme)
        if picture[8:12] == b"WEBP":
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(picture)
        else:
            shots.write_webp(target, picture)


def save_run(library: Library, name: str) -> None:
    """Keeps the pictures that are in the docs now as the run `name`."""
    folder = run_folder(library, name)
    if folder.exists():
        raise SetError(f"there is a run named {name!r} already")
    folder.mkdir(parents=True)
    for shot in shots.SHOTS:
        for theme in shots.THEMES:
            source = library.assets / picture_path(shot, theme)
            if source.is_file():
                target = folder / picture_path(shot, theme)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)


def take_shots(only: str | None, out: Path) -> list[str]:
    """Takes shots with the screenshot script into `out`, and returns what failed. The script is read again first, so a shot that was edited since the page was opened is taken as it is now."""
    importlib.reload(shots)
    with tempfile.TemporaryDirectory() as scratch:
        failures = Path(scratch) / "failures.json"
        shots.main(
            [
                *(["--only", only] if only else []),
                "--no-changed-only",
                "--out",
                str(out),
                "--failures-file",
                str(failures),
            ]
        )
        if not failures.exists():
            return []
        return [str(line) for line in json.loads(failures.read_text())]


def from_the_page(x_dojo_compare: Annotated[str | None, Header()] = None) -> None:
    """Refuses a request that another site could have sent: a browser lets only this page add a header of its own."""
    if x_dojo_compare is None:
        raise HTTPException(403, "not from the compare page")


def create_app(library: Library, take: Take = take_shots) -> FastAPI:
    """The app that serves the page and its sets of pictures."""
    app = FastAPI(title="Dojo screenshot compare")
    # a site whose name was pointed at this machine is refused by the name it used
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    writes = [Depends(from_the_page)]

    job = Job()
    # held while shots are being taken, since two runs would share a Dojo's cached job and the pictures
    busy = threading.Lock()
    counted: dict[str, Path] = {}

    def current_job() -> Job:
        folder = counted.get("folder")
        if job.running and folder is not None:
            job.done = sum(1 for _ in folder.rglob("*.webp"))
        return job

    def start(label: str, shot: str | None, folder: Path) -> None:
        if not busy.acquire(blocking=False):
            raise HTTPException(409, f"still busy: {job.label}")
        job.label, job.running, job.failures, job.done = label, True, [], 0
        # only a new run starts empty, so only its pictures can be counted
        job.total = 0 if shot else len(shots.SHOTS) * len(shots.THEMES)
        counted.clear()
        if not shot:
            counted["folder"] = folder

        def work() -> None:
            try:
                job.failures = take(shot, folder)
            except BaseException as error:
                job.failures = [f"{type(error).__name__}: {error}"]
            finally:
                current_job()
                job.running = False
                busy.release()

        threading.Thread(target=work, daemon=True).start()

    @app.exception_handler(SetError)
    def refused(request: Request, error: SetError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(PAGE, headers={"Cache-Control": "no-store"})

    @app.get("/api/sets")
    def sets() -> dict[str, object]:
        return {
            "shots": [
                {
                    "name": s.name,
                    "describe": s.describe,
                    "states": [step.name for step in s.states],
                }
                for s in shots.SHOTS.values()
            ],
            "states": {name: step.describe for name, step in shots.STATES.items()},
            "themes": shots.THEMES,
            "runs": saved_runs(library),
            "job": current_job(),
        }

    @app.get("/api/job")
    def get_job() -> Job:
        return current_job()

    @app.get("/api/compare")
    def compare(a: str, b: str) -> list[Pair]:
        first, second = reader(library, a), reader(library, b)
        wanted = [(s, t) for s in shots.SHOTS for t in shots.THEMES]
        with ThreadPoolExecutor() as pool:
            pairs = pool.map(lambda w: compare_pair(first, second, *w), wanted)
            return [pair for pair in pairs if pair is not None]

    def known(shot: str) -> str:
        if shot not in shots.SHOTS:
            raise SetError(f"there is no shot named {shot!r}")
        return shot

    def read_one(name: str, shot: str, theme: str) -> bytes:
        if theme not in shots.THEMES:
            raise SetError(f"there is no theme named {theme!r}")
        found = reader(library, name)(known(shot), theme)
        if found is None:
            raise HTTPException(404, f"{name} has no {theme} picture of {shot}")
        return found

    @app.get("/api/picture")
    def picture(of: str, shot: str, theme: str) -> Response:
        found = read_one(of, shot, theme)
        kind = "image/jpeg" if is_jpeg(found) else "image/webp"
        return Response(found, media_type=kind, headers={"Cache-Control": "no-store"})

    @app.get("/api/diff")
    def diff(a: str, b: str, shot: str, theme: str, tolerance: int) -> Response:
        old, new = comparable(read_one(a, shot, theme), read_one(b, shot, theme))
        out = io.BytesIO()
        shots.change_picture(new, old, tolerance).save(out, "PNG")
        return Response(
            out.getvalue(),
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/take", dependencies=writes)
    def take_into(request: TakeRequest) -> Job:
        folder = set_folder(library, request.into)
        if request.shot is None:
            if request.into == DOCS_SET or folder.exists():
                raise SetError("every shot is taken into a new run only")
            label = f'taking every screenshot, saved as "{request.into.removeprefix("run:")}"'
        else:
            known(request.shot)
            into = (
                "the docs"
                if request.into == DOCS_SET
                else f'"{request.into.removeprefix("run:")}"'
            )
            label = f"taking {request.shot} into {into}"
        start(label, request.shot, folder)
        return current_job()

    @app.post("/api/save", dependencies=writes)
    def save(request: SaveRequest) -> None:
        save_run(library, request.run)

    @app.post("/api/use", dependencies=writes)
    def use(request: UseRequest) -> None:
        use_in_docs(library, request.source, known(request.shot))

    return app


def main(argv: list[str] | None = None) -> int:
    """Serves the comparison page and returns the exit code."""
    parser = argparse.ArgumentParser(
        description="Compare two sets of the Dojo screenshots in a browser."
    )
    parser.add_argument("--port", type=int, default=8123)
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=shots.CACHE_DIR / "runs",
        help="where saved runs are kept",
    )
    args = parser.parse_args(argv)
    library = Library(root=shots.ROOT, assets=shots.ASSETS, runs=args.runs_dir)
    print(f"open http://localhost:{args.port} (ctrl+c to stop)", flush=True)
    # each request is printed, so it shows whether a browser reaches the page at all
    uvicorn.run(create_app(library), host="127.0.0.1", port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
