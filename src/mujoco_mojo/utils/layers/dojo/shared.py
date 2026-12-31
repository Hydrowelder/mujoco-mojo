# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""What the Dojo's app and routers share."""

import base64
import functools
import ipaddress
import json
import os
import re
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import Depends, HTTPException, Request, Response, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from jinja2.ext import Extension
from starlette.types import Scope

from mujoco_mojo.cdn import CDN_LIBRARIES
from mujoco_mojo.meta import DOCS_ASSETS_DIR, DOCS_SOURCE_DIR, LIBRARIES_DIR
from mujoco_mojo.settings import MujocoMojoSettings
from mujoco_mojo.utils.statusing import JOB_STATUS_FNAME, JobStatus, JobType

from .quick_tour import quick_tour

__all__ = [
    "CURRENT_JOB",
    "DEMO_JOB",
    "HERE",
    "VITE_DEV",
    "asset_url",
    "current_job",
    "current_workdir",
    "demo_cookie",
    "follow_demo",
    "is_localhost",
    "libraries",
    "on_demo",
    "preload_urls",
    "replace_job",
    "set_globals",
    "static",
    "template_globals",
    "templates",
]

HERE = Path(__file__).parent
# the frontend's sources, at the repo root. only a checkout has them, and only the dev server and the tests read them
FRONTEND_DIR = HERE.parents[4] / "frontend"
DIST_DIR = HERE / "templates" / "static" / "dist"
WORKDIR: Path | None = None
CURRENT_JOB: JobStatus | None = None
DEMO_JOB: JobStatus | None = None
"""The job the quick tours are shown on, loaded once a tour asks for it. A request with the tour's cookie is answered from it instead of `CURRENT_JOB`."""
_ON_DEMO: ContextVar[bool] = ContextVar("on_demo", default=False)
AUTH_PASSWORD: str | None = None

# the env var MOJO_DOJO_DEV (set by scripts/dev_dojo.sh) points the templates at the
# TypeScript sources a running Vite dev server serves instead of the built files, so a
# frontend edit needs no rebuild. read once at import: whether it is set can't change
# without a process restart.
VITE_DEV = os.environ.get("MOJO_DOJO_DEV", "").lower() in {"1", "true", "yes"}


class _StripHtmlComments(Extension):
    """Leaves the templates' HTML comments out of the pages, since they are notes for whoever reads the source.

    The template is edited as Jinja loads it, so a page costs nothing extra and nothing that is filled into it is touched.
    """

    # a jinja comment is matched too, so that a `<!--` written inside one starts nothing
    _COMMENT = re.compile(r"(\{#.*?#\})|<!--.*?-->", re.DOTALL)

    def preprocess(
        self, source: str, name: str | None, filename: str | None = None
    ) -> str:
        # the newlines stay, so an error still names the right line
        return self._COMMENT.sub(lambda m: m[1] or "\n" * m[0].count("\n"), source)


def demo_cookie(request: Request) -> str:
    """The cookie that has a browser's requests answered from the demo. Cookies are shared by every port of a host, so it is named for this one."""
    return f"mojo_demo_{request.url.port or 80}"


async def follow_demo(request: Request) -> None:
    """A dependency of every route: decides which job this request is answered from."""
    _ON_DEMO.set(
        DEMO_JOB is not None
        and request.cookies.get(demo_cookie(request)) == "1"
        and is_localhost(request)
    )


def on_demo() -> bool:
    """Whether this request is answered from the demo."""
    return _ON_DEMO.get()


def current_job() -> JobStatus | None:
    """The job this request is answered from."""
    return DEMO_JOB if on_demo() else CURRENT_JOB


def replace_job(job: JobStatus) -> None:
    """Keeps `job` in place of the one this request is answered from, for when another run takes over its workdir."""
    global CURRENT_JOB, DEMO_JOB
    if on_demo():
        DEMO_JOB = job
    else:
        CURRENT_JOB = job


def current_workdir() -> Path | None:
    """The workdir of the job this request is answered from."""
    return DEMO_JOB.workdir if on_demo() and DEMO_JOB else WORKDIR


def _demo_context(request: Request) -> dict[str, Any]:
    """What a page says about its job, put over the template globals for the demo."""
    if not (on_demo() and DEMO_JOB):
        return {"on_demo": False}
    return {
        "on_demo": True,
        "workdir_name": "tour demo",
        "workdir_path": str(DEMO_JOB.workdir),
        "job_status_path": str(DEMO_JOB.workdir / JOB_STATUS_FNAME),
        "owner": DEMO_JOB.started_by,
        "job_type": DEMO_JOB.job_type,
        "has_study": False,
    }


templates = Jinja2Templates(
    directory=HERE / "templates", context_processors=[_demo_context]
)
templates.env.add_extension(_StripHtmlComments)


class _RevalidatedStaticFiles(StaticFiles):
    """Static files that a browser keeps but checks with the Dojo before each use (`Cache-Control: no-cache`, answered with a 304 when unchanged). The built bundles keep their names from one build to the next, so a copy used without checking could be an old chunk under a new entry file, which breaks the page."""

    def file_response(
        self,
        full_path: str | os.PathLike[str],
        stat_result: os.stat_result,
        scope: Scope,
        status_code: int = 200,
    ) -> Response:
        response = super().file_response(full_path, stat_result, scope, status_code)
        response.headers["Cache-Control"] = "no-cache"
        return response


# the folder is looked in first, then the docs' own assets, so `/mojo-static/light-logo.svg` and `dark-logo.svg` are the logos of the docs source and the Dojo keeps no copy of them
static = _RevalidatedStaticFiles(
    directory=HERE / "templates" / "static",
    packages=[
        (
            "mujoco_mojo",
            DOCS_ASSETS_DIR.relative_to(DOCS_SOURCE_DIR.parent).as_posix(),
        )
    ],
)

# the files the frontend takes from a CDN, as a user keeps copies of them: a folder for each library, and the names they download as
LIBRARY_FILES = frozenset(
    f"{name}/{file}"
    for name, library in CDN_LIBRARIES.items()
    for file in library.files
)


class _UserLibraries(_RevalidatedStaticFiles):
    """The user's own copies of `LIBRARY_FILES`, and nothing else in their folder."""

    def lookup_path(self, path: str) -> tuple[str, os.stat_result | None]:
        # Starlette hands over the separators of the machine it runs on
        if Path(path).as_posix() not in LIBRARY_FILES:
            return "", None
        # read on each request, so changing the setting needs no restart
        folder = MujocoMojoSettings().dojo.library_folder or LIBRARIES_DIR
        file = folder.expanduser() / path
        try:
            return str(file), file.stat()
        except OSError:
            return "", None


libraries = _UserLibraries(check_dir=False)

# the same dict as `templates.env.globals`, typed for what it holds: jinja2 builds that dict from
# an unannotated literal of its own helpers, so a type checker infers a value type that
# rejects every global registered here
template_globals: dict[str, Any] = templates.env.globals

# base.html reads this on every page (not just the routes that already build
# their own per-route context, e.g. mosaic.py's get_trial_viewer) to seed
# store.ts's isFullscreen default - registered as a callable, not a plain
# `update()` value like the ones in set_globals() below, since those are
# fixed once at job startup while this must reflect the current
# settings.toml on every render (e.g. right after the settings panel saves
# a change, with no server restart in between).
template_globals["default_to_fullscreen"] = lambda: (
    MujocoMojoSettings().dojo.default_to_fullscreen
)

# same rationale as default_to_fullscreen above - read live on every render,
# only ever seed a browser's localStorage value the first time (see
# store.ts/trial-viewer.ts's own comments on the window.__mojoDefault*
# fallback pattern for why a value the user already set always wins).
template_globals["default_hide_invalid_profiles"] = lambda: (
    MujocoMojoSettings().dojo.hide_invalid_profiles
)
template_globals["default_profile_sort_mode"] = lambda: (
    MujocoMojoSettings().dojo.profile_sort_mode.value
)
template_globals["default_profile_sort_dir"] = lambda: (
    MujocoMojoSettings().dojo.profile_sort_dir.value
)
template_globals["default_hide_invalid_labs"] = lambda: (
    MujocoMojoSettings().dojo.hide_invalid_labs
)
template_globals["default_lab_sort_mode"] = lambda: (
    MujocoMojoSettings().dojo.lab_sort_mode.value
)
template_globals["default_lab_sort_dir"] = lambda: (
    MujocoMojoSettings().dojo.lab_sort_dir.value
)
template_globals["format_lab_on_save"] = lambda: (
    MujocoMojoSettings().dojo.format_lab_on_save
)
template_globals["cdn_addresses"] = lambda: MujocoMojoSettings().dojo.cdn.model_dump(
    mode="json"
)


def asset_url(name: str) -> str:
    """The URL a template loads a built frontend file from: `/mojo-static/dist/<name>`, or the TypeScript or CSS source Vite serves for it when `MOJO_DOJO_DEV` is set. `name` is a key of `frontend/entries.json`, the list `vite.config.ts` builds from too, so an unknown name raises `KeyError` in dev."""
    if not VITE_DEV:
        return f"/mojo-static/dist/{name}"
    entries: dict[str, str] = json.loads((FRONTEND_DIR / "entries.json").read_text())
    return f"/{entries[name]}"


def preload_urls(*names: str) -> list[str]:
    """The URLs of the chunks that the built files in `names` import, directly or through one another, for `<link rel="modulepreload">`. Without those links the browser learns of each level of imports only once the script above it has arrived. Chunks loaded on first use are not listed, and there are none under `MOJO_DOJO_DEV`."""
    if VITE_DEV:
        return []
    manifest = json.loads((DIST_DIR / "manifest.json").read_text())
    # the manifest names its chunks by keys of its own, and a page only knows the built files
    queue = [chunk for chunk in manifest.values() if chunk["file"] in names]
    found: dict[str, None] = {}
    while queue:
        for key in queue.pop().get("imports", []):
            file = manifest[key]["file"]
            if file not in found and file not in names:
                found[file] = None
                queue.append(manifest[key])
    return [asset_url(file) for file in found]


@functools.cache
def inline_svg(name: str) -> str:
    """One of the docs' SVG assets as a `data:` URL, for an image that should be there with a page's first paint."""
    encoded = base64.b64encode((DOCS_ASSETS_DIR / name).read_bytes()).decode()
    return f"data:image/svg+xml;base64,{encoded}"


template_globals["inline_svg"] = inline_svg

# base.html and the page templates build their <script>/<link> URLs with asset(), and
# add Vite's client (what reloads the page on an edit) when vite_dev is set
template_globals["asset"] = asset_url
template_globals["preload_urls"] = preload_urls
template_globals["vite_dev"] = VITE_DEV


basic_auth = HTTPBasic(auto_error=False)


def require_password(
    credentials: HTTPBasicCredentials | None = Depends(basic_auth),
) -> None:
    """Refuses a request with a 401 unless it holds the Dojo's password or none is set. The username is not looked at."""
    if not AUTH_PASSWORD:
        return
    if not credentials or credentials.password != AUTH_PASSWORD:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect Mojo Password",
            headers={"WWW-Authenticate": "Basic"},
        )


def is_localhost(request: Request) -> bool:
    """Whether the request's direct TCP peer is the loopback interface, regardless of which interface the server itself is bound to. Shared by every router that gates a write behind "only from the machine running Dojo" (settings, and the What's Changed toggle)."""
    host = request.client.host if request.client else None
    if host is None:
        return False
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


# base.html holds the SensAI sidebar's room for the first paint, so it has to know ahead of the page's own /sensai/config request whether there will be a sidebar and whose browser this is
template_globals["sensai_enabled"] = lambda: MujocoMojoSettings().sensai.enabled
template_globals["is_localhost"] = is_localhost
template_globals["demo_cookie"] = demo_cookie
template_globals["quick_tour"] = quick_tour


def set_globals(
    workdir: Path, owner: str, job_type: JobType, has_study: bool = False
) -> None:
    """Sets the job the Dojo serves."""
    global WORKDIR

    workdir = workdir.resolve()
    WORKDIR = workdir

    template_globals.update(current_year=datetime.now().year)
    template_globals.update(workdir_path=str(workdir))
    template_globals.update(workdir_name=workdir.name)
    template_globals.update(job_status_path=str(workdir / JOB_STATUS_FNAME))
    template_globals.update(owner=owner)
    template_globals.update(job_type=job_type)
    template_globals.update(JobType=JobType)
    template_globals.update(has_study=has_study)
