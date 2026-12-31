# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for how the Dojo's templates choose between the built frontend files and the sources a Vite dev server serves."""

import json
import posixpath
import re
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.routing import Mount
from starlette.testclient import TestClient

from mujoco_mojo.cdn import CDN_LIBRARIES, MATHJAX, MERMAID, MUJOCO_WASM
from mujoco_mojo.meta import DOCS_ASSETS_DIR
from mujoco_mojo.utils.layers.dojo import shared
from mujoco_mojo.utils.layers.dojo.main import dojo_app

TEMPLATES_DIR = shared.HERE / "templates"
DIST_DIR = TEMPLATES_DIR / "static" / "dist"
ENTRIES: dict[str, str] = json.loads((shared.FRONTEND_DIR / "entries.json").read_text())
DOCS_DIR = Path(__file__).parents[2] / "docs"


def test_built_files_are_served_from_dist_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shared, "VITE_DEV", False)
    assert shared.asset_url("trial-viewer.js") == "/mojo-static/dist/trial-viewer.js"
    assert shared.asset_url("main.css") == "/mojo-static/dist/main.css"


def test_dev_mode_points_at_the_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shared, "VITE_DEV", True)
    assert shared.asset_url("trial-viewer.js") == "/src/trial-viewer.ts"
    assert shared.asset_url("main.js") == "/src/store.ts"
    assert shared.asset_url("main.css") == "/src/styles/main.css"


def test_dev_mode_rejects_a_name_that_is_not_an_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shared, "VITE_DEV", True)
    with pytest.raises(KeyError):
        shared.asset_url("nope.js")


@pytest.mark.parametrize("name", sorted(ENTRIES))
def test_every_entry_has_a_source_and_a_built_file(name: str) -> None:
    assert (shared.FRONTEND_DIR / ENTRIES[name]).is_file()
    assert (DIST_DIR / name).is_file()


def test_the_users_copies_of_the_cdn_libraries_are_served(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MUJOCO_MOJO_DOJO__LIBRARY_FOLDER", str(tmp_path))
    client = TestClient(Starlette(routes=[Mount("/lib", shared.libraries)]))
    for name, text in {"mathjax": "math", "mujoco": "physics"}.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "other.js").write_text("private")
        file = "tex-svg.js" if name == "mathjax" else "mujoco.wasm"
        (tmp_path / name / file).write_text(text)
    (tmp_path / "tex-svg.js").write_text("loose")

    assert client.get("/lib/mathjax/tex-svg.js").text == "math"
    assert client.head("/lib/mathjax/tex-svg.js").status_code == 200
    assert client.get("/lib/mujoco/mujoco.wasm").text == "physics"
    assert client.get("/lib/mermaid/mermaid.min.js").status_code == 404
    assert client.get("/lib/mathjax/other.js").status_code == 404
    assert client.get("/lib/tex-svg.js").status_code == 404


def test_the_frontend_has_the_same_cdn_libraries() -> None:
    """A change to `cdn.py` reaches the browser only once `python scripts/gen_ts_models.py` has been run, so this fails until it has."""
    text = (shared.FRONTEND_DIR / "src/lib/generated/cdn.generated.ts").read_text()
    generated = json.loads(text.split("export const CDN = ")[1].split(" as const;")[0])

    assert generated == {
        name: library.model_dump() for name, library in CDN_LIBRARIES.items()
    }


def test_the_guide_downloads_the_files_the_frontend_runs() -> None:
    guide = (DOCS_DIR / "user-guides" / "features" / "dojo" / "dojo.md").read_text()

    for library in (MERMAID, MATHJAX):
        assert library.url in guide
        assert f"{library.title} {library.version}" in guide
    assert all(MUJOCO_WASM.url + file in guide for file in MUJOCO_WASM.files)
    assert all(f"-o {path} " in guide for path in shared.LIBRARY_FILES)


def test_every_page_hands_the_browser_the_cdn_addresses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "MUJOCO_MOJO_DOJO__CDN__MERMAID_URL", "https://mirror.example/m.js"
    )
    addresses = shared.template_globals["cdn_addresses"]()

    assert addresses["mermaid_url"] == "https://mirror.example/m.js"
    assert addresses["mathjax_url"] == MATHJAX.url
    assert addresses["mujoco_url"] == MUJOCO_WASM.url
    assert "window.__mojoCdn" in (TEMPLATES_DIR / "base.html").read_text()


def test_every_asset_a_template_asks_for_is_an_entry() -> None:
    pages = [
        *TEMPLATES_DIR.glob("*.html"),
        *(TEMPLATES_DIR / "partials").rglob("*.html"),
    ]
    asked = {
        name
        for path in pages
        for name in re.findall(
            r"""(?:asset\('|set page_script = ")([^'"]+)""", path.read_text()
        )
    }
    assert {"main.js", "monitor.js", "mosaic.js", "trial-viewer.js"} <= asked
    assert asked <= ENTRIES.keys()


def _static_imports(name: str) -> set[str]:
    """The built files `name` imports statically, followed through one another, read from the built code itself."""
    found: set[str] = set()
    queue = [name]
    while queue:
        file = queue.pop()
        for target in re.findall(
            r"""(?:^|[;\s}])import\s*(?:[^"'();]*?from\s*)?["'](\.{1,2}/[^"']+)["']""",
            (DIST_DIR / file).read_text(),
        ):
            imported = posixpath.normpath(
                posixpath.join(posixpath.dirname(file), target)
            )
            if imported not in found:
                found.add(imported)
                queue.append(imported)
    return found


@pytest.mark.parametrize("name", ["monitor.js", "mosaic.js", "trial-viewer.js"])
def test_a_page_preloads_what_its_scripts_import(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setattr(shared, "VITE_DEV", False)
    scripts = ["main.js", name, "sensai.js"]
    imported = set().union(*map(_static_imports, scripts)) - set(scripts)

    urls = shared.preload_urls(*scripts)

    assert sorted(urls) == sorted(f"/mojo-static/dist/{file}" for file in imported)


def test_nothing_is_preloaded_from_the_dev_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shared, "VITE_DEV", True)
    assert shared.preload_urls("main.js", "trial-viewer.js") == []


def test_a_page_is_sent_with_its_preloads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shared, "VITE_DEV", False)

    page = TestClient(dojo_app).get("/").text

    for url in shared.preload_urls("main.js", "monitor.js"):
        assert f'href="{url}"' in page
    assert "/mojo-static/dist/assets/plotly.js" in page


class TestTheLogos:
    """The Dojo's logos are the docs' own, in the docs source that ships with the package, so there is one copy of each in the package. `/mojo-static` serves them after its own folder."""

    @pytest.fixture
    def client(self) -> TestClient:
        return TestClient(Starlette(routes=[Mount("/mojo-static", app=shared.static)]))

    @pytest.mark.parametrize("name", ["light-logo.svg", "dark-logo.svg"])
    def test_the_logo_is_served_from_the_docs_source(
        self, client: TestClient, name: str
    ) -> None:
        response = client.get(f"/mojo-static/{name}")

        assert response.status_code == 200
        assert response.headers["content-type"] == "image/svg+xml"
        assert response.content == (DOCS_ASSETS_DIR / name).read_bytes()

    def test_the_dojos_own_files_are_still_served(self, client: TestClient) -> None:
        assert client.get("/mojo-static/dist/main.css").status_code == 200

    def test_a_file_that_is_in_neither_folder_is_not_found(
        self, client: TestClient
    ) -> None:
        assert client.get("/mojo-static/nope.svg").status_code == 404

    def test_every_logo_a_template_asks_for_is_served(self, client: TestClient) -> None:
        pages = [
            *TEMPLATES_DIR.glob("*.html"),
            *(TEMPLATES_DIR / "partials").rglob("*.html"),
        ]
        asked = {
            name
            for path in pages
            for name in re.findall(r"/mojo-static/([\w.-]+\.svg)", path.read_text())
        }

        assert {"light-logo.svg", "dark-logo.svg"} <= asked
        for name in sorted(asked):
            assert client.get(f"/mojo-static/{name}").status_code == 200, name

    def test_the_dojo_keeps_no_copy_of_a_docs_logo(self) -> None:
        """A second copy is what this replaced: the two would drift, and the wheel would carry both."""
        logos = {path.read_bytes() for path in DOCS_ASSETS_DIR.glob("*.svg")}
        copies = [
            path.name
            for path in (TEMPLATES_DIR / "static").glob("*.svg")
            if path.read_bytes() in logos
        ]

        assert copies == []


class TestCaching:
    """The built bundles keep their names from one build to the next, so a browser may keep them but must check each one before use, or it could pair an old chunk with a new entry file."""

    @pytest.fixture
    def client(self) -> TestClient:
        return TestClient(Starlette(routes=[Mount("/mojo-static", app=shared.static)]))

    @pytest.mark.parametrize(
        "path", ["dist/main.js", "dist/main.css", "light-logo.svg"]
    )
    def test_every_static_file_is_checked_before_use(
        self, client: TestClient, path: str
    ) -> None:
        response = client.get(f"/mojo-static/{path}")

        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-cache"

    def test_an_unchanged_file_is_answered_without_its_body(
        self, client: TestClient
    ) -> None:
        first = client.get("/mojo-static/dist/main.js")
        again = client.get(
            "/mojo-static/dist/main.js",
            headers={"If-None-Match": first.headers["etag"]},
        )

        assert again.status_code == 304
        assert again.content == b""
        assert again.headers["cache-control"] == "no-cache"
