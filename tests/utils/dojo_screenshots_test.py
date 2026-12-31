# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of `scripts/gen_dojo_screenshots.py` that need no browser. The shots it takes and the Dojo screenshots in the docs name the same images, so a page cannot point at a picture nothing makes and a shot cannot be taken for a picture no page shows. What the script presses and looks for is still in the templates, and the report it writes holds what a run found. The script needs Playwright (a development dependency, with a browser installed separately), so it is read as text here and never imported."""

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts" / "gen_dojo_screenshots.py"
REPORT = ROOT / "scripts" / "dojo_screenshots_report.py"
DOCS = ROOT / "docs"
TEMPLATES = ROOT / "src/mujoco_mojo/utils/layers/dojo/templates"

SHOT = re.compile(r'^@shot\(\s*"([\w/-]+)"', re.MULTILINE)
STATE = re.compile(r'^@state\(\s*"([\w-]+)"', re.MULTILINE)
AFTER = re.compile(r'\bafter="([\w-]+)"')
IMAGE = re.compile(r"assets/user-guides/([\w-]+)/(light|dark)/([\w-]+)\.webp")
SECTION = re.compile(r'\bsection\(page, "([^"]+)"\)')
TOC_NAME = re.compile(r'data-toc="([^"]+)"')
TRIAL_PARTIALS = TEMPLATES / "partials/trial_viewer"

# a button the script finds by its whole title, or with `^` by its start
PRESSED = re.compile(r'button\[title(\^?)="([^"{]+)"\]')
SIDEBAR = re.compile(r'click_sidebar\(page, "([^"]+)"\)')
TITLE = re.compile(r'(?<![\w-])(:?)title="([^"]*)"')
QUOTED = re.compile(r"'([^']*)'")


def shots() -> set[str]:
    """The names of the shots the script takes."""
    return set(SHOT.findall(SCRIPT.read_text(encoding="utf-8")))


def images() -> dict[str, set[str]]:
    """Each themed image the docs pages show, as its name with the themes it is shown in."""
    found: dict[str, set[str]] = {}
    for page in DOCS.rglob("*.md"):
        for folder, theme, stem in IMAGE.findall(page.read_text(encoding="utf-8")):
            found.setdefault(f"{folder}/{stem}", set()).add(theme)
    return found


def test_every_image_is_in_the_folder_of_the_guide_that_shows_it() -> None:
    """A guide's pictures are kept together under its own name."""
    wrong = sorted(
        f"{page.stem} shows {folder}/{theme}/{name}"
        for page in DOCS.rglob("*.md")
        for folder, theme, name in IMAGE.findall(page.read_text(encoding="utf-8"))
        if folder != page.stem
    )

    assert not wrong, f"in another guide's folder: {wrong}"


def test_the_script_takes_shots() -> None:
    assert shots()


def test_every_themed_image_in_the_docs_has_a_shot() -> None:
    """A page that shows `mosaic/light/versus.webp` needs the `mosaic/versus` shot to make it."""
    missing = sorted(images().keys() - shots())

    assert not missing, f"no shot takes: {missing}"


def test_every_shot_is_shown_in_the_docs() -> None:
    """A shot nothing shows is a picture taken for no reason, and is slow to take."""
    unused = sorted(shots() - images().keys())

    assert not unused, f"no page shows: {unused}"


def test_every_trial_section_a_shot_looks_for_is_on_the_page() -> None:
    """A section is found by its `data-toc` name, so one that was renamed or removed would only fail partway through a run."""
    wanted = set(SECTION.findall(SCRIPT.read_text(encoding="utf-8")))
    named = {
        name
        for partial in TRIAL_PARTIALS.glob("*.html")
        for name in TOC_NAME.findall(partial.read_text(encoding="utf-8"))
    }

    assert wanted
    assert not wanted - named, f"no section is named: {sorted(wanted - named)}"


def test_every_image_is_shown_in_both_themes() -> None:
    """The script takes each shot in both themes, and a page shows the one that matches the reader's."""
    one_sided = sorted(name for name, themes in images().items() if len(themes) != 2)

    assert not one_sided, f"shown in one theme only: {one_sided}"


@pytest.mark.parametrize("definition", [SHOT, STATE])
def test_no_name_is_defined_twice(definition: re.Pattern[str]) -> None:
    """The second definition would take the place of the first without a word."""
    names = definition.findall(SCRIPT.read_text(encoding="utf-8"))

    assert names
    assert len(names) == len(set(names))


def test_the_states_and_what_comes_after_them_match() -> None:
    """An `after` that names no state stops the script as it starts, and a state nothing comes after is never reached."""
    source = SCRIPT.read_text(encoding="utf-8")
    states, after = set(STATE.findall(source)), set(AFTER.findall(source))

    assert not after - states, f"no state is named: {sorted(after - states)}"
    assert not states - after, f"nothing comes after: {sorted(states - after)}"


def titles() -> set[str]:
    """Every title the templates write, and each quoted string of one that Alpine works out."""
    found: set[str] = set()
    for template in TEMPLATES.rglob("*.html"):
        for bound, value in TITLE.findall(template.read_text(encoding="utf-8")):
            found.update(QUOTED.findall(value) if bound else [value])
    return found


def test_every_button_a_shot_presses_is_on_a_page() -> None:
    """A button is found by its title, so one that was reworded would only fail partway through a run."""
    source = SCRIPT.read_text(encoding="utf-8")
    pressed = set(PRESSED.findall(source)) | {("", t) for t in SIDEBAR.findall(source)}
    written = titles()
    missing = sorted(
        title
        for starts, title in pressed
        if not any(w.startswith(title) if starts else w == title for w in written)
    )

    assert pressed
    assert not missing, f"no button has the title: {missing}"


@pytest.fixture(scope="module")
def report() -> ModuleType:
    """The module that writes the report, which needs no Playwright."""
    spec = importlib.util.spec_from_file_location("dojo_screenshots_report", REPORT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def written(page: Path) -> dict[str, dict[str, object]]:
    """The nodes a report page holds, by their id."""
    found = re.search(
        r"^const \{ themes, nodes \} = (.*);$",
        page.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert found is not None
    return {node["id"]: node for node in json.loads(found.group(1))["nodes"]}


def put(path: Path) -> None:
    """An empty file at `path`, which is all the report asks of a picture."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def test_a_picture_goes_in_its_guides_folder(report: ModuleType) -> None:
    assert report.picture_path("signal-lab/find", "dark") == "signal-lab/dark/find.webp"
    # a state has no guide
    assert report.picture_path("trial", "light") == "light/trial.webp"


def test_the_report_says_what_changed_and_what_failed(
    report: ModuleType, tmp_path: Path
) -> None:
    folder, docs = tmp_path / "diff", tmp_path / "docs"
    for name in ("same", "changed", "added"):
        put(docs / "guide" / "light" / f"{name}.webp")
    put(folder / "steps" / "light" / "trial.webp")
    put(folder / "before" / "guide" / "light" / "changed.webp")
    put(folder / "guide" / "light" / "changed.png")
    nodes = [
        report.Node("state:trial", "state", "trial", None, "A trial", "/", "job"),
        *(
            report.Node(
                f"shot:{n}",
                "shot",
                f"guide/{n}",
                "state:trial",
                "</script>",
                "/",
                "job",
            )
            for n in ("same", "changed", "added", "broken")
        ),
    ]

    page = report.write_report(
        folder,
        nodes,
        docs,
        ("light",),
        {"shot:broken": "boom"},
        ["guide/light/changed.webp"],
        ["guide/light/added.webp"],
    )
    found = written(page)

    assert {key: node["status"] for key, node in found.items()} == {
        "state:trial": "same",
        "shot:same": "same",
        "shot:changed": "changed",
        "shot:added": "new",
        "shot:broken": "failed",
    }
    assert found["shot:broken"]["error"] == "boom"
    assert found["shot:broken"]["images"] == {"light": {}}
    assert found["state:trial"]["images"] == {
        "light": {"after": "steps/light/trial.webp"}
    }
    assert found["shot:changed"]["images"] == {
        "light": {
            "after": "../docs/guide/light/changed.webp",
            "before": "before/guide/light/changed.webp",
            "diff": "guide/light/changed.png",
        }
    }
    # a `</script>` in the data would end the element that holds it
    assert page.read_text(encoding="utf-8").count("</script>") == 1


def test_clearing_the_report_leaves_other_files(
    report: ModuleType, tmp_path: Path
) -> None:
    gone = ["light/a.png", "before/light/a.webp", "steps/light/a.webp", "index.html"]
    for name in (*gone, "notes.txt"):
        put(tmp_path / name)

    report.clear_report(tmp_path, ("light", "dark"))

    assert not any((tmp_path / name).exists() for name in gone)
    assert (tmp_path / "notes.txt").exists()
