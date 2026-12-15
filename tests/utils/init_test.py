import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import polars as pl
import pytest
from typer.testing import CliRunner

import mujoco_mojo.settings as settings_module
from mujoco_mojo.meta import DOCS_SOURCE_DIR
from mujoco_mojo.stochas import DistName, DistributionDict, UniformDistribution
from mujoco_mojo.utils.defaults import (
    DEFAULT_WORKDIR,
    NAMED_VALUES_FNAME,
    STOCHAS_DIR_NAME,
    STOCHAS_DISTS_FNAME,
)
from mujoco_mojo.utils.layers.cli import cli_app


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty directory to run `init` in, with a global settings file already present so it does not ask to make one."""
    global_settings = tmp_path / "global" / "settings.toml"
    global_settings.parent.mkdir()
    global_settings.write_text("")
    monkeypatch.setattr(settings_module, "GLOBAL_SETTINGS_FILE", global_settings)
    work = tmp_path / "project"
    work.mkdir()
    monkeypatch.chdir(work)
    return work


def test_the_reloaded_script_leaves_the_viewer_to_the_settings(project: Path) -> None:
    """A viewer written into the script would be right for the machine `init` ran on and wrong for any other the project is used on."""
    result = CliRunner().invoke(cli_app, ["init"])

    assert result.exit_code == 0, result.output
    script = project / "scripts" / "reloaded.sh"
    assert "-ui" not in script.read_text()
    assert "-g simulation.generate" in script.read_text()
    assert script.stat().st_mode & 0o111


def run_init() -> str:
    result = CliRunner().invoke(cli_app, ["init"])

    assert result.exit_code == 0, result.output
    return result.output


@pytest.mark.skipif(
    shutil.which("bash") is None or sys.platform == "win32", reason="needs bash"
)
@pytest.mark.parametrize("script", ["run.sh", "reloaded.sh"])
def test_the_scripts_run_from_the_project_folder(
    project: Path, tmp_path: Path, script: str
) -> None:
    """Reloaded imports and watches what is in the folder it starts in, which has to be the project's and not `scripts/`."""
    run_init()
    stand_in = tmp_path / "bin" / "mujoco-mojo"
    stand_in.parent.mkdir()
    stand_in.write_text("#!/bin/bash\npwd\n")
    stand_in.chmod(0o755)

    result = subprocess.run(
        ["bash", str(project / "scripts" / script)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{stand_in.parent}{os.pathsep}{os.environ['PATH']}",
        },
    )

    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()).resolve() == project.resolve()


def test_a_scripts_folder_that_is_there_is_used(project: Path) -> None:
    (project / "scripts").mkdir()
    (project / "scripts" / "mine.sh").write_text("# mine\n", encoding="utf-8")

    run_init()

    assert (project / "scripts" / "run.sh").is_file()
    assert (project / "scripts" / "mine.sh").read_text(encoding="utf-8") == "# mine\n"


def test_a_file_named_scripts_stops_init_before_anything_is_written(
    project: Path,
) -> None:
    (project / "scripts").write_text("mine\n", encoding="utf-8")

    result = CliRunner().invoke(cli_app, ["init"])

    assert result.exit_code == 1
    assert "already exist" in result.output
    assert not (project / "simulation.py").exists()


class TestTheAgentsFile:
    """`init` writes an AGENTS.md that tells coding agents where the Mojo guides are, so an agent that never heard of Mojo can still find them."""

    def test_it_is_written_and_points_at_the_guides_command(
        self, project: Path
    ) -> None:
        run_init()

        text = (project / "AGENTS.md").read_text(encoding="utf-8")
        assert text.startswith("# MuJoCo Mojo")
        assert "`mujoco-mojo docs path`" in text

    def test_every_file_it_names_is_in_the_bundle(self, project: Path) -> None:
        """A guide renamed in the docs would leave every new project pointing at nothing."""
        run_init()

        named = re.findall(
            r"`([\w./-]+\.md)`", (project / "AGENTS.md").read_text(encoding="utf-8")
        )

        assert "docs/user-guides/workflow/getting-started.md" in named
        assert "docs/reference/cli.md" in named
        for path in named:
            assert (DOCS_SOURCE_DIR / path).is_file(), path

    def test_the_scripts_it_names_are_the_ones_init_writes(self, project: Path) -> None:
        run_init()

        text = (project / "AGENTS.md").read_text(encoding="utf-8")
        named = re.findall(r"`bash ([\w./]+)`", text)
        assert len(named) == 2
        for script in named:
            assert (project / script).is_file(), script

    def test_it_is_listed_with_the_other_files_init_wrote(self, project: Path) -> None:
        output = run_init()

        assert "AGENTS.md" in output
        assert "points coding agents at the guides" in output

    def test_an_agents_file_that_is_there_is_left_alone(self, project: Path) -> None:
        (project / "AGENTS.md").write_text("# Mine\n\nKeep this.\n", encoding="utf-8")

        output = run_init()

        assert (project / "AGENTS.md").read_text(
            encoding="utf-8"
        ) == "# Mine\n\nKeep this.\n"
        assert "points coding agents at the guides" not in output

    def test_and_the_text_to_add_is_shown_whole_for_copying(
        self, project: Path
    ) -> None:
        (project / "AGENTS.md").write_text("# Mine\n", encoding="utf-8")

        output = run_init()

        assert "AGENTS.md already exists, so it was left alone" in output
        # a line of it, unbroken: no wrapping of rich's own in text meant to be copied
        assert (
            "- Run the campaign with `bash scripts/run.sh` and open the interactive viewer with `bash scripts/reloaded.sh`."
            in output
        )

    def test_the_other_files_are_written_whether_or_not_it_was(
        self, project: Path
    ) -> None:
        (project / "AGENTS.md").write_text("# Mine\n", encoding="utf-8")

        run_init()

        for name in ("simulation.py", "scripts/run.sh", "scripts/reloaded.sh"):
            assert (project / name).is_file(), name

    def test_an_existing_script_still_stops_init_and_no_agents_file_is_written(
        self, project: Path
    ) -> None:
        (project / "simulation.py").write_text("# mine\n", encoding="utf-8")

        result = CliRunner().invoke(cli_app, ["init"])

        assert result.exit_code == 1
        assert "already exist" in result.output
        assert not (project / "AGENTS.md").exists()

    def test_a_second_run_does_not_rewrite_it(self, project: Path) -> None:
        run_init()
        (project / "AGENTS.md").write_text("# Edited by hand\n", encoding="utf-8")
        for name in ("simulation.py", "scripts/run.sh", "scripts/reloaded.sh"):
            (project / name).unlink()

        run_init()

        assert (project / "AGENTS.md").read_text(
            encoding="utf-8"
        ) == "# Edited by hand\n"

    def test_the_optimizer_project_gets_it_too(self, project: Path) -> None:
        result = CliRunner().invoke(cli_app, ["init", "--optimizer"])

        assert result.exit_code == 0, result.output
        assert (project / "AGENTS.md").is_file()


class TestWhenClaudeMdIsInTheWay:
    """Claude Code reads CLAUDE.md instead of AGENTS.md when both are there, so a project with one would never see the pointer."""

    HINT = "Add this line to it so it reads AGENTS.md too"

    @staticmethod
    def flat(output: str) -> str:
        """The output on one line, since rich wraps a sentence at the width of the terminal."""
        return " ".join(output.split())

    def test_a_claude_file_in_the_project_gets_a_hint_to_import_agents_md(
        self, project: Path
    ) -> None:
        (project / "CLAUDE.md").write_text("# Notes\n", encoding="utf-8")

        output = run_init()

        assert self.HINT in self.flat(output)
        assert "@AGENTS.md" in output

    def test_one_in_a_folder_above_counts_too(self, project: Path) -> None:
        (project.parent / "CLAUDE.md").write_text("# Notes\n", encoding="utf-8")

        assert self.HINT in self.flat(run_init())

    def test_one_that_already_imports_it_gets_no_hint(self, project: Path) -> None:
        (project / "CLAUDE.md").write_text("# Notes\n\n@AGENTS.md\n", encoding="utf-8")

        assert self.HINT not in self.flat(run_init())

    def test_no_claude_file_gets_no_hint(self, project: Path) -> None:
        output = run_init()

        assert self.HINT not in self.flat(output)
        assert "CLAUDE.md" not in output

    def test_the_hint_comes_with_an_existing_agents_file_too(
        self, project: Path
    ) -> None:
        (project / "AGENTS.md").write_text("# Mine\n", encoding="utf-8")
        (project / "CLAUDE.md").write_text("# Notes\n", encoding="utf-8")

        assert self.HINT in self.flat(run_init())


class TestThePostProcessFiles:
    """A project gets a `post_process.py` that plots its job's inputs with Trendify, and a script that runs it."""

    def test_the_monte_carlo_project_gets_both_and_the_script_runs_the_file(
        self, project: Path
    ) -> None:
        run_init()

        assert (project / "post_process.py").is_file()
        assert (project / "scripts" / "post_process.sh").stat().st_mode & 0o111

    def test_they_are_listed_with_the_other_files_init_wrote(
        self, project: Path
    ) -> None:
        output = run_init()

        assert "post_process.py" in output
        assert "plot the inputs and outputs with Trendify" in output
        assert "bash scripts/post_process.sh" in output

    def test_the_optimizer_project_gets_both_too(self, project: Path) -> None:
        result = CliRunner().invoke(cli_app, ["init", "--optimizer"])

        assert result.exit_code == 0, result.output
        assert (project / "post_process.py").is_file()
        assert (project / "scripts" / "post_process.sh").stat().st_mode & 0o111
        assert "bash scripts/post_process.sh" in result.output

    def test_files_that_are_there_are_left_alone(self, project: Path) -> None:
        (project / "post_process.py").write_text("# mine\n", encoding="utf-8")
        (project / "scripts").mkdir()
        script = project / "scripts" / "post_process.sh"
        script.write_text("# also mine\n", encoding="utf-8")

        output = run_init()

        assert (project / "post_process.py").read_text(encoding="utf-8") == "# mine\n"
        assert script.read_text(encoding="utf-8") == "# also mine\n"
        assert "post_process" not in output
        assert (project / "simulation.py").is_file()

    def test_one_that_is_missing_is_still_written(self, project: Path) -> None:
        (project / "post_process.py").write_text("# mine\n", encoding="utf-8")

        run_init()

        assert (project / "post_process.py").read_text(encoding="utf-8") == "# mine\n"
        assert (project / "scripts" / "post_process.sh").is_file()

    def test_the_generator_hands_each_trial_what_it_saved(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The telemetry and its metadata, what the trial drew, how its requirements came out, and the job's distributions."""
        run_init()
        workdir = project / DEFAULT_WORKDIR
        write_job(workdir)
        trial = workdir / "trials" / "trial_000"
        pl.DataFrame({"time": [0.0, 1.0]}).write_parquet(trial / "telemetry.parquet")
        (trial / NAMED_VALUES_FNAME).write_text(
            json.dumps({"drift": {"name": "drift", "stored_value": [0.1]}})
        )
        (trial / "requirements.json").write_text(
            json.dumps([{"name": "settles", "passed": True, "message": "ok"}])
        )
        post_process = load_post_process(project)
        seen: list[tuple[Any, ...]] = []

        def keep(*loaded: Any, once: bool) -> list[Any]:
            seen.append((*loaded, once))
            return []

        monkeypatch.setattr(post_process, "trial_records", keep)

        later = workdir / "trials" / "trial_002"
        pl.DataFrame({"time": [0.0]}).write_parquet(later / "telemetry.parquet")
        (later / NAMED_VALUES_FNAME).write_text(
            json.dumps({"drift": {"name": "drift", "stored_value": [0.5]}})
        )

        post_process.generate_records(trial)
        post_process.generate_records(workdir / "trials" / "trial_001")
        post_process.generate_records(later)

        # the second trial saved no telemetry, so it has nothing more to plot, and only the first adds what a plot needs once
        assert [loaded[-1] for loaded in seen] == [True, False]
        df, column_metadata, named_values, requirements, distributions, _ = seen[0]
        assert df["time"].to_list() == [0.0, 1.0]
        assert column_metadata == {}
        assert list(named_values) == ["drift"]
        assert [r.name for r in requirements] == ["settles"]
        assert list(distributions) == ["drift"]

    @pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
    def test_the_script_renders_a_plot_of_each_input_into_the_workdir(
        self, project: Path
    ) -> None:
        """Runs `post_process.sh` itself on a job in the workdir `run.sh` writes to: each trial is given to the generator, and the plots land in the workdir."""
        run_init()
        workdir = project / DEFAULT_WORKDIR
        write_job(workdir)
        # the entry point `trendify` is in the folder of the interpreter that runs the tests
        env = {
            **os.environ,
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        }

        result = subprocess.run(
            ["bash", str(project / "scripts" / "post_process.sh")],
            capture_output=True,
            text=True,
            env=env,
        )

        assert result.returncode == 0, result.stdout + result.stderr
        plot = (
            workdir / "trendify" / "assets" / "inputs" / "uncategorized" / "drift.jpg"
        )
        assert plot.is_file()
        assert not (project / "trendify").exists()


def load_post_process(project: Path) -> ModuleType:
    """The `post_process.py` that `init` wrote, imported."""
    spec = importlib.util.spec_from_file_location(
        "post_process", project / "post_process.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_job(workdir: Path) -> None:
    """A job with one uniform input that four trials drew."""
    table = DistributionDict()
    table.update(
        UniformDistribution(
            name=DistName("drift"),
            nominal=0.5,
            low=0.0,
            high=1.0,
            category="uncategorized",
        )
    )
    (workdir / STOCHAS_DIR_NAME).mkdir(parents=True)
    (workdir / STOCHAS_DIR_NAME / STOCHAS_DISTS_FNAME).write_text(
        table.model_dump_json()
    )
    for number, value in enumerate([0.1, 0.4, 0.5, 0.9]):
        folder = workdir / "trials" / f"trial_{number:03d}"
        folder.mkdir(parents=True)
        (folder / NAMED_VALUES_FNAME).write_text(
            json.dumps({"drift": {"stored_value": [value]}})
        )
