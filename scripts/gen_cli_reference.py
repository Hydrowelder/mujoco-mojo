# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Writes the command line reference of `mujoco-mojo` to `docs/reference/cli.md`.

The page is read off the Typer app itself, so every command, argument and option is on it with the type, default and help the command line gives, and it cannot drift from the code. It is a docs page like the others, in the Reference section: the docs site shows it, `scripts/gen_docs_source.py` bundles it into the package with the rest of the docs source, and SensAI answers questions about the commands from it.

Typer bundles its own copy of click (`typer._click`), so a `click.Group`, `click.Option` or `click.Argument` check on one of its commands is never true. This reads them by what they have instead: a command with `commands` is a group, and a parameter says what it is in `param_type_name`.

Many defaults on the command line come from the user's settings (the global `settings.toml` in the user config folder, a project's `.mujoco-mojo/settings.toml`, `MUJOCO_MOJO_*` variables), and the viewer default depends on whether this machine's MuJoCo can serve the web viewer. A page written from whatever machine ran the script would show that machine's values, and the test that checks the page would fail on any machine that differs. So the real command line is read in a child process on a clean footing (see `clean_environment`): an empty home, no `MUJOCO_MOJO_*` variables, and the viewer pinned to `web`.

Usage:
    python scripts/gen_cli_reference.py           # rewrite the page
    python scripts/gen_cli_reference.py --check   # exit 1 if the page is out of date, changing nothing

The pre-commit hook `gen-cli-reference` runs it when the command line changes, and a test fails if the page is stale.
"""

from __future__ import annotations

import enum
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import typer
from rich.text import Text
from typer.main import get_command

from mujoco_mojo.meta import USER_DIR_VARIABLES

ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "docs" / "reference" / "cli.md"

# the license header of the page, not of this script
# REUSE-IgnoreStart
SPDX_HEADER = """<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->"""
# REUSE-IgnoreEnd

_TYPE_NAMES = {
    "str": "text",
    "text": "text",
    "int": "integer",
    "integer": "integer",
    "int range": "integer",
    "integer range": "integer",
    "float": "number",
    "float range": "number",
    "path": "path",
    "boolean": "boolean",
}

_HEADER = (
    "<!-- Written by scripts/gen_cli_reference.py from the command line itself. "
    "Do not edit it by hand: change the command and run the script. -->"
)


def markdown_text(markup: str) -> str:
    """A help text as markdown, with its Rich markup taken out the way `--help` takes it out.

    The command line uses `[bold cyan]` for commands and code, which become backticks, and `[bold]` for emphasis; any other tag is dropped and its text kept. Lines of one paragraph are joined, as the terminal wraps them to its own width.

    Returns:
        The markdown.

    """
    text = re.sub(r"\[bold cyan\](.*?)\[/bold cyan\]", r"`\1`", markup, flags=re.DOTALL)
    text = re.sub(r"\[bold\](.*?)\[/bold\]", r"**\1**", text, flags=re.DOTALL)
    plain = Text.from_markup(text).plain
    paragraphs = [" ".join(part.split()) for part in plain.split("\n\n")]
    return "\n\n".join(p for p in paragraphs if p)


def _cell(text: str) -> str:
    """Text for a table cell: one line, with the pipes escaped."""
    return markdown_text(text).replace("\n\n", " ").replace("|", "\\|")


def _is_group(command: Any) -> bool:
    return hasattr(command, "commands")


def _visible_params(command: Any, kind: str) -> list[Any]:
    return [
        p
        for p in command.params
        if p.param_type_name == kind and not getattr(p, "hidden", False)
    ]


def walk(command: Any, path: list[str]) -> Iterator[tuple[list[str], Any]]:
    """Each command under `command`, with its path, in the order they are defined. Hidden ones are left out."""
    yield path, command
    for name, sub in getattr(command, "commands", {}).items():
        if not getattr(sub, "hidden", False):
            yield from walk(sub, [*path, name])


def _range_text(kind: Any) -> str:
    low, high = getattr(kind, "min", None), getattr(kind, "max", None)
    if low is not None and high is not None:
        return f"between {low} and {high}"
    if low is not None:
        return f"at least {low}"
    if high is not None:
        return f"at most {high}"
    return ""


def type_text(param: Any) -> str:
    """What a parameter takes: its type, the choices it is limited to or the range it is in, and whether it can be repeated."""
    kind = param.type
    if getattr(param, "count", False):
        return "count"
    if getattr(param, "is_flag", False):
        return "flag"
    choices = getattr(kind, "choices", None)
    if choices:
        text = "one of " + ", ".join(f"`{c}`" for c in choices)
    else:
        name = str(kind.name)
        text = _TYPE_NAMES.get(name, name)
        if name.endswith("range") and (limit := _range_text(kind)):
            text += f", {limit}"
    return f"{text}, repeatable" if getattr(param, "multiple", False) else text


def default_text(param: Any) -> str:
    """What a parameter is when it is left out: `required`, `none`, or its default value as the command line writes it."""
    if param.required:
        return "required"
    default = param.default
    if getattr(param, "count", False):
        return f"`{default or 0}`"
    if getattr(param, "is_flag", False):
        both = getattr(param, "secondary_opts", None)
        if both:
            return f"`{param.opts[0] if default else both[0]}`"
        return "on" if default else "off"
    if default is None or default in ([], ()):
        return "none"
    if isinstance(default, enum.Enum):
        default = default.value
    elif isinstance(default, list | tuple):
        default = ", ".join(str(item) for item in default)
    return f"`{default}`"


def option_names(param: Any) -> str:
    """The names an option goes by. A flag that can be turned off shows both ways, as `--resume` / `--no-resume`."""
    names = ", ".join(f"`{name}`" for name in param.opts)
    off = getattr(param, "secondary_opts", None)
    if off:
        names += " / " + ", ".join(f"`{name}`" for name in off)
    return names


def usage_line(path: list[str], command: Any) -> str:
    """The command as it is typed: the program and sub-commands, `[OPTIONS]`, then each argument in capitals."""
    words = [" ".join(path)]
    if _is_group(command):
        return f"{words[0]} [OPTIONS] COMMAND [ARGS]..."
    words.append("[OPTIONS]")
    for arg in _visible_params(command, "argument"):
        name = str(arg.name).upper()
        words.append(name if arg.required else f"[{name}]")
    return " ".join(words)


def anchor(path: list[str]) -> str:
    """Where the heading of a command is on the page."""
    return " ".join(path).replace(" ", "-")


def _summary(command: Any) -> str:
    """The first paragraph of a command's help."""
    return markdown_text(command.help or "").split("\n\n")[0]


def _table(headers: list[str], rows: list[list[str]]) -> str:
    """A markdown table with every column padded to its widest cell, so the source lines up."""
    widths = [max(len(cell) for cell in column) for column in zip(headers, *rows)]

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"

    rule = ["-" * w for w in widths]
    return "\n".join(
        [line(headers), line([":" + r[1:] for r in rule]), *(line(r) for r in rows)]
    )


def _commands_table(rows: list[tuple[list[str], Any]]) -> str:
    return _table(
        ["Command", "What it does"],
        [
            [f"[`{' '.join(path)}`](#{anchor(path)})", _cell(_summary(command))]
            for path, command in rows
        ],
    )


def _options_table(params: list[Any]) -> str:
    return _table(
        ["Option", "Type", "Default", "Description"],
        [
            [
                option_names(p),
                _cell(type_text(p)),
                default_text(p),
                _cell(getattr(p, "help", None) or ""),
            ]
            for p in params
        ],
    )


def _arguments_table(params: list[Any]) -> str:
    return _table(
        ["Argument", "Type", "Description"],
        [
            [
                f"`{str(p.name).upper()}`",
                _cell(type_text(p)),
                _cell(getattr(p, "help", None) or ""),
            ]
            for p in params
        ],
    )


def _section(path: list[str], command: Any) -> str:
    """The page's section for one command: its heading, description, usage and tables, one heading level deeper for each sub-command it sits under."""
    level = "#" * len(path)
    blocks = [f"{level} `{' '.join(path)}`"]
    if command.help:
        blocks.append(markdown_text(command.help))
    blocks.append(f'``` bash linenums="0"\n{usage_line(path, command)}\n```')
    arguments = _visible_params(command, "argument")
    if arguments:
        blocks.append("**Arguments**\n\n" + _arguments_table(arguments))
    options = _visible_params(command, "option")
    if options:
        blocks.append("**Options**\n\n" + _options_table(options))
    if _is_group(command):
        subs = [(p, c) for p, c in walk(command, path) if len(p) == len(path) + 1]
        blocks.append("**Commands**\n\n" + _commands_table(subs))
    return "\n\n".join(blocks)


def clean_environment(home: str) -> dict[str, str]:
    """The environment to read the real command line in: this one with `home` as the home directory and none of the variables that move the user folders (`USER_DIR_VARIABLES`), so no global settings file is found, no `MUJOCO_MOJO_*` variable (so no setting is overridden), and the viewer set to `web`. The viewer default is the one that comes from the machine and not from the code (`web` where MuJoCo can serve it, `opengl` where it cannot), so it is pinned to one value for the page to read the same everywhere."""
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("MUJOCO_MOJO_") and name not in USER_DIR_VARIABLES
    }
    environment.update(
        HOME=home,
        USERPROFILE=home,
        PYTHONIOENCODING="utf-8",
        MUJOCO_MOJO_RELOADED__UI="web",
    )
    return environment


def render_here(app: typer.Typer | None = None, program: str = "mujoco-mojo") -> str:
    """The text of the page for `app` as this process reads it, the `mujoco-mojo` command line unless another is given. Its defaults are this machine's, so the real command line is read with `render`, which cleans them."""
    if app is None:
        from mujoco_mojo.utils.layers.cli import cli_app

        app = cli_app
    root = get_command(app)
    top = [(p, c) for p, c in walk(root, [program]) if len(p) == 2]
    blocks = [
        _HEADER,
        SPDX_HEADER,
        "# Command Line Reference",
        f"Every `{program}` command with its arguments and options. Add `--help` to any command to see the same in your terminal.",
        _commands_table(top),
    ]
    global_options = _visible_params(root, "option")
    if global_options:
        blocks.append("## Global options\n\n" + _options_table(global_options))
    for path, command in walk(root, [program]):
        if len(path) > 1:
            blocks.append(_section(path, command))
    return "\n\n".join(blocks) + "\n"


def render(app: typer.Typer | None = None, program: str = "mujoco-mojo") -> str:
    """The text of the page for `app`, the `mujoco-mojo` command line unless another is given. The real command line is read in a child process on the clean footing `clean_environment` gives, and the page comes back through a file, so anything the import prints cannot get into it."""
    if app is not None:
        return render_here(app, program)
    with tempfile.TemporaryDirectory() as home:
        page = Path(home) / "cli.md"
        done = subprocess.run(  # noqa: S603, this script started again
            [sys.executable, str(Path(__file__).resolve()), "--render-to", str(page)],
            cwd=home,
            env=clean_environment(home),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"reading the command line failed:\n{done.stdout}\n{done.stderr}"
            )
        return page.read_text(encoding="utf-8")


def stale(page: str | None = None) -> bool:
    """Whether the page is missing or differs from what the command line gives, which is `page` when it is already rendered (reading the command line takes a moment)."""
    if page is None:
        page = render()
    return not OUTPUT.is_file() or OUTPUT.read_text(encoding="utf-8") != page


def main(argv: list[str]) -> int:
    """Writes the command line reference page, or checks that it is current."""
    if "--render-to" in argv:
        # what `render` runs in its child process: this process's own reading of the command line
        target = Path(argv[argv.index("--render-to") + 1])
        target.write_text(render_here(), encoding="utf-8", newline="\n")
        return 0
    page = render()
    if "--check" in argv:
        if stale(page):
            print(f"out of date: {OUTPUT.relative_to(ROOT)}")
            print("Run: python scripts/gen_cli_reference.py")
        return 1 if stale(page) else 0
    if stale(page):
        OUTPUT.write_text(page, encoding="utf-8", newline="\n")
        print(f"Written -> {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
