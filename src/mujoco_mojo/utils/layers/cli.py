# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Defines the CLI for mujoco-mojo."""

from __future__ import annotations

import importlib
import inspect
import logging
import os
import sys
import threading
from collections.abc import Callable
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, overload

import typer
from rich.align import Align
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# get logger is not called at the top of this module since it MUST be called after setup_logger is run
# but since setup_logger doesnt know its verbosity until runtime get_logger needs to be called AS NEEDED
from mujoco_mojo.examples import EXAMPLES, ExampleName
from mujoco_mojo.meta import ALL_INTERFACES, home_relative
from mujoco_mojo.settings import MujocoMojoSettings
from mujoco_mojo.stochas import NOMINAL_TRIAL_NUM
from mujoco_mojo.typing import Direction, Sampler, StudioGraphics, UserInterface
from mujoco_mojo.utils.arguments import smart_parse, split_keyword
from mujoco_mojo.utils.log import get_logger, setup_logger
from mujoco_mojo.utils.statusing import ExecutionMode
from mujoco_mojo.utils.utils import find_free_port, get_local_ip, make_executable
from mujoco_mojo.utils.watching import WatchOutcome, watch_job

from ..defaults import (
    DEFAULT_MC_N_TRIAL,
    DEFAULT_OP_N_TRIAL,
    DEFAULT_RUNTIME,
    DEFAULT_SEED,
    DEFAULT_WORKDIR,
    STUDY_DB_FNAME,
)

if TYPE_CHECKING:
    from mujoco_mojo.utils.runner import MojoRunner

console = Console()

VERSION = version("mujoco-mojo")

# Loaded once, at CLI startup - every mujoco-mojo invocation is a fresh
# process, so "once at import time" already means "current settings.toml as
# of this run," the same freshness a per-command MujocoMojoSettings() call
# would give. Referencing its fields directly as each promoted option's
# literal default (instead of a None sentinel resolved inside the command
# body) is what lets `--help` show the real effective value for that flag,
# exactly like every other default in this file already does - a None
# sentinel would otherwise just show up as "None" in --help, hiding the
# value a user would actually get. `Final` (pyright-enforced, not a runtime
# guard) so a stray `_SETTINGS = ...` typo'd into some command body later
# can't silently shadow/reassign the one shared instance every command's
# defaults were already computed from at import time.
_SETTINGS: Final = MujocoMojoSettings()


# "MUJOCO" and "MOJO" in the ANSI Shadow figlet font
_LOGO_LINES = [
    "███╗   ███╗██╗   ██╗     ██╗ ██████╗  ██████╗ ██████╗       ███╗   ███╗ ██████╗      ██╗ ██████╗ ",
    "████╗ ████║██║   ██║     ██║██╔═══██╗██╔════╝██╔═══██╗      ████╗ ████║██╔═══██╗     ██║██╔═══██╗",
    "██╔████╔██║██║   ██║     ██║██║   ██║██║     ██║   ██║      ██╔████╔██║██║   ██║     ██║██║   ██║",
    "██║╚██╔╝██║██║   ██║██   ██║██║   ██║██║     ██║   ██║      ██║╚██╔╝██║██║   ██║██   ██║██║   ██║",
    "██║ ╚═╝ ██║╚██████╔╝╚█████╔╝╚██████╔╝╚██████╗╚██████╔╝      ██║ ╚═╝ ██║╚██████╔╝╚█████╔╝╚██████╔╝",
    "╚═╝     ╚═╝ ╚═════╝  ╚════╝  ╚═════╝  ╚═════╝ ╚═════╝       ╚═╝     ╚═╝ ╚═════╝  ╚════╝  ╚═════╝ ",
]

_SHADES = [
    "#67e8f9",
    "#22d3ee",
    "#06b6d4",
    "#0891b2",
    "#0e7490",
    "#155e75",
]


def print_logo() -> None:
    """Prints the logo."""
    body = Text(justify="center")
    for i, (line, shade) in enumerate(zip(_LOGO_LINES, _SHADES)):
        body.append(line, style=f"bold {shade}")
        if i != len(_LOGO_LINES) - 1:
            body.append("\n")

    console.print(
        Panel(
            Align.center(body),
            expand=False,
            border_style="cyan",
            subtitle=f"[dim]v{VERSION}[/dim]",
        )
    )


def _setup_cli_logging(verbose: int, quiet: int) -> logging.Logger:
    level = logging.INFO - (verbose * 10) + (quiet * 10)
    return setup_logger(level=level)


def _is_file_reference(target: str) -> bool:
    """Whether `target` names a Python file and not a module: it ends in `.py` or holds a path separator."""
    return target.lower().endswith(".py") or "/" in target or os.sep in target


def _import_target(target: str) -> ModuleType | None:
    """Imports the module, or the Python file, that `target` names, and returns None when there is no such module or file. A file is imported by its name, as a script's own folder is on `sys.path`, so it can import the files beside it and `importlib.reload` can find it again."""
    if not _is_file_reference(target):
        try:
            return importlib.import_module(target)
        except ModuleNotFoundError as e:
            # only a missing target is a missing module, not one that the target imports
            if e.name == target or target.startswith(f"{e.name}."):
                return None
            raise
    file = Path(target).expanduser().resolve()
    if not file.is_file():
        return None
    if str(file.parent) not in sys.path:
        sys.path.insert(0, str(file.parent))
    name = file.stem
    imported = sys.modules.get(name)
    if imported is not None:
        imported_from = getattr(imported, "__file__", None)
        if imported_from is None or Path(imported_from).resolve() != file:
            raise ImportError(
                f"A module named `{name}` is already imported from somewhere else, so `{file}` cannot be imported under that name. Rename the file."
            )
    return importlib.import_module(name)


@overload
def _load_func(
    path: str, _return_module: Literal[False] = False, *, quiet: bool = False
) -> Callable[..., Any]: ...
@overload
def _load_func(
    path: str, _return_module: Literal[True], *, quiet: bool = False
) -> tuple[Callable[..., Any], ModuleType]: ...
def _load_func(
    path: str, _return_module: bool = False, *, quiet: bool = False
) -> Callable[..., Any] | tuple[Callable[..., Any], ModuleType]:
    """Helper to dynamically import user logic, supporting classes and methods.

    The path is one of three forms: a dotted path (`pkg.module.Class.method`), where the longest importable prefix is the module; a module and an attribute path split by a colon (`pkg.module:Class.method`), the form entry points and uvicorn use; or a Python file and an attribute path split by a colon (`path/to/file.py:Class.method`), where the file is imported as a module named after it, with its folder on `sys.path` as it is for a script, so it can import its siblings and be reloaded.

    If `_return_module` is set, returns a `(obj, module)` tuple, where `module` is the importable module the path resolved against (e.g. a package `__init__` re-exporting a class), as opposed to the module the attribute is actually defined in. Reloading that module is what's needed to pick up re-exported names after an edit.

    A path that cannot be loaded is printed and ends the command, unless `quiet` is set, which raises a `ValueError` with the reason instead and prints nothing, for a caller that carries on.
    """
    if "." not in sys.path:
        sys.path.insert(0, ".")

    mod = None
    attr_parts = None
    import_error: Exception | None = None

    if ":" in path:
        # an attribute path never holds a colon, so the last one splits, which leaves a Windows drive letter in the file
        target, _, attribute = path.rpartition(":")
        attr_parts = attribute.split(".")
        if target and "" not in attr_parts:
            try:
                mod = _import_target(target)
            except Exception as e:
                import_error = e
    else:
        parts = path.split(".")

        # try to find the longest importable module path
        for i in range(len(parts) - 1, 0, -1):
            mod_path = ".".join(parts[:i])
            try:
                mod = importlib.import_module(mod_path)
                attr_parts = parts[i:]
                break
            except ModuleNotFoundError as e:
                # only keep trying shorter prefixes if mod_path itself (or one of its
                # parent packages) is what's missing - otherwise mod_path exists but
                # failed to import for some other reason, which is a real error
                if e.name == mod_path or mod_path.startswith(f"{e.name}."):
                    continue
                import_error = e
                break
            except Exception as e:
                import_error = e
                break

    if import_error is not None:
        if quiet:
            raise ValueError(
                f"Failed to import module for `{path}`: {import_error}"
            ) from import_error
        logger = get_logger(__name__)
        console.print(
            f"[bold red]Error:[/bold red] Failed to import module for [bold green]`{path}`[/bold green]: {import_error}"
        )
        logger.error(
            f"Failed to import module for `{path}`",
            exc_info=import_error,
            extra={"file_only": True},
        )
        raise typer.Exit(code=1)

    if mod is None or attr_parts is None:
        if quiet:
            raise ValueError(f"Could not find module for `{path}`")
        logger = get_logger(__name__)
        console.print(
            f"[bold red]Error:[/bold red] Could not find module for [bold green]`{path}`[/bold green]"
        )
        logger.error(f"Could not find module for `{path}`", extra={"file_only": True})
        raise typer.Exit(code=1)

    # drill down to the attributes (Class -> Method)
    try:
        obj = mod
        for part in attr_parts:
            obj = getattr(obj, part)
    except AttributeError as e:
        if quiet:
            raise ValueError(f"`{path}` not found: {e}") from e
        logger = get_logger(__name__)
        console.print(
            f"[bold red]Error:[/bold red] [bold green]`{path}`[/bold green] not found: {e}"
        )
        logger.exception(f"`{path}`not found: {e}", extra={"file_only": True})
        raise typer.Exit(code=1)

    if not callable(obj):
        if quiet:
            raise ValueError(
                f"`{path}` resolved to a {type(obj).__name__}, which is not callable."
            )
        logger = get_logger(__name__)
        console.print(
            f"[bold red]Error:[/bold red] [bold green]`{path}`[/bold green] resolved to a "
            f"[bold]{type(obj).__name__}[/bold], which is not callable."
        )
        logger.error(
            f"`{path}` resolved to a non-callable {type(obj).__name__}",
            extra={"file_only": True},
        )
        raise typer.Exit(code=1)

    if _return_module:
        return obj, mod
    return obj


def _process_kwargs(kwargs: list[str]) -> dict[str, Any]:
    """Parses keyword arguments such as ["key=val", "name=gable"] into {"key": "val", "name": "gable"}."""
    processed_kwargs = {}
    for kv in kwargs:
        try:
            k, v = split_keyword(kv)
        except ValueError as e:
            console.print(f"[bold red]Error:[/bold red] {escape(str(e))}")
            get_logger(__name__).error(str(e), extra={"file_only": True})
            raise typer.Exit(1)
        processed_kwargs[k] = v
    return processed_kwargs


# this `if True` is just so I can collapse this code block
if True:
    # main
    VerboseType = Annotated[
        int,
        typer.Option(
            "--verbose",
            "-v",
            help="Increase verbosity (can be repeated, e.g., -vv for DEBUG).",
            count=True,
        ),
    ]
    QuietType = Annotated[
        int,
        typer.Option(
            "--quiet",
            "-q",
            help="Decrease verbosity (can be repeated, e.g., -qq for ERROR).",
            count=True,
        ),
    ]

    # mojo runner
    GeneratorType = Annotated[
        str,
        typer.Option(
            "--generator",
            "-g",
            help="Path to generator: a dotted path ('sim.gen'), a module and function ('sim:gen'), or a Python file and function ('path/to/sim.py:gen')",
            show_default=False,
        ),
    ]
    RuntimeType = Annotated[
        str | None,
        typer.Option(
            "--runtime",
            "-r",
            help="Runtime to use to run dynamics, as a dotted path ('sim.run'), a module and function ('sim:run'), or a Python file and function ('path/to/sim.py:run')",
        ),
    ]
    ObjectiveType = Annotated[
        str,
        typer.Option(
            "--objective",
            "-ob",
            help="Objective function to score the model, as a dotted path ('sim.score'), a module and function ('sim:score'), or a Python file and function ('path/to/sim.py:score')",
        ),
    ]
    PostProcessorType = Annotated[
        str | None,
        typer.Option(
            "--post-processor",
            "-p",
            help="Optional runtime path",
        ),
    ]
    WorkdirType = Annotated[
        Path,
        typer.Option(
            "--workdir",
            "-w",
            help="Workspace directory. The job will be executed out of this directory. It will be made if it does not already exist.",
        ),
    ]
    ModelConfigNameType = Annotated[
        str | None,
        typer.Option(
            "--model-config-name",
            "-mcn",
            help="Name for model dump file (e.g. 'model_config.json')",
        ),
    ]
    XMLNameType = Annotated[
        str,
        typer.Option(
            "--xml-name",
            "-xml",
            help="Name for XML file (e.g. 'model.xml')",
        ),
    ]
    ResumeType = Annotated[
        bool,
        typer.Option(
            "--resume/--no-resume",
            help="Resume from previous state on disk",
        ),
    ]
    CleanWorkdirType = Annotated[
        bool,
        typer.Option(
            "--clean-workdir/--no-clean-workdir",
            help="Delete the workdir before running (mutually exclusive with --resume)",
        ),
    ]
    ArgsType = Annotated[
        list[str],
        typer.Option(
            "--arg",
            "-a",
            help=(
                "Positional arg passed to the [bold cyan]generator[/bold cyan], the [bold magenta]runtime[/bold magenta], and the objective. "
                "Repeat for multiple values (e.g., [italic]--arg high_friction --arg 1.5[/italic]). "
                "Values are [bold yellow]smart-parsed[/bold yellow] (e.g., '1.5' becomes a float and 'false' a bool). "
                "All of those functions get the same values, so each must accept them."
            ),
        ),
    ]
    KwargsType = Annotated[
        list[str],
        typer.Option(
            "--kwarg",
            "-k",
            help=(
                "Keyword arg (key=value) passed to the [bold cyan]generator[/bold cyan], the [bold magenta]runtime[/bold magenta], and the objective. "
                "Each function receives only the keywords it accepts, and a keyword that none of them accept is an error. "
                "Example: [italic]--kwarg mode='fast' --kwarg complexity=10[/italic]. "
                "Strings with special characters should be [underline]single-quoted[/underline] inside the double quotes."
            ),
        ),
    ]
    ExecutionModeType = Annotated[
        ExecutionMode,
        typer.Option(
            "--execution-mode",
            "-em",
            help="The strategy used to execute trials.",
            case_sensitive=False,
        ),
    ]
    TrialNumType = Annotated[
        int,
        typer.Option(
            "--trial-num",
            "-tn",
            help="Specific trial number to run ([italic]-tn 5[/italic])",
        ),
    ]
    PaddingType = Annotated[
        int | None,
        typer.Option(
            "--padding",
            min=1,
            help=(
                "Zero-padding width of the trial folder name ([italic]--padding 3[/italic] gives [italic]trial_007[/italic]). "
                "Defaults to no padding for a single trial. SLURM workers pass the width of the whole job so their folders match."
            ),
        ),
    ]
    TrialNumsType = Annotated[
        list[int],
        typer.Option(
            "--trial-num",
            "-tn",
            help="Specific trial numbers to run ([italic]-tn 5 -tn 42[/italic])",
        ),
    ]
    SeedType = Annotated[
        int | None,
        typer.Option(
            "--seed",
            "-s",
            help="Seed to use for the job.",
        ),
    ]
    OverridesType = Annotated[
        Path | None,
        typer.Option(
            "--overrides",
            "-o",
            help="File which contains NamedValue overrides to use in all trials.",
        ),
    ]
    # monte carlo
    NTrialType = Annotated[
        int,
        typer.Option(
            "--n-trial",
            "-nt",
            help="Number of trials to be performed in the job.",
        ),
    ]
    NProcType = Annotated[
        int,
        typer.Option(
            "--n-proc",
            "-np",
            help="Parallel processes to use in executing tasks (such as running Monte Carlo or status file proccessing for the Dojo process)."
            " [bold red underline]Be a good citizen.[/bold red underline] It is easy to abuse this command. Only use what resouces you [bold white underline]absolutely need[/bold white underline].",
        ),
    ]

    # Dojo
    DojoWorkdirType = Annotated[
        Path,
        typer.Argument(
            help="Workspace directory to build the Dojo process for. This should be the same argument as what is used for other mujoco-mojo run commands.",
        ),
    ]
    HostType = Annotated[
        str,
        typer.Option(
            "--host",
            "-h",
            help="What host IP should be used to serve the process. [bold]127.0.0.1[/bold] keeps the Dojo, the docs server and the browser viewer of Reloaded ([bold]-ui web[/bold]) to this machine. [bold]0.0.0.0[/bold] opens them to every network interface without encryption, and only the Dojo can ask for a password, so use it only on a network you trust.",
        ),
    ]
    PortType = Annotated[
        int,
        typer.Option(
            "--port",
            "-p",
            help="Port number to use to serve the process. Auto-selects the next free port at or after this one if it's already taken.",
        ),
    ]
    DojoPassword = Annotated[
        str | None,
        typer.Option(
            "--password",
            "-pw",
            help="Enable Basic Auth protection",
        ),
    ]

    # docs
    DocsRebuildType = Annotated[
        bool,
        typer.Option(
            "--rebuild",
            help="Build the docs again even if this version's docs are already built.",
        ),
    ]
    # a None sentinel and not the installed version: the version is not a fixed value, and the generated command line reference has to read the same wherever it is written
    DocsVersionType = Annotated[
        str | None,
        typer.Option(
            "--version",
            help="Which version's docs to serve, such as 2.7.1. Defaults to the installed version. Another version has to have been built already, by an install of that version.",
        ),
    ]

    # examples
    ExampleNameType = Annotated[
        ExampleName,
        typer.Argument(
            help="Which example to open. [dim]mujoco-mojo examples list[/dim] says what each one models.",
            case_sensitive=False,
        ),
    ]
    # a None sentinel because the default depends on the example
    ExampleWorkdirType = Annotated[
        Path | None,
        typer.Option(
            "--workdir",
            "-w",
            help="Workspace directory the example's trials are written to. Defaults to a folder named for the example in [italic]mojo-examples[/italic], in the current directory.",
            show_default=False,
        ),
    ]

    # Reloaded
    ConfigPathFileType = Annotated[
        Path | None,
        typer.Option(
            "--config",
            "-c",
            help="File which contains a model config definition. Mutually exclusive with the generator option.",
        ),
    ]
    ReloadedObjectiveType = Annotated[
        str | None,
        typer.Option(
            "--objective",
            "-ob",
            help="Objective function to score each run of the runtime, as an optimization scores a trial, as a dotted path ('sim.score'), a module and function ('sim:score'), or a Python file and function ('path/to/sim.py:score'). The score shows after every run, beside the one before it.",
        ),
    ]
    ReloadedGeneratorType = Annotated[
        str | None,
        typer.Option(
            "--generator",
            "-g",
            help="Path to generator: a dotted path ('sim.gen'), a module and function ('sim:gen'), or a Python file and function ('path/to/sim.py:gen')",
        ),
    ]

    WatchType = Annotated[
        bool,
        typer.Option(
            "--watch/--no-watch",
            help="Automatically reload when [dim]*.py[/dim] source files change.",
        ),
    ]

    RecordType = Annotated[
        bool,
        typer.Option(
            "--record/--no-record",
            help="Record telemetry to a per-trial 'telemetry.parquet' (so the run can be inspected with [dim]mujoco-mojo dojo[/dim]) and capture frames for any registered video recorders. Off by default since interactive sessions can run indefinitely.",
        ),
    ]

    UIType = Annotated[
        UserInterface,
        typer.Option(
            "--user-interface",
            "-ui",
            help=(
                "Which viewer to show the model in. [bold]opengl[/bold] is the classic MuJoCo window: it needs a display (X11 forwarding over SSH) but is ideal for local development. "
                "[bold]studio[/bold] is a native MuJoCo Studio window and [bold]web[/bold] is MuJoCo Studio in a browser, which works over SSH and without a display."
            ),
            case_sensitive=False,
        ),
    ]

    _opts = ", ".join([f"[bold]{o.value}[/bold]" for o in StudioGraphics])
    GfxType = Annotated[
        StudioGraphics,
        typer.Option(
            "--gfx",
            # the choices are in the help text, because a metavar never wraps and the longest one sets the width of the whole column
            metavar="See desc.",
            help=f"How the native MuJoCo Studio window is drawn (Studio's own [dim]--gfx[/dim] option): {_opts} where the display only has software OpenGL, such as a remote desktop, and the default fails to draw. Ignored by the [bold]web[/bold] and [bold]opengl[/bold] viewers.",
            case_sensitive=False,
        ),
    ]

    # optimize
    StudyNameType = Annotated[
        str,
        typer.Option(
            "--study-name",
            "-sn",
            help="Unique identifier for the Optuna study. Useful for resuming or tracking in a database.",
        ),
    ]
    DirectionType = Annotated[
        Direction,
        typer.Option(
            "--direction",
            "-d",
            help="The optimization goal.",
            case_sensitive=False,
        ),
    ]
    SamplerType = Annotated[
        Sampler,
        typer.Option(
            "--sampler",
            "-sm",
            help="The search algorithm to use (e.g., 'tpe' for Bayesian, 'cmaes', or 'random').",
        ),
    ]
    StorageType = Annotated[
        bool,
        typer.Option(
            "--storage/--no-storage",
            help="Whether or not to use database storage. Required for multi-process optimization.",
        ),
    ]
    TimeoutType = Annotated[
        float | None,
        typer.Option(
            "--timeout",
            "-to",
            help="Stop searching for new design parameters after N seconds have elapsed.",
        ),
    ]
    EvalsPerTrialType = Annotated[
        int,
        typer.Option(
            help="Number of evaluations (different seeds) per trial to average."
        ),
    ]
    PopulationSizeType = Annotated[
        int | None,
        typer.Option(
            min=2,
            help="Trials per generation of the cmaes, nsgaii and nsgaiii samplers. Leave unset for the sampler's own size.",
        ),
    ]
    RefineSearchFactorType = Annotated[
        float | None,
        typer.Option(
            help="Shrink search bounds by this factor on resume (0.1 = aggressive)."
        ),
    ]
    PruneFailedTrialsType = Annotated[
        bool,
        typer.Option(help="Immediately stop trials that hit physics instabilities."),
    ]

# initialize the CLI with rich formatting
cli_app = typer.Typer(
    name="mujoco-mojo",
    help="[bold cyan]MuJoCo Mojo:[/bold cyan] High-performance and extensible physics simulation manager",
    rich_markup_mode="rich",
    no_args_is_help=True,
    context_settings={
        "help_option_names": [
            # "-h",
            "--help",
        ]
    },
)


def version_callback(value: bool) -> None:
    """Prints the version and exits."""
    if value:
        console.print(f"[bold cyan]mujoco-mojo[/bold cyan] [bold white]{VERSION}")
        raise typer.Exit()


# create a run group for the run commands
run_app = typer.Typer(
    help="Execution commands for various Mojo generators and solvers (Monte Carlo, optimization, etc.)."
)
cli_app.add_typer(run_app, name="run")

# settings subcommand group
settings_app = typer.Typer(
    help="Manage global mujoco-mojo settings ([bold cyan]~/.config/mujoco-mojo/settings.toml[/bold cyan] on Linux).",
    no_args_is_help=True,
)
cli_app.add_typer(settings_app, name="settings")

# docs subcommand group
docs_app = typer.Typer(
    help="Find the documentation that ships with this version of mujoco-mojo, and build and browse its site.",
    no_args_is_help=True,
)
cli_app.add_typer(docs_app, name="docs")

# examples subcommand group
examples_app = typer.Typer(
    help="List the examples that ship with mujoco-mojo, and open one in Reloaded.",
    no_args_is_help=True,
)
cli_app.add_typer(examples_app, name="examples")


@cli_app.callback(
    epilog="Check out the [link=https://hydrowelder.github.io/mujoco-mojo/]full documentation[/link] for more info."
)
def main(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=version_callback,
            is_eager=True,
            help="Show version and exit.",
        ),
    ] = False,
) -> None:
    """[bold cyan]MuJoCo Mojo:[/bold cyan] High-performance and extensible physics simulation manager."""


def _prepare_runner(
    generator: GeneratorType,
    runtime: RuntimeType,
    objective: ObjectiveType | None,
    workdir: WorkdirType,
    model_config_name: ModelConfigNameType,
    seed: SeedType,
    xml_name: str,
    args: ArgsType,
    kwargs: KwargsType,
) -> MojoRunner:
    from mujoco_mojo.utils.runner import MojoRunner

    if generator is None:
        raise RuntimeError(
            "Generator cannot be None to make a MojoRunner. Please contact a MuJoCo Mojo developer."
        )

    # proccess args and kwargs
    processed_args = [smart_parse(a) for a in args]
    processed_kwargs = _process_kwargs(kwargs)

    # resolve code paths
    gen_func = _load_func(generator)
    run_func = _load_func(runtime) if runtime else None
    objective_func = _load_func(objective) if objective else None

    runner = MojoRunner(
        generator=gen_func,
        generator_path=generator,  # needed for SLURM
        runtime=run_func,
        runtime_path=runtime,  # needed for SLURM
        objective=objective_func,
        objective_path=objective,
        workdir=workdir,
        seed=seed,
        model_config_name=model_config_name,
        xml_name=xml_name,
        args=processed_args,
        kwargs=processed_kwargs,
    )

    # a misspelled --kwarg is dropped silently by the per-function filtering, so catch it now
    try:
        runner.validate_kwargs()
    except ValueError as exc:
        from rich.markup import escape

        console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1)

    return runner


@run_app.command(name="monte-carlo")
def run_monte_carlo(
    ctx: typer.Context,
    generator: GeneratorType,
    runtime: RuntimeType = DEFAULT_RUNTIME,
    workdir: WorkdirType = DEFAULT_WORKDIR,
    n_trial: NTrialType = DEFAULT_MC_N_TRIAL,
    n_proc: NProcType = _SETTINGS.general.n_proc,
    resume: ResumeType = _SETTINGS.run.monte_carlo.resume,
    seed: SeedType = DEFAULT_SEED,
    clean_workdir: CleanWorkdirType = _SETTINGS.run.monte_carlo.clean_workdir,
    model_config_name: ModelConfigNameType = _SETTINGS.general.model_config_name,
    xml_name: XMLNameType = _SETTINGS.general.xml_name,
    execution_mode: ExecutionModeType = ExecutionMode.LOCAL,
    overrides: OverridesType = None,
    trial_nums: TrialNumsType = [],
    args: ArgsType = [],
    kwargs: KwargsType = [],
    verbose: VerboseType = 0,
    quiet: QuietType = 0,
) -> None:
    """[bold yellow]Execute a Monte Carlo campaign[/bold yellow].

    This command handles the directory setup, distribution salting, and parallel execution of physics trials.
    """
    from numpydantic import NDArray

    from mujoco_mojo.stochas import NamedValueDict
    from mujoco_mojo.utils.runner import MonteCarloConfig

    logger = _setup_cli_logging(
        verbose=_SETTINGS.general.verbose + verbose,
        quiet=_SETTINGS.general.quiet + quiet,
    )

    print_logo()

    workdir = workdir.resolve()

    logger.info("Initializing Monte Carlo with CLI!")

    dojo_cmd = f'mujoco-mojo dojo "{workdir}"'
    console.print(
        Panel(
            "[bold green]Campaign Initialized![/]\n\n"
            "[white]To monitor progress and view results, run:[/]\n"
            f"    [bold yellow]{dojo_cmd}[/]",
            title="[cyan]Monte Carlo Initialized[/]",
            expand=False,
            border_style="cyan",
        )
    )

    global_overrides = None
    if overrides:
        overrides = overrides.resolve()
        logger.info(f"Retrieving global NamedValue overrides from `{overrides}`")
        global_overrides = NamedValueDict[NDArray].model_validate_json(
            overrides.read_text()
        )

        if len(global_overrides) == 0:
            logger.warning(
                "Global NamedValue overrides had no entries. Continuing anyway."
            )
        else:
            logger.info(
                f"Global NamedValue overrides had {len(global_overrides)} entries."
            )

    if n_trial != 0 and trial_nums:
        logger.warning(
            "n-trial was not set to 0 with trial IDs provided. Setting n-trial to 0 and continuing."
        )
        n_trial = 0

    runner = _prepare_runner(
        generator=generator,
        runtime=runtime,
        workdir=workdir,
        objective=None,
        model_config_name=model_config_name,
        seed=seed,
        xml_name=xml_name,
        args=args,
        kwargs=kwargs,
    )

    # 2. build config
    runner.config = MonteCarloConfig(n_trial=n_trial, n_proc=n_proc, resume=resume)

    # 3. run
    console.print(
        f"[bold magenta]Starting {n_trial} trials[/bold magenta] (using {n_proc} workers)..."
    )
    logger.info(
        f"Starting {n_trial} trials (using {n_proc} workers)...",
        extra={"file_only": True},
    )
    had_fails = runner.run(
        global_overrides=global_overrides
        if global_overrides
        else NamedValueDict[NDArray](),
        clean_workdir=clean_workdir,
        execution_mode=execution_mode,
        trial_nums=trial_nums,
    )

    match execution_mode:
        case ExecutionMode.LOCAL:
            if had_fails:
                preamble = "[bold red]Monte Carlo finished with failures![/bold red]"
                logger.error(
                    f"Monte Carlo finished with failures! See results in {runner.workdir.resolve()}",
                    extra={"file_only": True},
                )
            else:
                preamble = "[bold green]Monte Carlo finished![/bold green]"
                logger.info(
                    f"Monte Carlo finished! See results in {runner.workdir.resolve()}",
                    extra={"file_only": True},
                )
            console.print(
                f"\n{preamble} Results located at [italic underline]{runner.workdir.resolve()}[/italic underline]"
            )
        case ExecutionMode.SLURM:
            if had_fails:
                finished_msg = (
                    "[bold red]Failed to orchestrate SLURM Monte Carlo![/bold red]"
                )
                logger.error(
                    "Failed to orchestrate SLURM Monte Carlo!",
                    extra={"file_only": True},
                )
            else:
                finished_msg = (
                    "[bold green]SLURM Monte Carlo orchestration finished![/bold green]"
                )
                logger.info(
                    "SLURM Monte Carlo orchestration finished!",
                    extra={"file_only": True},
                )
            console.print(f"\n{finished_msg}")

    raise typer.Exit(code=1 if had_fails else 0)


@run_app.command(name="single")
def run_single(
    ctx: typer.Context,
    generator: GeneratorType,
    runtime: RuntimeType = DEFAULT_RUNTIME,
    workdir: WorkdirType = DEFAULT_WORKDIR,
    n_proc: NProcType = _SETTINGS.general.n_proc,
    resume: ResumeType = _SETTINGS.run.single.resume,
    seed: SeedType = DEFAULT_SEED,
    clean_workdir: CleanWorkdirType = _SETTINGS.run.single.clean_workdir,
    model_config_name: ModelConfigNameType = _SETTINGS.general.model_config_name,
    xml_name: XMLNameType = _SETTINGS.general.xml_name,
    execution_mode: ExecutionModeType = ExecutionMode.LOCAL,
    overrides: OverridesType = None,
    trial_num: TrialNumType = NOMINAL_TRIAL_NUM,
    padding: PaddingType = None,
    args: ArgsType = [],
    kwargs: KwargsType = [],
    verbose: VerboseType = 0,
    quiet: QuietType = 0,
) -> None:
    """[bold yellow]Execute a single trial[/bold yellow].

    This command handles the directory setup, distribution salting, and execution of exactly one physics trial (trial 0, the nominal run, unless [bold cyan]--trial-num[/bold cyan] targets a different one).
    """
    from numpydantic import NDArray

    from mujoco_mojo.stochas import NamedValueDict
    from mujoco_mojo.utils.runner import MonteCarloConfig

    logger = _setup_cli_logging(
        verbose=_SETTINGS.general.verbose + verbose,
        quiet=_SETTINGS.general.quiet + quiet,
    )

    print_logo()

    workdir = workdir.resolve()

    logger.info("Initializing single trial with CLI!")

    dojo_cmd = f'mujoco-mojo dojo "{workdir}"'
    console.print(
        Panel(
            "[bold green]Trial Ready![/]\n\n"
            "[white]To monitor progress and view results, run:[/]\n"
            f"    [bold yellow]{dojo_cmd}[/]",
            title="[cyan]Single Run Initialized[/]",
            expand=False,
            border_style="cyan",
        )
    )

    global_overrides = None
    if overrides:
        overrides = overrides.resolve()
        logger.info(f"Retrieving global NamedValue overrides from `{overrides}`")
        global_overrides = NamedValueDict[NDArray].model_validate_json(
            overrides.read_text()
        )

        if len(global_overrides) == 0:
            logger.warning(
                "Global NamedValue overrides had no entries. Continuing anyway."
            )
        else:
            logger.info(
                f"Global NamedValue overrides had {len(global_overrides)} entries."
            )

    runner = _prepare_runner(
        generator=generator,
        runtime=runtime,
        workdir=workdir,
        objective=None,
        model_config_name=model_config_name,
        seed=seed,
        xml_name=xml_name,
        args=args,
        kwargs=kwargs,
    )

    # a single trial is always just one trial - n_trial only exists on
    # MonteCarloConfig for padding-width bookkeeping, it doesn't affect which
    # trial actually runs (that's `trial_num`, passed explicitly below)
    runner.config = MonteCarloConfig(
        n_trial=1, n_proc=n_proc, resume=resume, padding=padding
    )

    console.print(f"[bold magenta]Running trial {trial_num}[/bold magenta]...")
    logger.info(f"Running trial {trial_num}...", extra={"file_only": True})

    had_fails = runner.run(
        global_overrides=global_overrides
        if global_overrides
        else NamedValueDict[NDArray](),
        clean_workdir=clean_workdir,
        execution_mode=execution_mode,
        trial_nums=[trial_num],
    )

    match execution_mode:
        case ExecutionMode.LOCAL:
            if had_fails:
                preamble = "[bold red]Trial finished with failures![/bold red]"
                logger.error(
                    f"Trial finished with failures! See results in {runner.workdir.resolve()}",
                    extra={"file_only": True},
                )
            else:
                preamble = "[bold green]Trial finished![/bold green]"
                logger.info(
                    f"Trial finished! See results in {runner.workdir.resolve()}",
                    extra={"file_only": True},
                )
            console.print(
                f"\n{preamble} Results located at [italic underline]{runner.workdir.resolve()}[/italic underline]"
            )
        case ExecutionMode.SLURM:
            if had_fails:
                finished_msg = "[bold red]Failed to orchestrate SLURM trial![/bold red]"
                logger.error(
                    "Failed to orchestrate SLURM trial!",
                    extra={"file_only": True},
                )
            else:
                finished_msg = (
                    "[bold green]SLURM trial orchestration finished![/bold green]"
                )
                logger.info(
                    "SLURM trial orchestration finished!",
                    extra={"file_only": True},
                )
            console.print(f"\n{finished_msg}")

    raise typer.Exit(code=1 if had_fails else 0)


IntervalType = Annotated[
    float,
    typer.Option("--interval", "-i", min=1.0, help="Seconds between checks."),
]


@run_app.command(name="watch-workdir")
def run_watch_workdir(
    workdir: WorkdirType = DEFAULT_WORKDIR,
    interval: IntervalType = 10.0,
    n_proc: NProcType = _SETTINGS.general.n_proc,
    verbose: VerboseType = 0,
    quiet: QuietType = 0,
) -> None:
    """[bold yellow]Keep a job's status current until it finishes[/bold yellow].

    For jobs whose trials are run by other processes, such as the tasks of a SLURM job. They only write their own trial's status, so [bold]job_status.json[/bold] (elapsed time, trial durations) and the runtime report would otherwise stay as they were at submission. This checks the trials every few seconds and updates both, and exits by itself once every trial is done. Safe to stop with Ctrl+C and start again; the job is not affected.
    """
    _setup_cli_logging(
        verbose=_SETTINGS.general.verbose + verbose,
        quiet=_SETTINGS.general.quiet + quiet,
    )

    try:
        outcome = watch_job(
            workdir, interval=interval, n_proc=max(1, n_proc), console=console
        )
    except FileNotFoundError as exc:
        console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped watching.[/yellow] The job keeps running.")
        raise typer.Exit(code=0)
    raise typer.Exit(code=0 if outcome is WatchOutcome.DONE else 1)


@docs_app.command(name="path")
def docs_path() -> None:
    """[bold yellow]Print the folder that holds the documentation source[/bold yellow].

    It is the same pages and `mkdocs.yml` as the online docs, as markdown, for the version you have installed, so it needs no network. The guides are in `docs/user-guides/` and the command line reference is `docs/reference/cli.md`. The images are left out. Only the path is printed, for scripts and coding assistants to use. To read the pages as a site, see `docs serve`.
    """
    from mujoco_mojo.meta import DOCS_SOURCE_DIR

    # echo, not the rich console: a long path must not be wrapped or styled
    typer.echo(DOCS_SOURCE_DIR)


def _build_docs_with_status(rebuild: bool) -> Path:
    """Builds the docs site of the installed version behind a status line, and turns a failure into the red error and exit code 1 the other commands give."""
    from mujoco_mojo.utils.docs_site import DocsBuildError, build_docs

    try:
        with console.status("Building the documentation site, which takes a moment..."):
            return build_docs(VERSION, rebuild=rebuild)
    except (ModuleNotFoundError, DocsBuildError) as exc:
        console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1)


@docs_app.command(name="build")
def docs_build(rebuild: DocsRebuildType = False) -> None:
    r"""[bold yellow]Build the documentation site for this version of mujoco-mojo[/bold yellow].

    The site is the same as the online docs, built from the source that ships with the package and kept in your user cache folder (`~/.cache/mujoco-mojo/docs/v<version>` on Linux). It is built once per version: the command does nothing if it is already there, unless `--rebuild` is given. Building needs the `docs` extra (`pip install mujoco-mojo\[docs]`). Browsing the site afterwards does not, see `docs serve`. The folder is printed.
    """
    typer.echo(_build_docs_with_status(rebuild))


@docs_app.command(name="serve")
def docs_serve(
    version: DocsVersionType = None,
    host: HostType = _SETTINGS.general.default_host,
    port: PortType = _SETTINGS.general.default_port,
) -> None:
    r"""[bold yellow]Browse the documentation site in a web browser[/bold yellow].

    Serves the site built by `docs build`. If this version's docs are not built yet they are built first, which needs the `docs` extra (`pip install mujoco-mojo\[docs]`) once; after that nothing extra is needed.
    """
    import uvicorn

    from mujoco_mojo.utils.docs_site import (
        built_versions,
        docs_app_for,
        docs_site_dir,
        is_built,
    )

    chosen = (version or VERSION).removeprefix("v")
    site = docs_site_dir(chosen)
    if not is_built(site):
        if chosen != VERSION:
            built = ", ".join(built_versions()) or "none"
            console.print(
                f"[bold red]Error:[/bold red] The docs for v{escape(chosen)} are not built, and this install (v{VERSION}) can only build its own. Built versions: {escape(built)}"
            )
            raise typer.Exit(code=1)
        console.print(f"The docs for v{VERSION} are not built yet. Building them now.")
        site = _build_docs_with_status(rebuild=False)

    port = find_free_port(host, port)
    connection_info = f"Local: [bold cyan u]http://127.0.0.1:{port}[/bold cyan u]"
    if host == ALL_INTERFACES:
        connection_info += (
            f"\nMobile: [bold cyan u]http://{get_local_ip()}:{port}[/bold cyan u]"
        )
    else:
        connection_info += "\n\n[dim]Tip: To view on other devices, run with[/dim] [yellow]--host 0.0.0.0[/yellow]"

    console.print(
        Panel(
            f"""[bold green]The MuJoCo Mojo docs are live![/bold green]\n\n{connection_info}\n\n[yellow]Press CTRL+C to stop[/yellow]""",
            border_style="cyan",
            expand=False,
            title="Mojo Docs",
            subtitle=f"v{chosen}",
        )
    )

    uvicorn.run(docs_app_for(site), host=host, port=port, log_level="critical")


@docs_app.command(name="index")
def docs_index() -> None:
    """[bold yellow]Get SensAI's search of the docs and Python API ready now[/bold yellow].

    Indexes this version's docs and API with the model that [bold cyan]sensai.search_model[/bold cyan] names, downloading a listed model first. No model is used until you choose one there. SensAI and [bold cyan]mujoco-mojo mcp[/bold cyan] do this by themselves on their first search, so run it to have it done ahead of time, such as before going offline, or to check a model of your own. It needs the [bold cyan]sensai[/bold cyan] extra.
    """
    try:
        from mujoco_mojo.utils.sensai.tools.api_catalog import index_api
        from mujoco_mojo.utils.sensai.tools.docs_catalog import index_docs
        from mujoco_mojo.utils.sensai.tools.semantic_search import (
            building,
            chosen_model,
        )
    except ModuleNotFoundError as e:
        typer.echo(
            f'{e}. Install the sensai extra: pip install "mujoco-mojo[sensai]"',
            err=True,
        )
        raise typer.Exit(code=1)
    from rich.progress import Progress

    from mujoco_mojo.meta import SEARCH_DIR
    from mujoco_mojo.settings import GLOBAL_SETTINGS_FILE
    from mujoco_mojo.typing import SearchModel

    model = chosen_model()
    if model is SearchModel.NONE:
        console.print(
            "[bold red]Unable to index the docs:[/bold red] no embedding model is configured."
        )
        commands = [
            f"mujoco-mojo settings set sensai.search_model {SearchModel.GRANITE}"
        ]
        # `settings set` refuses to run without a file to write to
        if not GLOBAL_SETTINGS_FILE.exists():
            commands.insert(0, "mujoco-mojo settings init")
        console.print("Choose one with:")
        for command in commands:
            # soft wrapped so each can be copied in one piece
            console.print(f"  [bold cyan]{command}[/bold cyan]", soft_wrap=True)
        raise typer.Exit(code=1)

    console.print(f"Getting [bold cyan]{model}[/bold cyan] ready")
    try:
        # held across both, or a waiting search would take the second over and lose it on quitting
        with building(), Progress(console=console) as progress:
            for label, index in (("docs", index_docs), ("Python API", index_api)):
                task = progress.add_task(label, total=None)
                index(
                    model,
                    on_progress=lambda done, total, task=task: progress.update(
                        task, completed=done, total=total
                    ),
                )
                # an index that was already there reports nothing
                progress.update(task, completed=1, total=1)
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {escape(str(e))}")
        raise typer.Exit(code=1)
    console.print(f"Ready in {escape(home_relative(SEARCH_DIR))}")


@docs_app.command(name="list")
def docs_list() -> None:
    """[bold yellow]List the documentation sites that are built[/bold yellow].

    One line for each, the version and the folder it is in, oldest first, with a `*` before the installed version. A site is built by `docs build` (or by `docs serve`, the first time) and kept in your user cache folder (`~/.cache/mujoco-mojo/docs` on Linux), and one that an older install built is still there. Serve one with `docs serve --version`.
    """
    from mujoco_mojo.utils.docs_site import built_versions, docs_site_dir

    versions = built_versions()
    if not versions:
        console.print(
            "No docs are built yet. Run [bold]mujoco-mojo docs build[/bold] to build them."
        )
        return
    width = max(len(built) for built in versions)
    for built in versions:
        marker = "*" if built == VERSION else " "
        # echo, not the rich console: a long path must not be wrapped or styled
        typer.echo(f"{marker} {built:<{width}}  {docs_site_dir(built)}")


@examples_app.command(name="list")
def examples_list() -> None:
    """[bold yellow]List the examples that ship with mujoco-mojo[/bold yellow].

    Open one in Reloaded by its name with [bold]mujoco-mojo examples run[/bold]. The guides in the docs walk through their code.
    """
    table = Table(box=None, show_header=False, pad_edge=False)
    table.add_column(style="bold cyan", no_wrap=True)
    table.add_column()
    for name, example in EXAMPLES.items():
        table.add_row(name.value, example.summary)
    console.print(table)


def _web_viewer_port(ui: UserInterface, host: str, port: int) -> int | None:
    """The port the browser viewer starts from, or `None` when `ui` is not the browser viewer. Exits with an error when the viewer cannot listen on `host`."""
    if ui != UserInterface.WEB:
        return None
    from .reloaded.backends import ViewerUnavailableError, web_viewer_is_private

    try:
        web_viewer_is_private(host)
    except ViewerUnavailableError as e:
        console.print(f"[bold red]Error:[/bold red] {escape(str(e))}")
        raise typer.Exit(code=1)
    return find_free_port(host, port)


def _source_location(func: Callable[..., Any]) -> str:
    """Where `func` is defined, as `path:line`, which the terminal of an editor such as VS Code opens at that line on Ctrl+click."""
    _, line = inspect.getsourcelines(func)
    return f"{inspect.getsourcefile(func)}:{line}"


@examples_app.command(name="run")
def examples_run(
    name: ExampleNameType,
    workdir: ExampleWorkdirType = None,
    ui: UIType = _SETTINGS.reloaded.ui,
    gfx: GfxType = _SETTINGS.reloaded.gfx,
    seed: SeedType = DEFAULT_SEED,
    trial_num: TrialNumType = 0,
    record: RecordType = _SETTINGS.reloaded.record,
    host: HostType = _SETTINGS.general.default_host,
    port: PortType = _SETTINGS.general.default_port,
    verbose: VerboseType = 0,
    quiet: QuietType = 0,
) -> None:
    """[bold yellow]Open an example in Reloaded[/bold yellow].

    The first line of Reloaded's log is the path to the example's source, which the terminal of an editor such as VS Code opens on Ctrl+click. Its trials are written to the workdir, and it needs no files beyond the package, so it runs offline.
    """
    from .crash_guard import run_supervised

    example = EXAMPLES[name]
    workdir = (workdir or Path("mojo-examples") / name.value).resolve()

    # first of all, for the same reason as in `reloaded`
    status = run_supervised(workdir / "crash.log")
    if status is not None:
        raise typer.Exit(status)

    _setup_cli_logging(
        verbose=_SETTINGS.general.verbose + verbose,
        quiet=_SETTINGS.general.quiet + quiet,
    )

    try:
        module = importlib.import_module(example.module)
    except ModuleNotFoundError as e:
        if e.name is None or e.name.split(".")[0] == "mujoco_mojo":
            raise
        install = escape("pip install 'mujoco-mojo[examples]'")
        console.print(
            f"[bold red]Error:[/bold red] The {name} example needs [bold]{e.name}[/bold], which is not installed. Install the examples extra: [bold]{install}[/bold]"
        )
        raise typer.Exit(code=1)

    from .reloaded import MojoReloaded

    web_port = _web_viewer_port(ui, host, port)

    MojoReloaded(
        generator=example.generator,
        runtime=example.runtime,
        workdir=workdir,
        ui=ui,
        gfx=gfx,
        overrides_path=None,
        config_path=None,
        trial_num=trial_num,
        seed=seed,
        model_config_name=_SETTINGS.general.model_config_name,
        xml_name=_SETTINGS.general.xml_name,
        record=record,
        keys=_SETTINGS.reloaded.keys,
        studio=_SETTINGS.reloaded.studio,
        args=[],
        kwargs={},
        host=host,
        port=web_port,
        intro=[
            f"Source of the {name} example: {escape(_source_location(module.generate))}"
        ],
    ).run()


def _agents_follow_up(wrote: bool, snippet: str) -> None:
    """What `init` tells the user about `AGENTS.md` once it has run.

    A project that already had one keeps it untouched, so the text to add is shown instead. And when a `CLAUDE.md` is in this folder or above it, Claude Code reads that and not `AGENTS.md`, so the line that imports it is shown too (unless the file has it already).
    """
    if not wrote:
        console.print(
            "\n[bold yellow]AGENTS.md[/bold yellow]\n"
            "[bold cyan]AGENTS.md[/bold cyan] already exists, so it was left alone. "
            "To point coding agents at the Mojo guides, add this to it:\n"
        )
        # soft_wrap: it is meant to be copied, so no line breaks of rich's own in it
        console.print(snippet, markup=False, highlight=False, soft_wrap=True)
    here = Path.cwd()
    claude = next(
        (d / "CLAUDE.md" for d in (here, *here.parents) if (d / "CLAUDE.md").is_file()),
        None,
    )
    if claude is not None and "@AGENTS.md" not in claude.read_text(
        encoding="utf-8", errors="replace"
    ):
        console.print(
            "\n[bold yellow]CLAUDE.md[/bold yellow]\n"
            f"Claude Code reads [bold cyan]{escape(str(claude))}[/bold cyan] instead of "
            "AGENTS.md when both exist. Add this line to it so it reads AGENTS.md too:\n\n"
            "    [bold yellow]@AGENTS.md[/bold yellow]"
        )


@cli_app.command(name="init")
def init_project(
    optimizer: Annotated[
        bool,
        typer.Option(
            "--optimizer/--no-optimizer",
            "-op/-nop",
            help="Include an [bold cyan]objective[/bold cyan] function stub for use with [bold]mujoco-mojo run optimization[/bold].",
        ),
    ] = False,
) -> None:
    """[bold yellow]Initialize a new empty mujoco-mojo project[/bold yellow].

    Writes these to the current directory: a [bold cyan]simulation.py[/bold cyan] scaffold, the [bold cyan]scripts/run.sh[/bold cyan] and [bold cyan]scripts/reloaded.sh[/bold cyan] scripts, a project settings file, and an [bold cyan]AGENTS.md[/bold cyan] that points coding agents at the user guides (an existing [bold cyan]AGENTS.md[/bold cyan] is left alone). The scaffold contains stub implementations of [bold]generate[/bold], [bold]runtime[/bold], and [bold]UserData[/bold]. Pass [bold cyan]--optimizer[/bold cyan] to also include an [bold]objective[/bold] stub.

    It also writes [bold cyan]post_process.py[/bold cyan], which plots the job's inputs and what it measured with Trendify, and [bold cyan]scripts/post_process.sh[/bold cyan], which runs the Trendify command line with it (an existing file of either name is left alone). The scripts run from the current directory wherever they are called from.
    """
    from importlib.resources import files

    tmpl = files("mujoco_mojo.templates")

    py_dest = Path("simulation.py")
    scripts_dir = Path("scripts")
    run_dest = scripts_dir / "run.sh"
    reloaded_dest = scripts_dir / "reloaded.sh"

    conflicts = [p for p in (py_dest, run_dest, reloaded_dest) if p.exists()]
    if scripts_dir.is_file():
        conflicts.append(scripts_dir)
    if conflicts:
        names = ", ".join(f"[bold cyan]{p.as_posix()}[/bold cyan]" for p in conflicts)
        console.print(
            f"[bold red]Error:[/bold red] {names} already exist. "
            "Remove them first or rename them before running init."
        )
        raise typer.Exit(code=1)

    py_template = "optimization.py" if optimizer else "monte_carlo.py"
    sh_template = "run_opt.sh" if optimizer else "run_mc.sh"

    py_dest.write_text(
        tmpl.joinpath(py_template).read_text(encoding="utf-8"), encoding="utf-8"
    )
    scripts_dir.mkdir(exist_ok=True)
    run_dest.write_text(
        tmpl.joinpath(sh_template).read_text(encoding="utf-8"), encoding="utf-8"
    )
    reloaded_dest.write_text(
        tmpl.joinpath("reloaded.sh").read_text(encoding="utf-8"), encoding="utf-8"
    )

    make_executable(run_dest)
    make_executable(reloaded_dest)

    # not among the conflicts above: a project often has one already, and it is the user's
    agents_dest = Path("AGENTS.md")
    agents_text = tmpl.joinpath("AGENTS.md").read_text(encoding="utf-8")
    agents_written = not agents_dest.exists()
    if agents_written:
        agents_dest.write_text(agents_text, encoding="utf-8")

    # not among the conflicts either: a project often has its own post-processing, and it is the user's
    post_sh_dest = scripts_dir / "post_process.sh"
    post_notes = {
        Path("post_process.py"): "plot the inputs and outputs with Trendify",
        post_sh_dest: "run Trendify on the workdir",
    }
    post_written = [p for p in post_notes if not p.exists()]
    for dest in post_written:
        dest.write_text(
            tmpl.joinpath(dest.name).read_text(encoding="utf-8"), encoding="utf-8"
        )
        if dest.suffix == ".sh":
            make_executable(dest)

    shown = [py_dest, run_dest, reloaded_dest, *post_written]
    if agents_written:
        shown.append(agents_dest)
    w = max(len(p.as_posix()) for p in shown)
    post_lines = "".join(
        f"  [bold cyan]{p.as_posix().ljust(w)}[/bold cyan]  - {post_notes[p]}\n"
        for p in post_written
    )
    agents_line = (
        f"  [bold cyan]{agents_dest.as_posix().ljust(w)}[/bold cyan]  - points coding agents at the guides\n"
        if agents_written
        else ""
    )
    plot_hint = (
        "\n\n[white]Then plot the results:[/white]\n"
        f"    [bold yellow]bash {post_sh_dest.as_posix()}[/bold yellow]"
        if post_sh_dest in post_written
        else ""
    )
    console.print(
        Panel(
            f"[bold green]Project initialized![/bold green]\n\n"
            f"  [bold cyan]{py_dest.as_posix().ljust(w)}[/bold cyan]  - simulation stubs\n"
            f"  [bold cyan]{run_dest.as_posix().ljust(w)}[/bold cyan]  - run the campaign\n"
            f"  [bold cyan]{reloaded_dest.as_posix().ljust(w)}[/bold cyan]  - interactive viewer\n"
            f"{post_lines}"
            f"{agents_line}\n"
            f"[white]Get started:[/white]\n"
            f"    [bold yellow]bash {run_dest.as_posix()}[/bold yellow]"
            f"{plot_hint}",
            title="[cyan]Mojo Init[/cyan]",
            expand=False,
            border_style="cyan",
        )
    )

    _agents_follow_up(agents_written, agents_text)

    settings_init(force=False, project=True)

    from rich.prompt import Confirm

    from mujoco_mojo.settings import GLOBAL_SETTINGS_FILE

    if not GLOBAL_SETTINGS_FILE.exists():
        console.print("\n[bold yellow]Global Settings[/bold yellow]")
        if Confirm.ask(
            "No user settings file found. Set one up now with defaults?", default=True
        ):
            settings_init(force=False)
        else:
            console.print(
                "You can set it up later with:\n"
                "    [bold cyan]mujoco-mojo settings init[/bold cyan]"
            )

    if not Path("typings", "mujoco").exists():
        console.print("\n[bold yellow]Type Hints Setup[/bold yellow]")
        console.print(
            "[bold white]MuJoCo does not ship Python type stubs.[/bold white] "
            "Generate them once for Pylance, Pyright, or ty autocomplete:\n\n"
            "[bold yellow]"
            "pip install pybind11-stubgen\n"
            "pybind11-stubgen mujoco -o typings/ --numpy-array-wrap-with-annotated\n"
            "pybind11-stubgen mujoco.viewer -o typings/ --numpy-array-wrap-with-annotated\n"
            "pybind11-stubgen mujoco.studio -o typings/ --numpy-array-wrap-with-annotated\n"
            "pybind11-stubgen mujoco.studio.dear_imgui.dear_imgui -o typings/ --numpy-array-wrap-with-annotated\n"
            "python -c \"import pathlib, shutil, mujoco.studio as s; shutil.copytree(pathlib.Path(s.__file__).parent, 'typings/mujoco/studio', ignore=shutil.ignore_patterns('*.so', '*.pyd', '__pycache__', 'assets'), dirs_exist_ok=True)\""
            "[/bold yellow]\n\n"
            "The last line copies in Studio's Python modules, which pybind11-stubgen leaves out. "
            "Run from the project root. Then add to [bold cyan]pyproject.toml[/bold cyan]. For Pyright:\n\n"
            "[dim]"
            "\\[tool.pyright]\n"
            'stubPath = "typings"\n'
            'venvPath = "."\n'
            'venv    = ".venv"'
            "[/dim]\n\n"
            "For ty:\n\n"
            "[dim]"
            "\\[tool.ty.environment]\n"
            'extra-paths = ["typings"]'
            "[/dim]",
            # a wrapped command cannot be pasted back into a shell
            soft_wrap=True,
        )


@settings_app.command(name="init")
def settings_init(
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            "-f",
            help="Overwrite an existing settings file (will not overwrite existing settings).",
        ),
    ] = False,
    project: Annotated[
        bool,
        typer.Option(
            "--project",
            "-p",
            help="Initialize the project-local settings file (./.mujoco-mojo/settings.toml, in the current directory) instead of the global one.",
        ),
    ] = False,
) -> None:
    """[bold yellow]Initialize a settings file with defaults[/bold yellow].

    Writes [bold cyan]settings.toml[/bold cyan] in your user config folder, [bold cyan]~/.config/mujoco-mojo[/bold cyan] on Linux (or, with [bold]--project[/bold], [bold cyan]./.mujoco-mojo/settings.toml[/bold cyan]) plus a [bold]settings.schema.json[/bold] and [bold].taplo.toml[/bold] colocated in the same directory, for TOML editor intellisense. Safe to re-run any time to refresh the schema, e.g. after upgrading mujoco-mojo. A project file is meant to hold only the specific keys that differ from the global settings (e.g. per-project SLURM extras or force-scaling), not a full copy - and gets its own self-contained schema, independent of the global one, so intellisense keeps working even when only the project directory is visible to your editor (e.g. opened over SSH/SSHFS without the home directory mounted).
    """
    from mujoco_mojo.settings import (
        PROJECT_SETTINGS_DIR_NAME,
        SETTINGS_DIR,
        MujocoMojoSettings,
        find_project_settings_file,
    )

    # --project always creates the file for the current directory (like `uv init`), even
    # when a parent directory already has one; looked up before anything is written, so
    # it can only find a file that was there already
    parent_project_file = find_project_settings_file() if project else None
    target_dir = Path.cwd() / PROJECT_SETTINGS_DIR_NAME if project else SETTINGS_DIR
    target = target_dir / "settings.toml"
    already_existed = target.exists()

    if project:
        # model_construct() bypasses env/TOML loading entirely - save(project=True)
        # never reads the instance's field values, and re-running this must work
        # even if the existing project file (or the unrelated global one) is
        # currently malformed, since it never touches an existing file's contents
        MujocoMojoSettings.model_construct().save(target_dir, project=True)
        setting_msg = (
            f"[yellow]Project settings already exist:[/yellow] {target}"
            if already_existed
            else f"[green]Project settings written:[/green] {target}"
        )
        extra = "[white]Add only the keys you want to override for this project.\n\n"
        if parent_project_file is not None and parent_project_file != target:
            extra = (
                f"[yellow]Note:[/yellow] {parent_project_file} already applies to this directory. "
                "This file is nested inside it, so its values win over that one from here down.\n\n"
                + extra
            )
        title = "Project Settings Initialized"
    elif already_existed and not force:
        MujocoMojoSettings.write_schema_files(target_dir)
        setting_msg = f"[yellow]Settings already exist:[/yellow] {target} [dim](Pass [bold]--force[/bold] to overwrite.)[/dim]"
        extra = ""
        title = "Settings Initialized"
    else:
        MujocoMojoSettings().save(target_dir)
        setting_msg = f"[green]Settings written:[/green]       {target}"
        extra = ""
        title = "Settings Initialized"

    schema_file = target_dir / "settings.schema.json"
    taplo_file = target_dir / ".taplo.toml"

    console.print(
        Panel(
            f"{setting_msg}\n"
            f"[green]Schema:[/green]                 {schema_file}\n"
            f"[green]Taplo config:[/green]           {taplo_file}\n\n"
            f"{extra}"
            "[white]TOML intellisense is now available for any taplo-powered editor "
            "(VS Code Even Better TOML, Neovim, etc.) with no additional configuration.",
            title=f"[cyan]{title}[/cyan]",
            expand=False,
            border_style="cyan",
        )
    )


def _pad_for_subtitle(content: str, subtitle: str) -> str:
    """Appends a blank line of spaces to `content` if `subtitle` is longer than `content`'s longest line, so a Rich `Panel(expand=False)` sizes itself wide enough to show the full subtitle without truncating it.

    Args:
        content: The panel's body text (e.g. TOML source).
        subtitle: The plain subtitle text that will appear in the panel's bottom border (no Rich markup - measure the visible text, not the markup-wrapped string).

    Returns:
        `content`, with an extra padding line appended if needed.

    """
    longest_line = max((len(line) for line in content.splitlines()), default=0)
    if len(subtitle) > longest_line:
        content += "\n" + " " * (len(subtitle) + 1)
    return content


class SettingsScope(StrEnum):
    """Which settings `settings show` should display."""

    EFFECTIVE = "effective"
    """The fully resolved, merged settings (project + global + env + defaults)."""

    PROJECT = "project"
    """The raw, unmerged contents of just the project-local settings file."""

    GLOBAL = "global"
    """The raw, unmerged contents of just the global settings file."""


@settings_app.command(name="show")
def settings_show(
    scope: Annotated[
        SettingsScope,
        typer.Option(
            "--scope",
            "-s",
            help="Which settings to display.",
            case_sensitive=False,
        ),
    ] = SettingsScope.EFFECTIVE,
) -> None:
    """[bold yellow]Display settings[/bold yellow].

    By default, resolves values from all sources in priority order (environment variables, project settings file, global settings file, then defaults) and shows the resulting effective settings, with the API key masked. Pass [bold]--scope project[/bold] or [bold]--scope global[/bold] to instead show the raw, unmerged contents of just that one file (also masked).
    """
    import tomlkit
    from rich.syntax import Syntax

    from mujoco_mojo.settings import (
        GLOBAL_SETTINGS_FILE,
        find_project_settings_file,
        project_settings_file,
    )

    if scope is not SettingsScope.EFFECTIVE:
        target = (
            project_settings_file()
            if scope is SettingsScope.PROJECT
            else GLOBAL_SETTINGS_FILE
        )
        label = scope.value.capitalize()
        if not target.exists():
            init_cmd = (
                "mujoco-mojo settings init --project"
                if scope is SettingsScope.PROJECT
                else "mujoco-mojo settings init"
            )
            where = (
                f" in {Path.cwd()} or any parent directory"
                if scope is SettingsScope.PROJECT
                else ""
            )
            console.print(
                f"[yellow]No {scope.value} settings file found{where}.[/yellow] "
                f"Run [bold cyan]{init_cmd}[/bold cyan] to create one."
            )
            return

        doc = tomlkit.parse(target.read_text(encoding="utf-8"))
        match scope:
            case SettingsScope.PROJECT:
                target_str = str(target)
            case SettingsScope.GLOBAL:
                target_str = home_relative(GLOBAL_SETTINGS_FILE)
        raw_str = _pad_for_subtitle(tomlkit.dumps(doc).rstrip("\n"), target_str)

        console.print(
            Panel(
                Syntax(raw_str, "toml", theme="ansi_dark"),
                title=f"[cyan]{label} Settings File[/cyan]",
                subtitle=f"[dim]{target_str}[/dim]",
                expand=False,
                border_style="cyan",
            )
        )
        return

    from mujoco_mojo.settings import MujocoMojoSettings

    settings = MujocoMojoSettings()
    d = settings.model_dump(mode="json", exclude_none=True)

    toml_str = tomlkit.dumps(d).rstrip("\n")
    if GLOBAL_SETTINGS_FILE.exists():
        source = home_relative(GLOBAL_SETTINGS_FILE)
    else:
        source = "defaults only"

    # the project file can be in a parent directory, so show it relative to here (`../x`)
    project_file = find_project_settings_file()
    if project_file is not None:
        source += f" + {Path(os.path.relpath(project_file, Path.cwd())).as_posix()}"

    toml_str = _pad_for_subtitle(toml_str, source)

    console.print(
        Panel(
            Syntax(toml_str, "toml", theme="ansi_dark"),
            title="[cyan]MuJoCo Mojo Settings[/cyan]",
            subtitle=f"[dim]{source}[/dim]",
            expand=False,
            border_style="cyan",
        )
    )


@settings_app.command(name="set")
def settings_set_cmd(
    key: Annotated[
        str,
        typer.Argument(
            help="Dotted key path (e.g. [bold cyan]sensai.enabled[/bold cyan])",
            show_default=False,
        ),
    ],
    value: Annotated[
        str,
        typer.Argument(
            help="Value to assign. Integers, floats, and [bold]True[/bold]/[bold]False[/bold] are auto-parsed.",
            show_default=False,
        ),
    ],
    project: Annotated[
        bool,
        typer.Option(
            "--project",
            "-p",
            help="Write to the project-local settings file (the nearest .mujoco-mojo/settings.toml in this or a parent directory, else a new one in ./.mujoco-mojo/) instead of the global one.",
        ),
    ] = False,
) -> None:
    """[bold yellow]Update a setting[/bold yellow].

    Example: [bold cyan]mujoco-mojo settings set sensai.enabled true[/bold cyan]

    Add [bold]--project[/bold] to write only the changed key into this project's local override file, leaving everything else there untouched.
    """
    from pydantic import ValidationError

    from mujoco_mojo.settings import GLOBAL_SETTINGS_FILE, MujocoMojoSettings

    parsed = smart_parse(value)

    if project:
        try:
            written = MujocoMojoSettings.set_project_value(key, parsed)
        except KeyError:
            console.print(
                f"[bold red]Error:[/bold red] Unknown settings path: [bold cyan]{key}[/bold cyan]"
            )
            raise typer.Exit(code=1)
        except ValidationError as e:
            console.print(f"[bold red]Validation error:[/bold red] {e}")
            raise typer.Exit(code=1)
        console.print(
            f"[green]Updated project setting[/green] [bold cyan]{key}[/bold cyan] = {parsed!r} [dim]({written})[/dim]"
        )
        return

    if not GLOBAL_SETTINGS_FILE.exists():
        console.print(
            "[bold red]Error:[/bold red] No settings file found. "
            "Run [bold cyan]mujoco-mojo settings init[/bold cyan] first."
        )
        raise typer.Exit(code=1)

    settings = MujocoMojoSettings()
    data = settings.model_dump()

    parts = key.split(".")
    target: dict[str, Any] = data
    for part in parts[:-1]:
        if part not in target or not isinstance(target[part], dict):
            console.print(
                f"[bold red]Error:[/bold red] Unknown settings path: [bold cyan]{key}[/bold cyan]"
            )
            raise typer.Exit(code=1)
        target = target[part]

    leaf = parts[-1]
    if leaf not in target:
        console.print(
            f"[bold red]Error:[/bold red] Unknown settings key: [bold cyan]{key}[/bold cyan]"
        )
        raise typer.Exit(code=1)

    target[leaf] = parsed

    try:
        updated = MujocoMojoSettings.model_validate(data)
    except ValidationError as e:
        console.print(f"[bold red]Validation error:[/bold red] {e}")
        raise typer.Exit(code=1)

    updated.save()
    console.print(f"[green]Updated[/green] [bold cyan]{key}[/bold cyan] = {parsed!r}")


@settings_app.command(name="reset")
def settings_reset(
    project: Annotated[
        bool,
        typer.Option(
            "--project",
            "-p",
            help="Delete the project-local settings file (the nearest .mujoco-mojo/settings.toml in this or a parent directory) instead of resetting the global one.",
        ),
    ] = False,
) -> None:
    """[bold yellow]Reset settings back to their defaults[/bold yellow].

    Without [bold]--project[/bold]: overwrites every value in the global settings file ([bold cyan]~/.config/mujoco-mojo/settings.toml[/bold cyan] on Linux) with its default (comments you've added by hand are kept). With [bold]--project[/bold]: deletes the project-local override file entirely, since it's meant to hold only a small, deliberate diff, not a full copy of every setting.
    """
    from rich.prompt import Confirm

    from mujoco_mojo.settings import MujocoMojoSettings, project_settings_file

    if project:
        target = project_settings_file()
        if not target.exists():
            console.print(
                f"[yellow]No project settings file found[/yellow] in {Path.cwd()} or any parent directory. "
                "Nothing to reset."
            )
            return
        if not Confirm.ask(
            f"Are you sure you want to delete your project settings file ({target})?",
            default=False,
        ):
            console.print("[yellow]Aborted.[/yellow] No changes made.")
            raise typer.Exit()
        target.unlink()
        console.print("[green]Project settings file deleted.[/green]")
        return

    if not Confirm.ask(
        "Are you sure you want to reset all settings to their defaults?",
        default=False,
    ):
        console.print("[yellow]Aborted.[/yellow] No changes made.")
        raise typer.Exit()

    MujocoMojoSettings.defaults().save()
    console.print("[green]Settings reset to defaults.[/green]")


@cli_app.command(name="reloaded")
def run_reloaded(
    generator: ReloadedGeneratorType = None,
    runtime: RuntimeType = DEFAULT_RUNTIME,
    objective: ReloadedObjectiveType = None,
    workdir: WorkdirType = DEFAULT_WORKDIR,
    ui: UIType = _SETTINGS.reloaded.ui,
    gfx: GfxType = _SETTINGS.reloaded.gfx,
    overrides_path: OverridesType = None,
    trial_num: TrialNumType = 0,
    seed: SeedType = DEFAULT_SEED,
    config_path: ConfigPathFileType = None,
    model_config_name: ModelConfigNameType = _SETTINGS.general.model_config_name,
    xml_name: XMLNameType = _SETTINGS.general.xml_name,
    watch: WatchType = _SETTINGS.reloaded.watch,
    record: RecordType = _SETTINGS.reloaded.record,
    args: ArgsType = [],
    kwargs: KwargsType = [],
    host: HostType = _SETTINGS.general.default_host,
    port: PortType = _SETTINGS.general.default_port,
    verbose: VerboseType = 0,
    quiet: QuietType = 0,
) -> None:
    """[bold yellow]Run a development session in a terminal UI, with the model shown in a MuJoCo viewer[/bold yellow].

    Regenerates and reloads the MJCF model on command, or whenever your source files change, for rapid prototyping.
    """
    from .crash_guard import run_supervised

    # first of all: the work is done by a child process that this one waits for, so that if the child is killed
    # (by a crash in the viewer, say) the terminal is put right before the shell has it back
    status = run_supervised(Path(workdir).resolve() / "crash.log")
    if status is not None:
        raise typer.Exit(status)

    from .reloaded import MojoReloaded

    web_port = _web_viewer_port(ui, host, port)

    _logger = _setup_cli_logging(
        verbose=_SETTINGS.general.verbose + verbose,
        quiet=_SETTINGS.general.quiet + quiet,
    )

    # initialize and resolve
    overrides_path = None if not overrides_path else overrides_path.resolve()
    processed_args = [smart_parse(a) for a in args]
    processed_kwargs = _process_kwargs(kwargs)

    MojoReloaded(
        generator=generator,
        runtime=runtime,
        objective=objective,
        workdir=workdir,
        ui=ui,
        gfx=gfx,
        overrides_path=overrides_path,
        config_path=config_path,
        trial_num=trial_num,
        seed=seed,
        model_config_name=model_config_name,
        xml_name=xml_name,
        watch=watch,
        record=record,
        keys=_SETTINGS.reloaded.keys,
        studio=_SETTINGS.reloaded.studio,
        args=processed_args,
        kwargs=processed_kwargs,
        host=host,
        port=web_port,
    ).run()


@cli_app.command(name="dojo")
def run_dojo(
    ctx: typer.Context,
    workdir: DojoWorkdirType,
    host: HostType = _SETTINGS.general.default_host,
    port: PortType = _SETTINGS.general.default_port,
    n_proc: NProcType = _SETTINGS.general.n_proc,
    # deliberately kept as a None sentinel, unlike every other option above -
    # baking the resolved settings value in as a literal default here would
    # print the real password in plaintext every time --help runs.
    password: DojoPassword = None,
    verbose: VerboseType = 0,
    quiet: QuietType = 0,
) -> None:
    """[bold yellow]Launch the Mojo Dojo to monitor the progress of a running job[/bold yellow].

    This command reads status files in the workdir to give live updates.
    """
    import warnings

    import uvicorn

    if password is None and _SETTINGS.dojo.password is not None:
        password = _SETTINGS.dojo.password.get_secret_value()
    port = find_free_port(host, port)

    _logger = _setup_cli_logging(
        verbose=_SETTINGS.general.verbose + verbose,
        quiet=_SETTINGS.general.quiet + quiet,
    )

    # fastmcp (a transitive dependency of the sensai agent) pulls in key_value.aio,
    # which calls beartype_this_package() on itself. beartype then trips over
    # numpydantic's NDArray metaclass, which breaks isinstance() checks.
    # this is purely a third-party incompatibility; suppress the noise.
    warnings.filterwarnings("ignore", module=r"key_value\.")

    import mujoco_mojo.utils.layers.dojo.shared as shared
    from mujoco_mojo.utils.layers.dojo.main import dojo_app
    from mujoco_mojo.utils.statusing import JOB_STATUS_FNAME, JobStatus, JobType

    status_file = (workdir / JOB_STATUS_FNAME).resolve()
    if not status_file.exists():
        console.print(
            f"[bold red]Error:[/bold red] No status file found at {status_file}"
        )
        raise typer.Exit(code=1)

    # read job status file for monitoring and inject
    job = JobStatus.model_validate_json(status_file.read_text())
    job.refresh_from_disk(n_proc=n_proc, persist=False)

    shared.CURRENT_JOB = job
    shared.AUTH_PASSWORD = password
    # a study kept in memory leaves no database, and the dashboard fails on a missing or empty one
    study_db = workdir / STUDY_DB_FNAME
    optimizing = job.job_type == JobType.OPTIMIZE
    has_study = optimizing and study_db.is_file() and study_db.stat().st_size > 0
    if optimizing and not has_study:
        console.print(
            f"[yellow]No saved study at {escape(str(study_db))}, so Morph is hidden.[/yellow]"
        )
    shared.set_globals(
        workdir=workdir,
        owner=job.started_by,
        job_type=job.job_type,
        has_study=has_study,
    )

    if has_study:
        from mujoco_mojo.utils.layers.dojo.routers.morph import mount_optuna_engine

        db_path = f"sqlite:///{study_db}"
        try:
            mount_optuna_engine(dojo_app, db_path)
        except ModuleNotFoundError as e:
            console.print(f"[bold red]Error:[/bold red] {escape(str(e))}")
            raise typer.Exit(code=1)

    # detect ip
    local_ip = get_local_ip()
    if password:
        connection_info = "[yellow]Auth enabled. Use [u]any[/u] username and your provided password.[/yellow]\n\n"
    else:
        connection_info = ""

    connection_info += f"Local: [bold cyan u]http://127.0.0.1:{port}[/bold cyan u]"

    if host == ALL_INTERFACES:
        connection_info += (
            f"\nMobile: [bold cyan u]http://{local_ip}:{port}[/bold cyan u]"
        )
        caution = (
            "The password is sent unencrypted."
            if password
            else "There is no password; set one with --password."
        )
        warning = f"The Dojo is open to the network: anyone who can reach this port can see this job and change saved labs and plots. Only do this on a network you trust. {caution}"
        connection_info += f"\n\n[bold yellow]{warning}[/bold yellow]"
        # the panel shows it, so this is only for mojo.log
        _logger.warning(warning, extra={"file_only": True})

    console.print(
        Panel(
            f"""[bold green]MuJoCo Mojo Dojo is Live![/bold green]\n\n{connection_info}\n\n[yellow]Press CTRL+C to stop[/yellow]""",
            border_style="cyan",
            expand=False,
            title="Mojo Dojo",
            subtitle=f"Workers: {n_proc}",
        )
    )

    # here rather than in the app's startup, which tests run too
    threading.Thread(target=_index_for_search, daemon=True).start()
    threading.Thread(target=_build_tour_demo, daemon=True).start()

    # uvicorn.run(dojo_app, host=host, port=port, log_level="info")
    uvicorn.run(dojo_app, host=host, port=port, log_level="critical")


def _index_for_search() -> None:
    """Starts indexing if the chosen search model's index is out of date, and logs a failure."""
    from mujoco_mojo.meta import SEARCH_INDEX_LOG_FILE
    from mujoco_mojo.utils.search_offer import index_if_stale

    logger = get_logger(__name__)
    try:
        process = index_if_stale()
    except (OSError, ValueError) as e:
        logger.error(f"Indexing for search did not start: {e}")
        return
    if process is not None and process.wait() != 0:
        logger.error(f"Indexing failed. See {home_relative(SEARCH_INDEX_LOG_FILE)}")


def _build_tour_demo() -> None:
    """Runs the job the quick tours are shown on, while any tour is still to be offered, and logs a failure."""
    from mujoco_mojo.utils.layers.dojo import demo_job
    from mujoco_mojo.utils.layers.dojo.quick_tour import QuickTourPage, quick_tour

    logger = get_logger(__name__)
    try:
        if not any(quick_tour(page, local=True)["offer"] for page in QuickTourPage):
            return
        process = demo_job.start_building()
    except (OSError, ValueError) as e:
        logger.error(f"The quick tour's demo did not start: {e}")
        return
    if process is not None and process.wait() != 0:
        logger.error(
            f"The quick tour's demo failed. See the logs in {home_relative(demo_job.workdir().parent)}"
        )


@cli_app.command(name="mcp")
def run_mcp() -> None:
    """[bold yellow]Serve SensAI's docs and job tools to an AI assistant over MCP[/bold yellow].

    The assistant starts this command and talks to it over stdin and stdout, so register it with the assistant instead of running it yourself, such as with [bold cyan]claude mcp add mujoco-mojo -- mujoco-mojo mcp[/bold cyan]. It needs the [bold cyan]sensai[/bold cyan] extra, but no model or API key.
    """
    from mujoco_mojo.meta import MCP_LOG_FILE

    # stdout carries the protocol, so log to a file only, and before the server sets up logging of its own
    setup_logger(terminal=False, log_file=MCP_LOG_FILE)

    try:
        from mujoco_mojo.utils.sensai.mcp_server import server
    except ModuleNotFoundError as e:
        typer.echo(
            f'{e}. Install the sensai extra: pip install "mujoco-mojo[sensai]"',
            err=True,
        )
        raise typer.Exit(code=1)

    server.run("stdio")


@run_app.command(name="optimization")
def run_optimizer(
    ctx: typer.Context,
    generator: GeneratorType,
    objective: ObjectiveType,
    runtime: RuntimeType = DEFAULT_RUNTIME,
    workdir: WorkdirType = DEFAULT_WORKDIR,
    n_trial: NTrialType = DEFAULT_OP_N_TRIAL,
    n_proc: NProcType = _SETTINGS.general.n_proc,
    timeout: TimeoutType = _SETTINGS.run.optimize.timeout,
    study_name: StudyNameType = _SETTINGS.run.optimize.study_name,
    direction: DirectionType = _SETTINGS.run.optimize.direction,
    sampler: SamplerType = _SETTINGS.run.optimize.sampler,
    storage: StorageType = _SETTINGS.run.optimize.storage,
    resume: ResumeType = _SETTINGS.run.optimize.resume,
    seed: SeedType = DEFAULT_SEED,
    evals_per_trial: EvalsPerTrialType = _SETTINGS.run.optimize.evals_per_trial,
    population_size: PopulationSizeType = _SETTINGS.run.optimize.population_size,
    refine_search_factor: RefineSearchFactorType = _SETTINGS.run.optimize.refine_search_factor,
    prune_failed_trials: PruneFailedTrialsType = _SETTINGS.run.optimize.prune_failed_trials,
    clean_workdir: CleanWorkdirType = _SETTINGS.run.optimize.clean_workdir,
    model_config_name: ModelConfigNameType = _SETTINGS.general.model_config_name,
    xml_name: XMLNameType = _SETTINGS.general.xml_name,
    overrides: OverridesType = None,
    args: ArgsType = [],
    kwargs: KwargsType = [],
    verbose: VerboseType = 0,
    quiet: QuietType = 0,
) -> None:
    """[bold yellow]Execute an automated Design Optimization study[/bold yellow].

    This command uses Optuna to intelligently navigate the search space defined by [bold cyan]model.design_float[/bold cyan] and [bold cyan]model.design_categorical[/bold cyan] calls within your generator.
    """
    try:
        import optuna
    except ModuleNotFoundError:
        console.print(
            "[bold red]Error:[/bold red] The `optuna` package is required for optimization. "
            r"Install with [bold]uv add mujoco-mojo\[optimize][/bold] or "
            r"[bold]pip install mujoco-mojo\[optimize][/bold]"
        )
        raise typer.Exit(code=1)
    from numpydantic import NDArray

    from mujoco_mojo.stochas import NamedValueDict
    from mujoco_mojo.utils.runner import OptimizerConfig

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    logger = _setup_cli_logging(
        verbose=_SETTINGS.general.verbose + verbose,
        quiet=_SETTINGS.general.quiet + quiet,
    )
    print_logo()

    workdir = workdir.resolve()

    dojo_cmd = f'mujoco-mojo dojo "{workdir}"'
    console.print(
        Panel(
            f"[bold green]Optimization Engine Engaged![/]\n\n"
            f"[white]Study:[/]      [cyan]{study_name}[/]\n"
            f"[white]Direction:[/]  [magenta]{direction}[/]\n"
            f"[white]Sampler:[/]    [yellow]{sampler}[/]\n\n"
            f"[white]To monitor live progress, run:[/]\n"
            f"    [bold yellow]{dojo_cmd}[/]",
            title="[cyan]Optimizer Initialized[/]",
            expand=False,
            border_style="cyan",
        )
    )

    global_overrides = None
    if overrides:
        overrides = overrides.resolve()
        logger.info(f"Loading global NamedValue overrides from `{overrides}`")
        global_overrides = NamedValueDict[NDArray].model_validate_json(
            overrides.read_text()
        )

    runner = _prepare_runner(
        generator=generator,
        runtime=runtime,
        workdir=workdir,
        objective=objective,
        model_config_name=model_config_name,
        seed=seed,
        xml_name=xml_name,
        args=args,
        kwargs=kwargs,
    )

    runner.config = OptimizerConfig(
        n_trial=n_trial,
        n_proc=n_proc,
        timeout=timeout,
        study_name=study_name,
        direction=direction,
        sampler=sampler,
        storage=storage,
        resume=resume,
        evals_per_trial=evals_per_trial,
        population_size=population_size,
        refine_search_factor=refine_search_factor,
        prune_failed_trials=prune_failed_trials,
    )

    try:
        had_fails = runner.run(
            global_overrides=global_overrides
            if global_overrides
            else NamedValueDict[NDArray](),
            clean_workdir=clean_workdir,
            execution_mode=ExecutionMode.LOCAL,
        )
    except ModuleNotFoundError as e:
        console.print(f"[bold red]Error:[/bold red] {escape(str(e))}")
        raise typer.Exit(code=1)

    if had_fails:
        console.print(
            f"\n[bold red]Optimization finished with errors.[/] See logs in {workdir}"
        )
    else:
        console.print(
            f"\n[bold green]Optimization study complete![/] Best parameters saved to [italic]{workdir}/best_params.json[/italic]"
        )

    raise typer.Exit(code=1 if had_fails else 0)


if __name__ == "__main__":
    cli_app()
