# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Loading the user's functions and running a Reloaded session."""

import ast
import importlib
import importlib.util
import logging
import shutil
import sys
import threading
import time
import types
from bdb import BdbQuit
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, assert_never, cast

import mujoco
import typer
from numpydantic import NDArray
from rich.console import Console
from rich.markup import escape

import mujoco_mojo.runtime as rt
from mujoco_mojo.mj_state import MjState
from mujoco_mojo.mojo_model import MojoModel
from mujoco_mojo.settings import (
    MujocoMojoSettings,
    ReloadedKeySettings,
    ReloadedStudioSettings,
)
from mujoco_mojo.stochas import (
    DesignValueDict,
    DistributionDict,
    NamedValue,
    NamedValueDict,
)
from mujoco_mojo.typing import KeyName, StudioGraphics, UserInterface
from mujoco_mojo.utils.defaults import (
    DEFAULT_WORKDIR,
    NAMED_VALUES_FNAME,
    STOCHAS_DIR_NAME,
    STOCHAS_DISTS_FNAME,
)
from mujoco_mojo.utils.log import TerminalFilter, get_logger, get_trial_log_handler
from mujoco_mojo.utils.runner import (
    GENERATOR_FIXED_ARGS,
    OBJECTIVE_FIXED_ARGS,
    RUNTIME_FIXED_ARGS,
    MojoGenerator,
    MojoObjective,
    MojoRunner,
    MojoRuntime,
    select_kwargs,
    validate_shared_kwargs,
)
from mujoco_mojo.utils.statusing import (
    JOB_STATUS_FNAME,
    TRIAL_STATUS_FNAME,
    Completion,
    ExecutionMode,
    JobStatus,
    JobType,
    MetricResult,
    RequirementResult,
    Step,
    TrialStatus,
    describe_args,
    describe_kwargs,
)
from mujoco_mojo.utils.utils import write_dojo_script

from ..crash_guard import CrashGuard
from .backends import (
    LOOPBACK_HOST,
    OnReloadCallback,
    OpenGLBackend,
    StudioBackend,
    ViewerBackend,
    ViewerUnavailableError,
    check_studio_available,
)
from .controller import FunctionRole, ReloadedController
from .tui import LogBuffer, ReloadedApp, TuiLogHandler

logger = get_logger(__name__)
console = Console()

UNRECORDED_DIR = ".unrecorded"
"""The folder in the workdir that a run with `record` off writes its telemetry and requirement results to, for its requirements and objective to read, so a recorded trial's files are left alone."""


def completion_of(results: list[RequirementResult]) -> Completion:
    """How a run that finished went, as the runner decides it: a failure when any requirement failed."""
    return (
        Completion.FAILURE
        if any(not result.passed for result in results)
        else Completion.SUCCESS
    )


def start_key_argument(start_key: str | None) -> KeyName | int | None:
    """The `key` that `Mujoco.prep_for_sim` takes for the session's `start_key`: an index for a whole number, and a name otherwise."""
    if start_key is None:
        return None
    return int(start_key) if start_key.isdigit() else KeyName(start_key)


def check_distinct_functions(paths: dict[str, str | None]) -> None:
    """Raises a `ValueError` naming both roles when two of the functions in `paths`, by role, have the same import path. A role with no path is skipped."""
    seen: dict[str, str] = {}
    for role, path in paths.items():
        if path is None:
            continue
        if path in seen:
            raise ValueError(
                f"'{path}' is assigned to both '{seen[path]}' and '{role}'. "
                "Each function must be unique."
            )
        seen[path] = role


_MOJO_PACKAGES = (__name__.partition(".")[0], "stochas")
_MOJO_EXAMPLES = f"{_MOJO_PACKAGES[0]}.examples"


def _is_mojo_library(module: types.ModuleType) -> bool:
    """Whether a module is part of Mojo itself, which a reload must leave alone even when its source sits under the project root, as it does in Mojo's own checkout: a second copy of a class like `UnitDescriptor` is rejected by every model that was built against the first. The packaged examples are the exception, since they are written like user code."""
    name = getattr(module, "__name__", "")
    if name == _MOJO_EXAMPLES or name.startswith(f"{_MOJO_EXAMPLES}."):
        return False
    return name.partition(".")[0] in _MOJO_PACKAGES


def _is_project_module(module: types.ModuleType, project_root: Path) -> bool:
    """Whether a module is a file under `project_root` that is not an installed library or Mojo itself."""
    if _is_mojo_library(module):
        return False
    file = getattr(module, "__file__", None)
    if not file:
        return False
    path = Path(file).resolve()
    is_library = "site-packages" in path.parts or "dist-packages" in path.parts
    return path.is_relative_to(project_root) and not is_library


def _imported_siblings(module: types.ModuleType) -> list[types.ModuleType]:
    """The loaded modules that a module's source imports from its own package, which its namespace can't be trusted to lead back to since a name like `US` points at the module of its class and not at the file that made it."""
    file = getattr(module, "__file__", None)
    if not file:
        return []
    try:
        tree = ast.parse(Path(file).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return []

    package = module.__package__ or ""
    siblings: dict[str, types.ModuleType] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        try:
            base = importlib.util.resolve_name(
                "." * node.level + (node.module or ""), package
            )
        except ImportError:
            continue
        for name in (base, *(f"{base}.{alias.name}" for alias in node.names)):
            target = sys.modules.get(name)
            if target is None or target is module:
                continue
            # an ancestor package is never a dependency, and an absolute import is followed only
            # inside the importing file's own package so the library itself is left alone
            if module.__name__.startswith(name + "."):
                continue
            within = name.startswith(package + ".") if package else "." not in name
            if node.level > 0 or within:
                siblings[name] = target
    return list(siblings.values())


def recursive_reload(
    module: types.ModuleType,
    project_root: Path,
    visited: set[types.ModuleType] | None = None,
) -> None:
    """Recursively reloads modules, but only if they live inside project_root."""
    if visited is None:
        visited = set()

    if module in visited:
        return
    visited.add(module)

    # skip reloading these
    BLOCKLIST = {"numpy", "scipy", "matplotlib", "PIL", "cv2", "mujoco"}

    if getattr(module, "__name__", "") in BLOCKLIST:
        return

    # collect all submodules of the package
    submoduels_to_reload = []
    if hasattr(module, "__path__"):
        module_name = module.__name__
        # find all submodules in sys modules that belong to this package
        for name, mod in list(sys.modules.items()):
            if (
                mod is not None
                and name.startswith(module_name + ".")
                and mod not in visited
                and _is_project_module(mod, project_root)
            ):
                submoduels_to_reload.append(mod)

    # recursively reload discovered submodules first
    for submod in submoduels_to_reload:
        recursive_reload(submod, project_root, visited)

    # reload what the source imports before this module, so its own imports see the new code
    for sibling in _imported_siblings(module):
        if sibling not in visited and _is_project_module(sibling, project_root):
            recursive_reload(sibling, project_root, visited)

    # check objects in module dict for cross-moduel references
    for name in list(module.__dict__.keys()):
        obj = module.__dict__[name]
        if hasattr(obj, "__module__"):
            child_module = sys.modules.get(obj.__module__)

            if (
                child_module
                and child_module not in visited
                and _is_project_module(child_module, project_root)
            ):
                recursive_reload(child_module, project_root, visited)

    try:
        importlib.reload(module)
    except Exception as e:
        # a failed reload leaves the previous version of the module in sys.modules,
        # so swallowing here would silently keep running stale code - the error
        # (e.g. a SyntaxError in the edited file) must reach the caller
        logger.error(f"Failed to reload {module.__name__}: {e}")
        raise


@dataclass
class MojoReloaded:
    """A `reloaded` session: regenerates the model on command, runs the runtime on it, and shows it in a viewer while the terminal UI controls it."""

    generator: str | None
    """Import path of the `generate` function, such as `sim.Experiment.generate`. Mutually exclusive with `config_path`."""

    runtime: str | None
    """Import path of the `runtime` function to run on the generated model, or `None` to only generate."""

    workdir: Path
    """Workspace directory that the trial folders and the job status are written to."""

    ui: UserInterface
    """Which viewer shows the model: the classic `opengl` window, a native `studio` window, or `web` for Studio in a browser."""

    overrides_path: Path | None
    """A JSON file of `NamedValue` overrides applied to the generated model, or `None` for no overrides."""

    config_path: Path | None
    """A saved `model_config.json` to load instead of calling a generator. Its seed and trial number replace `seed` and `trial_num`, and its folder becomes the `workdir` when that is still the default."""

    trial_num: int
    """The trial whose random draws are generated."""

    seed: int | None
    """The seed that the random draws are tied to, or `None` when no seed was given."""

    model_config_name: str | None
    """File name the model's config is saved under in each trial folder, or `None` to not save it."""

    xml_name: str
    """File name the generated MJCF is written to in each trial folder."""

    args: list[Any]
    """Positional arguments (`--arg`) passed to the generator and the runtime after the ones Mojo passes itself. The `arg` command and the arguments pane change them during the session."""

    kwargs: dict[str, Any]
    """Keyword arguments (`--kwarg`) passed to the generator and the runtime, each receiving only the ones it accepts. The `kwarg` command and the arguments pane change them during the session."""

    port: int | None
    """The first port to try for the browser viewer, or `None` to start from the viewer's default. Only `web` uses it."""

    host: str = LOOPBACK_HOST
    """Where the browser viewer listens: `127.0.0.1` for this machine only, or `0.0.0.0` for every network interface, which has no authentication or encryption. Only `web` uses it."""

    gfx: StudioGraphics = StudioGraphics.DEFAULT
    """How the native Studio window is drawn. The `web` and `opengl` viewers ignore it."""

    objective: str | None = None
    """Import path of an objective function that scores every run of the runtime, as optimization scores a trial, or `None` for no score."""

    pins: dict[str, NamedValue[NDArray]] = field(default_factory=dict)
    """Named values held at a value, by name, used in place of a draw like the overrides file's and ahead of them. The `pin` command and the values pane change them during the session."""

    requirement_results: list[RequirementResult] = field(default_factory=list)
    """The requirements of the last run and whether each passed. Empty when it registered none or the runtime did not run."""

    metric_results: list[MetricResult] = field(default_factory=list)
    """The metrics of the last run. Empty when it registered none or the runtime did not run."""

    objective_score: float | None = None
    """What the objective gave the last run, or `None` with no objective or no run that finished."""

    named_values: dict[str, NamedValue[NDArray]] = field(default_factory=dict)
    """The named values of the last model built, by name, with the ones its runtime added."""

    file_overrides: frozenset[str] = frozenset()
    """The names the overrides file set for the last model built."""

    _runtime_manager: rt.RuntimeManager | None = None
    """The runtime manager of the run in progress, or of the last run, whose requirements `requirement_states` reads."""

    watch: bool = False
    """Whether saving a `*.py` file reloads with the last command. The `watch` command turns it on and off during the session."""

    record: bool = False
    """Whether telemetry is recorded to each trial's `telemetry.parquet` and video recorders capture frames. The `record` command turns it on and off during the session."""

    start_key: str | None = None
    """The key every run starts from, by name, or by index when it is a whole number, or `None` for the model's initial key. The `key` command sets it during the session."""

    key_names: tuple[str, ...] = ()
    """The name of each key of the last model built, in order, with an empty string for a key without one."""

    initial_key: str | None = None
    """The name of the last model's key marked `initial`, or `None` if no key is."""

    keys: ReloadedKeySettings = field(default_factory=ReloadedKeySettings)
    """The keys that trigger the terminal UI's actions, from the `reloaded.keys` settings."""

    studio: ReloadedStudioSettings = field(default_factory=ReloadedStudioSettings)
    """Which parts of Studio are showing when it opens, from the `reloaded.studio` settings."""

    intro: list[str] = field(default_factory=list)
    """Messages, as rich markup, logged before the first generation, so they are the first lines of the log pane. `mujoco-mojo examples run` uses one to say where the example's source is."""

    _sync_hook: rt.runtime_manager.SyncHook | None = None
    """Called by the runtime manager after every step with the state and the arrows and lines to draw, so the viewer follows the run. Set from the viewer backend while the session runs."""

    _viewer_lock: Callable[[], AbstractContextManager[Any]] | None = None
    """Gives the context manager that the runtime manager holds while it steps, so the viewer is not drawing a state that is changing. Set from the viewer backend while the session runs."""

    playback_speed: float = 1.0
    """Speed handed to each run's `RuntimeManager`: 1 is real time, 0 waits at every step, and `inf` runs as fast as it can."""

    _current_trial_dir: Path | None = None
    """Folder of the trial being run, which holds the model file the viewer shows. `None` until the first run."""

    _job_status: JobStatus | None = None
    """Status of the job that holds this session's trials, created the first time it is needed and reused after that."""

    stop_event: threading.Event = field(default_factory=threading.Event)
    """Set to abort the run in progress. Handed to every `RuntimeManager` this session creates."""

    run_control: rt.RunControl = field(default_factory=rt.RunControl)
    """How the interface pauses, steps, and changes the speed of a run in progress. Handed to every `RuntimeManager` this session creates."""

    output_sink: Callable[[str], None] | None = field(
        default=None, repr=False, compare=False
    )
    """When set, messages that would be printed to the terminal are passed to this callable as rich markup strings instead. The terminal UI uses it to show them in its log pane."""

    _trial_padding_style = "03d"
    """Format spec that zero-pads trial numbers in folder names, such as `trial_007`. Matched to the folders already in the workdir when the session starts."""

    def _print(self, *args: Any, **kwargs: Any) -> None:
        """Prints a message to the terminal, or, once the terminal UI has taken over the screen, hands it to `output_sink` as rich markup."""
        if self.output_sink is not None:
            self.output_sink(" ".join(str(a) for a in args))
            return
        console.print(*args, **kwargs)

    def trial_dir_for(self, trial_num: int) -> Path:
        """Per-trial output directory, mirroring the layout `Trial`/`MojoRunner` use.

        Keeping this layout lets `mujoco-mojo dojo` discover and plot reloaded runs the same way it discovers Monte Carlo / Optimize trials.

        Returns:
            The directory.

        """
        return (
            self.workdir / "trials" / f"trial_{trial_num:{self._trial_padding_style}}"
        ).resolve()

    def _infer_padding_style(self) -> str:
        """Detects the zero-padding width already used by `trial_*` folders on disk, so reconnecting `reloaded` to an existing workdir (e.g. one a Monte Carlo / Optimize job created) extends it with matching folder names instead of creating a mismatched width alongside them (e.g. 'trial_0042' next to existing 'trial_00042's).

        Falls back to the current default if the workdir has no trial folders yet.

        Returns:
            The format spec, such as `05d`.

        """
        widths: set[int] = set()
        for p in (self.workdir / "trials").glob("trial_*"):
            suffix = p.name.removeprefix("trial_")
            if p.is_dir() and suffix.isdigit():
                widths.add(len(suffix))

        if not widths:
            return self._trial_padding_style

        return f"0{max(widths)}d"

    def _ensure_job_status(
        self,
        gen_func: MojoGenerator | None,
        run_func: MojoRuntime | None,
        objective_func: MojoObjective | None,
    ) -> JobStatus:
        """Lazily builds the `JobStatus` tracker for this session, the same way `MojoRunner` does for a job.

        Seeds `trial_nums` from any `trial_*` folders already on disk and refreshes the cache from their `trial_status.json` files, so relaunching reloaded against an existing workdir picks up prior trials instead of starting from a blank slate.

        Returns:
            The tracker.

        """
        if self._job_status is not None:
            return self._job_status

        on_disk: set[int] = set()
        for p in (self.workdir / "trials").glob("trial_*"):
            suffix = p.name.removeprefix("trial_")
            if p.is_dir() and suffix.isdigit():
                on_disk.add(int(suffix))

        job_status = JobStatus(
            workdir=self.workdir,
            job_type=JobType.RELOADED,
            execution_mode=ExecutionMode.LOCAL,
            n_proc=1,
            seed=self.seed,
            padding_style=self._trial_padding_style,
            generator=MojoRunner.inspect_protocol(gen_func),
            runtime=MojoRunner.inspect_protocol(run_func),
            objective=MojoRunner.inspect_protocol(objective_func),
            args_used=describe_args(self.args),
            kwargs_used=describe_kwargs(self.kwargs),
            trial_nums=sorted(on_disk | {self.trial_num}),
        )
        job_status.refresh_from_disk()
        job_status.dump_to_path(self.workdir / JOB_STATUS_FNAME)
        self._job_status = job_status
        return job_status

    @staticmethod
    def _record_step(
        trial_status: TrialStatus | None, step_name: Step
    ) -> AbstractContextManager[None]:
        """Wraps `TrialStatus.record_step` when recording is enabled, otherwise a no-op context manager."""
        if trial_status is None:
            return nullcontext()
        return trial_status.record_step(step_name=step_name)

    def function_paths(self) -> dict[str, str | None]:
        """The import path of each function by role, `None` for one the session has none of."""
        return {
            "generator": self.generator,
            "runtime": self.runtime,
            "objective": self.objective,
        }

    def set_function(self, role: FunctionRole, path: str | None) -> None:
        """Gives `role` the function at the import path `path`, which the next `generate_construct` calls, or takes the runtime or the objective away with `None`.

        Raises:
            ValueError: Saying why, when it cannot, and nothing changes then: the generator cannot be removed, or given to a session that loads a saved config, a path cannot be shared with another role, and the path has to import and be callable.

        """
        from ..cli import _load_func

        if path is None:
            if role == "generator":
                raise ValueError("A generator is needed to build the model.")
            setattr(self, role, None)
            return
        if role == "generator" and self.config_path:
            raise ValueError(
                "This session loads a saved config, so it has no generator to change."
            )
        check_distinct_functions({**self.function_paths(), role: path})
        _load_func(path, quiet=True)
        setattr(self, role, path)

    def validate(self) -> None:
        """Checks that the options given fit together."""
        if self.generator and self.config_path:
            raise ValueError(
                "Generator option is mutually exclusive with the config option."
            )
        elif not self.generator and not self.config_path:
            raise ValueError("A generator option or config option must be provided.")

        check_distinct_functions(self.function_paths())

        if self.config_path:
            self.config_path = self.config_path.resolve()
            if self.seed:
                logger.warning(
                    "Since running with a config path, your seed and trial num will be ignored!"
                )
            mojo_model = MojoModel.model_validate_json(self.config_path.read_text())
            self.seed = mojo_model.seed
            self.trial_num = mojo_model.trial_num

            if self.workdir == DEFAULT_WORKDIR:
                self.workdir = self.config_path.parent
                logger.info(f"Using config path folder ({self.workdir}) as workdir!")

    def generate_construct(
        self, use_runtime: bool, on_reload_callback: OnReloadCallback | None
    ) -> MjState:
        """Helper to run a generation. The simulation starts from `start_key` when it is set, and from the model's initial key otherwise."""
        from ..cli import _load_func

        project_root = Path.cwd()
        self.requirement_results = []
        self.metric_results = []
        self.objective_score = None
        self._runtime_manager = None

        def reload_with_check(
            path_str: str, label: str
        ) -> Callable[..., Any] | tuple[Callable[..., Any], types.ModuleType]:
            """Internal helper to validate file existance before reloading."""
            try:
                # attempt to find the module the dotted path resolves against, which may be a
                # package `__init__` re-exporting a class/function defined in a submodule
                _, mod = _load_func(path_str, _return_module=True)

                if mod and hasattr(mod, "__file__") and mod.__file__:
                    source_file = Path(mod.__file__).resolve()

                    # edge case check: file no longer exists
                    if not source_file.exists():
                        self._print(
                            f"[bold red]Stop![/bold red] The source file for {label} is missing.\n"
                            f"Expected: [dim]{source_file}[/dim]\n"
                            f"[yellow]Hint:[/yellow] Did you rename [bold]'{source_file.name}'[/bold] or move it?"
                        )
                        raise FileNotFoundError(
                            f"Unable to find source file for {path_str}. Did you rename or move it?"
                        )

                    # reloading the entry module re-resolves any re-exported names (e.g.
                    # `from .robot import RobotGenerator`) after their source modules reload
                    recursive_reload(module=mod, project_root=project_root)

                # reload to get the reference
                return _load_func(path_str)

            except (ModuleNotFoundError, ImportError) as e:
                self._print(
                    f"[bold red]Error:[/bold red] Failed to import [bold green]{path_str}[/bold green]: {e}\n"
                    f"[yellow]Hint:[/yellow] Check the module path for typos, and check the imports inside your file."
                )
                raise

        gen_func: MojoGenerator | None = None
        if self.generator:
            gen_func = cast(
                MojoGenerator, reload_with_check(self.generator, "Generator")
            )

        run_func: MojoRuntime | None = None
        if self.runtime:
            run_func = cast(MojoRuntime, reload_with_check(self.runtime, "Runtime"))

        objective_func: MojoObjective | None = None
        if self.objective:
            objective_func = cast(
                MojoObjective, reload_with_check(self.objective, "Objective")
            )

        # a misspelled --kwarg is dropped silently by the per-function filtering, so say so
        shared_targets: dict[str, tuple[Callable[..., Any], int]] = {}
        if gen_func is not None:
            shared_targets["generator"] = (gen_func, GENERATOR_FIXED_ARGS)
        if run_func is not None:
            shared_targets["runtime"] = (run_func, RUNTIME_FIXED_ARGS)
        if objective_func is not None:
            shared_targets["objective"] = (objective_func, OBJECTIVE_FIXED_ARGS)
        try:
            validate_shared_kwargs(self.kwargs, self.args, shared_targets)
        except ValueError as e:
            self._print(f"[bold red]Error:[/bold red] {escape(str(e))}")
            raise

        global_overrides = NamedValueDict[NDArray]()
        if self.overrides_path and self.overrides_path.exists():
            logger.info(
                f"Retrieving global NamedValue overrides from `{self.overrides_path}`"
            )
            global_overrides = NamedValueDict[NDArray].model_validate_json(
                self.overrides_path.read_text()
            )

            if len(global_overrides) == 0:
                logger.warning(
                    "Global NamedValue overrides had no entries. Continuing anyway."
                )
            else:
                logger.info(
                    f"Global NamedValue overrides had {len(global_overrides)} entries."
                )
        file_overrides = frozenset(global_overrides.keys())
        # a pin outranks the file, and is copied because the model draws into the dict it is given
        for pin in self.pins.values():
            global_overrides.force_update(pin.model_copy(deep=True), warn=False)

        # each trial number gets its own output folder, mirroring the Runner's layout
        trial_dir = self.trial_dir_for(self.trial_num)
        trial_dir.mkdir(parents=True, exist_ok=True)
        self._current_trial_dir = trial_dir

        # set up a per-trial log file capturing everything logged during this run, mirroring
        # the Runner's mojo.log. Unlike the Runner, overwrite (rather than append) on each
        # reload, since the same trial_dir is reused across many reload/run iterations in a
        # single interactive session and appending would mix logs from unrelated runs.
        trial_log_handler = get_trial_log_handler(trial_dir / "mojo.log", mode="w")
        root_logger = logging.getLogger()
        root_logger.addHandler(trial_log_handler)

        # only worth tracking via TrialStatus/JobStatus if telemetry will actually be recorded
        trial_status: TrialStatus | None = None
        trial_status_path: Path | None = None
        if self.record:
            trial_status_path = trial_dir / TRIAL_STATUS_FNAME
            trial_status = TrialStatus(trial_num=self.trial_num)
            trial_status._path = trial_status_path
            with trial_status.record_step(step_name="pending"):
                pass

        runtime_manager: rt.RuntimeManager | None = None
        try:
            # execute generation
            start = time.time()
            with self._record_step(trial_status, "generating"):
                if self.generator:
                    if not gen_func:
                        raise RuntimeError("There is no generator function to call")
                    # explicitly reset all stochas registries, then reinsert overrides
                    mojo_model = MojoModel()
                    mojo_model.named = NamedValueDict[NDArray]()
                    mojo_model.dists = DistributionDict()
                    mojo_model.design = DesignValueDict()

                    mojo_model = (
                        mojo_model.with_overrides(overrides=global_overrides)
                        .with_seed(seed=self.seed)
                        .with_trial_num(self.trial_num)
                    )
                    mojo_model = gen_func(
                        mojo_model,
                        global_overrides,
                        *self.args,
                        **select_kwargs(
                            gen_func, GENERATOR_FIXED_ARGS, self.args, self.kwargs
                        ),
                    )
                    mojo_model._trial_dir = trial_dir
                    self._save_model(mojo_model, trial_dir)

                    # clear and rebuild on every reload (rather than write-once like
                    # the Runner) since the user's generator, and therefore which
                    # distributions exist (or whether any exist at all), can change
                    # between reloads; wiping first means a dropped category/dist_type
                    # or an emptied dists dict doesn't leave stale files behind
                    stochas_dir = self.workdir / STOCHAS_DIR_NAME
                    shutil.rmtree(stochas_dir, ignore_errors=True)
                    if mojo_model.dists:
                        stochas_dir.mkdir(exist_ok=True)
                        mojo_model.dists.to_tables(stochas_dir)
                        tmp = stochas_dir / "dists.tmp.json"
                        tmp.write_text(
                            mojo_model.dists.model_dump_json(), encoding="utf-8"
                        )
                        tmp.replace(stochas_dir / STOCHAS_DISTS_FNAME)
                else:
                    if not self.config_path:
                        raise RuntimeError("There is no generator and no saved model")
                    try:
                        mojo_model = MojoModel.model_validate_json(
                            self.config_path.read_text()
                        ).with_overrides(overrides=global_overrides)
                        mojo_model._trial_dir = trial_dir
                        logger.info(
                            f"Playback mode: Loaded frozen state from {self.config_path.name}"
                        )
                    except Exception as e:
                        msg = f"Failed to load model config: {e}"
                        logger.error(msg)
                        raise ValueError(msg)

                try:
                    state = mojo_model.mjcf.prep_for_sim(
                        save_path=trial_dir / self.xml_name,
                        unit_system=mojo_model.us,
                        key=start_key_argument(self.start_key),
                    )
                except Exception as e:
                    msg = f"Failed to compile with MuJoCo: {e}"
                    logger.error(msg)
                    raise ValueError(msg)

                model = state.model
                self.key_names = tuple(model.key(i).name for i in range(model.nkey))
                initial = mojo_model.mjcf.initial_key
                self.initial_key = initial.name if initial else None
                self.named_values = dict(mojo_model.named.items())
                self.file_overrides = file_overrides

            # sync the viewer
            if on_reload_callback:
                on_reload_callback(state)

            self._print(
                f"[dim white]Model generated in [bold]{time.time() - start:.2f}s[/bold].[/dim white]"
            )

            # execute runtime
            with self._record_step(trial_status, "solving"):
                if run_func and use_runtime:
                    # an unrecorded run's telemetry is only for its requirements and objective, so it goes where it cannot replace a recorded trial's
                    telemetry_dir = (
                        trial_dir if self.record else self.workdir / UNRECORDED_DIR
                    )
                    runtime_manager = rt.RuntimeManager(
                        signal_manager=rt.SignalManager(
                            export_path=telemetry_dir
                            / rt.SignalManager.default_output_name(),
                            unit_system=mojo_model.us,
                        ),
                        _sync_hook=self._sync_hook,
                        _viewer_lock=self._viewer_lock,
                        _skip_recording=not self.record,
                        _needs_telemetry=objective_func is not None,
                        playback_speed=self.playback_speed,
                        _stop_event=self.stop_event,
                        _run_control=self.run_control,
                    )
                    # requirements are evaluated against the model, and skipped without it
                    runtime_manager._mojo_model = mojo_model
                    self._runtime_manager = runtime_manager
                    start = time.time()
                    try:
                        run_func(
                            mojo_model,
                            runtime_manager,
                            state,
                            *self.args,
                            **select_kwargs(
                                run_func, RUNTIME_FIXED_ARGS, self.args, self.kwargs
                            ),
                        )
                    except (rt.RequirementSatisfied, rt.RequirementTerminated):
                        # a requirement that ended the run decided how it went, so it is finished like a run that ran out; a stop the user asked for is not
                        self._finish_run(
                            objective_func,
                            mojo_model,
                            runtime_manager,
                            state,
                            trial_dir,
                        )
                        raise
                    except Exception:
                        self._keep_unfinished_model(mojo_model, trial_dir)
                        raise
                    finally:
                        self.requirement_results = list(
                            runtime_manager.requirement_results
                        )
                        self.metric_results = list(runtime_manager.metric_results)
                    self._print(
                        f"[dim white]Runtime completed in [bold]{time.time() - start:.2f}s[/bold].[/dim white]"
                    )
                    self._finish_run(
                        objective_func, mojo_model, runtime_manager, state, trial_dir
                    )
                else:
                    mujoco.mj_forward(state.model, state.data)
        except rt.SimulationStopped as stopped:
            if trial_status is not None:
                trial_status.step = "done"
                trial_status.requirements = self.requirement_results
                trial_status.metrics = self.metric_results
                # a live requirement that ended the run early as a success leaves the outcome to the requirement results, as the runner does
                trial_status.completion = (
                    completion_of(self.requirement_results)
                    if isinstance(stopped, rt.RequirementSatisfied)
                    else Completion.TERMINATED
                )
            raise
        except (BdbQuit, KeyboardInterrupt):
            raise
        except Exception:
            if trial_status is not None:
                trial_status.step = "done"
                trial_status.requirements = self.requirement_results
                trial_status.metrics = self.metric_results
                trial_status.completion = Completion.ERROR
            raise
        else:
            if trial_status is not None:
                trial_status.step = "done"
                trial_status.requirements = self.requirement_results
                trial_status.metrics = self.metric_results
                trial_status.completion = completion_of(self.requirement_results)
        finally:
            # persist the final trial status and fold it into the job-level tracker,
            # the same way `MojoRunner` calls `update_trial` after each trial completes
            if trial_status is not None and trial_status_path is not None:
                trial_status.dump_to_path(trial_status_path)
                job_status = self._ensure_job_status(gen_func, run_func, objective_func)
                if self.trial_num not in job_status.trial_nums:
                    job_status.trial_nums = sorted(
                        {*job_status.trial_nums, self.trial_num}
                    )
                # the functions and arguments can change between runs, so the job records the latest
                job_status.generator = MojoRunner.inspect_protocol(gen_func)
                job_status.runtime = MojoRunner.inspect_protocol(run_func)
                job_status.objective = MojoRunner.inspect_protocol(objective_func)
                job_status.args_used = describe_args(self.args)
                job_status.kwargs_used = describe_kwargs(self.kwargs)
                job_status.update_trial(status=trial_status)

            root_logger.removeHandler(trial_log_handler)
            trial_log_handler.close()

        return state

    def requirement_states(self) -> list[rt.RequirementState]:
        """Where each requirement of the run in progress, or of the last run, stands. Empty before the runtime registers any. Safe to call from another thread while the run goes on."""
        manager = self._runtime_manager
        return [] if manager is None else manager.requirements.states()

    def _save_model(self, mojo_model: MojoModel, trial_dir: Path) -> None:
        """Writes a generated model's config, when one is kept, and its named values to the trial folder."""
        if self.model_config_name:
            mojo_model.dump_to_path(trial_dir / self.model_config_name)
        (trial_dir / NAMED_VALUES_FNAME).write_text(mojo_model.named.model_dump_json())

    def _keep_unfinished_model(self, mojo_model: MojoModel, trial_dir: Path) -> None:
        """Saves the model of a run that did not finish, with what its runtime added. A failed save is only logged, so the reason the run stopped is what is raised."""
        try:
            if self.generator:
                self._save_model(mojo_model, trial_dir)
            self.named_values = dict(mojo_model.named.items())
        except Exception:
            logger.exception("Unable to save the model after its runtime stopped")

    def _finish_run(
        self,
        objective_func: MojoObjective | None,
        mojo_model: MojoModel,
        runtime_manager: rt.RuntimeManager,
        state: MjState,
        trial_dir: Path,
    ) -> None:
        """Scores a run that finished, and saves the model again, as the runner does, since the runtime can add named values."""
        if objective_func is not None:
            if runtime_manager.signal_manager is None:
                raise RuntimeError("The run has no signals to score")
            self.objective_score = self._score(
                objective_func,
                mojo_model,
                runtime_manager.signal_manager.export_path,
                state,
            )
        if self.generator:
            self._save_model(mojo_model, trial_dir)
        self.named_values = dict(mojo_model.named.items())

    def _score(
        self,
        objective_func: MojoObjective,
        mojo_model: MojoModel,
        telemetry: Path,
        state: MjState,
    ) -> float | None:
        """What the objective gives a run, or `None` after logging why it gave nothing. A broken objective does not fail the run it scores."""
        try:
            score = objective_func(
                mojo_model,
                telemetry,
                state,
                *self.args,
                **select_kwargs(
                    objective_func, OBJECTIVE_FIXED_ARGS, self.args, self.kwargs
                ),
            )
            return float(score)
        except Exception as e:
            logger.exception(f"The objective failed: {e}")
            return None

    def run(self) -> None:
        """Runs the session until the app is closed."""
        self.validate()

        self.workdir = self.workdir.resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        (self.workdir / ".gitignore").write_text("*")
        write_dojo_script(self.workdir)
        self._trial_padding_style = self._infer_padding_style()

        # picked before the first generation, so a viewer that cannot run here fails at once instead of after the wait
        try:
            backend = self._create_backend()
        except ViewerUnavailableError as e:
            console.print(f"[bold red]Error:[/bold red] {escape(str(e))}")
            raise typer.Exit(1)

        # the log pane does not exist yet during the first generation, so what that logs (a deprecated attribute, a color out of range) is collected here and handed to the pane, which shows it before anything else
        early_logs = LogBuffer()
        early_handler = TuiLogHandler(early_logs)
        early_handler.addFilter(TerminalFilter())
        logging.getLogger().addHandler(early_handler)
        for message in self.intro:
            logger.info(message)
        try:
            start = time.time()
            with console.status(
                "[bold magenta]Performing initial generation...[/bold magenta]"
            ):
                initial_state = self.generate_construct(
                    use_runtime=False, on_reload_callback=None
                )
            console.print(
                f"[dim white]Model reloaded in [bold]{time.time() - start:.2f}s[/bold].[/dim white]"
            )
        except Exception as e:
            console.print(f"[bold red]Initial Generation Failed:[/bold red] {e}")
            raise typer.Exit(1)
        finally:
            logging.getLogger().removeHandler(early_handler)

        try:
            self._run_tui(backend, initial_state, early_logs)
        except ViewerUnavailableError as e:
            console.print(f"[bold red]Error:[/bold red] {escape(str(e))}")
            raise typer.Exit(1)
        console.print("\n[bold yellow]Exiting MuJoCo Mojo Reloaded[/bold yellow]")
        if backend.failure is not None:
            console.print(
                f"[bold red]The viewer stopped:[/bold red] {escape(backend.failure)}"
            )

    def _create_backend(self) -> ViewerBackend:
        """The viewer to show the model in, chosen by `ui`. The terminal UI drives every one of them the same way."""
        match self.ui:
            case UserInterface.OPENGL:
                return OpenGLBackend(xml_path=self._trial_xml_path)
            case UserInterface.STUDIO | UserInterface.WEB:
                check_studio_available(self.ui)
                return StudioBackend(
                    xml_path=self._trial_xml_path,
                    web=self.ui is UserInterface.WEB,
                    port=self.port,
                    host=self.host,
                    gfx=self.gfx,
                    studio=self.studio,
                )
            case _ as unreachable:
                assert_never(unreachable)

    def _trial_xml_path(self) -> Path:
        """The file the current model was written to."""
        if self._current_trial_dir is None:
            raise RuntimeError("No trial has been generated")
        return self._current_trial_dir / self.xml_name

    def _run_tui(
        self,
        backend: ViewerBackend,
        state: MjState,
        logs: LogBuffer | None = None,
    ) -> None:
        """Opens the viewer on `state` and runs the terminal UI over it until the user quits or the viewer is closed. `logs` holds what was logged before the UI started, which its log pane shows first."""
        controller = ReloadedController(self, backend)
        backend.attach(controller)
        # if native code in the viewer crashes the process, this saves where, and puts the terminal right
        with CrashGuard(self.workdir / "crash.log"):
            backend.start(state)
            try:
                self._sync_hook = backend.sync_hook
                self._viewer_lock = backend.viewer_lock
                self.run_control.pump = backend.pump
                ReloadedApp(
                    controller,
                    backend,
                    keys=self.keys,
                    subtitle=f"{self.ui.value} | {self.workdir}",
                    logs=logs,
                    sensai=MujocoMojoSettings().sensai.enabled,
                    search_index=True,
                ).run()
            finally:
                self._sync_hook = None
                self._viewer_lock = None
                self.run_control.pump = None
                backend.close()
