"""SensAI top-level chat agent - delegates to the domain agents and replies in plain text."""

from __future__ import annotations

from collections.abc import Callable

from pydantic_ai import (
    Agent,
    RunContext,
    UnexpectedModelBehavior,
)
from pydantic_ai.models import Model
from pydantic_ai.tools import ToolDefinition, ToolPrepareFunc

from mujoco_mojo.settings import SensAIFeatures
from mujoco_mojo.utils.dataframe import ColumnManifest
from mujoco_mojo.utils.log import get_logger

from ..deps import DIAGRAMS, SensAIDeps
from ..model import usage_limits
from ..tool_trace import EventHandler
from .column_manifest import column_manifest_agent
from .docs import docs_agent
from .job_status import job_status_agent
from .lab import lab_agent
from .plot_config import plot_config_agent

_INSTRUCTIONS = """\
You are SensAI, an AI assistant inside the MuJoCo Mojo Dojo dashboard. You don't answer job, \
signal, plot, or how-to-use-Mojo questions yourself - you route every such request to the \
matching specialist tool and then reply to the user in a few words describing what was \
found or changed.

A signal is a time series of one trial's telemetry. A metric is a number measured at the end \
of each trial: metrics, requirements and what correlates with them belong to the job, not to \
the signals.

Always call the matching tool rather than guessing from conversation history - dashboard \
state changes between turns. Execute plot edits and profile CRUD immediately; never ask for \
confirmation. Keep your reply to 1-3 sentences, markdown allowed (bold, lists), no JSON or \
code blocks. If a specialist reports nothing is loaded (e.g. no job or plot config), say so \
plainly instead of inventing details. When a specialist gives numbers or trial numbers, repeat \
them exactly, and a formula between $ signs as it is, signs included, which typesets it.
"""

_DOCS_ROUTING = """\
Questions about how to use MuJoCo Mojo itself (installing it, writing the generate or \
runtime scripts, adding something to a model, running jobs, SLURM, the Dojo, Reloaded, \
requirements, optimization, the examples, which setting does what), about its Python API \
(what a class, method or argument is for) and about what changed in a release go to \
ask_docs_agent. Its answer is already written the way the Mojo docs are, so reply with it \
word for word, its code blocks and "See" link included. Your limits on length and code \
blocks do not apply to it. Do not add anything it did not say.

The dashboard state says which Dojo page the user is on. A question about what a feature, \
button, section or number on "this page" does is about that page: send it to ask_docs_agent \
with the page's name and its guide paths from the state in the request, and do not guess \
from the job's data.
"""

_ASKS_HOW = """\
Each tool takes asks_how, which you decide from the user's message. It is true when they want \
to learn to do something themselves, such as how to do it or where it is in the Dojo ("can \
you show me how to change the line style?", "where do I export?", "how do I view the draws of \
an input?"). It is false when they want it done for them ("make the line dashed"), when they \
ask about their data ("show me how the energy changes") and when they ask for a script.
"""

_HOW_TO_DOCS = "Send a question with asks_how true to ask_docs_agent."

_SHOW_ME = """\
With asks_how true, the Dojo puts a Show me button under your reply by itself: do not list the \
steps again or mention the button.
"""

NO_SIGNALS = "No trial is open, so no signals are listed. Opening a trial from the Mosaic lists them. This says nothing about the job, and metrics are not signals: ask_job_status_agent knows the job and its metrics."

logger = get_logger(__name__)


class EditFailed(Exception):
    """The plot or lab agent could not make the change. The message is what to tell the user, and the chat agent is not asked to put it in its own words: a model that was told the change failed would keep sending the same request to that agent again."""

    def __init__(self, message: str, route: str) -> None:
        super().__init__(message)
        self.route = route
        """The specialist that gave up, as the tool traces name it."""


# instructions, not a system prompt: pydantic-ai leaves the system prompt out of a run given message history, which every message after a chat's first one is
chat_agent: Agent[SensAIDeps, str] = Agent(
    deps_type=SensAIDeps,
    output_type=str,
    instructions=_INSTRUCTIONS,
)


def turned_off(features: SensAIFeatures) -> list[str]:
    """The features the user turned off, by the titles the settings panel shows them under."""
    fields = type(features).model_fields
    return [
        fields[name].title or name
        for name, on in features.model_dump().items()
        # Tutorial Mode only adds a button, so with it off the question is still answered
        if not on and name != "tutorial"
    ]


@chat_agent.instructions
def _feature_instructions(ctx: RunContext[SensAIDeps]) -> str:
    """Where docs questions go, when the docs agent is on, which features are off, so a request for one is answered with that and not with whatever tool is left, and that diagrams can be drawn, when they can."""
    features = ctx.deps.features
    parts = [_DOCS_ROUTING] if features.docs else []
    if ctx.deps.diagrams:
        parts.append(DIAGRAMS)
    specialists = (
        features.docs,
        features.plot,
        features.lab,
        features.job_status,
        features.signals,
    )
    if any(specialists):
        parts.append(_ASKS_HOW)
        if features.docs:
            parts.append(_HOW_TO_DOCS)
        if _can_tour(ctx.deps):
            parts.append(_SHOW_ME)
    if off := turned_off(features):
        parts.append(
            f"These features are turned off in the user's settings, so you have no tool for them: {', '.join(off)}. "
            "When asked for one, say it is turned off and can be turned on in the settings, under SensAI > Features. "
            "Do not try to answer it another way."
        )
    return "\n".join(parts)


def _can_tour(deps: SensAIDeps) -> bool:
    """Whether Tutorial Mode is on and there is a page to point at."""
    return deps.features.tutorial and bool(deps.controls)


def tours_after_answer(deps: SensAIDeps) -> bool:
    """Whether the Dojo plans a tour once the answer is written, which the docs answer it is planned from has to be."""
    return _can_tour(deps) and deps.asks_how


def _offered_when(
    feature: Callable[[SensAIFeatures], bool],
) -> ToolPrepareFunc[SensAIDeps]:
    """A tool's `prepare` that offers it to the model only while `feature` is on in `sensai.features`."""

    async def prepare(
        ctx: RunContext[SensAIDeps], tool_def: ToolDefinition
    ) -> ToolDefinition | None:
        return tool_def if feature(ctx.deps.features) else None

    return prepare


def _delegate_model(ctx: RunContext[SensAIDeps]) -> Model | None:
    """
    The `Model` this run is actually using, to pass through explicitly to a delegated domain-agent `.run()` call.

    `RunContext.model` is typed as the broader `AbstractModel`, not the narrower `Model` `Agent.run(model=...)` accepts - every model `chat_agent` is ever actually run with (see `build_fallback_model`) is a real `Model`, but this narrows it properly with `isinstance` rather than asserting it, so a delegated call still fails loudly (its own "model must be set" `UserError`) instead of silently passing something invalid on the rare `AbstractModel` that isn't one.

    """
    return ctx.model if isinstance(ctx.model, Model) else None


def _watch(ctx: RunContext[SensAIDeps], route: str) -> EventHandler | None:
    """The handler that records the tool calls of the specialist at `route` for the chat to show, or None when this message is not being traced (a run made outside the Dojo's chat route)."""
    trace = ctx.deps.trace
    return trace.handler(route) if trace is not None else None


def _redirect_how(ctx: RunContext[SensAIDeps], request: str) -> str:
    """Records that the user asked how, and sends the chat agent to the docs for the answer. Said by the tool and not the prompt: told in words, a model still did the thing."""
    ctx.deps.asks_how = True
    ctx.deps.question = request
    explain = (
        "Call ask_docs_agent with the question."
        if ctx.deps.features.docs
        else "Tell them how in a sentence or two."
    )
    return f"Nothing was done, since the user asked how. {explain}"


@chat_agent.tool(prepare=_offered_when(lambda features: features.job_status))
async def ask_job_status_agent(
    ctx: RunContext[SensAIDeps], request: str, asks_how: bool
) -> str:
    """
    Forward a job-status request to the job-status agent and return its answer. It knows the job's progress, trials, timing, errors and logs, the requirements and metrics measured at the end of each trial, which inputs correlate with them, and the input distributions the trials were sampled from and what each trial drew. It needs no trial open.

    Args:
        ctx: The calling agent's run context - `ctx.model` (the same `FallbackModel` this run was given) has to be passed through explicitly, since `job_status_agent` has no `model=` of its own to fall back on; `ctx.deps`/`ctx.usage` share dashboard state and token accounting with the nested run the same way.
        request: The request to hand off, in natural language (e.g. "how far along is the job?", "which trials are running?", "which trial took the longest?", "what metrics did this run have?", "what drives the touchdown speed?", "what range is the wind speed sampled from?" or "which trials drew a high wind speed?").
        asks_how: True when the user wants to learn where or how to see something in the Dojo themselves, such as "how do I view all the draws of the wind speed?" or "where can I see which trials failed?": nothing is looked up then. False when they want the answer, such as "what did each trial draw?".

    Returns:
        The answer, in words, with the numbers and trial numbers from the job's status. Say it as it is: do not round or change them.

    """
    if asks_how:
        return _redirect_how(ctx, request)
    result = await job_status_agent.run(
        request,
        model=_delegate_model(ctx),
        deps=ctx.deps,
        usage=ctx.usage,
        usage_limits=usage_limits(ctx.deps.max_requests),
        event_stream_handler=_watch(ctx, "job_status"),
    )
    return result.output


@chat_agent.tool(prepare=_offered_when(lambda features: features.signals))
async def ask_column_manifest_agent(
    ctx: RunContext[SensAIDeps], request: str, asks_how: bool
) -> ColumnManifest | str:
    """
    Forward a signal-column request to the column-manifest agent and return its answer. Signals are the time series in a trial's telemetry. A metric, a number measured at the end of each trial, is not a signal: ask_job_status_agent knows those.

    Args:
        ctx: The calling agent's run context - `ctx.model` (the same `FallbackModel` this run was given) has to be passed through explicitly, since `column_manifest_agent` has no `model=` of its own to fall back on; `ctx.deps`/`ctx.usage` share dashboard state and token accounting with the nested run the same way.
        request: The request to hand off, in natural language (e.g. "what signals can I plot?").
        asks_how: True when the user wants to learn where or how to find signals themselves, such as "how do I search for a signal?". False when they want to know which there are, such as "what signals can I plot?".

    Returns:
        The current column manifest, or why there is none.

    """
    if asks_how:
        return _redirect_how(ctx, request)
    if not ctx.deps.column_manifest["all"]:
        # an empty manifest was read as nothing at all being loaded
        if ctx.deps.trial_num is not None:
            return f"Trial {ctx.deps.trial_num} is open, but its signals have not loaded, so none are listed."
        return NO_SIGNALS
    result = await column_manifest_agent.run(
        request,
        model=_delegate_model(ctx),
        deps=ctx.deps,
        usage=ctx.usage,
        usage_limits=usage_limits(ctx.deps.max_requests),
        event_stream_handler=_watch(ctx, "column_manifest"),
    )
    return result.output


@chat_agent.tool(prepare=_offered_when(lambda features: features.docs))
async def ask_docs_agent(
    ctx: RunContext[SensAIDeps], request: str, asks_how: bool
) -> str:
    """
    Forward a question about how to use MuJoCo Mojo, its Python API, or what changed in a release, to the docs agent and return its answer.

    Use this for "how do I..." and "what is..." questions about Mojo itself: installing it, starting a project, the generate and runtime scripts, adding something to a model, running Monte Carlo jobs, SLURM, the Dojo, Reloaded, requirements, optimization, the examples, which setting does what, what a Python class, method or argument is for, and what changed in a release. It answers from the Mojo docs (the user guides, the command line reference and the changelog), the Python API and the list of settings, and links the page.

    Args:
        ctx: The calling agent's run context - `ctx.model` (the same `FallbackModel` this run was given) has to be passed through explicitly, since `docs_agent` has no `model=` of its own to fall back on; `ctx.usage` shares token accounting with the nested run the same way. The docs agent reads no dashboard state, so `ctx.deps` is not passed on.
        request: The question, in natural language, with any class or argument name as the user wrote it, such as "how do I submit a job to SLURM?". The docs agent sees none of the conversation, so name what it is about: for "is there a setting for that?" after a question about a tracer's color, write "which setting sets the tracer's color?".
        asks_how: True when the user wants to learn to do something themselves, such as "how do I add a note?" or "where do I export the data?". False for a question about what something is or what changed, such as "what does z-score mean?".

    Returns:
        The answer, with the steps or code it found and a link to the page. Reply to the user with it word for word.

    """
    # asked again it reads the same pages, and a model unhappy with an answer spent every request of a message that way. calls made together still each run
    if ctx.deps.docs_answer is not None:
        return f"The docs agent has already answered this message. Reply with its answer:\n\n{ctx.deps.docs_answer}"
    if asks_how:
        ctx.deps.asks_how = True
        ctx.deps.question = request
    result = await docs_agent.run(
        request,
        model=_delegate_model(ctx),
        usage=ctx.usage,
        usage_limits=usage_limits(ctx.deps.max_requests),
        event_stream_handler=_watch(ctx, "docs"),
        instructions=DIAGRAMS if ctx.deps.diagrams else None,
    )
    ctx.deps.docs_answer = result.output
    return result.output


@chat_agent.tool(prepare=_offered_when(lambda features: features.plot))
async def ask_plot_config_agent(
    ctx: RunContext[SensAIDeps], request: str, asks_how: bool
) -> str:
    """
    Forward a plot request to the plot-config agent and return what it did or found.

    Use this for any request about the trial viewer plot: reading its current state, changing \
    it (colors, axes, grid, signals, filters, ...), loading a saved plot profile, versus mode \
    (showing other trials, such as the ones that failed a requirement, behind this one), or writing \
    the plot as a Python Trendify script, which is also how to put it in a post-processing script. \
    The plot itself is updated by the agent; you only report what it says. A script is shown to \
    the user under your reply, so never write one, or any other plotting code, yourself.

    Args:
        ctx: The calling agent's run context - `ctx.model` (the same `FallbackModel` this run was given) has to be passed through explicitly, since `plot_config_agent` has no `model=` of its own to fall back on; `ctx.deps`/`ctx.usage` share dashboard state and token accounting with the nested run the same way.
        request: The request to hand off, in natural language (e.g. "make the box_acc:y line red" or "save this as robotics/baseline").
        asks_how: True when the user wants to learn to do this themselves, such as "how do I make a line dashed?" or "show me how to switch to a polar plot": nothing is changed then. False when they want it done or looked up, such as "make the line dashed" or "what is plotted?", and when they ask for a script.

    Returns:
        A short description of what was changed or found.

    """
    if asks_how:
        return _redirect_how(ctx, request)
    return await _run_editor(ctx, plot_config_agent, "plot_config", request)


@chat_agent.tool(prepare=_offered_when(lambda features: features.lab))
async def ask_lab_agent(
    ctx: RunContext[SensAIDeps], request: str, asks_how: bool
) -> str:
    """
    Forward a Signal Lab request to the lab agent and return what it did or found.

    Use this to make a new signal out of the trial's signals (a speed from a position, the \
    length of a vector, a difference, an integral, a smoothed copy under a new name, ...), \
    including with a value the trial has one of, such as a drawn input or a metric, \
    for any request about the lab open in the Signal Lab or its nodes, to name a lab it \
    builds or put it in a folder, and to check the open lab or saved ones for problems \
    ("are any of my labs broken?"). Changing how a line \
    that is already plotted looks or is filtered is the plot agent's, unless the user means \
    the lab. The change is not saved or plotted: a button under your reply opens it. \
    Also use this to move saved labs into a folder: a Move button under your reply moves \
    them when pressed. Renaming a saved lab is the user's, with F2 in the Saved labs list.

    Args:
        ctx: The calling agent's run context - `ctx.model` (the same `FallbackModel` this run was given) has to be passed through explicitly, since `lab_agent` has no `model=` of its own to fall back on; `ctx.deps`/`ctx.usage` share dashboard state and token accounting with the nested run the same way.
        request: The request to hand off, in natural language (e.g. "build the speed of box1 from its position" or "add a low-pass before the integral"). The lab agent sees none of the conversation, so name what it is about. Pass a question on as a question, never reworded as a change: "why not use the mean node?" asks for a reason and changes nothing.
        asks_how: True when the user wants to learn to do this themselves, such as "how do I make a derivative in the lab?": nothing is built then. False when they want it done or looked up.

    Returns:
        A short description of what was built, changed or found.

    """
    if asks_how:
        return _redirect_how(ctx, request)
    return await _run_editor(ctx, lab_agent, "lab", request)


async def _run_editor(
    ctx: RunContext[SensAIDeps],
    agent: Agent[SensAIDeps, str],
    route: str,
    request: str,
) -> str:
    """Runs an agent that edits something, and raises `EditFailed` with its last refusal when it gives up."""
    ctx.deps.edit_refusal = None
    try:
        result = await agent.run(
            request,
            model=_delegate_model(ctx),
            deps=ctx.deps,
            usage=ctx.usage,
            usage_limits=usage_limits(ctx.deps.max_requests),
            event_stream_handler=_watch(ctx, route),
        )
    except UnexpectedModelBehavior as exc:
        # the model kept repeating a refused call until it ran out of tries; its reason
        # is the reply, so it does not fail the message and the chat agent cannot retry
        name = route.replace("_", "-")
        reason = ctx.deps.edit_refusal or f"the {name} agent could not finish."
        logger.info(
            "SensAI %s agent gave up: %s", route.removesuffix("_config"), reason
        )
        msg = f"The last change could not be applied: {reason}"
        raise EditFailed(msg, route) from exc
    return result.output
