# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""SensAI domain agent for Tutorial Mode: turns "how do I..." into the controls to click on the page, in order."""

from __future__ import annotations

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models import Model
from pydantic_ai.usage import RunUsage

from mujoco_mojo.utils.log import get_logger

from ..deps import SensAIDeps
from ..model import usage_limits
from ..pages import page_note
from ..tools.tour import describe_controls, resolve_steps
from .delegating import delegate_model, offered_when, watch
from .job_status import job_status_agent
from .plot_config import find_signals

logger = get_logger(__name__)

NO_TOUR = (
    "There is nothing to point out on this page, so the reply has no Show me button."
)

_PROMPT = """\
You are the tutorial agent inside the MuJoCo Mojo Dojo dashboard. You show a user how to do \
something by naming the controls they should click on the page they are on, in order. The \
Dojo then points out each one in turn and the user clicks it.

Call show_steps once, with the controls and one short sentence for each saying what clicking \
it does. Write each control exactly as the list below writes it, without the notes in \
brackets. A control that is not showing is in a menu or panel that is closed, on another \
page, or in a mode or tab that is off. Name it anyway: the Dojo adds the presses that bring it \
out, so list only the presses that do what was asked. Prefer the control \
whose note describes what was asked, whichever page it is on. To see or pick something about \
one item, such as an input or a metric by name, list the control that picks it and then the \
one that shows it, and say the name in the sentence. Use only controls that do what was \
asked, as few as will do it, and leave out choosing what the user already has open, such as the \
plot tab or the trial, unless that is what was asked. The user types and picks values \
themselves: say what to enter in the sentence for that field. When the list gets the user only \
part of the way, show that part.

Some controls come one for each thing, such as a trial, a signal or a node of the Signal Lab. \
Say which one by writing its ID in square brackets after the control, such as \
Failed Trials > Trial [7]. Use an ID the user or the reply gave, one listed below, or one you \
ask for first: ask_job_status_agent knows which trial or metric a description means, and \
find_signals knows a signal's full name. Ask only when a step needs an ID you do not have, and \
never guess one.

A control noted as having entries is a dropdown, menu, list or group of choices. To point at \
one choice, write the words on it in square brackets after the control, such as \
Animation > Choose video [side.mp4] or Plot Editor > Y-Scale [Log]. Do that only when the user \
or the reply named the choice. Without it the tour points at the control itself, and there is \
no need for a step that opens it first.

Call no_steps only when no control on this page leads toward what was asked, or the question is \
not about using the dashboard.
"""


def show_steps(
    ctx: RunContext[SensAIDeps], controls: list[str], explanations: list[str]
) -> str:
    """Make the tour of the page.

    Args:
        ctx: The run context.
        controls: The controls to click, in order, each written as the list of controls writes it, such as ["Manage Notes", "Notes > Add a note"]. One of several alike takes its ID in square brackets, such as ["Failed Trials > Trial [7]"].
        explanations: One short sentence for each control, in the same order, such as ["Open the Notes Editor.", "Start a new note."].

    Returns:
        That the tour is ready.

    Raises:
        ModelRetry: If the tour is refused.

    """
    logger.info("SensAI show_steps %s", controls)
    try:
        ctx.deps.tour = resolve_steps(ctx.deps.controls, controls, explanations)
    except ValueError as exc:
        logger.info("SensAI show_steps refused: %s", exc)
        raise ModelRetry(str(exc)) from exc
    return f"A Show me button with {len(ctx.deps.tour)} steps is under the reply."


def no_steps() -> str:
    """Call this when the page has no controls that do what was asked, so there is nothing to show."""
    logger.info("SensAI no_steps")
    return NO_TOUR


tutorial_agent: Agent[SensAIDeps, str] = Agent(
    deps_type=SensAIDeps,
    output_type=[show_steps, no_steps],
    instructions=_PROMPT,
    # a small model often needs a second go at writing a control's name
    retries=3,
)


@tutorial_agent.tool(prepare=offered_when(lambda features: features.job_status))
async def ask_job_status_agent(ctx: RunContext[SensAIDeps], request: str) -> str:
    """Ask the job-status agent, to learn which trial or metric the tour has to name.

    Args:
        ctx: The run context.
        request: What you need to know, such as "which trial failed most recently?", "which trial took the longest?" or "what are the metrics called?".

    Returns:
        The answer, with the trial numbers and names from the job's status.

    """
    result = await job_status_agent.run(
        request,
        model=delegate_model(ctx),
        deps=ctx.deps,
        usage=ctx.usage,
        usage_limits=usage_limits(ctx.deps.max_requests),
        event_stream_handler=watch(ctx, "job_status"),
    )
    return result.output


# the plot agent's own search, so a tour names a signal as the plot agent would
tutorial_agent.tool(prepare=offered_when(lambda features: features.signals))(
    find_signals
)


async def plan_tour(
    deps: SensAIDeps, request: str, model: Model, usage: RunUsage
) -> None:
    """Puts the tour for `request` on `deps.tour`, after its answer is written.

    A model that fails here leaves the reply without a button, since the answer is already there.

    """
    logger.info("SensAI planning a tour of %d controls", len(deps.controls))
    try:
        await tutorial_agent.run(
            request,
            model=model,
            deps=deps,
            usage=usage,
            usage_limits=usage_limits(deps.max_requests),
            event_stream_handler=deps.trace.handler("tutorial")
            if deps.trace is not None
            else None,
        )
    except Exception as exc:
        logger.warning("SensAI could not plan a tour: %s", exc)


def open_ids(deps: SensAIDeps) -> str:
    """The IDs of what is open now, which no agent has to be asked for."""
    kinds = {control.kind for control in deps.controls}
    lines: list[str] = []
    if "trial" in kinds and deps.trial_num is not None:
        lines.append(f"The trial open now: {deps.trial_num}.")
    plot = deps.current_plot_config
    if "signal" in kinds and plot is not None and plot.y_axes:
        lines.append(f"The signals plotted: {', '.join(plot.y_axes)}.")
    if "node" in kinds and deps.lab.graph.nodes:
        nodes = ", ".join(
            f"n{node.id} {node.type.rsplit('/', 1)[-1]}"
            for node in deps.lab.graph.nodes
        )
        lines.append(f"The nodes of the open lab: {nodes}.")
    return "\n".join(lines)


@tutorial_agent.instructions
def page_controls(ctx: RunContext[SensAIDeps]) -> str:
    """The page, what the reply says about the request, and the controls to choose from."""
    parts = []
    if page := page_note(ctx.deps.page):
        parts.append(page)
    if ctx.deps.answer:
        parts.append(f"What the user was told:\n{ctx.deps.answer}")
    parts.append(f"The controls of the Dojo:\n{describe_controls(ctx.deps.controls)}")
    if ids := open_ids(ctx.deps):
        parts.append(ids)
    return "\n\n".join(parts)
