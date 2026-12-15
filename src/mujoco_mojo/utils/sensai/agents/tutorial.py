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
brackets. A control that is not showing is in a menu or panel that is closed, or on another \
page. Name it anyway: the Dojo adds the step that opens its panel or page. Prefer the control \
whose note describes what was asked, whichever page it is on. To see or pick something about \
one item, such as an input or a metric by name, list the control that picks it and then the \
one that shows it, and say the name in the sentence. If it is in a dropdown the Dojo cannot open, such as a list \
of options, put the control that opens the dropdown first. Use only controls that do what was \
asked, as few as will do it, and leave out choosing what the user already has open, such as the \
plot tab or the trial, unless that is what was asked. The user types and picks values \
themselves: say what to enter in the sentence for that field. When the list gets the user only \
part of the way, show that part.

Call no_steps only when no control on this page leads toward what was asked, or the question is \
not about using the dashboard.
"""


def show_steps(
    ctx: RunContext[SensAIDeps], controls: list[str], explanations: list[str]
) -> str:
    """
    Make the tour of the page.

    Args:
        ctx: The run context.
        controls: The controls to click, in order, each written as the list of controls writes it, such as ["Manage Notes", "Notes > Add a note"].
        explanations: One short sentence for each control, in the same order, such as ["Open the Notes Editor.", "Start a new note."].

    Returns:
        That the tour is ready.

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


async def plan_tour(
    deps: SensAIDeps, request: str, model: Model, usage: RunUsage
) -> None:
    """
    Puts the tour for `request` on `deps.tour`, after its answer is written.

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
        )
    except Exception as exc:
        logger.warning("SensAI could not plan a tour: %s", exc)


@tutorial_agent.instructions
def page_controls(ctx: RunContext[SensAIDeps]) -> str:
    """The page, what the reply says about the request, and the controls to choose from."""
    parts = []
    if page := page_note(ctx.deps.page):
        parts.append(page)
    if ctx.deps.answer:
        parts.append(f"What the user was told:\n{ctx.deps.answer}")
    parts.append(f"The controls of the Dojo:\n{describe_controls(ctx.deps.controls)}")
    return "\n\n".join(parts)
