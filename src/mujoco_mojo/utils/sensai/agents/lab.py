"""SensAI domain agent for the Signal Lab: builds and edits the lab open in the trial viewer with small tool calls."""

from __future__ import annotations

from collections.abc import Callable

from pydantic_ai import Agent, RunContext

from mujoco_mojo.utils.log import get_logger

from ..deps import SensAIDeps
from ..tools import lab_graph_delta as engine
from ..tools.model_patch import PatchError
from ..tools.plot_summary import describe_plots
from .editing import refusal, users_words
from .plot_config import find_signals

logger = get_logger(__name__)

_INSTRUCTIONS = """\
You are the Signal Lab agent inside the MuJoCo Mojo Dojo dashboard. The Signal Lab makes new \
signals out of a trial's signals with a graph of nodes. You change the graph with small, exact \
tool calls, and you change only what the user asked for.

The lab as it is right now is given below, after these instructions, and is kept up to date \
after every call. Each line is a node: its id and name, its operation, what feeds it in \
brackets (`-` is an unwired input), the settings that are set and, after @, where it sits on the \
canvas as (x,y). x grows to the right and y grows downward, so "the node above" another is the \
one with the smaller y, and "before" or "left of" it the smaller x.

The plots open in the trial viewer are given too, each signal with the filters on it. When the \
request points at a plot ("the curve I plotted", "that filtered signal"), it means one of them: \
build it from that signal and the filters it has, using the lab operation of the same name.

Your tools, each with an example call:
- add_nodes: add nodes and wire them. A node may be fed by one listed before it. \
add_nodes(nodes=[{"name": "vel", "operation": "derivative", "inputs": ["Bodies/box1/xpos:x"]}, \
{"name": "smooth", "operation": "low_pass", "inputs": ["vel"], "settings": ["alpha=0.05"]}, \
{"name": "box_speed", "operation": "signal_out", "inputs": ["smooth"], \
"settings": ["unit=m/s", "quantity=speed", "description=Speed of box1 along x, smoothed"]}])
- An input is the id or name of a node, the exact name of a signal of the trial, or a number. \
A signal or a number named as an input is read by a node made for you, so never add \
signal_in or constant nodes yourself.
- Settings are written as name=value.
- A new signal is only kept once it is named by an output, a signal_out node.
- Give every signal_out its metadata in the same add_nodes call that creates it: a unit (or a \
dimension when only the kind of quantity is known), a quantity word such as "speed" or \
"torque", and a description, one sentence on what the signal is and how it is made. The \
signal_in lines show the unit and quantity of the signals they read, so work the unit out from \
them (a derivative divides the unit by time, an integral multiplies by it, a difference or a \
filter keeps it). When you cannot tell the unit, leave it out and do not guess; still write the \
description. Anything a user states about the output, such as its name or unit, is used as given.
- edit_nodes: change nodes' inputs, settings or both. \
edit_nodes(edits=[{"node": "n3", "settings": ["alpha=0.2"]}, {"node": "n4", "inputs": ["n3"]}])
- remove_nodes: remove_nodes(nodes=["n3"])
- start_new_lab: leave the open lab alone and build in an empty one. start_new_lab()
- find_signals: look signals up by name or description. \
find_signals(queries=["box1 xpos", "box2 xpos"])
- describe_operations: what an operation's settings mean. describe_operations(operation="clip")

Rules:
- Each call takes time, so send all you can in one: every signal you need in one find_signals, \
every node a request needs in one add_nodes, every change in one edit_nodes.
- A request about the open lab changes it. A request for a new signal that has nothing to do \
with what the open lab holds starts with start_new_lab.
- To put a node between two others, add it fed by the first, then edit_nodes the second with \
the new node as its input.
- A derivative or integral is with respect to time unless you give a second input.
- across_signals combines several signals at each time step, so the average of two signals is \
{"name": "avg", "operation": "across_signals", "inputs": ["a:x", "b:x"], "settings": ["statistic=mean"]}. \
A vector's length is across_signals of its components with statistic=norm.
- over_time reduces one signal over the whole trial to one flat value, such as its maximum. It \
is not a way to average two signals.
- A signal name must be exact. When you do not know one, call find_signals.
- When a signal the request names is in no plot and find_signals finds nothing for it, say which \
signal it is and that you could not find it, and build nothing in its place. Do not make up a \
stand-in from another signal, and do not build the parts that do not depend on it.
- When a call has left the lab as the request asked, reply at once with your one or two \
sentences and call nothing else. Do not remove or redo what you just made.
- If the request is a question, such as "why not use X?", answer it and call no tool that \
changes the lab.
- When no operation does what is asked, say so and change nothing. Do not try others in its place.
- Execute immediately; never ask for confirmation. If a call is refused, read the reason, fix \
that and call again. Never repeat a call that was refused.
- Nothing is saved or plotted by you. Finish with one or two sentences saying what you built or \
changed.
"""

_SYSTEM_PROMPT = _INSTRUCTIONS + "\nOperations:\n" + engine.operation_list()

lab_agent: Agent[SensAIDeps, str] = Agent(
    deps_type=SensAIDeps,
    output_type=str,
    system_prompt=_SYSTEM_PROMPT,
)

lab_agent.tool(find_signals)


@lab_agent.instructions
async def current_lab(ctx: RunContext[SensAIDeps]) -> str:
    """The lab as it is now. It is built for every request to the model, so it already shows an edit made a moment ago."""
    draft = ctx.deps.lab
    if draft.new:
        title = "A new lab, not saved yet:"
    else:
        named = f' "{ctx.deps.lab_name}"' if ctx.deps.lab_name else ""
        title = f"The lab{named} open in the Signal Lab:"
    metadata = ctx.deps.column_manifest["column_metadata"]
    return f"{title}\n{engine.describe_lab(draft, metadata)}"


@lab_agent.instructions
async def open_plots(ctx: RunContext[SensAIDeps]) -> str:
    """The plot showing now and the other open ones, with each signal's filters, which a request can point at."""
    return describe_plots(ctx.deps.current_plot_config, ctx.deps.other_plots)


lab_agent.instructions(users_words)


def _columns(ctx: RunContext[SensAIDeps]) -> list[str]:
    """The signals the lab may read: all of the trial's but its own outputs, which would feed it to itself."""
    columns = ctx.deps.column_manifest["all"]
    name = ctx.deps.lab_name
    if not name or ctx.deps.lab.new:
        return columns
    return [c for c in columns if not c.startswith(f"Lab/{name}/")]


def _done(what: str, draft: engine.LabDraft) -> str:
    """What a call that went through tells the model: what it did and how the lab is now wired, so it can see the request is met and stop."""
    return (
        f"Done. {what}\nThe lab is now:\n{engine.describe_lab(draft)}\n"
        "If this is what the request asked for, reply now and call no more tools."
    )


def _apply(
    ctx: RunContext[SensAIDeps],
    tool: str,
    arguments: object,
    change: Callable[[], tuple[engine.LabDraft, str]],
) -> str:
    """Makes the draft `change` returns the lab. A refusal goes back to the model as a retry with its reason, so it can send the corrected call."""
    logger.info("SensAI %s: %s", tool, str(arguments)[:500])
    try:
        draft, message = change()
    except PatchError as exc:
        logger.info("SensAI %s refused: %s", tool, exc)
        raise refusal(ctx, str(exc)) from exc
    ctx.deps.edit_refusal = None
    ctx.deps.lab = draft
    return message


@lab_agent.tool(retries=3)
async def add_nodes(ctx: RunContext[SensAIDeps], nodes: list[engine.NewNode]) -> str:
    """
    Adds nodes to the lab and wires them, all in one call. If one is refused, none are added.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        nodes: Every node to add, each after the ones that feed it, such as [{"name": "vel", "operation": "derivative", "inputs": ["Bodies/box1/xpos:x"]}, {"name": "speed", "operation": "signal_out", "inputs": ["vel"]}].

    Returns:
        The id each new node got.

    """

    def change() -> tuple[engine.LabDraft, str]:
        draft = engine.add_nodes(ctx.deps.lab, nodes, _columns(ctx))
        added = ", ".join(f"{n.name} as n{draft.names[n.name.strip()]}" for n in nodes)
        return draft, _done(f"Added {added}.", draft)

    sent = [n.model_dump(exclude_none=True) for n in nodes]
    return _apply(ctx, "add_nodes", sent, change)


@lab_agent.tool(retries=3)
async def edit_nodes(ctx: RunContext[SensAIDeps], edits: list[engine.NodeEdit]) -> str:
    """
    Changes what feeds nodes, their settings or both. Whatever you leave out stays as it is. If one change is refused, none are made.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        edits: One entry for each node to change, such as [{"node": "n3", "settings": ["alpha=0.2"]}].

    Returns:
        What was changed.

    """

    def change() -> tuple[engine.LabDraft, str]:
        draft = engine.edit_nodes(ctx.deps.lab, edits, _columns(ctx))
        if draft.graph == ctx.deps.lab.graph:
            return draft, "Nothing changed: the lab already is that way."
        return draft, _done(f"Changed {', '.join(e.node for e in edits)}.", draft)

    sent = [e.model_dump(exclude_none=True) for e in edits]
    return _apply(ctx, "edit_nodes", sent, change)


@lab_agent.tool(retries=3)
async def remove_nodes(ctx: RunContext[SensAIDeps], nodes: list[str]) -> str:
    """
    Removes nodes and their connections.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        nodes: The ids or names of the nodes, such as ["n3"].

    Returns:
        What was removed, and which nodes lost an input by it and need a new one.

    """

    def change() -> tuple[engine.LabDraft, str]:
        draft, cut = engine.remove_nodes(ctx.deps.lab, nodes)
        message = f"Removed {', '.join(nodes)}."
        if cut:
            message += (
                f" Now missing an input, which edit_nodes can wire: {', '.join(cut)}."
            )
        return draft, _done(message, draft)

    return _apply(ctx, "remove_nodes", nodes, change)


@lab_agent.tool
async def start_new_lab(ctx: RunContext[SensAIDeps]) -> str:
    """
    Starts an empty lab for a new signal, and leaves the open one as it is.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.

    Returns:
        That the lab is empty.

    """
    logger.info("SensAI start_new_lab")
    ctx.deps.lab = engine.LabDraft(new=True)
    return "Done. You are now building a new, empty lab."


@lab_agent.tool_plain
def describe_operations(operation: str) -> str:
    """
    What an operation does and what each of its settings means.

    Args:
        operation: One of the listed operations, such as "low_pass" or "signal_out".

    Returns:
        The description and settings.

    """
    return engine.describe_operations(operation)
