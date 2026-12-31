# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""SensAI domain agent for the Signal Lab: builds and edits the lab open in the trial viewer with small tool calls."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path

from pydantic_ai import Agent, RunContext

from mujoco_mojo.utils.layers.dojo import lab_move, lab_variables
from mujoco_mojo.utils.layers.dojo.lab_graph import LabGraph
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.signal_metadata import ColumnMetadata

from ..deps import DIAGRAMS, SensAIDeps
from ..tools import lab_check, lab_units, signal_search
from ..tools import lab_graph_delta as engine
from ..tools.model_patch import PatchError
from ..tools.plot_summary import describe_plots
from .editing import refusal, users_words
from .plot_config import find_signals, ranked_names

logger = get_logger(__name__)

_MOST_NAMES = 100
"""How many saved labs, and folders, the model is told of."""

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
"settings": ["quantity=speed", "description=Speed of box1 along x, smoothed"]}])
- An input is the id or name of a node, the exact name of a signal of the trial or of one of \
its values, or a number. A signal, value or number named as an input is read by a node made \
for you, so never add signal_in, variable or constant nodes for them yourself.
- Settings are written as name=value.
- A new signal is only kept once it is named by an output, a signal_out node.
- Document every new lab and template you build: in the same add_nodes call, add a note node, \
{"name": "about", "operation": "note", "inputs": [], "settings": ["text=Speed of box1 along x. \
The derivative of its position, then smoothed with alpha 0.05 to hide the solver jitter."]}. It \
says in plain sentences what the lab is for and why the less obvious choices were made, such as \
a cutoff or a limit. Add a second note for any stage a reader could not follow from its name. \
A note is for people and changes nothing, so do not add one to a lab you are only editing, \
unless asked.
- Give every signal_out a quantity word such as "speed" or "torque" and a description, one \
sentence on what the signal is and how it is made, in the same add_nodes call that creates it. \
Its unit is worked out for you from the signals it reads, so leave unit and dimension out \
unless the user states one, or the result of a call says it could not be worked out and you \
know it (such as after scale converts radians to degrees). Never guess one. Anything a user \
states about the output, such as its name or unit, is used as given.
- After each change you are told what every output looks like on the open trial. When one has a \
warning it should not have, such as all zeros for a signal that moves, fix it once. If it is \
still there, say what is wrong.
- edit_nodes: change nodes' inputs, settings or both. \
edit_nodes(edits=[{"node": "n3", "settings": ["alpha=0.2"]}, {"node": "n4", "inputs": ["n3"]}])
- remove_nodes: remove_nodes(nodes=["n3"])
- start_new_lab: leave the open lab alone and build in an empty one. start_new_lab()
- find_signals: look signals up by name or description. \
find_signals(queries=["box1 xpos", "box2 xpos"])
- find_variables: look up the values the trial has one of: its number, its named values such \
as drawn inputs, and its metrics. find_variables(queries=["box mass", "release time"])
- describe_operations: what an operation's settings mean. describe_operations(operation="clip")
- make_template: copy the lab into a new tab as a template, with its signals as inputs and its \
outputs as the template's outputs. make_template(lab_name="templates/smoothed_speed")
- copy_lab: copy the open lab, or a saved one, into a new tab to change without touching the \
original. copy_lab() for the open lab, copy_lab(source="arm/speed", lab_name="arm/speed_smoothed") \
for a saved one. A copy is a new lab with its own outputs, so edit it afterwards.
- name_lab: name the lab being built, folders included. name_lab(name="arm/tip_speed"). \
add_nodes, make_template and copy_lab take the same as lab_name.
- inspect_lab: check for problems and change nothing. inspect_lab() for the open lab, \
inspect_lab(saved_labs=["arm/speed"]) for saved ones by name, which also shows their nodes, and \
inspect_lab(every_saved_lab=true) for all of them.
- propose_move: offer to move saved labs or folders into a folder, which the user confirms with \
a button. propose_move(labs=["old/box_accelerations"], into="boxes_model")

Rules:
- When asked whether a lab works, what is wrong with it or why it gives what it does, call \
inspect_lab, reply with what it found, one line for each problem, and change nothing unless \
asked to fix it. You can only change the open lab, so to change a saved one, call copy_lab on it \
and say that the fix is in a copy, or tell the user to open it.
- To make a variant of a lab, call copy_lab and then change the copy. Never rebuild a lab you \
could copy.
- Each call takes time, so send all you can in one: every signal you need in one find_signals, \
every node a request needs in one add_nodes, every change in one edit_nodes.
- A request about the open lab changes it. A request for a new signal that has nothing to do \
with what the open lab holds starts with start_new_lab.
- Give every new lab and template a lab_name in the call that builds it: the one the user asks \
for, or else a short one for what it makes, in the saved folder it belongs with and named the \
way the labs there are. Make a new folder only when the user asks for one. Say in your reply \
where it will be saved.
- To move a saved lab or folder, call propose_move: it moves once the user presses Move, so never \
say it has moved. Renaming a saved lab is the user's alone, with F2 in the Saved labs list.
- To put a node between two others, add it fed by the first, then edit_nodes the second with \
the new node as its input.
- A derivative or integral is with respect to time unless you give a second input.
- across_signals combines several signals at each time step, so the average of two signals is \
{"name": "avg", "operation": "across_signals", "inputs": ["a:x", "b:x"], "settings": ["statistic=mean"]}. \
A vector's length is across_signals of its components with statistic=norm.
- over_time reduces one signal over the whole trial to one flat value, such as its maximum. It \
is not a way to average two signals.
- A signal name must be exact. When you do not know one, call find_signals.
- A drawn input, a parameter, a metric or the trial number is not a signal. Look it up with \
find_variables and name it as an input, such as "Named/mass". Never type its number in as a \
constant, since it differs from trial to trial.
- When a signal the request names is in no plot and find_signals finds nothing for it, say which \
signal it is and that you could not find it, and build nothing in its place. Do not make up a \
stand-in from another signal, and do not build the parts that do not depend on it.
- When a call has left the lab as the request asked, reply at once with your one or two \
sentences and call nothing else. Do not remove or redo what you just made.
- If the request is a question, such as "why not use X?", answer it and call no tool that \
changes the lab.
- A template is a chain saved to be used on other signals. To use one of the saved templates \
listed below, add a template_ref node: {"name": "s", "operation": "template_ref", "inputs": \
["Bodies/box2/xpos:x"], "settings": ["name=my_template"]}. When a request fits a saved \
template, use it instead of building its nodes again.
- To make a template, build the chain on real signals with a signal_out for each result, then \
call make_template(). You never save, so tell the user to press Save on the new tab: the \
template can be used only once it is saved.
- When no operation does what is asked, say so and change nothing. Do not try others in its place.
- Execute immediately; never ask for confirmation. If a call is refused, read the reason, fix \
that and call again. Never repeat a call that was refused.
- Nothing is saved or plotted by you. Finish with one or two sentences saying what you built or \
changed, or with what inspect_lab found.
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
    if draft.name:
        title = f'The lab, not saved yet, to be saved as "{draft.name}":'
    elif draft.new:
        title = "A new lab, not saved yet:"
    else:
        named = f' "{ctx.deps.lab_name}"' if ctx.deps.lab_name else ""
        title = f"The lab{named} open in the Signal Lab:"
    metadata = lab_check.input_metadata(
        _telemetry(ctx.deps), ctx.deps.column_manifest["column_metadata"]
    )
    return f"{title}\n{engine.describe_lab(draft, metadata)}"


@lab_agent.instructions
async def open_plots(ctx: RunContext[SensAIDeps]) -> str:
    """The plot showing now and the other open ones, with each signal's filters, which a request can point at."""
    return describe_plots(ctx.deps.current_plot_config, ctx.deps.other_plots)


@lab_agent.instructions
async def saved_names() -> str:
    """The folders and names of the saved labs, which a new one is named after."""
    labs, folders = lab_check.saved_names()
    lines = []
    for title, names in (("Folders of saved labs", folders), ("Saved labs", labs)):
        if not names:
            continue
        more = len(names) - _MOST_NAMES
        rest = f", and {more} more" if more > 0 else ""
        lines.append(f"{title}: {', '.join(names[:_MOST_NAMES])}{rest}")
    return "\n".join(lines)


@lab_agent.instructions
async def saved_templates(ctx: RunContext[SensAIDeps]) -> str:
    """The saved templates and their ports, when there are any."""
    lines = []
    for name, graph in lab_check.saved_templates().items():
        nodes = LabGraph.model_validate(graph).nodes
        ins, outs = (
            ", ".join(str(n.properties.get("label")) for n in nodes if n.kind == kind)
            for kind in ("template_in", "template_out")
        )
        lines.append(f"- {name}: inputs ({ins}), outputs ({outs})")
    return "\n".join(["Saved templates:", *lines]) if lines else ""


@lab_agent.instructions
async def trial_values(ctx: RunContext[SensAIDeps]) -> str:
    """How many values of each kind the open trial has. Their names are searched for, since a job can have hundreds."""
    variables = await asyncio.to_thread(_variables, ctx.deps)
    if not variables:
        return ""
    # embedding them now has them ready when find_variables searches by meaning
    signal_search.prepare(list(variables), _described(variables))
    named = sum(name.startswith("Named/") for name in variables)
    metrics = sum(name.startswith("Metric/") for name in variables)
    return f"The open trial's values, which find_variables searches: {lab_variables.TRIAL_NUMBER}, {named} named values and {metrics} metrics."


lab_agent.instructions(users_words)


@lab_agent.instructions
def _open_note(ctx: RunContext[SensAIDeps]) -> str:
    """The note the user is editing, so "this note" is told from the others."""
    return ctx.deps.open_note() or ""


@lab_agent.instructions
def _diagrams(ctx: RunContext[SensAIDeps]) -> str:
    """That a note can hold a diagram, when the browser can draw one."""
    return DIAGRAMS if ctx.deps.diagrams else ""


def _variables(deps: SensAIDeps) -> dict[str, lab_variables.TrialVariable]:
    """The values of the open trial, or none without one."""
    telemetry = _telemetry(deps)
    return {} if telemetry is None else lab_variables.read_variables(telemetry.parent)


def _described(
    variables: dict[str, lab_variables.TrialVariable],
) -> dict[str, ColumnMetadata]:
    """What the search of the values reads of each besides its name."""
    return {
        name: ColumnMetadata.lenient(
            {"description": v.description, "unit": v.unit or None}
        )
        for name, v in variables.items()
    }


@lab_agent.tool
async def find_variables(
    ctx: RunContext[SensAIDeps], queries: list[str]
) -> dict[str, list[dict[str, str]]]:
    """Searches the values the open trial has one of, by name and by description, so one can be named exactly as a node's input.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        queries: Every search to make, such as ["box mass", "spring release time"]. Each is words from the name or from what the value is, and every word of a search has to match. "named" lists named values and "metric" metrics.

    Returns:
        For each search, the values found, each with its exact name, its value on the open trial and its unit and description where it has them. Those that only mean the same are marked `match`.

    """
    variables = await asyncio.to_thread(_variables, ctx.deps)
    metadata = _described(variables)

    def search(query: str) -> list[dict[str, str]]:
        found, similar = ranked_names(list(variables), metadata, query)
        logger.info(
            "SensAI find_variables %r: %d match(es), %d by meaning",
            query,
            len(found),
            len(similar),
        )
        entries: list[dict[str, str]] = []
        for name in [*found, *similar]:
            variable = variables[name]
            entry = {"name": name, "value": f"{variable.value:.6g}"}
            if variable.unit:
                entry["unit"] = variable.unit
            if variable.description:
                entry["description"] = variable.description
            if name in similar:
                entry["match"] = "found by RAG search, not by the words"
            entries.append(entry)
        return entries

    return {query: search(query) for query in queries}


def _columns(ctx: RunContext[SensAIDeps]) -> list[str]:
    """The signals the lab may read: all of the trial's but its own outputs, which would feed it to itself."""
    columns = ctx.deps.column_manifest["all"]
    name = ctx.deps.lab_name
    if not name or ctx.deps.lab.new:
        return columns
    return [c for c in columns if not c.startswith(f"Lab/{name}/")]


def _named(
    deps: SensAIDeps, draft: engine.LabDraft, name: str
) -> tuple[engine.LabDraft, str]:
    """`draft` to be saved as `name`, and what to tell the model of it. An open lab that is saved keeps its name.

    Returns:
        The draft and the message.

    Raises:
        PatchError: If nothing is left of the name once it is safe to save under.

    """
    open_name = deps.lab_name
    if not draft.new and open_name and lab_check.is_saved(open_name):
        return draft, (
            f'It keeps its name, since it is saved as "{open_name}". Move it to a folder with propose_move. Only the user can rename it, in the Saved labs list.'
        )
    if not lab_check.usable_name(name):
        raise PatchError("Give the lab a name, with letters or digits in it.")
    free = lab_check.free_lab_name(name)
    taken = " The name asked for is taken." if lab_check.is_saved(name) else ""
    return draft.model_copy(update={"name": free}), (
        f'It will be saved as "{free}" when the user presses Save.{taken}'
    )


def _telemetry(deps: SensAIDeps) -> Path | None:
    return lab_check.trial_telemetry(deps.job_status, deps.trial_num)


def _done(what: str, draft: engine.LabDraft, report: list[str]) -> str:
    """What a call that went through tells the model: what it did, how the lab is now wired and what comes out of it, so it can see the request is met and stop."""
    lines = [f"Done. {what}", "The lab is now:", engine.describe_lab(draft), *report]
    lines.append(
        "If this is what the request asked for, reply now and call no more tools."
    )
    return "\n".join(lines)


def _report(deps: SensAIDeps, before: LabGraph, after: LabGraph) -> list[str]:
    """Writes the worked-out units into `after`, and says what the model should know of the result."""
    telemetry = _telemetry(deps)
    metadata = lab_check.input_metadata(
        telemetry, deps.column_manifest["column_metadata"]
    )
    lines = lab_units.apply_units(before, after, metadata)
    for node in after.nodes:
        props = node.properties
        if node.kind == "signal_out" and not (
            props.get("unit") or props.get("dimension")
        ):
            label = props.get("label") or f"n{node.id}"
            lines.append(f'The unit of "{label}" could not be worked out.')
    return [*lines, *lab_check.check_outputs(after, telemetry)]


async def _apply(
    ctx: RunContext[SensAIDeps],
    tool: str,
    arguments: object,
    change: Callable[[], tuple[engine.LabDraft, str]],
) -> str:
    """Makes the draft `change` returns the lab. A refusal goes back to the model as a retry with its reason, so it can send the corrected call."""
    logger.info("SensAI %s: %s", tool, str(arguments)[:500])
    try:
        draft, what = change()
    except PatchError as exc:
        logger.info("SensAI %s refused: %s", tool, exc)
        raise refusal(ctx, str(exc)) from exc
    ctx.deps.edit_refusal = None
    before = ctx.deps.lab.graph
    if draft.graph == before:
        ctx.deps.lab = draft
        return what
    # reading the trial is file work, which would hold up the server's event loop
    report = await asyncio.to_thread(_report, ctx.deps, before, draft.graph)
    ctx.deps.lab = draft
    return _done(what, draft, report)


@lab_agent.tool(retries=3)
async def add_nodes(
    ctx: RunContext[SensAIDeps], nodes: list[engine.NewNode], lab_name: str = ""
) -> str:
    """Adds nodes to the lab and wires them, all in one call. If one is refused, none are added.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        nodes: Every node to add, each after the ones that feed it, such as [{"name": "vel", "operation": "derivative", "inputs": ["Bodies/box1/xpos:x"]}, {"name": "speed", "operation": "signal_out", "inputs": ["vel"]}].
        lab_name: The name to save the lab under, folders included, such as "arm/tip_speed". Give it when you build a new lab.

    Returns:
        The id each new node got.

    """

    def change() -> tuple[engine.LabDraft, str]:
        draft = engine.add_nodes(
            ctx.deps.lab,
            nodes,
            _columns(ctx),
            lab_check.saved_templates(),
            _variables(ctx.deps),
        )
        added = ", ".join(f"{n.name} as n{draft.names[n.name.strip()]}" for n in nodes)
        message = f"Added {added}."
        if lab_name:
            draft, said = _named(ctx.deps, draft, lab_name)
            message += f" {said}"
        return draft, message

    sent = [n.model_dump(exclude_none=True) for n in nodes]
    return await _apply(ctx, "add_nodes", sent, change)


@lab_agent.tool(retries=3)
async def edit_nodes(ctx: RunContext[SensAIDeps], edits: list[engine.NodeEdit]) -> str:
    """Changes what feeds nodes, their settings or both. Whatever you leave out stays as it is. If one change is refused, none are made.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        edits: One entry for each node to change, such as [{"node": "n3", "settings": ["alpha=0.2"]}].

    Returns:
        What was changed.

    """

    def change() -> tuple[engine.LabDraft, str]:
        draft = engine.edit_nodes(
            ctx.deps.lab, edits, _columns(ctx), _variables(ctx.deps)
        )
        if draft.graph == ctx.deps.lab.graph:
            return draft, "Nothing changed: the lab already is that way."
        return draft, f"Changed {', '.join(e.node for e in edits)}."

    sent = [e.model_dump(exclude_none=True) for e in edits]
    return await _apply(ctx, "edit_nodes", sent, change)


@lab_agent.tool(retries=3)
async def remove_nodes(ctx: RunContext[SensAIDeps], nodes: list[str]) -> str:
    """Removes nodes and their connections.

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
        return draft, message

    return await _apply(ctx, "remove_nodes", nodes, change)


@lab_agent.tool(retries=3)
async def make_template(ctx: RunContext[SensAIDeps], lab_name: str = "") -> str:
    """Copies the lab into a new tab as a template: every signal it reads becomes an input and every output becomes an output of the template.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        lab_name: The name to save the template under, folders included, such as "templates/smoothed_speed".

    Returns:
        The template that was made, which the user has to save before a lab can use it.

    """

    def change() -> tuple[engine.LabDraft, str]:
        draft = engine.make_template(ctx.deps.lab)
        message = "Made a template of it in a new tab. Tell the user to press Save there before it can be used."
        if lab_name:
            draft, said = _named(ctx.deps, draft, lab_name)
            message += f" {said}"
        return draft, message

    return await _apply(ctx, "make_template", lab_name, change)


@lab_agent.tool(retries=3)
async def copy_lab(
    ctx: RunContext[SensAIDeps], source: str = "", lab_name: str = ""
) -> str:
    """Copies a lab, nodes, wiring, settings and places as they are, into a new tab to change without touching the original.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        source: The saved lab to copy, such as "arm/speed". Leave it out to copy the open lab.
        lab_name: The name to save the copy under, folders included, such as "arm/speed_smoothed". Leave it out to name it after the original.

    Returns:
        The copy, which is now the lab you build in, and the name it will be saved under.

    """

    def change() -> tuple[engine.LabDraft, str]:
        if source:
            graph, original = lab_check.saved_lab(source), source
        else:
            graph, original = ctx.deps.lab.graph, ctx.deps.lab_name or "lab"
            if not graph.nodes:
                raise PatchError("The open lab is empty, so there is nothing to copy.")
        draft = engine.LabDraft(graph=graph.model_copy(deep=True), new=True)
        draft, said = _named(ctx.deps, draft, lab_name or f"{original}_copy")
        return draft, f'Copied "{original}" into a new tab. {said}'

    return await _apply(ctx, "copy_lab", f"{source} {lab_name}", change)


@lab_agent.tool(retries=3)
async def name_lab(ctx: RunContext[SensAIDeps], name: str) -> str:
    """Names the lab being built, folders included. It is the name the user's Save writes to. A lab that is already saved keeps its name.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        name: The name, such as "arm/tip_speed" for tip_speed in the folder arm.

    Returns:
        The name the lab will be saved under.

    """
    return await _apply(
        ctx, "name_lab", name, lambda: _named(ctx.deps, ctx.deps.lab, name)
    )


@lab_agent.tool(retries=3)
async def propose_move(ctx: RunContext[SensAIDeps], labs: list[str], into: str) -> str:
    """Offers to move saved labs, or folders of them, into a folder. It puts a Move button under your reply, and nothing moves until the user presses it.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        labs: The saved labs or folders to move, such as ["old/box_accelerations"].
        into: The folder to move them into, such as "boxes_model", which is made if it is not there. "" for the top.

    Returns:
        What the Move button will do.

    Raises:
        ModelRetry: If no lab is named, or a move cannot be made.

    """
    logger.info("SensAI propose_move: %s into %s", labs, into)
    if not labs:
        error = refusal(ctx, "Name the saved labs to move.")
        raise error
    try:
        moves = [lab_check.proposed_move(source, into) for source in labs]
    except (ValueError, OSError) as exc:
        logger.info("SensAI propose_move refused: %s", exc)
        error = refusal(ctx, str(exc))
        raise error from exc
    ctx.deps.edit_refusal = None
    # a second offer for the same lab replaces the first
    sources = {m.source for m in moves}
    ctx.deps.lab_moves = [
        m for m in ctx.deps.lab_moves if m.source not in sources
    ] + moves
    listed = ", ".join(
        f"{m.source} to {lab_move.moved_path(m.source, m.into)}" for m in moves
    )
    return f"The Move button will move {listed}. Nothing has moved yet: tell the user to press Move under your reply."


@lab_agent.tool
async def start_new_lab(ctx: RunContext[SensAIDeps]) -> str:
    """Starts an empty lab for a new signal, and leaves the open one as it is.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.

    Returns:
        That the lab is empty.

    """
    logger.info("SensAI start_new_lab")
    ctx.deps.lab = engine.LabDraft(new=True)
    return "Done. You are now building a new, empty lab."


@lab_agent.tool
async def inspect_lab(
    ctx: RunContext[SensAIDeps],
    saved_labs: list[str] | None = None,
    every_saved_lab: bool = False,
) -> str:
    """Checks labs for problems and changes nothing: inputs not wired, signals the open trial does not have, nodes passing their input through, units that disagree, and outputs that are all zeros, flat or have missing values.

    Args:
        ctx: The run context holding the dashboard state; it is not something you send.
        saved_labs: Names of saved labs to check, such as ["arm/speed"]. Leave it out to check the lab that is open.
        every_saved_lab: True to check all the saved labs in one call, such as for "are any of my labs broken?".

    Returns:
        The problems of each lab checked, by node.

    """
    logger.info("SensAI inspect_lab: %s every=%s", saved_labs, every_saved_lab)

    def inspect() -> str:
        telemetry = _telemetry(ctx.deps)
        metadata = lab_check.input_metadata(
            telemetry, ctx.deps.column_manifest["column_metadata"]
        )
        return lab_check.inspect_labs(
            ctx.deps.lab,
            "" if ctx.deps.lab.new else ctx.deps.lab_name or "",
            saved_labs or [],
            every_saved_lab,
            telemetry,
            metadata,
        )

    # running labs on a trial is file work, which would hold up the server's event loop
    return await asyncio.to_thread(inspect)


@lab_agent.tool_plain
def describe_operations(operation: str) -> str:
    """What an operation does and what each of its settings means.

    Args:
        operation: One of the listed operations, such as "low_pass" or "signal_out".

    Returns:
        The description and settings.

    """
    return engine.describe_operations(operation)
