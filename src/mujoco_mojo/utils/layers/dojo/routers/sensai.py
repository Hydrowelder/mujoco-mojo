# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""SensAI API router for the Dojo dashboard."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field, ValidationError, field_validator
from pydantic_ai import RunContext, RunUsage
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import (
    AgentStreamEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelResponse,
    ToolReturnPart,
)
from pydantic_ai_harness.compaction import compact_now
from sse_starlette.sse import EventSourceResponse

from mujoco_mojo.settings import MujocoMojoSettings
from mujoco_mojo.utils.dataframe import ColumnManifest
from mujoco_mojo.utils.layers.dojo.lab_graph import LabGraph
from mujoco_mojo.utils.layers.dojo.plot_config import PlotConfig, VersusState
from mujoco_mojo.utils.sensai import (
    CHAT_AGENT,
    ToolTrace,
    build_fallback_model,
    usage_limits,
)
from mujoco_mojo.utils.sensai.agents.chat import (
    EditFailed,
    chat_agent,
    tours_after_answer,
)
from mujoco_mojo.utils.sensai.agents.tutorial import plan_tour
from mujoco_mojo.utils.sensai.compaction import (
    KEEP_ON_REQUEST,
    anchored,
    context_gauge,
    conversation_compaction,
    conversation_only,
    overhead_tokens,
    reanchored,
)
from mujoco_mojo.utils import chat_store
from mujoco_mojo.utils.sensai.deps import SensAIDeps
from mujoco_mojo.utils.sensai.errors import close_abandoned_streams, error_message
from mujoco_mojo.utils.sensai.history import (
    ContextReading,
    HistoryEntry,
    dumped,
    kept_history,
    to_history,
    to_model_messages,
)
from mujoco_mojo.utils.sensai.model import smallest_context_window
from mujoco_mojo.utils.sensai.pages import DOJO_PAGES, page_note
from mujoco_mojo.utils.sensai.stopping import WorkStopped, unless_stopped
from mujoco_mojo.utils.sensai.tools.lab_check import free_lab_name, with_lab_signals
from mujoco_mojo.utils.sensai.tools.lab_graph_delta import LabDraft
from mujoco_mojo.utils.sensai.tools.plot_summary import parse_plots
from mujoco_mojo.utils.sensai.tools.tour import PageControl, with_settings
from mujoco_mojo.utils.sensai.tools.ui_map import with_ui_map
from mujoco_mojo.utils.log import get_logger, quiet_in_terminal
from mujoco_mojo.utils.signal_metadata import ColumnMetadata

from .. import shared
from .sensai_chats import require_localhost
from .sensai_lazy import config_router

logger = get_logger(__name__)
# the chat shows what a message did, so the console does not have to
quiet_in_terminal(__name__)

router = APIRouter()
# the settings routes are in sensai_lazy, which the Dojo registers without importing this module
router.include_router(config_router)


# ---------------------------------------------------------------------------
# chat endpoint
# ---------------------------------------------------------------------------


# the plot agent reads the config itself, so the chat agent only needs to know roughly what is plotted
_SIGNALS_IN_CONTEXT = 10


def _build_context_block(deps: SensAIDeps) -> str:
    """The live dashboard state, which goes with a message as the run's instructions and not in the message, so the conversation a chat keeps is what the user typed."""
    lines: list[str] = ["[Current dashboard state]"]

    job = deps.job_status
    if job is None:
        lines.append("Job: none loaded")
    else:
        lines.append(
            f"Job: {job.n_done}/{job.n_trial} trials done"
            f" ({job.progress:.0%}, {job.n_success} succeeded, {job.n_failed} failed requirements, {job.n_error} errored)"
        )

    if page := page_note(deps.page):
        lines.append(page)

    if deps.lab.graph.nodes and not deps.lab.new:
        outputs = [
            str(n.properties.get("label"))
            for n in deps.lab.graph.nodes
            if n.kind == "signal_out" and n.properties.get("label")
        ]
        lines.append(
            f"Signal Lab: a lab is open ({len(deps.lab.graph.nodes)} nodes, "
            f"outputs: {', '.join(outputs) or 'none'})"
        )

    if editing := deps.open_note():
        lines.append(editing)

    if note := deps.open_trial_note():
        lines.append(note)
        if not deps.column_manifest["all"]:
            lines.append("Signals: not loaded yet, so none are listed")
    elif not deps.column_manifest["all"]:
        lines.append("Trial: none open, so no signals are listed")

    config = deps.current_plot_config
    if config is None:
        lines.append("Plot config: none loaded")
    else:
        signals = list(config.y_axes)
        shown = ", ".join(signals[:_SIGNALS_IN_CONTEXT])
        if len(signals) > _SIGNALS_IN_CONTEXT:
            shown += f", and {len(signals) - _SIGNALS_IN_CONTEXT} more"
        lines.append(
            f"Plot: x-axis {config.x_axis.col}, {len(signals)} signal(s) plotted"
            + (f": {shown}" if signals else "")
        )

    lines.append("[End state]")
    return "\n".join(lines)


class OpenLab(BaseModel):
    """A tab of the Signal Lab."""

    tab_id: str
    """The browser's id of the tab."""

    name: str = ""
    """The name the tab shows."""

    graph: dict[str, Any] | None = None
    """The tab's lab in the JSON it is saved as, or None for one that was never opened. It is validated separately, so a graph that cannot be read does not fail the message."""

    note: int | None = None
    """The id of the note node whose editor is open, or None."""


class ChatRequest(BaseModel):
    """Request body for the chat endpoint."""

    message: str
    """The user's message."""

    chat_id: str = Field(pattern=chat_store.ID_PATTERN)
    """The chat the message is in. Its history is read here, and the message and its reply are added to it."""

    title: str | None = None
    """The title the user gave a chat nothing was said in yet, or None to title it from the message."""

    all_columns: list[str] = Field(default_factory=list)
    """All signal column names currently loaded in the trial viewer."""

    rotatable_vectors: list[str] = Field(default_factory=list)
    """Signal columns that can be rotated using a quaternion."""

    available_quats: list[str] = Field(default_factory=list)
    """Quaternion column names available for rotating rotatable_vectors."""

    column_metadata: dict[str, ColumnMetadata] = Field(default_factory=dict)
    """Description, unit and quantity of the trial's signals."""

    @field_validator("column_metadata", mode="before")
    @classmethod
    def _lenient_column_metadata(cls, v: Any) -> Any:
        # this payload echoes what the manifest endpoint sent, so load it without failing the request on an odd entry
        if isinstance(v, dict):
            return {k: ColumnMetadata.lenient(m) for k, m in v.items()}
        return v

    current_plot_config_json: str | None = None
    """JSON-serialized PlotConfig currently active in the trial viewer, or None."""

    versus: VersusState | None = None
    """Versus mode as the trial viewer has it, or None when the message did not come from a trial viewer."""

    lab: OpenLab | None = None
    """The tab the Signal Lab has open, or None when it has none."""

    other_plots: list[dict[str, Any]] = Field(default_factory=list)
    """The configs of the trial viewer's other plot tabs, so the lab agent can build from what they plot. One that is not a plot config is ignored."""

    trial_num: int | None = None
    """The number of the trial open in the trial viewer, or None when the message did not come from one."""

    page: str | None = None
    """Which Dojo page the message was sent from (`monitor`, `mosaic`, `trial_viewer`, `morph`), or None. One the server does not know is ignored, so a page added to the browser first does not fail a chat."""

    controls: list[PageControl] = Field(default_factory=list)
    """The buttons, links and fields of that page, which Tutorial Mode builds a tour from."""

    diagrams: bool = False
    """Whether the browser can draw a mermaid block, which it knows by reaching the CDN mermaid comes from."""


# ---------------------------------------------------------------------------
# undo - cheap, deterministic, client-side history pop; no LLM involved
# ---------------------------------------------------------------------------

_UNDO_RE = re.compile(r"\bundo\b|\brevert\b|\bgo\s+back\b", re.IGNORECASE)

# a fenced block of code in a reply, up to its closing fence or the end of the reply
_CODE_BLOCK = re.compile(
    r"^[ \t]*```[^`\n]*\n.*?(?:^[ \t]*```[ \t]*$|\Z)", re.MULTILINE | re.DOTALL
)


def _is_undo_intent(message: str) -> bool:
    return bool(_UNDO_RE.search(message))


# ---------------------------------------------------------------------------
# which specialist answered, and whether the plot changed
# ---------------------------------------------------------------------------

_DELEGATION_TOOL_ROUTES = {
    "ask_job_status_agent": "job_status",
    "ask_column_manifest_agent": "column_manifest",
    "ask_plot_config_agent": "plot_config",
    "ask_lab_agent": "lab",
    "ask_docs_agent": "docs",
}

_DELEGATION_TOOL_LABELS = {
    "ask_job_status_agent": "Checking job status...",
    "ask_column_manifest_agent": "Looking up available signals...",
    "ask_plot_config_agent": "Reading the plot configuration...",
    "ask_lab_agent": "Working in the Signal Lab...",
    "ask_docs_agent": "Looking through the Mojo docs...",
}


# what to tell the user when a message hits the request limit: which specialist was at
# work when it did, and what they can do about it. a message that stopped while the plot
# agent was working says the plot was left alone; one that stopped on a job question
# must not
_STOPPED_WHILE: dict[str, tuple[str, str]] = {
    "ask_plot_config_agent": (
        " while changing the plot",
        " Try asking for one change at a time, with the exact signal name if you know it.",
    ),
    "ask_lab_agent": (
        " while working on the lab",
        " Try asking for one change at a time, with the exact signal name if you know it.",
    ),
    "ask_job_status_agent": (
        " while looking at the job",
        " Try asking a narrower question, such as one about a single trial.",
    ),
    "ask_column_manifest_agent": (
        " while looking up signals",
        " Try asking about one kind of signal at a time.",
    ),
    "ask_docs_agent": (
        " while looking through the docs",
        " Try asking about one thing at a time.",
    ),
}


def _warn_failed(what: str, exc: BaseException) -> None:
    """Warns in a line, and leaves the traceback and the provider's response to `mojo.log`."""
    logger.warning("%s: %s", what, error_message(exc))
    logger.warning(what, exc_info=exc, extra={"file_only": True})


_EDITED: dict[str, str] = {
    "ask_plot_config_agent": "plot",
    "ask_lab_agent": "lab",
}
"""What each editing specialist changes, for saying whether it was left alone."""


def _stopped_message(
    delegate: str | None, max_requests: int, *, kept: bool = False
) -> str:
    """The error for a message that ran into the request limit of `max_requests`, worded for the specialist that was working on it (none known: the chat agent itself). `kept` is whether what it had changed by then stays."""
    while_, advice = _STOPPED_WHILE.get(
        delegate or "", ("", " Try rephrasing your request.")
    )
    if edited := _EDITED.get(delegate or ""):
        advice = (
            f" What it had changed in the {edited} so far was kept.{advice}"
            if kept
            else f" The {edited} was left as it was.{advice}"
        )
    return f"SensAI stopped after {max_requests} model requests without finishing{while_}.{advice} The limit is sensai.max_requests in settings."


def _with_script(message: str, script: str | None) -> str:
    """The reply with the plot's script under it as a Python code block and how to use it, when the plot agent wrote one. The model is only told the script is there, so a long script is never retyped, and the chat shows the block with a copy button. Any block the model wrote itself is taken out, since a small one writes code of its own anyway, and makes up the API."""
    if script is None:
        return message
    said = _CODE_BLOCK.sub("", message).strip()
    # the plot's function is the last one, after those of the labs it reads
    name = re.findall(r"^def (\w+)\(", script, re.MULTILINE)[-1]
    use = f"Paste it into `post_process.py` and add `*{name}(trial)` to the list `generate_records` returns. **Export > Trendify Script** copies the same code."
    return "\n\n".join(
        part for part in (said, f"```python\n{script.rstrip()}\n```", use) if part
    )


def _open_lab(lab: OpenLab | None) -> tuple[LabDraft, str | None]:
    """The draft the lab agent starts from, and the open lab's name. A tab whose graph cannot be read is left alone, and anything built goes to a new one."""
    if lab is None:
        return LabDraft(new=True), None
    try:
        graph = LabGraph.model_validate(lab.graph or {})
    except ValidationError as exc:
        logger.warning("Failed to read the open lab; proceeding without it: %s", exc)
        return LabDraft(new=True), None
    return LabDraft(graph=graph), lab.name or None


def _new_lab_name(graph: LabGraph) -> str:
    """A name for a lab SensAI built, from its first output, that no saved lab has, so saving it cannot overwrite one."""
    label = next(
        (
            str(n.properties["label"])
            for n in graph.nodes
            if n.kind in ("signal_out", "template_out") and n.properties.get("label")
        ),
        "",
    )
    return free_lab_name(label)


def _lab_update(lab: OpenLab | None, deps: SensAIDeps) -> dict[str, Any] | None:
    """What the browser is sent of a lab the message changed or built: the tab it changed (None for a new one), its name and its graph. None when there is nothing new."""
    draft = deps.lab
    if not draft.graph.nodes and (draft.new or lab is None):
        return None
    if draft.new:
        tab_id = None
        name = draft.name or _new_lab_name(draft.graph)
    else:
        start, _ = _open_lab(lab)
        if lab is None or (draft.graph == start.graph and not draft.name):
            return None
        tab_id = lab.tab_id
        name = draft.name or lab.name
    return {
        "tab_id": tab_id,
        "name": name,
        "graph": draft.graph.model_dump(mode="json"),
    }


def _changes(
    lab: OpenLab | None,
    plot: PlotConfig | None,
    deps: SensAIDeps,
) -> dict[str, dict[str, Any]]:
    """What the message has changed so far, by the name of the event that carries it: the lab and the plot are sent the same way, and a change that was made is the only one listed."""
    plot_update = _changed_plot_config(plot, deps.current_plot_config)
    found = {
        "lab_update": _lab_update(lab, deps),
        "plot_config_update": plot_update.model_dump() if plot_update else None,
    }
    return {event: update for event, update in found.items() if update is not None}


def _tool_calls(trace: ToolTrace) -> list[dict[str, Any]]:
    """The tool calls the message made, for the `result` or `error` event, so the chat can keep them with the reply."""
    return [call.model_dump() for call in trace.calls]


def _changed_plot_config(
    before: PlotConfig | None, after: PlotConfig | None
) -> PlotConfig | None:
    """The plot config to send the browser.

    The plot agent edits `SensAIDeps.current_plot_config` through its tools, so a question about the plot, or an edit that was refused, leaves it as it was and nothing is sent.

    Returns:
        `after` when SensAI changed the plot (or loaded one), else None.

    """
    return after if after != before else None


def _answering_model(messages: Sequence[ModelMessage]) -> str | None:
    """The name of the model that wrote the reply, for the chat to show, or None if the messages hold no model response.

    That is the model behind the chat agent's last response, which a `FallbackModel` reports as the one of its chain that actually answered, not as the fallback itself, so a reply from the second model says so.

    Returns:
        The name, or None.

    """
    for message in reversed(messages):
        if isinstance(message, ModelResponse):
            return message.model_name
    return None


class _ToolResultCapture:
    """Watches every event from a `chat_agent.run_stream` call as it happens.

    A delegation tool call (`ask_job_status_agent` and friends) takes a while - it's a whole nested agent run - so as soon as one starts, its label is pushed onto `queue` as a `tool_call` SSE event for the frontend to show as a "thinking" indicator; `routed_to` is recorded from the matching result event. Every tool call, this agent's and the specialists', is also recorded in `trace`, which is what the chat lists under the reply.

    """

    def __init__(
        self, queue: asyncio.Queue[dict[str, str] | None], trace: ToolTrace
    ) -> None:
        self._queue = queue
        self._trace = trace
        self.routed_to: str = "general"
        # the specialist the chat agent last handed a request to, which is the one
        # at work if the message then runs out of model requests
        self.delegate: str | None = None

    async def __call__(
        self, ctx: RunContext[SensAIDeps], events: AsyncIterable[AgentStreamEvent]
    ) -> None:
        async for event in self._trace.tap(CHAT_AGENT, events):
            if isinstance(event, FunctionToolCallEvent):
                logger.info(
                    "SensAI %s: %s", event.part.tool_name, str(event.part.args)[:300]
                )
                label = _DELEGATION_TOOL_LABELS.get(event.part.tool_name)
                if label is not None:
                    self.delegate = event.part.tool_name
                    await self._queue.put(
                        {"event": "tool_call", "data": json.dumps({"label": label})}
                    )
                continue
            if not isinstance(event, FunctionToolResultEvent) or not isinstance(
                event.part, ToolReturnPart
            ):
                continue
            route = _DELEGATION_TOOL_ROUTES.get(event.part.tool_name)
            if route is None:
                continue
            self.routed_to = route


# ---------------------------------------------------------------------------
# the chat a message belongs to, which is read and written here
# ---------------------------------------------------------------------------

_BUSY = "This chat is already being answered, perhaps in another browser tab."


def _read_chat(chat_id: str) -> chat_store.Chat | None:
    try:
        return chat_store.get(chat_id)
    except chat_store.DamagedChat as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="This chat's file could not be read.",
        ) from exc


@dataclass
class _Turn:
    """One message and its reply, and what has come of the reply so far."""

    chat_id: str
    question: str
    job: str
    history: list[HistoryEntry] = field(default_factory=list)
    kept_context: list[dict[str, Any]] | None = None
    number: int = 0
    text: str = ""
    trace: ToolTrace | None = None
    changed: dict[str, dict[str, Any]] = field(default_factory=dict)
    replied: bool = False

    def ask(self, title: str | None) -> None:
        """Reads the chat and adds the message to it."""
        chat = _read_chat(self.chat_id)
        self.history = kept_history(chat)
        self.kept_context = chat.context if chat else None
        number = chat_store.append(
            self.chat_id,
            self._message("user", self.question),
            title=title or chat_store.title_of(self.question),
            auto_titled=not title,
        )
        self.number = number or 0

    def _message(self, role: str, content: str, **rest: Any) -> dict[str, Any]:
        found = {k: v for k, v in rest.items() if v is not None}
        if self.job:
            found["job"] = self.job
        return {"role": role, "content": content, "ts": chat_store.now_ms(), **found}

    def reply(self, content: str, **rest: Any) -> None:
        """Adds the reply to the chat."""
        self.replied = True
        calls = _tool_calls(self.trace) if self.trace else []
        chat_store.append(
            self.chat_id,
            self._message("assistant", content, tool_calls=calls or None, **rest),
        )

    def go_on_from(
        self,
        reply: str,
        conversation: list[dict[str, Any]] | None,
        usage: dict[str, Any] | None,
    ) -> None:
        """Keeps what the next message carries: the run's conversation, or for a reply with none, the kept one with this exchange added."""
        if conversation is None:
            if self.kept_context is None:
                return
            chat = _read_chat(self.chat_id)
            usage = chat.context_usage if chat else None
            conversation = [
                *self.kept_context,
                {"role": "user", "content": self.question},
                {"role": "assistant", "content": reply},
            ]
        chat_store.set_context(self.chat_id, conversation, usage)

    def stop(self) -> None:
        """Adds the reply of a message the browser dropped, with what had been written of it. It does not await, since the task is being cancelled."""
        if self.replied:
            return
        if self.trace:
            self.trace.finish()
        note = "What it had changed so far was kept." if self.changed else ""
        written = self.text or "Stopped before there was an answer."
        self.reply(
            "\n\n".join(part for part in (written, note) if part),
            stopped=True,
            lab_update=self.changed.get("lab_update"),
        )


@router.post("/chat", dependencies=[Depends(require_localhost)])
async def post_chat(body: ChatRequest) -> EventSourceResponse:
    """Runs the SensAI agents and streams the response as SSE."""
    settings = MujocoMojoSettings()

    if not settings.sensai.enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="SensAI is not enabled. Set sensai.enabled = true in settings.",
        )

    current_plot_config: PlotConfig | None = None
    if body.current_plot_config_json:
        try:
            current_plot_config = PlotConfig.model_validate_json(
                body.current_plot_config_json
            )
        except Exception:
            logger.warning(
                "Failed to parse current_plot_config_json; proceeding without it."
            )
    column_manifest: ColumnManifest = with_lab_signals(
        {
            "all": body.all_columns,
            "rotatable_vectors": body.rotatable_vectors,
            "available_quats": body.available_quats,
            "column_metadata": body.column_metadata,
        }
    )

    lab, lab_name = _open_lab(body.lab)
    deps = SensAIDeps(
        lab=lab,
        lab_name=lab_name,
        job_status=shared.current_job(),
        column_manifest=column_manifest,
        current_plot_config=current_plot_config,
        other_plots=parse_plots(body.other_plots),
        user_message=body.message,
        versus=body.versus,
        trial_num=body.trial_num,
        note=body.lab.note if body.lab else None,
        page=body.page if body.page in DOJO_PAGES else None,
        controls=with_ui_map(with_settings(body.controls), body.page)
        if body.controls
        else [],
        max_requests=settings.sensai.max_requests,
        max_versus_trials=settings.sensai.max_versus_trials,
        features=settings.sensai.features,
        diagrams=body.diagrams,
    )

    model = build_fallback_model()
    window = smallest_context_window(settings.sensai.models, model)

    context_block = _build_context_block(deps)
    if chat_store.is_busy(body.chat_id):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_BUSY)
    # refused here, while there is still a status to refuse it with
    _read_chat(body.chat_id)
    turn = _Turn(body.chat_id, body.message, str(shared.current_workdir() or ""))

    async def event_stream() -> AsyncIterator[dict[str, Any]]:
        # claimed and added here, not above, so that a request whose stream never starts leaves nothing behind
        with chat_store.claimed(body.chat_id) as claimed:
            if not claimed:
                yield {"event": "error", "data": json.dumps({"detail": _BUSY})}
                return
            turn.ask(body.title)
            try:
                yield {"event": "accepted", "data": json.dumps({"number": turn.number})}
                async with contextlib.aclosing(answer_stream()) as events:
                    async for event in events:
                        yield event
            except (asyncio.CancelledError, GeneratorExit):
                turn.stop()
                raise

    async def answer_stream() -> AsyncGenerator[dict[str, Any]]:
        message_history = to_model_messages(turn.history)
        # undo path: restore previous plot config via client-side history
        if _is_undo_intent(body.message):
            undone = "Undid the last plot change."
            turn.reply(undone, routed_to="undo")
            turn.go_on_from(undone, None, None)
            yield {
                "event": "result",
                "data": json.dumps(
                    {
                        "message": undone,
                        "plot_config_update": None,
                        "routed_to": "undo",
                    }
                ),
            }
            return

        # tool_call events (fired the moment a delegation tool starts, well before
        # its result/the reply text) and text_delta events (from the plain text
        # loop below) both need to reach the client in the order they actually
        # happen - a shared queue lets _ToolResultCapture push the former in
        # concurrently with the latter, rather than only being able to report
        # tool calls after the fact once the whole run finishes.
        queue: asyncio.Queue[dict[str, str] | None] = asyncio.Queue()

        # what the editing agents have changed, as the browser was last told. each tool
        # call that goes through sends the lab and the plot as they now are, so the page
        # shows every step as it is made, not only when the reply is done
        sent = turn.changed

        async def send_changes() -> None:
            for event, update in _changes(body.lab, current_plot_config, deps).items():
                if update != sent.get(event):
                    sent[event] = update
                    await queue.put({"event": event, "data": json.dumps(update)})

        async def emit(event: str, payload: dict[str, Any]) -> None:
            await queue.put({"event": event, "data": json.dumps(payload)})
            if event == "tool_end" and payload.get("status") == "ok":
                await send_changes()

        # every tool call of the message, the specialists' included, is recorded and
        # sent as it starts and ends, and the whole list goes with the reply
        trace = ToolTrace(emit=emit)
        deps.trace = trace
        turn.trace = trace
        capture = _ToolResultCapture(queue, trace)
        accumulated = ""
        answering_model: str | None = None
        # what the chat goes on from, with any summary made on the way; None when the run
        # never finished (the plot agent gave up), so the chat adds the exchange itself
        conversation: list[ModelMessage] | None = None
        # why the run failed, as words: holding the error would keep its streams open
        failure: str | None = None
        over_limit = False
        # one count for the whole message: the specialists' runs add to it, and it is
        # what the request limit is checked against
        usage = RunUsage()

        async def _produce_text() -> None:
            nonlocal accumulated, answering_model, conversation, failure, over_limit
            try:
                async with chat_agent.run_stream(
                    body.message,
                    model=model,
                    deps=deps,
                    message_history=message_history,
                    instructions=context_block,
                    event_stream_handler=capture,
                    usage=usage,
                    usage_limits=usage_limits(deps.max_requests),
                    capabilities=[
                        conversation_compaction(
                            settings.sensai.compact_at, context_window=window
                        )
                    ],
                ) as streamed:
                    async for delta in streamed.stream_text(
                        delta=True, debounce_by=None
                    ):
                        accumulated += delta
                        turn.text = accumulated
                        await queue.put(
                            {
                                "event": "text_delta",
                                "data": json.dumps({"delta": delta}),
                            }
                        )
                    answering_model = _answering_model(streamed.all_messages())
                    conversation = anchored(
                        conversation_only(streamed.all_messages()),
                        streamed.new_messages(),
                    )
                if accumulated and tours_after_answer(deps):
                    deps.answer = accumulated
                    # the chat agent's wording stands alone, where "show me that" does not
                    await plan_tour(deps, deps.question or body.message, model, usage)
            except EditFailed as exc:
                # the plot or lab agent gave up: its reason is the reply, as it is, with no
                # model asked to rephrase it (that is what kept re-asking the agent)
                accumulated = str(exc)
                turn.text = accumulated
                capture.routed_to = exc.route
                await queue.put(
                    {"event": "text_delta", "data": json.dumps({"delta": accumulated})}
                )
            except UsageLimitExceeded as exc:
                over_limit = True
                logger.warning(
                    "SensAI chat stopped at the limit of %d model requests: %s",
                    deps.max_requests,
                    exc,
                )
            except Exception as exc:
                failure = error_message(exc)
                _warn_failed("SensAI could not answer", exc)
            finally:
                logger.info("SensAI chat made %d model request(s).", usage.requests)
                trace.finish()
                await queue.put(None)
            # a stopped message skips this, and the next one closes anything it left
            await close_abandoned_streams()

        producer = asyncio.create_task(_produce_text())
        finished = False
        try:
            while True:
                item = await queue.get()
                if item is None:
                    finished = True
                    break
                yield item
        finally:
            # a finished one may still be closing its streams, which is left to it
            if not finished and not producer.done():
                # the browser went away, which is how its Stop button and closing a chat end a message
                logger.info("SensAI chat was stopped before it finished.")
                producer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await producer

        # a run that failed is an error even when some text had already been sent: the
        # browser shows the text as it arrives, so a reply cut off after a word would
        # otherwise end as a finished reply that is one word long
        if over_limit or failure is not None or not accumulated:
            if over_limit:
                detail = _stopped_message(
                    capture.delegate, deps.max_requests, kept=bool(sent)
                )
            elif failure is not None and accumulated:
                detail = f"The reply was cut off.\n\n{failure}"
            elif failure is not None:
                detail = f"No response from model.\n\n{failure}"
            else:
                detail = "No response from model."
            if accumulated:
                # what arrived stays with the error, since it can be most of an answer
                detail += f"\n\nWhat the model had written:\n\n{accumulated}"
            if sent and not over_limit:
                detail += "\n\nWhat it had changed before then was kept."
            turn.reply(
                detail,
                error=True,
                limit=over_limit or None,
                lab_update=sent.get("lab_update"),
            )
            yield {
                "event": "error",
                "data": json.dumps(
                    {
                        "detail": detail,
                        "tool_calls": _tool_calls(trace),
                        "limit": over_limit,
                    }
                ),
            }
            return

        changes = _changes(body.lab, current_plot_config, deps)
        versus_update = deps.versus if deps.versus != body.versus else None
        message = _with_script(accumulated, deps.trendify_script)
        lab_moves = [move.model_dump() for move in deps.lab_moves]
        tour = [step.model_dump() for step in deps.tour]
        reading = (
            None
            if conversation is None
            else ContextReading.of(context_gauge(conversation, window)).model_dump()
        )
        turn.reply(
            message,
            plot_config_update=changes.get("plot_config_update"),
            routed_to=capture.routed_to,
            model=answering_model,
            lab_update=changes.get("lab_update"),
            lab_moves=lab_moves or None,
            tour={"steps": tour} if tour else None,
        )
        turn.go_on_from(
            message,
            None if conversation is None else dumped(to_history(conversation)),
            reading,
        )
        yield {
            "event": "result",
            "data": json.dumps(
                {
                    "message": message,
                    "plot_config_update": changes.get("plot_config_update"),
                    "versus_update": (
                        versus_update.model_dump(mode="json")
                        if versus_update is not None
                        else None
                    ),
                    "routed_to": capture.routed_to,
                    "lab_update": changes.get("lab_update"),
                    "lab_moves": lab_moves,
                    "tour": tour,
                    "model": answering_model,
                    "tool_calls": _tool_calls(trace),
                    **({} if reading is None else {"context": reading}),
                }
            ),
        }

    return EventSourceResponse(event_stream())


class CompactRequest(BaseModel):
    """Request body for the compact endpoint."""

    chat_id: str = Field(pattern=chat_store.ID_PATTERN)
    """The chat to summarize."""


class CompactResponse(BaseModel):
    """What came of a summary asked for by the user."""

    note: str
    """The message added to the chat to say what happened."""
    context: ContextReading
    """How full the context is after compacting."""
    compacted: bool
    """Whether anything was summarized."""


def _add_note(chat_id: str, note: str, *, error: bool = False) -> None:
    """Adds what compacting has to say to the chat."""
    chat_store.append(
        chat_id,
        {
            "role": "assistant",
            "content": note,
            "ts": chat_store.now_ms(),
            **({"error": True} if error else {}),
        },
    )


@router.post(
    "/compact",
    response_model_exclude_none=True,
    dependencies=[Depends(require_localhost)],
)
async def post_compact(body: CompactRequest, request: Request) -> CompactResponse:
    """Summarizes a chat's conversation, all but its first question and its latest question and answer, which the chat's Compact button asks for. It gives up when the browser does, which is how the chat's Stop button ends it."""
    settings = MujocoMojoSettings()
    if not settings.sensai.enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="SensAI is not enabled. Set sensai.enabled = true in settings.",
        )
    try:
        model = build_fallback_model()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    window = smallest_context_window(settings.sensai.models, model)
    with chat_store.claimed(body.chat_id) as claimed:
        if not claimed:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_BUSY)
        if (chat := _read_chat(body.chat_id)) is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="No such chat."
            )
        history = to_model_messages(kept_history(chat))
        try:
            compacted = conversation_only(
                await unless_stopped(
                    compact_now(
                        conversation_compaction(
                            settings.sensai.compact_at,
                            KEEP_ON_REQUEST,
                            context_window=window,
                        ),
                        history,
                        model=model,
                    ),
                    request.is_disconnected,
                )
            )
        except WorkStopped as exc:
            logger.info("SensAI stopped summarizing a chat.")
            _add_note(
                body.chat_id, "Stopped summarizing. The conversation is as it was."
            )
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT, detail="Stopped."
            ) from exc
        except Exception as exc:
            _warn_failed("SensAI could not summarize a chat", exc)
            detail = f"Could not summarize the conversation.\n\n{error_message(exc)}"
            _add_note(body.chat_id, detail, error=True)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY, detail=detail
            ) from exc
        done = len(compacted) < len(history)
        # the summary leaves no provider count that fits, so what goes with every request is carried over
        conversation = (
            reanchored(compacted, overhead_tokens(history)) if done else history
        )
        reading = ContextReading.of(context_gauge(conversation, window))
        if done:
            chat_store.set_context(
                body.chat_id,
                dumped(to_history(conversation)),
                reading.model_dump(),
            )
            note = (
                "Summarized the conversation so far. SensAI goes on from the summary."
            )
        else:
            note = "Nothing to summarize yet: the conversation is only its first and latest questions."
        _add_note(body.chat_id, note)
    return CompactResponse(note=note, context=reading, compacted=done)
