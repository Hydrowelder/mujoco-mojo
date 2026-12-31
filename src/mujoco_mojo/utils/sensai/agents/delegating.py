# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""What an agent needs to hand work to another: whether it is offered the hand-off, the model the other runs on, and the record of what it calls."""

from __future__ import annotations

from collections.abc import Callable

from pydantic_ai import RunContext
from pydantic_ai.models import Model
from pydantic_ai.tools import ToolDefinition, ToolPrepareFunc

from mujoco_mojo.settings import SensAIFeatures

from ..deps import SensAIDeps
from ..tool_trace import EventHandler


def offered_when(
    feature: Callable[[SensAIFeatures], bool],
) -> ToolPrepareFunc[SensAIDeps]:
    """A tool's `prepare` that offers it to the model only while `feature` is on in `sensai.features`."""

    async def prepare(
        ctx: RunContext[SensAIDeps], tool_def: ToolDefinition
    ) -> ToolDefinition | None:
        return tool_def if feature(ctx.deps.features) else None

    return prepare


def delegate_model(ctx: RunContext[SensAIDeps]) -> Model | None:
    """The `Model` this run is actually using, to pass through explicitly to a delegated domain-agent `.run()` call.

    `RunContext.model` is typed as the broader `AbstractModel`, not the narrower `Model` `Agent.run(model=...)` accepts - every model an agent here is ever run with (see `build_fallback_model`) is a real `Model`, but this narrows it properly with `isinstance` rather than asserting it, so a delegated call still fails loudly (its own "model must be set" `UserError`) instead of silently passing something invalid on the rare `AbstractModel` that isn't one.

    Returns:
        The model, or None.

    """
    return ctx.model if isinstance(ctx.model, Model) else None


def watch(ctx: RunContext[SensAIDeps], route: str) -> EventHandler | None:
    """The handler that records the tool calls of the specialist at `route` for the chat to show, or None when this message is not being traced (a run made outside the Dojo's chat route)."""
    trace = ctx.deps.trace
    return trace.handler(route) if trace is not None else None
