"""What the agents that edit something the user has open (the plot, a lab) share."""

from __future__ import annotations

from pydantic_ai import ModelRetry, RunContext

from ..deps import SensAIDeps


def refusal(ctx: RunContext[SensAIDeps], reason: str) -> ModelRetry:
    """The retry that sends `reason` back to the model, with the reason kept in the deps so the user can be told it if the model runs out of tries."""
    ctx.deps.edit_refusal = reason
    return ModelRetry(reason)
