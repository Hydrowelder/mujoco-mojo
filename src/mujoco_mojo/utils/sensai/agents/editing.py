# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""What the agents that edit something the user has open (the plot, a lab) share."""

from __future__ import annotations

from pydantic_ai import ModelRetry, RunContext

from ..deps import SensAIDeps


def users_words(ctx: RunContext[SensAIDeps]) -> str:
    """The user's own message, for an editing agent's instructions. The chat agent writes the agent's request from it and drops names and details, such as which curve was meant, so the agent reads both."""
    if not ctx.deps.user_message.strip():
        return ""
    return (
        "The user's own words, which the request above summarizes. "
        "Go by them where the request leaves something out:\n"
        f"{ctx.deps.user_message.strip()}"
    )


def refusal(ctx: RunContext[SensAIDeps], reason: str) -> ModelRetry:
    """The retry that sends `reason` back to the model, with the reason kept in the deps so the user can be told it if the model runs out of tries."""
    ctx.deps.edit_refusal = reason
    return ModelRetry(reason)
