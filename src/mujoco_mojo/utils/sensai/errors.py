# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""What a model provider's failure leaves to deal with: its message, without the response around it, and the streams it leaves open."""

from __future__ import annotations

import asyncio
import gc

from pydantic_ai.exceptions import ModelAPIError

__all__ = ["close_abandoned_streams", "error_message"]

_CLOSE_SECONDS = 0.05


async def close_abandoned_streams() -> None:
    """Closes the streams a failed model request leaves open. Call it once a message is over, holding none of its errors, since those keep the streams reachable.

    pydantic-ai closes only the outermost stream of a Gemini reply, so the layers under a failed one stay, down to the connection, in a reference cycle until Python happens to collect it. Closed all at once as the event loop shuts down, they print `aclose(): asynchronous generator is already running`. A reply from a backup model leaves the first one's behind too.
    """
    gc.collect()
    # collecting only hands each stream to the loop, which closes it in a task of its own
    await asyncio.sleep(_CLOSE_SECONDS)


def error_message(exc: BaseException) -> str:
    """The provider's own message from a model error's response, under the model's name. Any other error is as it prints."""
    if isinstance(exc, BaseExceptionGroup):
        # a fallback chain that failed whole, which prints none of its models' errors
        return "\n\n".join(error_message(each) for each in exc.exceptions)
    if isinstance(exc, ModelAPIError) and isinstance(exc.body, dict):
        inner = exc.body.get("error", exc.body)
        if isinstance(inner, dict) and (message := inner.get("message")):
            return f"{exc.model_name}: {message}"
    return str(exc)
