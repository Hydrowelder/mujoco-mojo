"""A model provider's error as the message it carries, without the response around it."""

from __future__ import annotations

from pydantic_ai.exceptions import ModelAPIError

__all__ = ["error_message"]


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
