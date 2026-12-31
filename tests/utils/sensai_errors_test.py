# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the message SensAI shows from a model provider's error."""

from typing import Any

import pytest
from pydantic_ai.exceptions import FallbackExceptionGroup, ModelHTTPError

from mujoco_mojo.utils.sensai.errors import error_message


def failed(body: Any, model: str = "gemini-flash") -> ModelHTTPError:
    return ModelHTTPError(status_code=503, model_name=model, body=body)


@pytest.mark.parametrize(
    "body",
    [{"error": {"code": 503, "message": "high demand"}}, {"message": "high demand"}],
)
def test_the_message_is_taken_out_of_the_response(body: dict[str, Any]) -> None:
    assert error_message(failed(body)) == "gemini-flash: high demand"


def test_models_that_all_failed_each_give_their_message() -> None:
    group = FallbackExceptionGroup(
        "all failed",
        [failed({"message": "busy"}, "first"), failed({"message": "gone"}, "second")],
    )

    assert error_message(group) == "first: busy\n\nsecond: gone"


@pytest.mark.parametrize(
    "error", [failed("Bad Gateway"), failed({"detail": "no"}), RuntimeError("broke")]
)
def test_an_error_without_a_message_in_its_response_is_as_it_prints(
    error: Exception,
) -> None:
    assert error_message(error) == str(error)
