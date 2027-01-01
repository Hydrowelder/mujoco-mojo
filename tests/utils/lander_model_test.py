# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The lander's model, which `scripts/gen_lander_model.py` writes for the frontend."""

import importlib
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parents[2] / "scripts"


def test_the_generated_model_is_current(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    generator = importlib.import_module("gen_lander_model")

    # run `python scripts/gen_lander_model.py` when this fails
    assert generator.TS_OUT.read_text(encoding="utf-8") == generator.generate()
