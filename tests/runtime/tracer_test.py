# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the width and color of a `Tracer`'s trail."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.runtime import tracer as tracer_module
from mujoco_mojo.runtime.tracer import Tracer
from mujoco_mojo.settings import VisualizationSettings
from mujoco_mojo.typing import Vec3


class _MovingTarget:
    def rt_pos(self, state: MjState) -> Vec3:
        return np.array([state.data.time, 0.0, 0.0])


@pytest.fixture
def state(monkeypatch: pytest.MonkeyPatch) -> MjState:
    """A state for a one body model, with settings that give trails a custom hex color and twice the width."""
    visualization = VisualizationSettings(
        trace_line="#123456", trace_line_width_scale=2.0
    )
    monkeypatch.setattr(
        tracer_module,
        "MujocoMojoSettings",
        lambda: SimpleNamespace(visualization=visualization),
    )
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><freejoint/><geom size="1"/></body></worldbody></mujoco>'
    )
    return MjState(model, mujoco.MjData(model))


def _one_segment(tracer: Tracer, state: MjState) -> tuple[float, np.ndarray]:
    for time in (0.0, 0.1):
        state.data.time = time
        tracer.update(state)
    (segment,) = tracer.get_visuals(state)
    return segment.width, segment.color


def test_a_trail_takes_its_width_and_color_from_the_settings(state: MjState) -> None:
    width, color = _one_segment(Tracer(target=_MovingTarget()), state)
    own_width, _ = _one_segment(Tracer(target=_MovingTarget(), width_scale=1.0), state)

    assert width == pytest.approx(2.0 * own_width)
    assert own_width > 0
    assert color[:3] == pytest.approx(np.array([0x12, 0x34, 0x56]) / 255.0)
