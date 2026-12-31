# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from pydantic import ValidationError

from mujoco_mojo.utils.layers.dojo.plot_config import PlotConfig


def test_ref_frame_defaults_to_world() -> None:
    assert PlotConfig().ref_frame == (None, None)


def test_ref_frame_accepts_quat_and_origin_pair() -> None:
    cfg = PlotConfig.model_validate({"refFrame": ["Bodies/B/quat", "Bodies/B/xpos"]})
    assert cfg.ref_frame == ("Bodies/B/quat", "Bodies/B/xpos")
    assert cfg.model_dump()["refFrame"] == ("Bodies/B/quat", "Bodies/B/xpos")


def test_ref_frame_halves_are_independently_optional() -> None:
    """A quaternion alone only rotates and an origin alone only translates."""
    rotate_only = PlotConfig.model_validate({"refFrame": ["Bodies/B/quat", None]})
    translate_only = PlotConfig.model_validate({"refFrame": [None, "Bodies/B/xpos"]})
    assert rotate_only.ref_frame == ("Bodies/B/quat", None)
    assert translate_only.ref_frame == (None, "Bodies/B/xpos")


def test_ref_frame_null_from_older_saved_configs_is_world() -> None:
    """Profiles and links saved before the frame was a pair store null for world."""
    assert PlotConfig.model_validate({"refFrame": None}).ref_frame == (None, None)


@pytest.mark.parametrize("legacy", ["Bodies/B/quat", "world", ""])
def test_ref_frame_rejects_the_old_string_form(legacy: str) -> None:
    with pytest.raises(ValidationError):
        PlotConfig.model_validate({"refFrame": legacy})


def test_ref_frame_rejects_a_single_element() -> None:
    with pytest.raises(ValidationError):
        PlotConfig.model_validate({"refFrame": ["Bodies/B/quat"]})
