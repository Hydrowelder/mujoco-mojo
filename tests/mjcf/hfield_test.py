# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Height field assets."""

from __future__ import annotations

import numpy as np
import pytest

import mujoco_mojo as mojo


def test_a_height_field_can_be_left_for_the_runtime_to_fill() -> None:
    field = mojo.HField(nrow=2, ncol=3, size=np.array((1, 1, 1, 1)))

    assert field.elevation is None


def test_elevation_is_normalized() -> None:
    field = mojo.HField(
        nrow=2,
        ncol=2,
        elevation=np.array((2, 4, 6, 10)),
        size=np.array((1, 1, 1, 1)),
    )

    np.testing.assert_allclose(np.asarray(field.elevation), (0, 0.25, 0.5, 1))


def test_elevation_of_the_wrong_length_is_refused() -> None:
    with pytest.raises(ValueError, match="does not match"):
        mojo.HField(nrow=2, ncol=2, elevation=np.arange(3), size=np.array((1, 1, 1, 1)))
