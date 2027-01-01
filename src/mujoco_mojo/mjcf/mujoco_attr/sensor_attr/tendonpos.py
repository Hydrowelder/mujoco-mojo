# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<tendonpos>` sensor."""

from pydantic import Field

from mujoco_mojo.mjcf.mujoco_attr.sensor_attr.base import SensorBase
from mujoco_mojo.typing import TendonName

__all__ = ["SensorTendonpos"]


class SensorTendonpos(SensorBase):
    """This element creates a tendon length sensor. It can be attached to both spatial and fixed tendons. Its output is scalar."""

    tag = "tendonpos"

    attributes = (
        *SensorBase.attributes,
        "tendon",
    )

    tendon: TendonName = Field(strict=True)
    """The tendon whose length will be sensed. The sensor output is copied from mjData.ten_length."""
