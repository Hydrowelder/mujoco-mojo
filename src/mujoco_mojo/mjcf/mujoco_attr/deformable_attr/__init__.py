# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The deformable elements."""

from .flex import Flex
from .flex_attr import FlexContact, FlexEdge, FlexElasticity
from .skin import DeformableSkin
from .skin_attr import Bone

__all__ = [
    "Bone",
    "DeformableSkin",
    "Flex",
    "FlexContact",
    "FlexEdge",
    "FlexElasticity",
]
