# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""Defines child attributes of the FlexComp class."""

from .contact import FlexCompContact
from .edge import FlexCompEdge
from .elasticity import FlexCompElasticity
from .pin import FlexCompPin

__all__ = [
    "FlexCompContact",
    "FlexCompEdge",
    "FlexCompElasticity",
    "FlexCompPin",
]
