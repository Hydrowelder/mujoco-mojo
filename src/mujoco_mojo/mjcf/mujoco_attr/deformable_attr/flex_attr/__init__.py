# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The children of `<flex>`."""

from .contact import FlexContact
from .edge import FlexEdge
from .elasticity import FlexElasticity

__all__ = [
    "FlexContact",
    "FlexEdge",
    "FlexElasticity",
]
