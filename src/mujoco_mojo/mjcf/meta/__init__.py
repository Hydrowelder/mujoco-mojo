# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""Meta elements, which the compiler expands into ordinary ones."""

from .frame import Frame
from .replicate import Replicate

__all__ = [
    "Frame",
    "Replicate",
]
