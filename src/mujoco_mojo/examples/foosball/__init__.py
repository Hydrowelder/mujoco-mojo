# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Example: A foosball table with a ball served from either side at a random angle and speed, and eight rods of figures that slide and rotate."""

from .simulation import generate, runtime

__all__ = ["generate", "runtime"]
