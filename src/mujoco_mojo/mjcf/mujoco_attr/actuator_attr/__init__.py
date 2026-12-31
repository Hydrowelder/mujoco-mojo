# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The kinds of actuator."""

from .adhesion import ActuatorAdhesion
from .cylinder import ActuatorCylinder
from .damper import ActuatorDamper
from .dcmotor import ActuatorDCMotor
from .general import ActuatorGeneral
from .intvelocity import ActuatorIntegratedVelocity
from .motor import ActuatorMotor
from .muscle import ActuatorMuscle
from .orientation import ActuatorOrientation
from .pid import ActuatorPid
from .plugin import ActuatorPlugin
from .position import ActuatorPosition
from .velocity import ActuatorVelocity

__all__ = [
    "ActuatorAdhesion",
    "ActuatorCylinder",
    "ActuatorDCMotor",
    "ActuatorDamper",
    "ActuatorGeneral",
    "ActuatorIntegratedVelocity",
    "ActuatorMotor",
    "ActuatorMuscle",
    "ActuatorOrientation",
    "ActuatorPid",
    "ActuatorPlugin",
    "ActuatorPosition",
    "ActuatorVelocity",
]
