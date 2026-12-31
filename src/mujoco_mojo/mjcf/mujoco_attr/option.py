# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<option>` element."""

from __future__ import annotations

import numpy as np
from pydantic import Field

from mujoco_mojo.mjcf.defaults import FRICTION_DEFAULT, SOLIMP_DEFAULT, SOLREF_DEFAULT
from mujoco_mojo.mjcf.mujoco_attr.option_attr.flag import Flag
from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import (
    ActuatorGroup,
    Cone,
    FrictionMix,
    Integrator,
    Jacobian,
    PartialVec2,
    PartialVec5,
    Solver,
    SolverMix,
    Vec3,
)

__all__ = ["Option"]


class Option(XMLModel):
    """This element is in one-to-one correspondence with the low level structure mjOption contained in the field mjModel.opt of mjModel. These are simulation options and do not affect the compilation process in any way; they are simply copied into the low level model. Even though mjOption can be modified by the user at runtime, it is nevertheless a good idea to adjust it properly through the XML."""

    tag = "option"

    attributes = (
        "timestep",
        "impratio",
        "gravity",
        "wind",
        "magnetic",
        "density",
        "viscosity",
        "o_margin",
        "o_solref",
        "o_solimp",
        "o_friction",
        "integrator",
        "cone",
        "jacobian",
        "solver",
        "iterations",
        "tolerance",
        "ls_iterations",
        "ls_tolerance",
        "noslip_iterations",
        "noslip_tolerance",
        "ccd_iterations",
        "ccd_tolerance",
        "sleep_tolerance",
        "sdf_iterations",
        "sdf_initpoints",
        "actuatorgroupdisable",
        "fricmix",
        "solmix",
    )
    children = ("flag",)
    """The fields written as child elements."""

    timestep: float = 0.002
    """Simulation time step in seconds. This is the single most important parameter affecting the speed-accuracy trade-off which is inherent in every physics simulation. Smaller values result in better accuracy and stability. To achieve real-time performance, the time step must be larger than the CPU time per step (or 4 times larger when using the RK4 integrator). The CPU time is measured with internal timers. It should be monitored when adjusting the time step. MuJoCo can simulate most robotic systems a lot faster than real-time, however models with many floating objects (resulting in many contacts) are more demanding computationally. Keep in mind that stability is determined not only by the time step but also by the Solver parameters; in particular softer constraints can be simulated with larger time steps. When fine-tuning a challenging model, it is recommended to experiment with both settings jointly. In optimization-related applications, real-time is no longer good enough and instead it is desirable to run the simulation as fast as possible. In that case the time step should be made as large as possible."""

    impratio: float = 1
    """This attribute determines the ratio of frictional-to-normal constraint impedance for elliptic friction cones. The setting of solimp determines a single impedance value for all contact dimensions, which is then modulated by this attribute. Settings larger than 1 cause friction forces to be "harder" than normal forces, having the general effect of preventing slip, without increasing the actual friction coefficient. For pyramidal friction cones the situation is more complex because the pyramidal approximation mixes normal and frictional dimensions within each basis vector; it is not recommended to use high impratio values with pyramidal cones."""

    gravity: Vec3 = np.array((0, 0, -9.81))
    """Gravitational acceleration vector. In the default world orientation the Z-axis points up. The MuJoCo GUI is organized around this convention (both the camera and perturbation commands are based on it) so we do not recommend deviating from it."""

    wind: Vec3 = np.array((0, 0, 0))
    """Velocity vector of the medium (i.e., wind). This vector is subtracted from the 3D translational velocity of each body, and the result is used to compute viscous, lift and drag forces acting on the body; recall Passive forces in the Computation chapter. The magnitude of these forces scales with the values of the next two attributes."""

    magnetic: Vec3 = np.array((0, -0.5, 0))
    """Global magnetic flux. This vector is used by magnetometer sensors, which are defined as sites and return the magnetic flux at the site position expressed in the site frame."""

    density: float = 0
    """Density of the medium, not to be confused with the geom density used to infer masses and inertias. This parameter is used to simulate lift and drag forces, which scale quadratically with velocity. In SI units the density of air is around 1.2 while the density of water is around 1000 depending on temperature. Setting density to 0 disables lift and drag forces."""

    viscosity: float = 0
    """Viscosity of the medium. This parameter is used to simulate viscous forces, which scale linearly with velocity. In SI units the viscosity of air is around 0.00002 while the viscosity of water is around 0.0009 depending on temperature. Setting viscosity to 0 disables viscous forces. Note that the default Euler integrator handles damping in the joints implicitly - which improves stability and accuracy. It does not presently do this with body viscosity. Therefore, if the goal is merely to create a damped simulation (as opposed to modeling the specific effects of viscosity), we recommend using joint damping rather than body viscosity, or switching to the implicit or implicitfast integrators."""

    o_margin: float = 0
    """This attribute replaces the margin parameter of all active contact pairs when Contact override is enabled. Otherwise MuJoCo uses the element-specific margin attribute of geom or pair depending on how the contact pair was generated. See also Collision detection in the Computation chapter. The related gap parameter does not have a global override."""

    o_solref: PartialVec2 = SOLREF_DEFAULT
    """These attributes replace the solref parameters of all active contact pairs when contact override is enabled. See Solver parameters for details."""

    o_solimp: PartialVec5 = SOLIMP_DEFAULT
    """These attributes replace the solimp parameters of all active contact pairs when contact override is enabled. See Solver parameters for details."""

    o_friction: PartialVec5 = FRICTION_DEFAULT
    """These attributes replace the friction parameters of all active contact pairs when contact override is enabled. See Solver parameters for details."""

    integrator: Integrator = Integrator.EULER
    """This attribute selects the numerical integrator to be used. Currently the available integrators are the semi-implicit Euler method, the fixed-step 4th-order Runge-Kutta method, the implicit-in-velocity Euler method, implicitfast, which drops the Coriolis and centrifugal terms, and discrete, a velocity-stepping integrator which unifies constraint solving and implicit position/velocity updates in an effective inertia metric. See Numerical Integration for more details."""

    cone: Cone = Cone.PYRAMIDAL
    """The type of contact friction cone. Elliptic cones are a better model of the physical reality, but pyramidal cones sometimes make the solver faster and more robust."""

    jacobian: Jacobian = Jacobian.AUTO
    """The type of constraint Jacobian and matrices computed from it. Auto resolves to dense when the number of degrees of freedom is up to 60, and sparse over 60."""

    solver: Solver = Solver.NEWTON
    """This attribute selects one of the constraint solver algorithms described in the Computation chapter. Guidelines for solver selection and parameter tuning are available in the Algorithms section above."""

    iterations: int = 100
    """Maximum number of iterations of the constraint solver. When the warmstart attribute of flag is enabled (which is the default), accurate results are obtained with fewer iterations. Larger and more complex systems with many interacting constraints require more iterations. Note that mjData.solver contains statistics about solver convergence, also shown in the profiler."""

    tolerance: float = 1e-8
    """Tolerance threshold used for early termination of the iterative solver. For PGS, the threshold is applied to the cost improvement between two iterations. For CG and Newton, it is applied to the smaller of the cost improvement and the gradient norm. Set the tolerance to 0 to disable early termination."""

    ls_iterations: int = 50
    """Maximum number of linesearch iterations performed by CG/Newton constraint solvers. Ensures that at most iterations times ls_iterations linesearch iterations are performed during each constraint solve."""

    ls_tolerance: float = 0.01
    """Tolerance threshold used for early termination of the linesearch algorithm."""

    noslip_iterations: int = 0
    """Maximum number of iterations of the NoSlip solver, which suppresses the slip/drift in friction dimensions resulting from the soft-constraint model. The default setting 0 disables NoSlip. By default NoSlip is a post-processing step that runs PGS sweeps over the friction dimensions after the main solver, and this attribute is the maximum number of sweeps. With the `primalnoslip` flag and the Newton or CG solver, NoSlip runs inside the main solver and this attribute is the maximum number of passes, where each pass solves the full problem again from a warm start. One pass does more than one sweep, so choose the value again when setting the flag; 1 to 5 passes are typical. Under the `discrete` integrator the default NoSlip uses an approximate matrix and can over-predict friction on models with multi-DOF tendon or actuator stiffness or damping; with Newton or CG, prefer `primalnoslip` there. See NoSlip for mechanics and tradeoffs, and slow slippage for practical guidance."""

    noslip_tolerance: float = 1e-6
    """Early-termination threshold for NoSlip. By default (or with PGS), dual post-processing sweeps stop when the per-sweep cost improvement falls below this threshold. When `primalnoslip` is enabled with Newton or CG, outer proximal passes stop when the change of the reference shift on active friction rows (measured in shift energy) falls below this threshold."""

    ccd_iterations: int = 35
    """Maximum number of iterations of the algorithm used for convex collisions. This rarely needs to be adjusted, except in situations where some geoms have very large aspect ratios."""

    ccd_tolerance: float = 1e-6
    """Tolerance threshold used for early termination of the convex collision algorithm."""

    sleep_tolerance: float = 1e-3
    """Velocity tolerance below which sleeping is allowed."""

    sdf_iterations: int = 10
    """Maximum number of local surface-polish iterations per surviving contact candidate in Signed Distance Field collisions (capped internally at 3; setting 0 skips polishing and emits raw surface-seeded contacts)."""

    sdf_initpoints: int = Field(
        40,
        deprecated="Option.sdf_initpoints is deprecated and MuJoCo ignores it. Remove it.",
    )
    """Deprecated and ignored by the unified Signed Distance Field narrowphase (retained for backwards compatibility); SDF collision pairs emit up to `mjMAXCONPAIR` contacts."""

    actuatorgroupdisable: set[ActuatorGroup] | None = None
    """List of actuator groups to disable. Actuators whose group is in this list will produce no force. If they are stateful, their activation states will not be integrated. Internally this list is implemented as an integer bitfield, so values must be in the range 0 <= group <= 30. If not set, all actuator groups are enabled. See example model and associated screen-capture on the right."""

    fricmix: FrictionMix = FrictionMix.MAX
    """Rule used to combine the friction coefficients of two colliding elements (geoms or flexes) with equal priority:

    - `max`: element-wise maximum `max(f1,f2)` (default).
    - `geometric`: element-wise geometric mean `(f1 * f2) ** 0.5`.
    - `min`: element-wise minimum `min(f1,f2)`.

    See Contact parameters."""

    solmix: SolverMix = SolverMix.AVERAGE
    """Rule used to combine the solref and solimp parameters of two colliding elements (geoms or flexes) with equal priority (and compiled pair elements whose solref or solimp is left undefined); see Contact parameters for full mathematical details:

    - `average`: legacy element-wise arithmetic average for standard solref and solimp, and element-wise minimum for direct or mixed-format solref (default).
    - `series`: viscoelastic series compliance (softer surface dominates). Unifies standard and direct solref in `(k,b)` space, combines stiffness via the harmonic mean, weights the damping ratio by each surface's share of strain energy, averages deformation compliance `R` (equivalently the harmonic mean of `d0,dw`, preserving smooth `d0=0` contact onset), and averages the sigmoid shape parameters (`widthwidth`, `midpointmidpoint`, `powerpower`) arithmetically.
    """

    flag: Flag = Flag()
    """Switches for parts of the physics pipeline."""
