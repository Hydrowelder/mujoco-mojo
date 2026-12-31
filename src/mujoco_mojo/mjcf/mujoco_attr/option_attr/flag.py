# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<flag>` element."""

from __future__ import annotations

from pydantic import Field

from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import EnableDisable

__all__ = ["Flag"]


class Flag(XMLModel):
    """This element sets the flags that enable and disable different parts of the simulation pipeline. The actual flags used at runtime are represented as the bits of two integers, namely mjModel.opt.disableflags and mjModel.opt.enableflags, used to disable standard features and enable optional features respectively. The reason for this separation is that setting both integers to 0 restores the default. In the XML we do not make this separation explicit, except for the default attribute values - which are "enable" for flags corresponding to standard features, and "disable" for flags corresponding to optional features. In the documentation below, we explain what happens when the setting is different from its default."""

    tag = "flag"

    attributes = (
        "constraint",
        "equality",
        "frictionloss",
        "limit",
        "contact",
        "spring",
        "damper",
        "gravity",
        "clampctrl",
        "warmstart",
        "filterparent",
        "actuation",
        "refsafe",
        "sensor",
        "midphase",
        "nativeccd",
        "island",
        "eulerdamp",
        "autoreset",
        "override",
        "energy",
        "fwdinv",
        "invdiscrete",
        "multiccd",
        "sleep",
        "diagexact",
        "ipc",
        "speculative",
        "primalnoslip",
    )

    constraint: EnableDisable = EnableDisable.ENABLE
    """This flag disables all standard computations related to the constraint solver. As a result, no constraint forces are applied. Note that the next four flags disable the computations related to a specific type of constraint. Both this flag and the type-specific flag must be set to "enable" for a given computation to be performed."""

    equality: EnableDisable = EnableDisable.ENABLE
    """This flag disables all standard computations related to equality constraints."""

    frictionloss: EnableDisable = EnableDisable.ENABLE
    """This flag disables all standard computations related to friction loss constraints, including capstan friction on spatial tendons."""

    limit: EnableDisable = EnableDisable.ENABLE
    """This flag disables all standard computations related to joint and tendon limit constraints."""

    contact: EnableDisable = EnableDisable.ENABLE
    """This flag disables collision detection and all standard computations related to contact constraints."""

    spring: EnableDisable = EnableDisable.ENABLE
    """This flag disables passive joint and tendon springs. If passive damper forces are also disabled, all passive forces are disabled, including gravity compensation, fluid forces, forces computed by the mjcb_passive callback, and forces computed by plugins when passed the mjPLUGIN_PASSIVE capability flag."""

    damper: EnableDisable = EnableDisable.ENABLE
    """This flag disables passive joint and tendon dampers. If passive spring forces are also disabled, all passive forces are disabled, including gravity compensation, fluid forces, forces computed by the mjcb_passive callback, and forces computed by plugins when passed the mjPLUGIN_PASSIVE capability flag."""

    gravity: EnableDisable = EnableDisable.ENABLE
    """This flag causes the gravitational acceleration vector in mjOption to be replaced with (0 0 0) at runtime, without changing the value in mjOption. Once the flag is re-enabled, the value in mjOption is used."""

    clampctrl: EnableDisable = EnableDisable.ENABLE
    """This flag disables the clamping of control inputs to all actuators, even if the actuator-specific attributes are set to enable clamping."""

    warmstart: EnableDisable = EnableDisable.ENABLE
    """This flag disables warm-starting of the constraint solver. By default the solver uses the solution (i.e., the constraint force) from the previous time step to initialize the iterative optimization. This feature should be disabled when evaluating the dynamics at a collection of states that do not form a trajectory - in which case warm starts make no sense and are likely to slow down the solver."""

    filterparent: EnableDisable = EnableDisable.ENABLE
    """This flag disables the filtering of contact pairs where the two geoms belong to a parent and child body; recall contact selection in the Computation chapter."""

    actuation: EnableDisable = EnableDisable.ENABLE
    """This flag disables all standard computations related to actuator forces, including the actuator dynamics. As a result, no actuator forces are applied to the simulation."""

    refsafe: EnableDisable = EnableDisable.ENABLE
    """This flag enables a safety mechanism that prevents instabilities due to solref[0] being too small compared to the simulation timestep. Recall that solref[0] is the stiffness of the virtual spring-damper used for constraint stabilization. If this setting is enabled, the solver uses max(solref[0], 2*timestep) in place of solref[0] separately for each active constraint."""

    sensor: EnableDisable = EnableDisable.ENABLE
    """This flag disables all computations related to sensors. When disabled, sensor values will remain constant, either zeros if disabled at the start of simulation, or, if disabled at runtime, whatever value was last computed."""

    midphase: EnableDisable = EnableDisable.ENABLE
    """This flag disables the mid-phase collision filtering using a static AABB bounding volume hierarchy (a BVH binary tree). If disabled, all geoms pairs that are allowed to collide are checked for collisions."""

    nativeccd: EnableDisable = EnableDisable.ENABLE
    """This flag enables the native convex collision detection pipeline instead of using the libccd library, see convex collisions for more details."""

    island: EnableDisable = EnableDisable.ENABLE
    """This flag enables discovery and construction of constraint islands: disjoint sets of constraints and degrees-of-freedom that do not interact and can be solved independently. Islanding is not yet supported by the PGS solver. See Constraint islands for more details. The mjVIS_ISLAND enables island visualization."""

    eulerdamp: EnableDisable = EnableDisable.ENABLE
    """This flag disables implicit integration with respect to joint damping in the Euler integrator. See the Numerical Integration section for more details."""

    autoreset: EnableDisable = EnableDisable.ENABLE
    """This flag disables the automatic resetting of the simulation state when numerical issues are detected."""

    override: EnableDisable = EnableDisable.DISABLE
    """This flag enables the Contact override mechanism."""

    energy: EnableDisable = EnableDisable.DISABLE
    """This flag enables the computation of potential and kinetic energy in mjData.energy[0, 1] respectively, and displayed in the simulate GUI info overlay. Potential energy includes the gravitational component summed over all bodies and energy stored in passive springs in joints, tendons and flexes. Note that potential and kinetic energy in constraints is not accounted for.

    The extra computation (also triggered by potential and kinetic energy sensors) adds some CPU time but it is usually negligible. Monitoring energy for a system that is supposed to be energy-conserving is one of the best ways to assess the accuracy of a complex simulation."""

    fwdinv: EnableDisable = EnableDisable.DISABLE
    """This flag enables the automatic comparison of forward and inverse dynamics. When enabled, the inverse dynamics is invoked after mj_forward (or internally within mj_step) and the difference in applied forces is recorded in mjData.solver_fwdinv[2]. The first value is the relative norm of the discrepancy in joint space, the next is in constraint space."""

    invdiscrete: EnableDisable = EnableDisable.DISABLE
    """This dual-purpose flag enables discrete-time inverse dynamics and disables midpoint integration.

    Enable discrete-time inverse dynamics
        This flag enables discrete-time inverse dynamics with mj_inverse for all integrators other than RK4. Recall from the numerical integration section that the one-step integrators (Euler, implicit and implicitfast), modify the mass matrix M -> M-hD. This implies that finite-differenced accelerations (v_(t+h)-v_t)/h will not correspond to the continuous-time acceleration mjData.qacc. When this flag is enabled, mj_inverse will interpret qacc as having been computed from the difference of two sequential velocities, and undo the above modification.

    Disable midpoint integration
        Additionally and relatedly, this flag disables midpoint integration for free bodies, which would otherwise break the linear relationship between finite-differenced velocities and forces assumed by discrete inverse dynamics. Note that disabling midpoint integration might be useful for debugging or for other reasons, regardless or whether inverse dynamics are used."""

    multiccd: EnableDisable = EnableDisable.ENABLE
    """This flag enables multiple-contact collision detection for geom pairs that use a general-purpose convex-convex collider e.g., mesh-mesh collisions. This can be useful when the contacting geoms have a flat surface and the single contact point generated by the convex-convex collider cannot accurately capture the surface contact, leading to instabilities that typically manifest as sliding or wobbling. The implementation of this feature depends on the selected convex collision pipeline, see convex collisions for more details."""

    sleep: EnableDisable = EnableDisable.DISABLE
    """This flag enables sleeping. Disabling this flag when some trees are sleeping will wake them.

    !!! warning "Flag value at initialization time"
        Unlike any other flag, the sleep flag has an effect during mjData initialization (mj_makeData or mj_resetData). First, it must be set at initialization time in order for the sleep-init policy to take effect. Second, it must be set in order for static quantities to be computed. See implementation notes for more details.
    """

    diagexact: EnableDisable = EnableDisable.DISABLE
    """This flag enables computation of the exact diagonal of the constraint-space inertia matrix A = J M^-1 J^T, replacing the body-based approximation normally used. The exact diagonal is computed from the whitened Jacobian Y = J M^-1/2 as A_ii = ||Y_i||^2. This provides a more accurate impedance computation, which can improve solver quality for models with complex kinematic coupling. See Diagonal approximation for details on the approximation errors that this flag eliminates. The cost is one back-substitution with the Cholesky factor of the mass matrix per active constraint row; if dual solvers are used (PGS or dual NoSlip), the cost is negligible since Y is computed anyway. Consider enabling this flag when observing divergence or poor constraint quality, particularly in models with highly anisotropic body inertias or bodies operating far from the initial configuration `qpos0`.

    Under the `discrete` integrator, the exact diagonal is computed against the factored backbone of the effective metric `M_hat`; tendon, actuator and flex couplings are not included."""

    ipc: EnableDisable = Field(
        EnableDisable.DISABLE,
        deprecated="Flag.ipc is deprecated and MuJoCo will remove it in a future release. Set `ipc=True` on the contact of each IPC flex or flexcomp instead, such as `FlexContact(ipc=True)`.",
    )
    """**Deprecated** (will be removed in a future release; use per-flex `contact/ipc="true"` or `<default><flex><contact ipc="true"/></flex></default>` instead). When enabled, emits a compile warning and overrides `ipc="false"` on all supported flexes, activating the IPC contact mode of the `discrete` integrator model-wide; it is an error with any other integrator. It keeps contact multipliers in mjData across steps that no state specification covers, so mj_getState and mj_setState do not capture its full state and exact replay from a saved state is not supported. The mode solves its subproblems with a primal solver (`Newton` by default, or `CG`), so solver cannot be `PGS`, and it cannot be combined with the `fwdinv` or `sleep` flags. Every supported flex (`dim="2"` vertex or interpolated flexes, interpolated `dim="3"` flexes via their boundary shell, and positive-radius circular `dim="1"` flexes) with `ipc="true"` (or any supported flex when this deprecated flag is enabled) has its contact solved this way, while non-interpolated `dim="3"`, zero-radius 1D, and box-section 1D flexes stay native under the deprecated flag (setting `ipc="true"` on an unsupported flex, including via `<default><flex>` unless overridden with `ipc="false"`, is a compile error). Contacts between two supported IPC flexes, and between a supported IPC flex and a static plane, sphere, capsule, box or mesh (plus static cylinders, ellipsoids and SDFs for `dim >= 2`), are resolved by the mode and the collision pipeline does not generate them; contacts with moving bodies and with the other geom types keep their constraint rows. Static cylinders, ellipsoids and SDFs (both mesh octree SDFs and analytic plugin SDFs) are tested at flex vertices only without geom edge or corner features against flex faces, so thin rims or sharp ridges narrower than the flex mesh spacing can poke between vertices (refine the flex mesh or use a `rigid="true"` flex for sharp-edged concave housings). Broad-phase pruning for plugin SDFs assumes `||grad phi|| <= 2` (consistent with the SDF plugin gradient guideline). Pairs with combined `condim >= 3` carry isotropic lagged Coulomb sliding friction using the pair's first `friction` coefficient (regularized below `1e-3` m/s and evaluated from the normal load and slip velocity at the start of the step); on circular 1D DER rods this sliding friction also couples into the rod's explicit axial twist DOFs. `condim="1"` keeps a pair frictionless, and torsional and rolling contact friction (`condim="4"` or `"6"`) are not modeled. Supported `dim >= 2` flexes can also enable cohesive `adhesion` (with optional one-sided `adhesionside` on 2D shells) against static geoms and other flexes; static geoms with `geom/adhesion` participate in flex-geom adhesion as well. The usual collision filtering applies to the pairs the mode resolves: none with the `contact` flag disabled, the contype/conaffinity rule of contact selection between a flex and a geom or between two flexes, and each flex's `selfcollide` for its self-contact (for interpolated flexes, vertices in the same or neighboring lattice cells are excluded, matching the native pipeline). For self-colliding 1D flexes, rest edge lengths should be at least `2 * radius` (shorter segments start with non-adjacent edges inside the physical standoff and trigger a compile warning). For non-interpolated 1D and 2D flexes, free vertices cannot sit under a jointed body, and pinned vertices may ride a static body or a body reached through slide joints only; for interpolated flexes, lattice nodes (free or pinned) may ride a static body or a body reached through slide joints only. In all cases, points move on the straight segments the mode sweeps; a hinge, ball or free joint on that chain is an error. The mode assumes meter-scale models with millimeter-thick flexes: its detection band and convergence speed are fixed at 3 mm and 0.05 m/s, and its rest standoff is capped at 1 mm for `dim >= 2` flexes while pairs involving a 1D flex use the flex's physical radius. Flex contact is solved by a barrier-free augmented-Lagrangian outer loop around the discrete solve: each step minimizes an incremental potential subject to linearized contact constraints, carried as one-sided rows of the constraint solver whose multipliers are updated between solves, re-linearizing contact at trial positions, and every committed position update is verified intersection-free by continuous collision detection, so flex contact cannot tunnel. Rigid bodies are carried through the same position-level step with their contacts kept in the constraint solver, and a model without supported flexes takes that step as well. Supported for dim-2 flexes: a flex with edge equality constraints keeps its elasticity in the constraint solver, while elastic2d elasticity is integrated implicitly through the effective metric. Under this flag the constraint stage of mj_forward is skipped for a model with a supported flex: after mj_forward, `mjData.qacc` holds the free-flight acceleration and the acceleration-stage sensors are computed from it. The step recomputes those sensors from its own acceleration and constraint force before it commits, so after mj_step they read as under the plain `discrete` integrator; a user or plugin sensor at the acceleration stage is evaluated twice per step. Inverse dynamics is not supported."""

    speculative: EnableDisable = EnableDisable.DISABLE
    """This flag enables speculative contacts for fast-moving convex geoms, adding contacts before impact to prevent tunneling through thin obstacles within a single timestep. See speculative contacts for more details."""

    primalnoslip: EnableDisable = EnableDisable.DISABLE
    """This flag runs NoSlip inside the Newton or CG solver instead of as a dual PGS post-processing pass. This is faster on contact-rich models (about 2x faster on the Roman arch example model), because the dual matrix `AR` is not built, and it solves normal forces together with friction instead of holding them fixed. Under the `discrete` integrator it uses the full metric, including coupled tendons, actuators and flexes, where the default NoSlip uses an approximation. It also covers capstan friction, to which the default NoSlip does not apply. The flag has no effect if `noslip_iterations` is 0 or the solver is PGS.

    With the flag set, `noslip_iterations` is the maximum number of passes, each a warm-started solve of the full problem (1 to 5 are typical), rather than the number of PGS sweeps; `noslip_tolerance` is the threshold on the change of the shift on active friction dimensions between passes; and `iterations` caps the total solver iterations over all passes. Sliding contacts are part of the loop: with elliptic cones their normal force no longer depends on `impratio`, and with pyramidal cones the dependence is reduced rather than removed. Convergence of the passes is not reported: `mjData.solver` holds the statistics of the inner solves only, so check the residual slip when choosing the number of passes.

    The flag is off by default because the default NoSlip holds some constraints better:

    - Torsional and rolling friction (`condim` 4 or 6) with small coefficients, including the defaults, are not held with the flag set, with either elliptic or pyramidal cones. With elliptic cones the default NoSlip holds them in one sweep.
    - `frictionloss` and soft constraints in general need more passes: each pass leaves a fraction `1 - d` of the remaining slip of an uncoupled row, where `d` is the impedance (0.1 at the default solimp). The default NoSlip is exact in one sweep on such a row.

    The flag is not implemented in MJX, and in MuJoCo Warp it is slower than the default NoSlip on very small models, with the CG solver, and with Newton and elliptic cones at large batch sizes. See NoSlip for details."""
