# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The types, enums and literal values used across the package."""

from __future__ import annotations

import importlib.util
import inspect
import os
import re
from collections.abc import Callable
from enum import IntEnum, StrEnum, unique
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Literal,
    NewType,
)

import numpy as np
from numpydantic import NDArray, Shape
from numpydantic.dtype import Float
from pydantic import Field

from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.utils import is_empty_list

__all__ = [
    "ActuatorControlLimited",
    "ActuatorForceLimited",
    "ActuatorGroup",
    "ActuatorLimited",
    "ActuatorName",
    "Align",
    "Angle",
    "AudioSamples",
    "BiasType",
    "BodyName",
    "CameraName",
    "CameraOutput",
    "CameraProjection",
    "ColorSpace",
    "Cone",
    "Conflict",
    "ContactExcludeName",
    "ContactPairName",
    "Coordinate",
    "DeformableSkinName",
    "DynType",
    "EdgeEquality",
    "EnableDisable",
    "EqualityName",
    "EulerSeq",
    "FlexCompDOF",
    "FlexCompType",
    "FlexName",
    "FlexSection",
    "FluidShape",
    "FrameName",
    "FrameScaling",
    "FrictionMix",
    "Fuse",
    "GainType",
    "GeomGroup",
    "GeomName",
    "GeomType",
    "GridLayoutStr",
    "HFieldName",
    "HeadlightActive",
    "Inertia",
    "InertiaFromGeom",
    "InertiaGroupRange",
    "InstanceName",
    "Integrator",
    "Jacobian",
    "JointLimited",
    "JointName",
    "JointType",
    "KeyName",
    "KinematicChild",
    "LayerRole",
    "LengthRangeMode",
    "LightName",
    "LightType",
    "Mark",
    "Mat2",
    "Mat3",
    "Mat4",
    "Mat5",
    "Mat6",
    "Mat7",
    "Mat9",
    "MatN",
    "MaterialName",
    "MeshName",
    "ModelName",
    "NumericName",
    "PartialVec2",
    "PartialVec3",
    "PartialVec5",
    "PartialVec6",
    "Passthrough",
    "PluginName",
    "ProximityType",
    "RangefinderData",
    "Sampler",
    "SearchModel",
    "SensorAttachableName",
    "SensorInterp",
    "SensorName",
    "SensorObjectType",
    "SignalCategory",
    "Simple",
    "SiteName",
    "Sleep",
    "Solver",
    "SolverMix",
    "StudioGraphics",
    "TendonLimited",
    "TendonName",
    "TextName",
    "TextureBuiltInType",
    "TextureEmbed",
    "TextureName",
    "TextureType",
    "TrackingMode",
    "TupleName",
    "Vec2",
    "Vec3",
    "Vec4",
    "Vec5",
    "Vec6",
    "Vec7",
    "Vec9",
    "VecN",
    "VecNInt",
]

logger = get_logger(__name__)

MeshName = NewType("MeshName", str)
"""Alias of string. Used to type hint a field is the name of a Mesh."""

HFieldName = NewType("HFieldName", str)
"""Alias of string. Used to type hint a field is the name of an HField."""

MaterialName = NewType("MaterialName", str)
"""Alias of string. Used to type hint a field is the name of a Material."""

TextureName = NewType("TextureName", str)
"""Alias of string. Used to type hint a field is the name of a Texture."""

ModelName = NewType("ModelName", str)
"""Alias of string. Used to type hint a field is the name of a Model."""

BodyName = NewType("BodyName", str)
"""Alias of string. Used to type hint a field is the name of a Body."""

JointName = NewType("JointName", str)
"""Alias of string. Used to type hint a field is the name of a Joint."""

GeomName = NewType("GeomName", str)
"""Alias of string. Used to type hint a field is the name of a Geom."""

SiteName = NewType("SiteName", str)
"""Alias of string. Used to type hint a field is the name of a Site."""

CameraName = NewType("CameraName", str)
"""Alias of string. Used to type hint a field is the name of a Camera."""

LightName = NewType("LightName", str)
"""Alias of string. Used to type hint a field is the name of a Light."""

FrameName = NewType("FrameName", str)
"""Alias of string. Used to type hint a field is the name of a Frame."""

KinematicChild = Literal[
    "inertial",
    "joints",
    "freejoints",
    "geoms",
    "sites",
    "cameras",
    "lights",
    "flexcomps",
    "plugins",
    "attaches",
    "frames",
    "bodies",
    "replicates",
]
"""The fields of a body, frame, or replicate that hold its children."""

ContactPairName = NewType("ContactPairName", str)
"""Alias of string. Used to type hint a field is the name of a contact Pair."""

ContactExcludeName = NewType("ContactExcludeName", str)
"""Alias of string. Used to type hint a field is the name of a contact Exclude."""

DeformableSkinName = NewType("DeformableSkinName", str)
"""Alias of string. Used to type hint a field is the name of a DeformableSkin."""

FlexName = NewType("FlexName", str)
"""Alias of string. Used to type hint a field is the name of a DeformableFlex."""

EqualityName = NewType("EqualityName", str)
"""Alias of string. Used to type hint a field is the name of an Eqaulity."""

TendonName = NewType("TendonName", str)
"""Alias of string. Used to type hint a field is the name of a Tendon."""

ActuatorName = NewType("ActuatorName", str)
"""Alias of string. Used to type hint a field is the name of an Actuator."""

PluginName = NewType("PluginName", str)
"""Alias of string. Used to type hint a field is the name of a Plugin."""

InstanceName = NewType("InstanceName", str)
"""Alias of string. Used to type hint a field is the name of a plugin Instance."""

SensorName = NewType("SensorName", str)
"""Alias of string. Used to type hint a field is the name of a Sensor."""

KeyName = NewType("KeyName", str)
"""Alias of string. Used to type hint a field is the name of a Key."""

NumericName = NewType("NumericName", str)
"""Alias of string. Used to type hint a field is the name of a custom numeric."""

TextName = NewType("TextName", str)
"""Alias of string. Used to type hint a field is the name of a custom text."""

TupleName = NewType("TupleName", str)
"""Alias of string. Used to type hint a field is the name of a custom tuple."""

SensorAttachableName = BodyName | GeomName | SiteName | CameraName
"""Alias of names which can have a sensor attached to them."""

Name = (
    MeshName
    | HFieldName
    | MaterialName
    | TextureName
    | ModelName
    | BodyName
    | JointName
    | GeomName
    | SiteName
    | CameraName
    | LightName
    | FrameName
    | ContactPairName
    | ContactExcludeName
    | DeformableSkinName
    | FlexName
    | EqualityName
    | TendonName
    | ActuatorName
    | PluginName
    | InstanceName
    | SensorName
    | KeyName
    | NumericName
    | TextName
    | TupleName
)
"""Alias of any name."""

ActuatorGroup = Annotated[int, Field(ge=0, le=30)]
"""An integer representing an actuator group index. Must be between 0 and 30 inclusive."""

GeomGroup = Annotated[int, Field(ge=0, le=30)]
"""An integer representing a geom group index. Must be between 0 and 30 inclusive."""

InertiaGroupRange = tuple[GeomGroup, GeomGroup]
"""A tuple specifying the inclusive range of geom groups used for inertia computation."""

GridLayoutStr = Annotated[
    str,
    Field(
        pattern=r"^[\.RLUDFB]+$",
        description="String which may only use `'.'`, `'R'`, `'L'`, `'U'`, `'D'`, `'F'`, and `'B'`",
    ),
]
"""A string used for texture grid layout. May only include `'.'`, `'R'`, `'L'`, `'U'`, `'D'`, `'F'`, and `'B'`."""

if TYPE_CHECKING:
    type _VecBase = np.ndarray

    type Vec2 = _VecBase
    """A 2-element numeric array."""

    type Vec3 = _VecBase
    """A 3-element numeric array, often used for positions or directions."""

    type Vec4 = _VecBase
    """A 4-element numeric array, often used for RGBA colors or quaternions."""

    type Vec5 = _VecBase
    """A 5-element numeric array."""

    type Vec6 = _VecBase
    """A 6-element numeric array."""

    type Vec7 = _VecBase
    """A 7-element numeric array."""

    type Vec9 = _VecBase
    """A 9-element numeric array."""

    type VecN = _VecBase
    """An N-element numeric array of arbitrary length."""

    type VecNInt = _VecBase
    """An N-element integer array of arbitrary length, such as vertex ids."""

    type PartialVec2 = _VecBase
    """One or two numbers, for an attribute where MuJoCo fills what is left out."""

    type PartialVec3 = _VecBase
    """Up to three numbers, for an attribute where MuJoCo fills what is left out."""

    type PartialVec5 = _VecBase
    """Up to five numbers, for an attribute where MuJoCo fills what is left out."""

    type PartialVec6 = _VecBase
    """Up to six numbers, for an attribute where MuJoCo fills what is left out."""

    type Mat2 = _VecBase
    """A 2x2 numeric matrix."""

    type Mat3 = _VecBase
    """A 3x3 numeric matrix, often used for rotation matrices or inertia tensors."""

    type Mat4 = _VecBase
    """A 4x4 numeric matrix."""

    type Mat5 = _VecBase
    """A 5x5 numeric matrix."""

    type Mat6 = _VecBase
    """A 6x6 numeric matrix."""

    type Mat7 = _VecBase
    """A 7x7 numeric matrix."""

    type Mat9 = _VecBase
    """A 9x9 numeric matrix."""

    type MatN = _VecBase
    """An NxN numeric matrix of arbitrary length."""

    type AudioSamples = _VecBase
    """Float audio samples of any precision, shaped `(samples,)` for mono or `(samples, 2)` for stereo."""
else:
    Vec2 = Annotated[NDArray[Shape["2"], float | int], ...]
    Vec3 = Annotated[NDArray[Shape["3"], float | int], ...]
    Vec4 = Annotated[NDArray[Shape["4"], float | int], ...]
    Vec5 = Annotated[NDArray[Shape["5"], float | int], ...]
    Vec6 = Annotated[NDArray[Shape["6"], float | int], ...]
    Vec7 = Annotated[NDArray[Shape["7"], float | int], ...]
    Vec9 = Annotated[NDArray[Shape["9"], float | int], ...]
    VecN = Annotated[NDArray[Shape["*"], float | int], ...]  # noqa: F722
    VecNInt = Annotated[NDArray[Shape["*"], int], ...]  # noqa: F722

    PartialVec2 = Annotated[NDArray[Shape["1-2"], float | int], ...]
    PartialVec3 = Annotated[NDArray[Shape["1-3"], float | int], ...]
    PartialVec5 = Annotated[NDArray[Shape["1-5"], float | int], ...]
    PartialVec6 = Annotated[NDArray[Shape["1-6"], float | int], ...]

    Mat2 = Annotated[NDArray[Shape["2, 2"], float | int], ...]
    Mat3 = Annotated[NDArray[Shape["3, 3"], float | int], ...]
    Mat4 = Annotated[NDArray[Shape["4, 4"], float | int], ...]
    Mat5 = Annotated[NDArray[Shape["5, 5"], float | int], ...]
    Mat6 = Annotated[NDArray[Shape["6, 6"], float | int], ...]
    Mat7 = Annotated[NDArray[Shape["7, 7"], float | int], ...]
    Mat9 = Annotated[NDArray[Shape["9, 9"], float | int], ...]
    MatN = Annotated[NDArray[Shape["*, *"], float | int], ...]  # noqa: F722

    AudioSamples = NDArray[Shape["*"], Float] | NDArray[Shape["*, 1-2"], Float]


def empty_list_field() -> Any:
    return Field(default_factory=list, exclude_if=is_empty_list)


class SignalCategory(StrEnum):
    """The top level group of a recorded signal."""

    BODIES = "Bodies"
    """Signals of bodies."""
    SITES = "Sites"
    """Signals of sites."""
    LOADS = "Loads"
    """Signals of loads."""
    JOINTS = "Joints"
    """Signals of joints."""
    SENSORS = "Sensors"
    """Signals of sensors."""
    GEOMS = "Geoms"
    """Signals of geoms."""
    ACTUATORS = "Actuators"
    """Signals of actuators."""
    TENDONS = "Tendons"
    """Signals of tendons."""
    CAMERAS = "Cameras"
    """Signals of cameras."""
    LIGHTS = "Lights"
    """Signals of lights."""
    CONSTRAINTS = "Constraints"
    """Signals of equality constraints."""
    PLUGINS = "Plugins"
    """Signals of plugins."""
    DEFORMABLES = "Deformables"
    """Signals of deformable objects."""
    PROXIMITIES = "Proximities"
    """Signals of proximity measurements."""
    REQUIREMENTS = "Requirements"
    """Results of requirements and metrics."""
    CUSTOM = "Custom"
    """Signals that a runtime records itself."""
    LAB = "Lab"
    """Signals computed by a Signal Lab graph."""


class EulerSeq(StrEnum):
    """Euler rotation sequences.

    - Lowercase letters denote intrinsic rotations (about the rotating frame).
    - Uppercase letters denote extrinsic rotations (about the fixed parent frame).
    """

    # Intrinsic Tait-Bryan
    xyz = "xyz"
    """Intrinsic Tait-Bryan xyz sequence."""
    xzy = "xzy"
    """Intrinsic Tait-Bryan xzy sequence."""
    yxz = "yxz"
    """Intrinsic Tait-Bryan yxz sequence."""
    yzx = "yzx"
    """Intrinsic Tait-Bryan yzx sequence."""
    zxy = "zxy"
    """Intrinsic Tait-Bryan zxy sequence."""
    zyx = "zyx"
    """Intrinsic Tait-Bryan zyx sequence."""

    # Intrinsic Proper Euler
    xyx = "xyx"
    """Intrinsic proper Euler xyx sequence."""
    xzx = "xzx"
    """Intrinsic proper Euler xzx sequence."""
    yxy = "yxy"
    """Intrinsic proper Euler yxy sequence."""
    yzy = "yzy"
    """Intrinsic proper Euler yzy sequence."""
    zxz = "zxz"
    """Intrinsic proper Euler zxz sequence."""
    zyz = "zyz"
    """Intrinsic proper Euler zyz sequence."""

    # the extrinsic members differ from the intrinsic ones only by case, as in MuJoCo's eulerseq, which the scanner
    # takes for a naming mistake (S1845). renaming them would break users' code

    # Extrinsic Tait-Bryan
    XYZ = "XYZ"  # NOSONAR(S1845)
    """Extrinsic Tait-Bryan XYZ sequence"""
    XZY = "XZY"  # NOSONAR(S1845)
    """Extrinsic Tait-Bryan XZY sequence"""
    YXZ = "YXZ"  # NOSONAR(S1845)
    """Extrinsic Tait-Bryan YXZ sequence"""
    YZX = "YZX"  # NOSONAR(S1845)
    """Extrinsic Tait-Bryan YZX sequence"""
    ZXY = "ZXY"  # NOSONAR(S1845)
    """Extrinsic Tait-Bryan ZXY sequence"""
    ZYX = "ZYX"  # NOSONAR(S1845)
    """Extrinsic Tait-Bryan ZYX sequence"""

    # Extrinsic Proper Euler
    XYX = "XYX"  # NOSONAR(S1845)
    """Extrinsic proper Euler XYX"""
    XZX = "XZX"  # NOSONAR(S1845)
    """Extrinsic proper Euler XZX"""
    YXY = "YXY"  # NOSONAR(S1845)
    """Extrinsic proper Euler YXY"""
    YZY = "YZY"  # NOSONAR(S1845)
    """Extrinsic proper Euler YZY"""
    ZXZ = "ZXZ"  # NOSONAR(S1845)
    """Extrinsic proper Euler ZXZ"""
    ZYZ = "ZYZ"  # NOSONAR(S1845)
    """Extrinsic proper Euler ZYZ"""


class LayerRole(StrEnum):
    """Role of the texture.

    The valid values, expected number of channels, and the role semantics are:
    """

    RGB = "rgb"
    """3 channels. base color / albedo [red, green, blue]."""

    NORMAL = "normal"
    """3 channels. bump map (surface normals)."""

    OCCLUSION = "occlusion"
    """1 channel. ambient occlusion."""

    ROUGHNESS = "roughness"
    """1 channel. roughness."""

    METALLIC = "metallic"
    """1 channel. metallicity."""

    OPACITY = "opacity"
    """1 channel. opacity (alpha channel)."""

    EMISSIVE = "emissive"
    """4 channels. RGB light emmision intensity, exposure weight in 4th channel."""

    ORM = "orm"
    """3 channels. packed 3 channel [occlusion, roughness, metallic]."""

    RGBA = "rgba"
    """4 channels. packed 4 channel [red, green, blue, alpha]."""


class UserInterface(StrEnum):
    """Which viewer `mujoco-mojo reloaded` shows the model in. The terminal UI that controls the session is the same for all of them."""

    OPENGL = "opengl"
    """The classic MuJoCo viewer, a native window drawn with OpenGL. Requires X11 forwarding over SSH, but is ideal for local development."""

    STUDIO = "studio"
    """A native MuJoCo Studio window."""

    WEB = "web"
    """MuJoCo Studio in a browser, served from the machine running Reloaded, so it works over SSH and without a display."""


class StudioGraphics(StrEnum):
    """How the native MuJoCo Studio window is drawn. These are Studio's own `--gfx` modes, and they do not apply to the browser viewer."""

    DEFAULT = "default"
    """Studio's own choice."""

    OPENGL = "opengl"
    """OpenGL, drawn by the machine's graphics driver."""

    OPENGL_SOFTWARE = "opengl_software"
    """OpenGL, drawn by the processor. Use this where the display only has software OpenGL, such as a remote desktop, and the default mode fails to draw."""

    VULKAN = "vulkan"
    """Vulkan, drawn by the machine's graphics driver."""

    VULKAN_SOFTWARE = "vulkan_software"
    """Vulkan, drawn by the processor."""


class SearchModel(StrEnum):
    """The embedding model that ranks searches of the docs and the Python API by meaning."""

    GRANITE = "granite-embedding-small-english-r2"
    """IBM Granite, recommended. About 200 MB, Apache 2.0."""

    ARCTIC_S = "snowflake-arctic-embed-s"
    """Snowflake Arctic, small. About 130 MB, Apache 2.0."""

    ARCTIC_XS = "snowflake-arctic-embed-xs"
    """Snowflake Arctic, extra small and the least accurate. About 90 MB, Apache 2.0."""

    NOMIC = "nomic-embed-text-v1.5"
    """Nomic Embed, which is slow to index. About 140 MB, Apache 2.0."""

    EMBEDDING_GEMMA = "embeddinggemma-300m"
    """Google EmbeddingGemma, large and slower. About 1.3 GB, under Google's Gemma terms of use."""

    FOLDER = "folder"
    """Your own ONNX model, in the folder that `sensai.search_folder` names. It runs on your machine."""

    PROVIDER = "provider"
    """Your own choice of model from a provider, such as Ollama or OpenAI, set up in `sensai.search_provider`. Searches and the docs are sent to it."""

    NONE = "none"
    """No model: searches match words, and nothing is downloaded."""


class Direction(StrEnum):
    """Which way is better. It is an optimization's goal for its score in `mujoco-mojo run optimization`, and the way a metric declares as better with `direction`, which the Dojo compares metrics by."""

    MINIMIZE = "minimize"
    """Lower is better. An optimization searches for design parameters that minimize the objective score, and the Dojo treats a metric's lowest values as its best."""

    MAXIMIZE = "maximize"
    """Higher is better. An optimization searches for design parameters that maximize the objective score, and the Dojo treats a metric's highest values as its best."""


class Sampler(StrEnum):
    """Optuna search algorithm for `mujoco-mojo run optimization`."""

    TPE = "tpe"
    """Tree-structured Parzen Estimator. Optuna's default, and generally the best choice for noisy physics simulations."""

    CMAES = "cmaes"
    """Covariance Matrix Adaptation Evolution Strategy - a robust evolutionary algorithm for continuous parameters."""

    RANDOM = "random"
    """Uniform random sampling. A useful baseline for comparison."""

    NSGAII = "nsgaii"
    """Genetic algorithm suited to multi-objective optimization."""

    NSGAIII = "nsgaiii"
    """Built for 3+ objectives, but also works as a robust single-objective genetic algorithm."""

    QMC = "qmc"
    """Quasi-Monte Carlo sampling. Low-discrepancy sequences for even coverage of the design space."""

    GP = "gp"
    """Gaussian Process. Best for very expensive simulations where only a few dozen trials are affordable."""

    BRUTE = "brute"
    """Exhaustive grid search over the entire space. Does not support a random seed."""

    @property
    def is_generational(self) -> bool:
        """Whether the sampler proposes its candidates in generations, which take a population size and which the Dojo can chart. A new generational sampler is added to this list."""
        return self in (Sampler.CMAES, Sampler.NSGAII, Sampler.NSGAIII)


class SortMode(StrEnum):
    """How the Dojo file-explorer trees (saved profiles, saved labs) are sorted."""

    NAME = "name"
    """Alphabetical by name."""

    MODIFIED = "modified"
    """By last-modified time."""


class SortDirection(StrEnum):
    """Sort direction paired with a `SortMode`."""

    ASC = "asc"
    """Ascending."""

    DESC = "desc"
    """Descending."""


class GeomType(StrEnum):
    """Enumeration of supported geometric types in MuJoCo."""

    PLANE = "plane"
    """Plane which is infinite for collision detection purposes."""

    HFIELD = "hfield"
    """Height field geom."""

    SPHERE = "sphere"
    """Sphere geom."""

    CAPSULE = "capsule"
    """A capsule, which is a cylinder capped with two half-spheres."""

    ELLIPSOID = "ellipsoid"
    """Ellipoid geom."""

    CYLINDER = "cylinder"
    """Cylinder geom."""
    BOX = "box"
    """Box geom."""

    MESH = "mesh"
    """Mesh geom."""

    SDF = "sdf"
    """Signed distance field (SDF, also referred to as signed distance function)."""


class Integrator(StrEnum):
    """Enumeration of simulation integrators."""

    EULER = "Euler"
    """Semi-implicit with implicit joint damping (Euler).

    For this method, D only includes derivatives of joint damping. Note that in this case D is diagonal and Mhat is symmetric, so LT L decomposition (a variant of Cholesky) can be used. This factorization is stored mjData.qLD. If the model has no joint damping or the eulerdamp disable-flag is set, implicit damping is disabled and the semi-implicit update (3) is used, rather than (6), avoiding the additional factorization of Mhat (additional because M is already factorized for the acceleration update (5))."""

    RK4 = "RK4"
    """4th-order Runge-Kutta (RK4).

    One advantage of our continuous-time formulation is that we can use higher order integrators such as Runge-Kutta or multistep methods. The only such integrator currently implemented is the fixed-step 4th-order Runge-Kutta method, though users can easily implement other integrators by calling mj_forward and integrating accelerations themselves. We have observed that for energy-conserving systems (example), RK4 is qualitatively better than the single-step methods, both in terms of stability and accuracy, even when the timestep is decreased by a factor of 4 (so the computational effort is identical). In the presence of large velocity- dependent forces, if the chosen single-step method integrates those forces implicitly, single-step methods can be significantly more stable than RK4.
    """
    IMPLICIT = "implicit"
    """Implicit-in-velocity (implicit).

    For this method, D includes derivatives of all forces except the constraint forces JTf(v). These are currently ignored since even though computing them is possible, it is complicated, and numerical tests show that including them does not confer much benefit. That said, analytical derivatives of constraint forces are planned for a future version. Additionally, we restrict D to have the same sparsity pattern as M, for computational efficiency. This restriction will exclude damping in tendons which connect bodies that are on different branches of the kinematic tree. Since D is not symmetric, we cannot use Cholesky factorization, but because D and M have the same sparsity pattern corresponding to the topology of the kinematic tree, reverse-order LU factorization of Mhat is guaranteed to have no fill-in. This factorization is stored mjData.qLU.
    """

    IMPLICITFAST = "implicitfast"
    """Fast implicit-in-velocity (implicitfast).

    For this method, D includes derivatives of all forces used in the implicit method, with the exception of the centripetal and Coriolis forces c(v) computed by the RNE algorithm. Additionally, it is symmetrized D←(D+DT)/2. One reason for dropping the RNE derivatives is that they are the most expensive to compute. Second, these forces change rapidly only at high rotational velocities of complex pendula and spinning bodies, scenarios which are not common and already well-handled by the Runge-Kutta integrator (see below). Because the RNE derivatives are also the main source of asymmetry of D, by dropping them and symmetrizing, we can use the faster LTL rather than LU decomposition.
    """

    DISCRETE = "discrete"
    """The integrators above preserve MuJoCo's continuous-time contract: forward dynamics compute the instantaneous acceleration, and integration is a separate stage which advances the state. This integrator gives up that separation, in the tradition of the velocity-stepping schemes: the constraint solve and the implicit update are one operation whose solution is the step itself, so integration is trivial and the additional factorization of `Mhat` performed by the integrators above (stored in `mjData.qH` or `mjData.qLU`) is not needed. The solver minimizes the same convex Gauss-principle objective, but in the effective metric `Mhat = M + hD + h^2K * M`, where `D` and `K` denote positive damping and stiffness matrices: the negated derivatives of the smooth forces, restricted to terms which keep `Mhat` positive definite. Constraint forces are therefore computed against the same effective inertia which performs the velocity update.

    The constraint rows are treated implicitly in the same way: each row's solref spring-damper is evaluated at the end of the step and folded into the row's impedance and reference. Constraint rows are then stable for any solref at any timestep. A contact or limit row whose spring is stiffer than the timestep can resolve (`timeconst * dampratio < h`) would however rebound on impact, so under this integrator the refsafe flag replaces such rows by the resolved row: the stiffest zero-restitution spring for the timestep at the authored damping ratio. Rows with `timeconst * dampratio >= h` and equality rows are left as authored; with refsafe disabled, every row is honored and timeconst -> 0 approaches the rigid-constraint limit (the violation is removed in one step) rather than an instability. The row's effective impedance is capped at the maximum impedance `mjMAXIMP`, which keeps the constraint weights well-conditioned. The cost is extra damping of the constraint response, growing with h/timeconsth/timeconst; the specified damping ratio is recovered as h -> 0.

    The `h^2 * K` term makes `discrete` the only integrator which is implicit in position: joint, tendon and flex stiffness and actuator position feedback are stable at timesteps far beyond the explicit stability limit `h ~< 2 / omega_max`, where `omega_max` is the highest natural frequency in the model. The terms entering `D` and `K` are: joint damping and stiffness, tendon damping and stiffness, actuator gains (clamped to the stabilizing sign), flex elasticity and damping, and the dissipative drag component of fluid forces. Terms which fit inside the sparsity pattern of `M` (the joint diagonals, the fluid drag blocks) join its tree-structured factorization with no fill-in and add no cost to the solve; the couplings introduced by tendon, actuator and flex terms are applied matrix-free inside the iterative solvers. This split determines solver support: CG is matrix-free and requires only products with `Mhat`, and Newton merges the metric directly into its Hessian, while the dual `PGS` and noslip solvers require an explicit factorization.

    Under PGS, tendon and actuator terms are therefore excluded from the metric and their forces integrate explicitly, like the sparsity-pattern restriction of `implicit` above. Noslip post-processing under a primal solver splits the metric: the main solve runs in the full `Mhat`, while the post-pass consumes the factored part alone as an approximation. Flex terms, which are too stiff to integrate explicitly, raise an error. The Coriolis and centripetal derivatives are excluded — they cannot enter a positive-definite metric — so gyroscopically-dominated mechanisms are better served by `implicit`; standalone free bodies receive the same local gyroscopic treatment as `implicitfast`.

    Under this integrator forward dynamics computes the discrete step map: `mjData.qacc` holds the velocity difference `(v+ - v) / h` rather than the continuous-time acceleration, so the same state yields a different `qacc` under a different timestep; as h -> 0 it converges to the continuous acceleration. Acceleration-stage sensors (accelerometer, force/torque) report this finite-difference acceleration, which is what a physical sensor averaging over one timestep measures. Inverse dynamics inverts the same relation, so the fwdinv consistency check remains meaningful and invdiscrete is implied. Because `qacc` is the step, derivatives of forward dynamics are derivatives of the discrete transition, with no discretization gap for gradient-based methods."""


class Cone(StrEnum):
    """Cone types used in collision/contact modeling."""

    PYRAMIDAL = "pyramidal"
    """Sometimes make the solver faster and more robust."""

    ELLIPTIC = "elliptic"
    """Better model of the physical reality."""


class Jacobian(StrEnum):
    """Jacobian computation methods."""

    DENSE = "dense"
    """Dense jacobian."""

    SPARSE = "sparse"
    """Sparse jacobian."""

    AUTO = "auto"
    """Resolves to dense when the number of degrees of freedom is up to 60, and sparse over 60."""


class FrictionMix(StrEnum):
    """Rule used to combine the friction coefficients of two colliding geoms or flexes with equal priority."""

    MAX = "max"
    """Element-wise maximum `max(f1,f2)`."""

    GEOMETRIC = "geometric"
    """Element-wise geometric mean `(f1 * f2) ** 0.5`."""

    MIN = "min"
    """Element-wise minimum `min(f1,f2)`."""


class SolverMix(StrEnum):
    """Rule used to combine the solref and solimp parameters of two colliding geoms or flexes with equal priority, and of contact pairs that leave them undefined."""

    AVERAGE = "average"
    """Legacy element-wise arithmetic average for standard solref and solimp, and element-wise minimum for direct or mixed-format solref."""

    SERIES = "series"
    """Viscoelastic series compliance (softer surface dominates). Unifies standard and direct solref in `(k,b)` space, combines stiffness via the harmonic mean, weights the damping ratio by each surface's share of strain energy, averages deformation compliance `R` (equivalently the harmonic mean of `d0,dw`, preserving smooth `d0=0` contact onset), and averages the sigmoid shape parameters (`widthwidth`, `midpointmidpoint`, `powerpower`) arithmetically."""


class TendonRef(StrEnum):
    """This attribute selects the reference tension that the scalar force of the tendon sets; friction determines the tensions around it."""

    MEAN = "mean"
    """The average tension over the length of the tendon, not counting turns wound on a spool, which is unchanged when the path is reversed."""

    FIRST = "first"
    """The tension at the start of the path."""

    LAST = "last"
    """The tension at the end of the path."""


class AdhesionSide(StrEnum):
    """Sticky face selector for 2D IPC flex adhesion."""

    BOTH = "both"
    """Makes both faces sticky."""

    POS = "pos"
    """Makes the `+n` winding face sticky."""

    NEG = "neg"
    """Makes the `-n` face sticky."""


class Solver(StrEnum):
    """Solver algorithms for constraint resolution."""

    PGS = "PGS"
    """Projected Gauss-Seidel method.

    This is the most common algorithm used in physics simulators, and used to be the default in MuJoCo, until we developed the Newton method which appears to be better in every way. PGS uses the dual formulation. Unlike gradient-based methods which improve the solution along oblique directions, Gauss-Seidel works on one scalar component at a time, and sets it to its optimal value given the current values of all other components. One sweep of PGS has the computational complexity of one matrix-vector multiplication (although the constants are larger). It has first-order convergence but nevertheless makes rapid progress in a few iterations."""

    CG = "CG"
    """Conjugate gradient method.

    This algorithm uses the non-linear conjugate gradient method with the Polak-Ribiere-Plus formula. Line-search is exact, using Newton's method in one dimension, with analytical second derivatives.
    """

    NEWTON = "Newton"
    """Newton's method.

    This algorithm implements the exact Newton method, with analytical second-order derivatives and Cholesky factorization of the Hessian. The line-search is the same as in the CG method. It is the default solver.
    """


class EnableDisable(StrEnum):
    """Enable or disable a feature."""

    ENABLE = "enable"
    """Enable the feature."""

    DISABLE = "disable"
    """Disable the feature."""


class Coordinate(StrEnum):
    """In previous versions, this attribute could be used to specify whether frame positions and orientations are expressed in local or global coordinates, but the "global" option has since been removed, and will cause an error to be generated. In order to convert older models which used the "global" option, load and save them in MuJoCo 2.3.3 or older."""

    LOCAL = "local"
    """Relative to the parent's frame."""
    GLOBAL = "global"
    """Relative to the world frame."""


class Angle(StrEnum):
    """This attribute specifies whether the angles in the MJCF model are expressed in units of degrees or radians. The compiler converts degrees into radians, and mjModel always uses radians. For URDF models the parser sets this attribute to "radian" internally, regardless of the XML setting."""

    RADIAN = "radian"
    """Angles in radians."""
    DEGREE = "degree"
    """Angles in degrees."""


class InertiaFromGeom(StrEnum):
    """This attribute controls the automatic inference of body masses and inertias from geoms attached to the body."""

    FALSE = "false"
    """No automatic inference is performed. In that case each body must have explicitly defined mass and inertia with the inertial element, or else a compile error will be generated."""

    TRUE = "true"
    """The mass and inertia of each body will be inferred from the geoms attached to it, overriding any values specified with the inertial element."""

    AUTO = "auto"
    """Masses and inertias are inferred automatically only when the inertial element is missing in the body definition."""


class LengthRangeMode(StrEnum):
    """Determines the type of actuators to which length range computation is applied."""

    NONE = "none"
    """Disables this functionality."""

    MUSCLE = "muscle"
    """Applies to actuators whose gaintype or biastype is set to `muscle`"""

    MUSCLEUSER = "muscleuser"
    """Applies to actuators whose gaintype or biastype is set to either `muscle` or `user`."""

    ALL = "all"
    """Applies to all actuators."""


class DynType(StrEnum):
    """Activation dynamics type of actuators."""

    NONE = "none"
    """No internal state"""

    INTEGRATOR = "integrator"
    """act_dot = ctrl"""

    FILTER = "filter"
    """act_dot = (ctrl - act) / dynprm[0]"""

    FILTEREXACT = "filterexact"
    """Like filter but with exact integration"""

    PID = "pid"
    """act_dot = position error; see pid"""

    DCMOTOR = "dcmotor"
    """DC motor electrical dynamics, see dcmotor"""

    MUSCLE = "muscle"
    """act_dot = mju_muscleDynamics(...)"""

    USER = "user"
    """act_dot = mjcb_act_dyn(...)"""


class GainType(StrEnum):
    """Gain type of actuators."""

    FIXED = "fixed"
    """gain_term = gainprm[0]"""

    AFFINE = "affine"
    """gain_term = gain_prm[0] + gain_prm[1] * length + gain_prm[2] * velocity"""

    MUSCLE = "muscle"
    """gain_term = mju_muscleGain(...)"""

    DCMOTOR = "dcmotor"
    """DC motor gain (K or K/R), see dcmotor."""

    PID = "pid"
    """gain_term = gainprm[0] (ki), applied to act (the integrated position error), for the pid actuator."""

    SO3 = "so3"
    """gain_term = gainprm[0] (kp), applied to the geodesic orientation error log(q^-1 q_target), for SO(3) transmissions."""

    USER = "user"
    """gain_term = mjcb_act_gain(...)"""


class BiasType(StrEnum):
    """Bias type of actuators."""

    NONE = "none"
    """bias_term = 0"""

    AFFINE = "affine"
    """bias_term = biasprm[0] + biasprm[1]*length + biasprm[2]*velocity"""

    MUSCLE = "muscle"
    """bias_term = mju_muscleBias(...)"""

    DCMOTOR = "dcmotor"
    """DC motor bias: back-EMF, cogging, LuGre friction, see dcmotor."""

    SO3 = "so3"
    """bias_term = biasprm[1]*log(q^-1 q_target) + biasprm[2]*omega, the geodesic analog of the affine bias for SO(3) transmissions."""

    USER = "user"
    """bias_term = mjcb_act_bias(...)"""


class Inertia(StrEnum):
    """This attribute controls how the mesh is used when mass and inertia are inferred from geometry. The current default value legacy will be changed to convex in a future release."""

    CONVEX = "convex"
    """Use the mesh's convex hull to compute volume and inertia, assuming uniform density."""

    EXACT = "exact"
    """Compute volume and inertia exactly, even for non-convex meshes. This algorithm requires a well-oriented, watertight mesh and will error otherwise."""

    LEGACY = "legacy"
    """Use the legacy algorithm, leads to volume overcounting for non-convex meshes. Though currently the default to avoid breakages, it is not recommended."""

    SHELL = "shell"
    """Assume mass is concentrated on the surface of the mesh. Use the mesh's surface to compute the inertia, assuming uniform surface density."""


class TextureType(StrEnum):
    """This attribute determines how the texture is represented and mapped to objects. It also determines which of the remaining attributes are relevant."""

    D2 = "2d"
    """Maps a 2D image to a 3D object using texture coordinates (a.k.a UV coordinates). However, UV coordinates are only available for meshes."""

    CUBE = "cube"
    """Has the effect of shrink-wrapping a texture cube over an object. Apart from the adjustment provided by the texuniform attribute of material, the process is automatic."""

    SKYBOX = "skybox"
    """Very similar to cube mapping, and in fact the texture data is specified in exactly the same way. The only difference is that the visualizer uses the first such texture defined in the model to render a skybox."""


class ColorSpace(StrEnum):
    """This attribute determines the color space of the texture. The default value auto means that the color space will be determined from the image file itself. If no color space is defined in the file, then linear is assumed."""

    AUTO = "auto"
    """Color space will be determined from the image file itself. If no color space is defined in the file, then linear is assumed."""

    LINEAR = "linear"
    """Linear color space."""

    SRGB = "sRGB"
    """SRGB color space."""


class TextureEmbed(StrEnum):
    """Whether the pixels of a texture are in the compiled model or the texture is left by reference."""

    FALSE = "false"
    """Asks for the texture to be by reference whatever the compiler's `passthrough` says. It is a compile error for a texture which cannot be: one which is procedural, given as a buffer or as six separate files, flipped, a composite grid, or whose file is served from memory by a virtual file system."""

    TRUE = "true"
    """Keeps the pixels in the model whatever the policy says, for example for a texture which is written into at runtime."""

    AUTO = "auto"
    """Follows the `passthrough` policy of the compiler."""


class TextureBuiltInType(StrEnum):
    """This and the remaining attributes control the generation of procedural textures. If the value of this attribute is different from "none", the texture is treated as procedural and any file names are ignored."""

    NONE = "none"
    """No builtin texture."""

    GRADIENT = "gradient"
    """Generates a color gradient from rgb1 to rgb2. The interpolation in color space is done through a sigmoid function. For cube and skybox textures the gradient is along the +Y axis, i.e., from top to bottom for skybox rendering."""

    CHECKER = "checker"
    """Generates a 2-by-2 checker pattern with alternating colors given by rgb1 and rgb2. This is suitable for rendering ground planes and also for marking objects with rotational symmetries. Note that 2d textures can be scaled so as to repeat the pattern as many times as necessary. For cube and skybox textures, the checker pattern is painted on each side of the cube."""

    FLAT = "flat"
    """Fills the entire texture with rgb1, except for the bottom face of cube and skybox textures which is filled with rgb2."""


class Mark(StrEnum):
    """Procedural textures can be marked with the markrgb color, on top of the colors determined by the builtin type. All markings are either one or two pixels wide, thus the markings may appear larger and more diffuse on smaller textures."""

    NONE = "none"
    """No marks."""

    EDGE = "edge"
    """Edges of all texture images are marked."""

    CROSS = "cross"
    """A cross is marked in the middle of each image."""

    RANDOM = "random"
    """Randomly chosen pixels are marked."""


"""Sleep policy for the tree under this body. This attribute is only supported by moving bodies which are the root of a kinematic tree. For the default auto, the compiler will set the sleep policy as follows:

    - A tree which is affected by actuators is not allowed to sleep (overridable).
    - Trees which are connected by tendons which have non-zero stiffness and damping are not allowed to sleep (overridable).
    - Trees which are connected by tendons which connect more than two trees are not allowed to sleep (not overridable).
    - flexes are not allowed to sleep (not overridable).
    - All other trees are allowed to sleep (overridable).

    The policies never and allowed constitute user overrides of the automatic compiler policy.

    The init sleep policy can only be specified by the user and means "initialize this tree as asleep". This policy is implemented in mj_resetData and mj_makeData and only applies to the default configuration. If a keyframe changes the configuration of (or assigns nonzero velocity to) a sleeping tree, it will be woken up. This policy is useful for very large models where waiting for the automatic sleeping mechanism to kick in can be expensive. Trees initialized as sleeping can be placed in unstable configurations like deep penetration or in mid-air, but will only move when woken up. Also note that this policy can fail. For example if a tree marked as sleep="init" is in contact with a tree not marked as such (i.e., they are in the same island) then it is impossible to put the tree to sleep; such a model compiles with a warning and the tree starts awake.

    See implementation notes for more details."""


class Sleep(StrEnum):
    """Sleep policy for the tree under this body. This attribute is only supported by moving bodies which are the root of a kinematic tree."""

    AUTO = "auto"
    """Compiler will set the sleep policy as follows:

    - A tree which is affected by actuators is not allowed to sleep (overridable).
    - Trees which are connected by tendons which have non-zero stiffness and damping are not allowed to sleep (overridable).
    - Trees which are connected by tendons which connect more than two trees are not allowed to sleep (not overridable).
    - flexes are not allowed to sleep (not overridable).
    - All other trees are allowed to sleep (overridable)."""

    NEVER = "never"
    """Constitute user overrides of the automatic compiler policy."""

    ALLOWED = "allowed"
    """Constitute user overrides of the automatic compiler policy."""

    INIT = "init"
    """Can only be specified by the user and means "initialize this tree as asleep". This policy is implemented in mj_resetData and mj_makeData and only applies to the default configuration. If a keyframe changes the configuration of (or assigns nonzero velocity to) a sleeping tree, it will be woken up. This policy is useful for very large models where waiting for the automatic sleeping mechanism to kick in can be expensive. Trees initialized as sleeping can be placed in unstable configurations like deep penetration or in mid-air, but will only move when woken up. Also note that this policy can fail. For example if a tree marked as sleep="init" is in contact with a tree not marked as such (i.e., they are in the same island) then it is impossible to put the tree to sleep; such a model compiles with a warning and the tree starts awake."""


class Simple(StrEnum):
    """Controls the simple body optimization. When a body qualifies as "simple", its inertial matrix block in the mass matrix is diagonal, representing independent translational and rotational degrees of freedom. The optimization omits storing of the zero-valued off-diagonal entries, reducing memory footprint and computation."""

    FALSE = "false"
    """Disables the optimization for this body."""

    AUTO = "auto"
    """Does not (always) disable the optimization for this body."""


class JointType(StrEnum):
    """Types of joints supported in MuJoCo."""

    FREE = "free"
    """Free "joint" with three translational degrees of freedom followed by three rotational degrees of freedom. In other words it makes the body floating. The rotation is represented as a unit quaternion. This joint type is only allowed in bodies that are children of the world body. No other joints can be defined in the body if a free joint is defined. Unlike the remaining joint types, free joints do not have a position within the body frame. Instead the joint position is assumed to coincide with the center of the body frame. Thus at runtime the position and orientation data of the free joint correspond to the global position and orientation of the body frame. Free joints cannot have limits."""

    BALL = "ball"
    """A ball joint with three rotational degrees of freedom. The rotation is represented as a unit quaternion. The quaternion (1,0,0,0) corresponds to the initial configuration in which the model is defined. Any other quaternion is interpreted as a 3D rotation relative to this initial configuration. The rotation is around the point defined by the pos attribute. If a body has a ball joint, it cannot have other rotational joints (ball or hinge). Combining ball joints with slide joints in the same body is allowed."""

    SLIDE = "slide"
    """A sliding or prismatic joint with one translational degree of freedom. Such joints are defined by a position and a sliding direction. For simulation purposes only the direction is needed; the joint position is used for rendering purposes."""

    HINGE = "hinge"
    """A hinge joint with one rotational degree of freedom. The rotation takes place around a specified axis through a specified position. This is the most common type of joint and is therefore the default. Most models contain only hinge and free joints."""


class JointLimited(StrEnum):
    """Specifies if the joint has limits."""

    FALSE = "false"
    """Joint limits are disabled."""

    TRUE = "true"
    """Joint limits are enabled."""

    AUTO = "auto"
    """Joint limits will be enabled if range is defined (if autolimits is set in compiler)."""


class TendonLimited(StrEnum):
    """Specifies if the tendon has limits."""

    FALSE = "false"
    """Tendon limits are disabled."""

    TRUE = "true"
    """Tendon limits are enabled."""

    AUTO = "auto"
    """Tendon limits will be enabled if range is defined (if autolimits is set in compiler)."""


class ActuatorControlLimited(StrEnum):
    """Specifies if the actuator control input has limits."""

    FALSE = "false"
    """Control input clamping is disabled."""

    TRUE = "true"
    """Control input to this actuator is automatically clamped to ctrlrange at runtime."""

    AUTO = "auto"
    """If `autolimits` is set in compiler, control clamping will automatically be set to true if `ctrlrange` is defined without explicitly setting this attribute to "true"."""


class ActuatorForceLimited(StrEnum):
    """This attribute specifies whether actuator forces acting on the joint should be clamped. See Force limits for details. It is available only for scalar joints (hinge and slider) and ignored for ball and free joints."""

    FALSE = "false"
    """Actuator force clamping is disabled."""

    TRUE = "true"
    """Actuator force clamping is enabled."""

    AUTO = "auto"
    """If `autolimits` is set in compiler, actuator force clamping will be enabled if `actuatorfrcrange`/`forcerange` is defined."""


class ActuatorLimited(StrEnum):
    """Specifies if the internal state (activation) associated with an actuator is clamped to `actrange` at runtime."""

    FALSE = "false"
    """Activation clamping is disabled."""

    TRUE = "true"
    """Activation clamping is enabled."""

    AUTO = "auto"
    """If `autolimits` is set in compiler, activation clamping will automatically be set to true if `actrange` is defined without explicitly setting this attribute to "true"."""


class HeadlightActive(StrEnum):
    """Specifies whether the built-in headlight is on."""

    FALSE = "false"
    """The headlight is off."""

    TRUE = "true"
    """The headlight is on."""

    AUTO = "auto"
    """Allows the runtime to decide whether or not the headlight should be enabled. For example, some tools can turn on the headlight if there are no other lights in the scene. For backwards compatibility, legacy renderers assume an "auto" headlight is always on."""


class Align(StrEnum):
    """Specifies alignment options for aligning body frame and free joint."""

    FALSE = "false"
    """No alignment will occur between the body frame and free joint."""

    TRUE = "true"
    """Body frame and free joint will automatically be aligned with inertial frame."""

    AUTO = "auto"
    """Compiler's alignfree global attribute will be respected."""


class FluidShape(StrEnum):
    """Geometry-level fluid interaction model."""

    NONE = "none"
    """The default. The geom does not use the ellipsoid-based fluid interaction model, so the model based on body inertia sizes applies to its body when fluid forces are enabled."""

    ELLIPSOID = "ellipsoid"
    """Activates the geom-level fluid interaction model based on an ellipsoidal approximation of the geom shape. When active, the model based on body inertia sizes is disabled for the body in which the geom is defined. See section on ellipsoid-based fluid interaction model for details."""


class TrackingMode(StrEnum):
    """Specifies how the camera/light position and orientation in world coordinates are computed in forward kinematics (which in turn determine what the camera/light sees)."""

    FIXED = "fixed"
    """The position and orientation specified are fixed relative to the body where the camera/light is defined."""

    TRACK = "track"
    """The camera/light position is at a constant offset from the body in world coordinates, while the camera/light orientation is constant in world coordinates. These constants are determined by applying forward kinematics in qpos0 and treating the camera/light as fixed. Tracking can be used for example to position a camera/light above a body, point it down so it sees the body, and have it always remain above the body no matter how the body translates and rotates."""

    TRACKCOM = "trackcom"
    """similar to "track" but the constant spatial offset is defined relative to the center of mass of the kinematic subtree starting at the body in which the camera/light is defined. This can be used to keep an entire mechanism in view. Note that the subtree center of mass for the world body is the center of mass of the entire model. So if a camera/light is defined in the world body in mode "trackcom", it will track the entire model."""

    TARGETBODY = "targetbody"
    """The camera/light position is fixed in the body frame, while the camera/light orientation is adjusted so that it always points towards the targeted body (which is specified with the target attribute below). This can be used for example to model an eye that fixates a moving object; the object will be the target, and the camera/light/eye will be defined in the body corresponding to the head."""

    TARGETBODYCOM = "targetbodycom"
    """The same as "targetbody" but the camera/light is oriented towards the center of mass of the subtree starting at the target body."""


class LightType(StrEnum):
    """Determines the type of light. Note that some light types may not be supported by some renderers (e.g. only spot and directional lights are supported by the default native renderer)."""

    SPOT = "spot"
    """Supported by default native renderer"""

    DIRECTIONAL = "directional"
    """Supported by default native renderer"""

    POINT = "point"
    """Not supported by default native renderer"""

    IMAGE = "image"
    """Not supported by default native renderer"""


class FlexCompDOF(StrEnum):
    """The parametrization of the flex's degrees of freedom (dofs)."""

    FULL = "full"
    """Three translational dofs per vertex. This is the most expressive but also the most expensive option."""

    RADIAL = "radial"
    """A single radial translational dof per vertex. Note that unlike in the "full" case, the radial parametrization requires a free joint at the flex's parent in order for free body motion to be possible. This type of parametrization is appropriate for shapes that are relatively spherical."""

    D2 = "2d"
    """Two orthogonal translational dofs (X and Y) per vertex. This restricts the motion of the vertices to planes parallel to the parent body's X-Y plane."""

    TRILINEAR = "trilinear"
    """Three translational dofs at each node of the interpolation grid (24 dofs for a `1 1 1` grid, independent of the number of vertices). In volume mode (`elastic2d="none"`), vertex positions are updated using trilinear interpolation over the bounding-box grid. In shell mode (`elastic2d` other than "none"), only the boundary nodes are created and shrink-wrapped onto the mesh surface to form a coarse triangulated shell cage, and mesh vertices follow the cage via linear barycentric weights."""

    QUADRATIC = "quadratic"
    """Three translational dofs per corner, edge, face, and volume of the bounding box of the flex, for a total of 81 dofs for the entire flex, independent of the number of vertices. The positions of the vertices are updated using quadratic interpolation over the bounding box. While this option requires more degrees of freedom than trilinear flexes, it enables curved deformation modes, while the only modes achievable for trilinear flexes are strech/compression and shear. To understand the difference between the two parametrizations, see a trilinear cube and a quadratic cube. Not supported in shell mode (`elastic2d` other than "none"); use trilinear with a finer `cellcount` instead."""


class FlexCompType(StrEnum):
    """The type of flexcomp object."""

    GRID = "grid"
    """`grid` generates a rectangular grid of points in 1D, 2D or 3D as specified by dim. The number of points in each dimension is determined by count while the grid spacing in each dimension is determined by spacing. Make sure the spacing is sufficiently large relative to radius to avoid permanent contacts. In 2D and 3D the grid is automatically triangulated, and corresponding flex elements are created (triangles or tetrahedra). In 1D the elements are capsules connecting consecutive pairs of points."""

    BOX = "box"
    """`box` generates a 3D box object, however flex bodies are only generated on the outer shell. Each flex body has a radial slider joint allowing it to move in and out from the center of the box. The parent body would normally be a floating body. The box surface is triangulated, and each flex element is a tetrahedron connecting the center of the box with one triangle face. count and spacing determine the count and spacing of the flex bodies, similar to the grid type in 3D."""

    CYLINDER = "cylinder"
    """`cylinder` is the same as box, except the points are projected on the surface of a cylinder."""

    ELLIPSOID = "ellipsoid"
    """`ellipsoid` is the same as box, except the points are projected on the surface of an ellipsoid."""

    DISC = "disc"
    """`disc` is the same as box, except the points are projected on the surface of a disc. It is only compatible with dim=2."""

    CIRCLE = "circle"
    """`circle` is the same as grid, except the points are sampled along a circle so that the first and last points are the same. The radius of the circle is computed such that each segment has the requested spacing. It is only compatible with dim=1."""

    MESH = "mesh"
    """`mesh` loads the flexcomp points and elements (i.e. triangles) from a mesh file, in the same file formats as mesh assets, excluding the legacy .msh format. A mesh asset is not actually added to the model. Instead the vertex and face data from the mesh file are used to populate the point and element data of the flexcomp. dim is automatically set to 2. Recall that a mesh asset in MuJoCo can be used as a rigid geom attached to a single body. In contrast, the flex generated here corresponds to a soft mesh with the same initial shape, where each vertex is a separate moving body (unless pinned)."""

    GMSH = "gmsh"
    """`gmsh` is similar to mesh, but it loads a GMSH file in format 4.1 and format 2.2 (ascii or binary). The file extension can be anything; the parser recognizes the format by examining the file header. This is a very rich file format, allowing all kinds of elements with different dimensionality and topology. MuJoCo only supports GMSH element types 1, 2, 4 which happen to correspond to our 1D, 2D and 3D flexes and assumes that the nodes are specified in a single block. Only the Nodes and Elements sections of the GMHS file are processed, and used to populate the point and element data of the flexcomp. The parser will generate an error if the GMSH file contains meshes that are not supported by MuJoCo. dim is automatically set to the dimensionality specified in the GMSH file. Presently this is the only mechanism to load a large tetrahedral mesh in MuJoCo and generate a corresponding soft entity. If such a mesh is available in a different file format, use the freely available GMSH software to convert it to GMSH in one of the supported versions."""

    DIRECT = "direct"
    """`direct` allows the user to specify the point and element data of the flexcomp directly in the XML. Note that flexcomp will still generate moving bodies automatically, as well as automate other settings; so it still provides convenience compared to specifing the corresponding flex directly."""


class FlexElastic2D(StrEnum):
    """Elastic contribution to passive forces of 2D flexes. Supported with `dof` **full** and **trilinear** (which shrink-wraps a coarse triangulated shell cage onto the surface); not supported with **quadratic**."""

    NONE = "none"
    """None."""

    BEND = "bend"
    """Bending only."""

    STRETCH = "stretch"
    """Stretching only."""

    BOTH = "both"
    "Bending and stretching."


class FlexSection(StrEnum):
    """Cross-section of 1D flexes, used to compute the second moment of area I of the bending stiffness."""

    CIRCLE = "circle"
    """I = pi r^4 / 4, where r is the flex radius."""

    BOX = "box"
    """A rectangle with half-sizes given by `sectionsize`. Since the bending model is isotropic, a box uses the second moment of area of its weak axis, I = min(w h^3, h w^3) / 12, where w and h are the full sizes."""


class SelfCollide(StrEnum):
    """This determines the strategy for midphase collision pruning of element pairs belonging to the same flex."""

    NONE = "none"
    """Flex elements cannot collide with each other."""

    NARROW = "narrow"
    """Narrow phase only (i.e. all pairs are checked). This is a diagnostic tool and is never a good idea in practice."""

    BVH = "bvh"
    """Bounding volume hierarchies (strategy for midphase collision pruning)."""

    SAP = "sap"
    """Sweep-and-prune (strategy for midphase collision pruning)."""

    AUTO = "auto"
    """Select sap in 1D and 2D, and bvh in 3D. Which strategy performs better depends on the specifics of the model. The automatic setting is just a simple rule which we have found to perform well in general."""


class SensorObjectType(StrEnum):
    """Types of objects to which a sensor may be attached. This must be an object type that has a spatial frame."""

    BODY = "body"
    """Attach to a body in the inertial frame."""

    XBODY = "xbody"
    """Attach to a body in the regular frame of the body (usually centered at the joint with the parent body)."""

    GEOM = "geom"
    """Attach to a geom."""

    SITE = "site"
    """Attach to a site."""

    CAMERA = "camera"
    """Attach to a camera."""


class ContactReduce(StrEnum):
    """Reduces the number of matched contacts to exactly num sub-arrays, or "slots". If less than num contacts match, the remaining slots are set to be identically zero. Note that the default, "unsorted" reduction criterion is potentitally non-deterministic. See reduce below."""

    NONE = "none"
    """Returns the first num contacts that satisfy the matching criterion, in the order that they appear in mjData.contact. Note that while this is the fastest option, it is also potentially non-deterministic: future changes to collision detection code may cause the identity and order of matching contacts to change."""

    MINDIST = "mindist"
    """Returns num contacts with the smallest penetration depth, ascending order."""

    MAXFORCE = "maxforce"
    """Returns num contacts with the largest force norm, descending order."""

    NETFORCE = "netforce"
    """This reduction criterion returns one new "synthetic" contact, located at the force-weighted centroid of all matched contacts. The frame of the contact is the global frame, so normal and tangent directions lose their natural semantic. The force and torque are computed such that a wrench applied at the computed position will have the same net effect as all the matching contacts combined. Note that this reduction criterion always returns exactly one contact."""


class ContactData(StrEnum):
    """Specification of which data field(s) to report from the selected contacts.

    Importantly, the data attribute can contain multiple sequential data types, as long as the relative order—as listed above—is maintained. For example, data = "found force dist" will return 5 numbers per contact (the concateneated values of [found, force, dist]), while data = "force found dist" is an error because found must come before force.

    Missing contacts:
        If less than num contacts satisfy the matching criterion, the entire data slot is set to be identically zero. Because most data types can take 0 as a valid value, only the zero-ness of the normal and tangent unit vectors can be used to unambiguously detect an empty slot. For this reason, the found data type is in place to allow for simple detection of missing contacts.

    Size of sensordata block:
        Unlike other sensors, the size of the corresponding sensordata block depends on the values of its attributes num and data. The total size of the output of a contact sensor is the product num x size(selected data fields). For example, requesting num = 6 contacts with data = "force dist normal" (3+1+3=7), will result in a sensordata block of 42 numbers (6 consecutive slots x 7 numbers per slot).

    Direction convention:
        Because contacts create two equal-and-opposite forces between contacting bodies, there is freedom in the choice of which body impinges on which.

        The sensor's convention is for "geom1/body1/subtree1" and "geom2/body2/subtree2" to determine the direction of the normal. The normal always points from the first to the second.

        In the case that a direction cannot be determined, as when only a site is used as the matching criterion, or when both subtrees are the same, the normal direction is the same as it is in mjData.contact, where the normal points from the first to the second geom, and the two geoms are sorted according to their order in mjtGeom.
    """

    FOUND = "found"
    """`float`: This field serves two purposes. First, it indicates whether a contact was found in this slot, 0 means not found while a positive number means found. Second, the positive value equals the number of matching contacts. So if num = 3 contacts were requested but only 2 were matched, the found fields will equal (2, 2, 0); if 6 were matched they will equal (6, 6, 6)."""

    FORCE = "force"
    """`Vec3`: The contact force, in the contact frame."""

    TORQUE = "torque"
    """`Vec3`: The contact torque, in the contact frame."""

    DIST = "dist"
    """`float`: The penetration distance."""

    POS = "pos"
    """`float`: The contact position, in the global frame."""

    NORMAL = "normal"
    """`Vec3`: The contact normal direction, in the global frame."""

    TANGENT = "tangent"
    """`Vec3`: The first tangent direction, in the global frame. In order to complete the full 3x3 contact frame, use tangent2 = cross(normal, tangent)."""

    LINVEL = "linvel"
    """`Vec3`: The relative linear velocity of the second contacting body with respect to the first at the contact position, expressed in the contact frame. Positive normal velocity (first component) corresponds to separation. Cannot be combined with `ContactReduce.NETFORCE`."""

    ANGVEL = "angvel"
    """`Vec3`: The relative angular velocity of the second contacting body with respect to the first, expressed in the contact frame. Cannot be combined with `ContactReduce.NETFORCE`."""


class DataType(StrEnum):
    """The type of output generated by this sensor."""

    AXIS = "axis"
    """Unit-length 3D vector."""

    QUATERNION = "quaternion"
    """Unit quaternion. These need to be declared because when MuJoCo adds noise, it must respect the vector normalization."""

    REAL = "real"
    """Generic array (or scalar) of real values to which noise can be added independently."""

    POSITIVE = "positive"
    """"""


class NeedStage(StrEnum):
    """The MuJoCo computation stage that must be completed before the user callback mjcb_sensor() is able to evaluate the output of this sensor."""

    POS = "pos"
    """Position stage."""

    VEL = "vel"
    """Velocity stage."""

    ACC = "acc"
    """Acceleration stage."""


class TextureMIME(StrEnum):
    """Enumerations for valid Texture MIME types."""

    PNG = "image/png"
    """Texture file is a PNG texture."""

    KTX = "image/ktx"
    """Texture file is a Khronos Texture."""


class ActuatorInput(StrEnum):
    """Specifies the input signal semantics.

    (see tech note, Section 2.5)
    """

    VOLTAGE = "voltage"
    """The control directly sets applied motor voltage"""

    POSITION = "pos"
    """The PID controller uses the control as a reference setpoint relative to the joint position."""

    VELOCITY = "vel"
    """The PID controller uses the control as a reference setpoint relative to the joint velocity."""

    FF = "ff"
    """The control is a torque feedforward, like with pid/input."""

    PRESSURE = "pressure"
    """The control is a pressure and the gain is an area. For a general actuator with a fixed or affine gaintype this declares what the control is, and does not affect the simulation."""

    NONE = "none"
    """The actuator will work as a passive device."""


class OrientationInput(StrEnum):
    """Chart of the commanded orientation for the orientation actuator."""

    EXPMAP = "expmap"
    """The control block is an exponential-map vector (3 controls, in radians)."""

    QUAT = "quat"
    """The control block is a quaternion (4 controls, w-first). The commanded quaternion is normalized by the servo, and the control block resets to the identity quaternion. Requires dyntype "none"."""


class CameraProjection(StrEnum):
    """Projection model of a camera."""

    PERSPECTIVE = "perspective"
    """Standard pinhole projection, optionally with lens distortion; see distortion."""

    ORTHOGRAPHIC = "orthographic"
    """Orthographic projection. Setting this attribute to "orthographic" changes the semantics of the fovy attribute, see below. Non-zero distortion is not supported."""

    FISHEYE = "fisheye"
    """Kannala-Brandt fisheye projection; see distortion. Fisheye rendering is supported by the MuJoCo Warp batch renderer (see Batch Rendering), with Filament support to come."""


class CameraOutput(StrEnum):
    """Types of output images supported by the camera."""

    RGB = "rgb"
    """RGB image."""

    DEPTH = "depth"
    """Depth image (distance from camera plane)."""

    DISTANCE = "distance"
    """Distance image (distance from camera origin)."""

    NORMAL = "normal"
    """Surface normal image."""

    SEGMENTATION = "segmentation"
    """Segmentation image."""


class RangefinderData(StrEnum):
    """The values a rangefinder can report."""

    DIST = "dist"
    """The distance from the ray origin to the nearest geom surface, -1 if no surface was hit. If this data type is included, rays will be visualized as lines."""

    DIR = "dir"
    """Normalized direction of the ray, or (0, 0, 0) if no surface was hit."""

    ORIGIN = "origin"
    """The point from which the ray emanates (global frame). For sites and perspective cameras, this is the site/camera xpos. However for orthographic cameras, ray origins are spatially distributed along the image plane."""

    POINT = "point"
    """The point where the ray intersects the nearest geom surface in the global frame, or (0, 0, 0) if no surface was hit. If this data type is included, intersection points will be visualized as spheres."""

    NORMAL = "normal"
    """The geom surface normal at the point where the ray intersects it, in the global frame, or (0, 0, 0) if no surface was hit. Note that normals always point towards the outside of the geom surface, regardless of the ray origin. If this data type is included along with either dist or point, normals will be visualized as arrows at the intersection points."""

    DEPTH = "depth"
    """The distance of the hit point from the camera plane, -1 if no surface was hit. Note that this depth semantic corresponds to depth images in the computer graphics sense."""


class SensorInterp(StrEnum):
    """The interpolation method used when reading from the history buffer. Corresponds to the interp argument in mj_readSensor."""

    ZOH = "zoh"
    """Zero-order hold (piecewise constant)."""

    LINEAR = "linear"
    """Piecewise linear interpolation."""

    CUBIC = "cubic"
    """Cubic spline interpolation (Catmull-Rom)."""


class EdgeEquality(StrEnum):
    """The type of equality constraint applied to this edge."""

    TRUE = "true"
    """Edge constraints are enforced."""

    FALSE = "false"
    """No equality constraint is applied."""

    STRAIN = "strain"
    """A constraint is added to enforce that the invariants of the strain tensor do not change; this is the only equality constraint type supported for trilinear and quadratic dofs elements, see here."""


@unique
class ProximityType(IntEnum):
    """Exit types from proximity calculations. Higher numbers tend to be more precise."""

    SPHERE_TO_SPHERE = 0
    """Returned value is from a broadphase test (bounding sphere to bounding sphere)."""

    CONVEX_HULL = 1
    """Returned value is from a convex hull to convex hull test."""

    VERTEX_TO_FACE = 2
    """Returned value is from a vertex to face test."""

    FACE_TO_FACE = 3
    """Returned value is from a face to face test."""

    CAD_TO_CAD = 4
    """Returned value is from a test between the CAD shapes the two meshes were made from."""


class Conflict(StrEnum):
    """This attribute controls how conflicting global attributes (physics options, sizes, visual settings) are resolved when a child spec is attached to a parent using mjs_attach. A conflict occurs when both the parent and child specify authored values for the same field and those values differ. See Attribute Merging for details and a per-field table."""

    WARNING = "warning"
    """Parent values take precedence. When a conflict is detected, a warning is emitted but the parent value is not modified. This is the default and preserves the pre-existing attachment behavior."""

    MERGE = "merge"
    """Fields are merged using field-specific strategies (minimum, maximum, OR, or error), depending on the field's semantics. When only the child specifies an authored value, it is adopted by the parent. See the merging table for per-field details."""

    ERROR = "error"
    """Any conflict between authored values results in a compile error. This is the strictest mode and is useful for detecting unintended attribute mismatches."""


class Passthrough(StrEnum):
    """Which assets the compiler leaves by reference instead of loading into the compiled model."""

    NONE = "none"
    """Every asset is loaded into the model."""

    TEXTURES = "textures"
    """A texture loaded from a single file is not read: the model holds its resolved path and the parameters a consumer needs to load it, and no pixels. Textures which the compiler would transform (flipped, composite grids, six separate files), procedural textures, textures given as a buffer and files served from memory by a virtual file system stay embedded."""


if TYPE_CHECKING:
    from pydantic_ai.embeddings import EmbeddingModel
    from pydantic_ai.models import Model
    from pydantic_ai.providers import Provider

_ENV_VAR_NAME_PATTERN = re.compile(r"`([A-Z][A-Z0-9_]*)`\s+environment variable")


def _pydantic_ai_provider_source(provider_id: str) -> str | None:
    """Returns the source text of `pydantic_ai`'s module for `provider_id` (for example `google-cloud` is `providers/google_cloud.py`), or `None` if `pydantic_ai` isn't installed or has no such module. Never imports anything: `find_spec` on a top-level name only locates the package, whereas one on `pydantic_ai.providers.<name>` imports its parent packages first and raises when `pydantic_ai` (an optional dependency) is missing."""
    try:
        package_spec = importlib.util.find_spec("pydantic_ai")
    except (ImportError, ValueError):
        return None
    if package_spec is None:
        return None

    module_name = provider_id.replace("-", "_")
    for location in package_spec.submodule_search_locations or ():
        providers_dir = Path(location) / "providers"
        # a provider is a single file in current pydantic_ai, but could become a package
        for candidate in (
            providers_dir / f"{module_name}.py",
            providers_dir / module_name / "__init__.py",
        ):
            try:
                return candidate.read_text(encoding="utf-8")
            except OSError:
                continue
    return None


class ModelProvider(StrEnum):
    OPEN_AI = "OpenAI"
    """OpenAI's models."""
    ANTHROPIC = "Anthropic"
    """Anthropic's models."""
    GOOGLE = "Google"
    """Google's models through the Gemini API."""
    GOOGLE_CLOUD = "Google Cloud"
    """Google's models through Google Cloud."""
    X_AI = "xAI"
    """xAI's models."""
    BEDROCK = "Bedrock"
    """Models through AWS Bedrock."""
    CEREBRAS = "Cerebras"
    """Models served by Cerebras."""
    COHERE = "Cohere"
    """Cohere's models."""
    CRUSOE = "Crusoe"
    """Models served by Crusoe."""
    GITHUB_COPILOT = "GitHub Copilot"
    """Models through GitHub Copilot."""
    GROQ = "Groq"
    """Models served by Groq."""
    HUGGING_FACE = "Hugging Face"
    """Models served through Hugging Face."""
    MISTRAL = "Mistral"
    """Mistral's models."""
    OLLAMA = "Ollama"
    """Models served by Ollama."""
    OPEN_AI_CODEX = "OpenAI Codex"
    """Models through OpenAI Codex."""
    OPEN_ROUTER = "OpenRouter"
    """Models through OpenRouter."""
    SNOWFLAKE_CORTEX = "Snowflake Cortex"
    """Models through Snowflake Cortex."""
    Z_AI = "Z.AI"
    """Z.AI's models."""

    def build_model(self, model_name: str, *, base_url: str | None = None) -> Model:
        """Builds a live `pydantic_ai` `Model` for this provider and `model_name`.

        Delegates to `pydantic_ai.models.infer_model` - the same `provider:model` resolution `Agent('google:gemini-3-flash')` uses internally - instead of hand-mapping every provider to its own `Provider`/`Model` class pair here. `infer_model` already owns that mapping (and every provider's exact `Model` subclass) and pydantic_ai keeps it current as it adds providers, so re-deriving it in a `match` statement here only gives us a second copy that can drift out of sync. The provider is otherwise constructed exactly as `Agent('provider:model')` would build it - reading whatever environment variable that provider looks for by default (see `env_var_name`).

        `base_url` points the provider at an endpoint other than its default: a self-hosted OpenAI-compatible server, an API gateway or a proxy. It is required for `OLLAMA`, whose `pydantic_ai` provider, unlike most others, has no built-in localhost default and raises without one. Leave it `None` to keep the provider's own default endpoint.

        `pydantic_ai`'s `AnthropicProvider` only reads `ANTHROPIC_API_KEY` (sent as an `x-api-key` header) and never `ANTHROPIC_AUTH_TOKEN`, the bearer token that gateways in front of Anthropic's API usually expect. When only `ANTHROPIC_AUTH_TOKEN` is set, the provider is built around an `AsyncAnthropic` client given that token, through `AnthropicProvider(anthropic_client=...)`, the extension point `pydantic_ai` documents for credentials its own constructor doesn't cover. When `ANTHROPIC_API_KEY` is set it is used exactly as before, whether or not a token is also set.

        Returns:
            The model.

        Raises:
            ValueError: If `base_url` is given but this provider's `pydantic_ai` constructor doesn't accept one. Quietly ignoring it would send requests to an endpoint other than the one asked for.
            ImportError: If the optional package this provider's SDK needs isn't installed - caught broadly rather than narrowed to `ModuleNotFoundError`, since some `pydantic_ai` provider modules (e.g. xAI) catch that themselves and re-raise a plain `ImportError` with a friendlier "pip install ..." message, which a `ModuleNotFoundError`-only handler would miss entirely.
            NotImplementedError: If this member has no `pydantic_ai` provider mapped - every current member does; this only guards a future member added to the enum without a matching `_MODEL_PROVIDER_IDS` entry.

        """
        from pydantic_ai.models import infer_model

        provider_id = self._provider_id()
        try:
            return infer_model(
                f"{provider_id}:{model_name}",
                provider_factory=self._provider_factory(base_url),
            )
        except ImportError as exc:
            msg = f"The pydantic_ai provider for {self.value!r} needs an optional package that isn't installed: {exc}"
            logger.error(msg)
            raise ImportError(msg) from exc

    def build_embedding_model(
        self, model_name: str, *, base_url: str | None = None
    ) -> EmbeddingModel:
        """Builds a `pydantic_ai` embedding model for this provider and `model_name`, with the provider set up as `build_model` sets it up.

        Returns:
            The embedding model.

        Raises:
            ValueError: If `base_url` is given but this provider doesn't accept one.
            ImportError: If the optional package this provider needs isn't installed.
            pydantic_ai.exceptions.UserError: If `pydantic_ai` has no embeddings for this provider.

        """
        from pydantic_ai.embeddings import infer_embedding_model

        return infer_embedding_model(
            f"{self._provider_id()}:{model_name}",
            provider_factory=self._provider_factory(base_url),
        )

    def _provider_id(self) -> str:
        provider_id = _MODEL_PROVIDER_IDS.get(self)
        if provider_id is None:
            msg = f"No pydantic_ai provider is mapped for {self.value!r}."
            logger.error(msg)
            raise NotImplementedError(msg)
        return provider_id

    def _provider_factory(self, base_url: str | None) -> Callable[[str], Provider[Any]]:
        from pydantic_ai.providers import infer_provider, infer_provider_class

        def factory(name: str) -> Provider[Any]:
            if name == "anthropic" and _anthropic_uses_bearer_token():
                return _anthropic_bearer_provider(base_url)
            if base_url is None:
                return infer_provider(name)
            provider_cls = infer_provider_class(name)
            if "base_url" not in inspect.signature(provider_cls).parameters:
                msg = f"{self.value}'s pydantic_ai provider doesn't accept a base_url, so one can't be set for it."
                logger.error(msg)
                raise ValueError(msg)
            provider_kwargs: dict[str, Any] = {"base_url": base_url}
            return provider_cls(**provider_kwargs)

        return factory

    @property
    def env_var_name(self) -> str | None:
        """Best-effort: the primary environment variable this provider's own `pydantic_ai` module documents for its credentials (e.g. `GOOGLE_API_KEY`, or `AWS_ACCESS_KEY_ID` for Bedrock), or `None` if it doesn't use one this way - OpenAI Codex uses an OAuth device-code flow instead of any single env var.

        `pydantic_ai` has no structured "get this provider's env var" API - every provider module only ever states it as prose, in its own `__init__` docstring and error message. Rather than hand-copying eighteen of those into a lookup table here (exactly the "second copy that can drift out of sync" problem `build_model` above avoids), this reads that provider's own `pydantic_ai.providers.<name>` source file directly and looks for its "`X_Y_Z` environment variable" phrasing - never importing/executing that module, so this works whether or not the provider's optional SDK is installed, and returns `None` rather than raising when `pydantic_ai` itself isn't installed. Best-effort because it's pattern-matching prose, not calling a documented API: a `pydantic_ai` wording change could stop matching, in which case this returns `None` rather than something wrong.

        """
        provider_id = _MODEL_PROVIDER_IDS.get(self)
        if provider_id is None:
            return None

        source = _pydantic_ai_provider_source(provider_id)
        if source is None:
            return None

        # the first hit is usually a `base_url` env var (documented before `api_key`
        # in most providers' __init__ docstrings), which isn't a credential - skip
        # those rather than trying to anchor on the "api_key" parameter specifically,
        # since a few providers (Bedrock, Snowflake) don't have one at all.
        names: list[str] = _ENV_VAR_NAME_PATTERN.findall(source)
        return next((name for name in names if not name.endswith("BASE_URL")), None)


def _anthropic_uses_bearer_token() -> bool:
    """Whether the Anthropic provider should authenticate with `ANTHROPIC_AUTH_TOKEN` (an `Authorization: Bearer` header) instead of `ANTHROPIC_API_KEY`: only when the token is set and the key is not, so a setup that works today with a key keeps working."""
    return bool(os.environ.get("ANTHROPIC_AUTH_TOKEN")) and not os.environ.get(
        "ANTHROPIC_API_KEY"
    )


def _anthropic_bearer_provider(base_url: str | None) -> Provider[Any]:
    """Builds `pydantic_ai`'s `AnthropicProvider` around an `AsyncAnthropic` client that sends `ANTHROPIC_AUTH_TOKEN` as a bearer token. With no `base_url` the client uses `ANTHROPIC_BASE_URL`, then Anthropic's public endpoint."""
    from anthropic import AsyncAnthropic
    from pydantic_ai.providers.anthropic import AnthropicProvider

    logger.info("Anthropic: authenticating with ANTHROPIC_AUTH_TOKEN (bearer).")
    client = AsyncAnthropic(
        auth_token=os.environ["ANTHROPIC_AUTH_TOKEN"], base_url=base_url
    )
    return AnthropicProvider(anthropic_client=client)


_MODEL_PROVIDER_IDS: dict[ModelProvider, str] = {
    ModelProvider.OPEN_AI: "openai",
    ModelProvider.ANTHROPIC: "anthropic",
    ModelProvider.GOOGLE: "google",
    ModelProvider.GOOGLE_CLOUD: "google-cloud",
    ModelProvider.X_AI: "xai",
    ModelProvider.BEDROCK: "bedrock",
    ModelProvider.CEREBRAS: "cerebras",
    ModelProvider.COHERE: "cohere",
    ModelProvider.CRUSOE: "crusoe",
    ModelProvider.GITHUB_COPILOT: "github-copilot",
    ModelProvider.GROQ: "groq",
    ModelProvider.HUGGING_FACE: "huggingface",
    ModelProvider.MISTRAL: "mistral",
    ModelProvider.OLLAMA: "ollama",
    ModelProvider.OPEN_AI_CODEX: "openai-codex",
    ModelProvider.OPEN_ROUTER: "openrouter",
    ModelProvider.SNOWFLAKE_CORTEX: "snowflake",
    ModelProvider.Z_AI: "zai",
}
"""Maps each `ModelProvider` member to the provider-id token `pydantic_ai` expects in a `provider:model` string (see `infer_provider_class`) - distinct from the member's own (human-display) `.value`."""


class Fuse(StrEnum):
    """Whether this body can be fused with its parent when static bodies are fused, by the fusestatic compiler option or by mjs_fuseStatic. With the default auto a static body is fused unless one of the conditions listed there prevents it. Setting this attribute to false keeps the body."""

    FALSE = "false"
    """This body can be fused with its parent when static bodies are fused, by the fusestatic compiler option or by mjs_fuseStatic.

    This option keeps the body."""

    AUTO = "auto"
    """Static body is fused unless one of the conditions listed there prevents it"""


class FrameScaling(StrEnum):
    """What changes along with size and mass when a frame is scaled. With s the frame's `scale` and m its `massscale`."""

    SIMILAR = "similar"
    """A change of the units of length and mass: every quantity of dimension L^a M^b T^c is multiplied by s^a m^b. Positions and sizes are multiplied by s, masses by m, rotational inertias and torques by m s^2, forces by m s, the stiffness of a slide joint by m; times and angles are unchanged. The scaled model moves exactly like the original would in gravity g/s. Gravity itself is not scaled, so relative to the model's own forces it is weaker by 1/s."""

    GEOMETRY = "geometry"
    """Only geometry and inertia change: lengths are multiplied by s, masses by m and rotational inertias by m s^2, while stiffness, damping, armature, friction loss, force limits and actuator gains keep their authored values. Quantities specified in the time domain, like springdamper or a servo's dampratio, keep that specification, so the stiffness and damping computed from them follow the inertia."""
