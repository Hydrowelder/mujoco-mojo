# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<flexcomp>` element."""

from __future__ import annotations

from copy import deepcopy
from typing import ClassVar, Self

import mujoco
import numpy as np
from pydantic import Field, model_validator

from mujoco_mojo.mjcf.dependency_path import DepPath
from mujoco_mojo.mjcf.mujoco_attr.body_attr.flexcomp_attr.contact import FlexCompContact
from mujoco_mojo.mjcf.mujoco_attr.body_attr.flexcomp_attr.edge import FlexCompEdge
from mujoco_mojo.mjcf.mujoco_attr.body_attr.flexcomp_attr.elasticity import (
    FlexCompElasticity,
)
from mujoco_mojo.mjcf.mujoco_attr.body_attr.flexcomp_attr.pin import FlexCompPin
from mujoco_mojo.mjcf.mujoco_attr.deformable_attr.flex import Flex
from mujoco_mojo.mjcf.plugin import Plugin
from mujoco_mojo.mjcf.pose import AnyPose, PoseQuat
from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import (
    FlexCompDOF,
    FlexCompType,
    MaterialName,
    MeshName,
    Vec3,
    Vec4,
    VecN,
)
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.utils import is_empty_list

__all__ = ["FlexComp"]

logger = get_logger(__name__)


class FlexComp(XMLModel):
    """This element is not a model element, but rather a macro which expands into multiple model elements representing a deformable entity. In particular this macro creates one flex element, a number of bodies that are children of the body in which the flexcomp is defined, and optionally one flex equality which constrains all flex edges to their initial length. A number of attributes are specified here and then passed through to the automatically-constructed flex. The primary role of flexcomp is to automate the creation of a (possibly large) collection of moving bodies with corresponding joints, and connect them with stretchable flex elements. See flex and deformable objects documentation for specifics on how flexes work. Here we only describe the automated construction process.

    An important distinction between flex and flexcomp is that the flex references bodies and specifies vertex coordinates in the frames of those bodies, while the flexcomp defines points. Each flexcomp point corresponds to one body and one vertex in the underlying flex. If the flexcomp point is pinned, the corresponding flex body is the parent body of the flexcomp, while the corresponding flex vertex coordinates equal the flexcomp point coordinates. If the flexcomp point is not pinned, a new child body is created at the coordinates of the flexcomp point (within the flexcomp parent body), and then the coordinates of the flex vertex within that new body are (0,0,0). The mechanism for pinning flexcomp points is explained below.

    Flexes generate their own collisions and shape-preserving forces, so the bodies created here need no geoms, sites or tendons. Most of the bodies created here have 3 orthogonal slider joints, corresponding to freely moving point masses. In some cases we generate radial slider joints, allowing only expansion and contraction, and for open-chain elastic 1D rods with `n >= 2` edges, extra per-edge `<name>_twist_0`, ..., `<name>_twist_{n-2}`, `<name>_twist` bodies and hinge joints are created under the world body to represent the edge twist angles (omitting `<name>_twist_0` when the first edge is clamped via `<pin id="0 1"/>`, and `<name>_twist` when the last two points of a rod with `n >= 3` edges are pinned). Since no geoms are generated, the bodies need to have explicit inertial parameters.

    Below is a simple example of a flexcomp, modeling a (somewhat flexible) double pendulum with one end pinned to the world:

    ```xml
    <mujoco>
        <worldbody>
            <flexcomp name="FL" type="grid" dim="1" count="3 1 1" mass="3" spacing="0.2 0.2 0.2">
                <pin id="0"/>
            </flexcomp>
        </worldbody>
    </mujoco>
    ```

    This flexcomp has 3 points, however the first point is pinned to the world (i.e. the parent of the flexcomp) and so only two bodies are automatically created, namely FL_1 and FL_2. Here is what this flexcomp generates after loading and saving the XML:

    ```xml
    <mujoco>
        <worldbody>
            <body name="FL_1">
                <inertial pos="0 0 0" mass="1" diaginertia="1.66667e-05 1.66667e-05 1.66667e-05"/>
                <joint pos="0 0 0" axis="1 0 0" type="slide"/>
                <joint pos="0 0 0" axis="0 1 0" type="slide"/>
                <joint pos="0 0 0" axis="0 0 1" type="slide"/>
            </body>
            <body name="FL_2" pos="0.2 0 0">
                <inertial pos="0 0 0" mass="1" diaginertia="1.66667e-05 1.66667e-05 1.66667e-05"/>
                <joint pos="0 0 0" axis="1 0 0" type="slide"/>
                <joint pos="0 0 0" axis="0 1 0" type="slide"/>
                <joint pos="0 0 0" axis="0 0 1" type="slide"/>
            </body>
        </worldbody>
        <deformable>
            <flex name="FL" dim="1" body="world FL_1 FL_2" vertex="-0.2 0 0 0 0 0 0 0 0" element="0 1 1 2"/>
        </deformable>
        <equality>
            <flex flex="FL"/>
        </equality>
    </mujoco>
    ```
    """

    tag = "flexcomp"
    compiler_asset_dir = "meshdir"
    """The compiler setting naming the folder the file is looked for in."""
    attributes = (
        "name",
        "class_",
        "dim",
        "dof",
        "type",
        "count",
        "cellcount",
        "spacing",
        "point",
        "element",
        "texcoord",
        "mass",
        "inertiabox",
        "file",
        "mesh",
        "rigid",
        "pose",
        "scale",
        "radius",
        "material",
        "rgba",
        "group",
        "flatskin",
        "origin",
    )

    children = ("contacts", "edges", "elasticities", "pins", "plugin")
    """The fields written as child elements."""

    _mjt_obj: ClassVar[mujoco.mjtObj | None] = mujoco.mjtObj.mjOBJ_FLEX

    name: str
    """The name of the flex element being generated automatically. This name is used as a prefix for all bodies that are automatically generated here, and is also referenced by the corresponding flex equality constraint (if applicable)."""

    class_: str | None = None
    """Defaults class for setting unspecified attributes of the generated flex. If omitted, inherits the enclosing body's or frame's `childclass` (or the top-level `main` defaults class)."""

    dim: int = 2
    """Dimensionality of the flex object. This value must be 1, 2 or 3. The flex elements are capsules in 1D, triangles with radius in 2D, and tetrahedra with radius in 3D. Certain flexcomp types imply a dimensionality, in which case the value specified here is ignored."""

    dof: FlexCompDOF = FlexCompDOF.FULL
    """The parametrization of the flex's degrees of freedom (dofs). See the video on the right illustrating the different parametrizations with deformable spheres. The three models in the video are respectively sphere_full, sphere_radial and sphere_trilinear.

    - `full`: Three translational dofs per vertex. This is the most expressive but also the most expensive option.
    - `radial`: A single radial translational dof per vertex. Note that unlike in the "full" case, the radial parametrization requires a free joint at the flex's parent in order for free body motion to be possible. This type of parametrization is appropriate for shapes that are relatively spherical.
    - `2d`: Two orthogonal translational dofs (X and Y) per vertex. This restricts the motion of the vertices to planes parallel to the parent body's X-Y plane.
    - `trilinear`: Three translational dofs at each node of the interpolation grid (24 dofs for a `1 1 1` grid, independent of the number of vertices). In volume mode (`elastic2d="none"`), vertex positions are updated using trilinear interpolation over the bounding-box grid. In shell mode (`elastic2d` other than "none"), only the boundary nodes are created and shrink-wrapped onto the mesh surface to form a coarse triangulated shell cage, and mesh vertices follow the cage via linear barycentric weights.

    Trilinear and quadratic flexes are much faster than the previous two options, and are the preferred choice if the expected deformations can be captured by the reduced parametriation. For example, see the video on the right comparing full and trilinear flexes for modeling deformable gripper pads.

    Note that the choice of dof parametrization affects the deformation modes of the flex but has no effect on the accuracy of the collision geometry, which always takes into account the high-resolution mesh of the flex.

    - `quadratic`: Three translational dofs per corner, edge, face, and volume of the bounding box of the flex, for a total of 81 dofs for the entire flex, independent of the number of vertices. The positions of the vertices are updated using quadratic interpolation over the bounding box. While this option requires more degrees of freedom than trilinear flexes, it enables curved deformation modes, while the only modes achievable for trilinear flexes are stretch/compression and shear. To understand the difference between the two parametrizations, see a trilinear cube and a quadratic cube. Not supported in shell mode (`elastic2d` other than `"none"`); use trilinear with a finer cellcount instead.

    Note that a higher interpolation order generally requires a smaller time step for stability, although usually not as large as with the "full" option and a fine mesh.

    For `full`, `trilinear`, and `quadratic` parametrizations (with `rigid="false"`), the generated vertex or node child bodies already carry 3 orthogonal translational slide joints. Unless at least one active vertex or node is pinned to the parent body, the parent body (and its ancestor bodies) must not have a `<freejoint/>` or other joints.
    """

    type: FlexCompType = FlexCompType.GRID
    """This attribute determines the type of flexcomp object. The remaining attributes and sub-elements are then interpreted according to the type. Default settings are also adjusted depending on the type. Different types correspond to different methods for specifying the flexcomp points and the stretchable elements that connect them. They fall in three categories: direct specification entered in the XML, direct specification loaded from file, and automated generation from higher-level specification.

    `grid` generates a rectangular grid of points in 1D, 2D or 3D as specified by dim. The number of points in each dimension is determined by count while the grid spacing in each dimension is determined by spacing. Make sure the spacing is sufficiently large relative to radius to avoid permanent contacts. In 2D and 3D the grid is automatically triangulated, and corresponding flex elements are created (triangles or tetrahedra). In 1D the elements are capsules connecting consecutive pairs of points.

    `box` generates a 3D box object, however flex bodies are only generated on the outer shell. Each flex body has a radial slider joint allowing it to move in and out from the center of the box. The parent body would normally be a floating body. The box surface is triangulated, and each flex element is a tetrahedron connecting the center of the box with one triangle face. count and spacing determine the count and spacing of the flex bodies, similar to the grid type in 3D.

    `cylinder` is the same as box, except the points are projected on the surface of a cylinder.

    `ellipsoid` is the same as box, except the points are projected on the surface of an ellipsoid.

    `disc` is the same as box, except the points are projected on the surface of a disc. It is only compatible with dim=2.

    `circle` is the same as grid, except the points are sampled along a circle so that the first and last points are the same. The radius of the circle is computed such that each segment has the requested spacing. It is only compatible with dim=1.

    `mesh` loads the flexcomp points and elements (i.e. triangles) from a mesh file, in the same file formats as mesh assets, excluding the legacy .msh format. A mesh asset is not actually added to the model. Instead the vertex and face data from the mesh file are used to populate the point and element data of the flexcomp. dim is automatically set to 2. Recall that a mesh asset in MuJoCo can be used as a rigid geom attached to a single body. In contrast, the flex generated here corresponds to a soft mesh with the same initial shape, where each vertex is a separate moving body (unless pinned).

    `gmsh` is similar to mesh, but it loads a GMSH file in format 4.1 and format 2.2 (ascii or binary). The file extension can be anything; the parser recognizes the format by examining the file header. This is a very rich file format, allowing all kinds of elements with different dimensionality and topology. MuJoCo only supports GMSH element types 1, 2, 4 which happen to correspond to our 1D, 2D and 3D flexes and assumes that the nodes are specified in a single block. Only the Nodes and Elements sections of the GMHS file are processed, and used to populate the point and element data of the flexcomp. The parser will generate an error if the GMSH file contains meshes that are not supported by MuJoCo. dim is automatically set to the dimensionality specified in the GMSH file. Presently this is the only mechanism to load a large tetrahedral mesh in MuJoCo and generate a corresponding soft entity. If such a mesh is available in a different file format, use the freely available GMSH software to convert it to GMSH in one of the supported versions.

    `direct` allows the user to specify the point and element data of the flexcomp directly in the XML. Note that flexcomp will still generate moving bodies automatically, as well as automate other settings; so it still provides convenience compared to specifing the corresponding flex directly.
    """
    count: tuple[int, int, int] = (10, 10, 10)
    """The number of automatically generated points in each dimension. This and the next attribute only apply to types grid, box, cylinder, ellipsoid."""

    cellcount: tuple[int, int, int] = (1, 1, 1)
    """Specifies the number of cells in each dimension for the background interpolation grid when using **trilinear** or **quadratic** dofs. Compilation and simulation cost scale with cellcount and the interpolation order (dof); compiled cell stiffness and cut-cell quadrature weights are cached across recompilations."""

    spacing: Vec3 = np.array((0.02, 0.02, 0.02))
    """The spacing between the automatically generated points in each dimension. The spacing should be sufficiently large compared to the radius, to avoid permanent contacts."""

    point: VecN | None = None
    """The 3D coordinates of the points. This attribute is only used with type direct. All other flexcomp types generate their own points. The points are used to construct bodies and vertices as explained earlier."""

    element: tuple[int, ...] | None = None
    """The zero-based point ids forming each flex elements. This attribute is only used with type direct. All other flexcomp types generate their own elements. This data is passed through to the automatically-generated flex."""

    texcoord: VecN | None = None
    """Texture coordinates of each point, passed through to the automatically-generated flex. Note that flexcomp does not generate texture coordinates automatically, except for 2D grids, box, cylinder and ellipsoid. For all other types, the user can specify explicit texture coordinates here, even if the points themselves were generated automatically. This requires understanding of the layout of the automatically-generated points and how they correspond to the texture referenced by the material."""

    mass: float = 1.0
    """The mass of each automatically-generated body equals this value divided by the number of points. Note that pinning some points does not affect the mass of the other bodies."""

    inertiabox: float = 0.005
    """Even though the automatically-generated bodies have the physics of point masses, with slider joints, MuJoCo still requires each body to have rotational inertia. The inertias generated here are diagonal, and are computed such that the corresponding equivalent-inertia boxes have sides equal to this value."""

    file: DepPath | None = None
    """The name of the file from which a surface (triangular) or volumetric (tetrahedral) mesh is loaded. For surface meshes, the file extension is used to determine the file format. Supported formats are GMSH and the formats specified in mesh assets, excluding the legacy .msh format. Volumetric meshes are supported only in GMSH format. See here for more information on GMSH files."""

    mesh: MeshName | None = Field(default=None, strict=True)
    """The name of a mesh asset from which a surface (triangular) or volumetric (tetrahedral) mesh is referenced. Can be used in place of `file`, but not together with it. If specified without an explicit `type`, the flexcomp type is `mesh`; any type other than `mesh` or `gmsh` is an error. The asset's `scale`, `refpos` and `refquat` are applied to the vertices and volumetric nodes, which are otherwise expressed in the frame of the asset, so that the flex coincides with a geom using the same mesh at the same position. In contrast, `file` uses the raw file coordinates. For `dim` 3, `origin` is expressed in the same frame. The mesh asset is read when the flexcomp is expanded, so later changes to the mesh asset do not affect the flex."""

    rigid: bool = False
    """If this is true, all points correspond to vertices within the parent body, and no new bodies are created. This is equivalent to pinning all points. Note that if all points are indeed pinned, the model compiler will detect that the flex is rigid (which behaves is a non-convex mesh in collision detection)."""

    pose: AnyPose = PoseQuat()
    """This 3D vector translates all points relative to the frame of the parent body.

    For the orientation, if using a quaternion, rotation of all points around the pos vector specified above. Together these two vectors define a pose transformation, used to position and orient the points as needed.

    Other orientations are options in place of quat."""

    scale: Vec3 = np.asarray((1, 1, 1))
    """Scaling of all point coordinates, for types that specify coordinates explicitly. Scaling is applied after the pose transformation."""

    radius: float = Field(
        default_factory=lambda: deepcopy(Flex.model_fields["radius"].default),
    )
    """Radius of all flex elements. It can be zero in 3D, but must be positive in 1D and 2D. The radius affects both collision detection and rendering. In 1D and 2D it is needed to make the elements volumetric.

    Directly passed through to the automatically-generated flex object and have the same meaning."""

    material: MaterialName | list[MaterialName] | None = Field(
        default_factory=lambda: deepcopy(Flex.model_fields["material"].default),
    )
    """If specified, this attribute applies a material to the flex. Note that textures specified in the material will be applied only if the flex has explicit texture coordinates. A single material name is applied to all elements of the flex, or a list gives one material name per element.

    Directly passed through to the automatically-generated flex object and have the same meaning."""

    rgba: Vec4 = Field(
        default_factory=lambda: deepcopy(Flex.model_fields["rgba"].default),
    )
    """Instead of creating material assets and referencing them, this attribute can be used to set color and transparency only. This is not as flexible as the material mechanism, but is more convenient and is often sufficient. If the value of this attribute is different from the internal default, it takes precedence over the material.

    Directly passed through to the automatically-generated flex object and have the same meaning."""

    group: int = Field(
        default_factory=lambda: deepcopy(Flex.model_fields["group"].default),
    )
    """Integer group to which the flex belongs. This attribute can be used for custom tags. It is also used by the visualizer to enable and disable the rendering of entire groups of flexes.

    Directly passed through to the automatically-generated flex object and have the same meaning."""

    flatskin: bool | None = None
    """This attribute determines whether 2D and 3D flexes that are rendered in flexskin mode will use smooth or flat shading. The default smooth shading is suitable in most cases, however if the object is intended to have visible sharp edges (such as a cube) then flat shading is more natural.

    Directly passed through to the automatically-generated flex object and have the same meaning."""

    origin: Vec3 | None = None
    """The origin of the flexcomp. Used for generating a volumetric mesh from an OBJ surface mesh. Each surface triangle is connected to the origin to create a tetrahedron, so the resulting volumetric mesh is guaranteed to be well-formed only for convex shapes."""

    contacts: list[FlexCompContact] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Contact properties grouping."""

    edges: list[FlexCompEdge] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Edge constraint properties grouping."""

    elasticities: list[FlexCompElasticity] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Elasticity properties grouping."""

    pins: list[FlexCompPin] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Pin properties grouping."""

    plugin: Plugin | None = None
    """Plugin for the body."""

    @model_validator(mode="after")
    def validate_mesh(self) -> Self:
        """Checks that a referenced mesh is not combined with options it replaces."""
        if self.mesh is None:
            return self

        if self.file is not None:
            msg = "A flexcomp can use either a mesh asset or a file, not both"
            logger.error(msg)
            raise ValueError(msg)

        if "type" not in self.model_fields_set:
            self.type = FlexCompType.MESH
        elif self.type not in (FlexCompType.MESH, FlexCompType.GMSH):
            msg = f"A mesh asset can only be used with flexcomp type mesh or gmsh, not {self.type.value}"
            logger.error(msg)
            raise ValueError(msg)
        return self
