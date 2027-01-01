# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The `<mesh>` asset and the meshes built from shapes."""

from __future__ import annotations

import threading
from abc import ABC
from collections.abc import Mapping
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Literal,
    NotRequired,
    Self,
    TypedDict,
    Unpack,
    overload,
)

import mujoco
import numpy as np
from pydantic import Field, field_validator, model_validator

from mujoco_mojo.base import whole_file
from mujoco_mojo.mjcf.dependency_path import DepPath
from mujoco_mojo.mjcf.plugin import Plugin
from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.typing import Inertia, MaterialName, MeshName, Vec3, Vec4
from mujoco_mojo.utils.log import get_logger

if TYPE_CHECKING:
    import trimesh
    from OCP.TopoDS import TopoDS_Shape
    from trimesh.typed import BooleanEngineType

    from mujoco_mojo.stochas import UnitSystem

logger = get_logger(__name__)

_COACD_LOCK = threading.Lock()

__all__ = [
    "AnyMesh",
    "Mesh",
    "MeshBox",
    "MeshCone",
    "MeshCylinder",
    "MeshDisc",
    "MeshEllipsoid",
    "MeshGrid",
    "MeshHemisphere",
    "MeshPlate",
    "MeshSphere",
    "MeshSquare",
    "MeshSupersphere",
    "MeshTorus",
    "MeshWedge",
]

# the reference lists `material` last, after the `builtin` and `params` of a builtin mesh
_mesh_start = (
    "name",
    "class_",
    "content_type",
    "file",
    "scale",
    "inertia",
    "smoothnormal",
    "maxhullvert",
    "vertex",
    "normal",
    "texcoord",
    "face",
    "facetexcoord",
    "refpos",
    "refquat",
)
_mesh_attr = (*_mesh_start, "material")
# every builtin mesh writes its shape and a `params` attribute that packs its per-shape fields
_builtin_mesh_attr = (*_mesh_start, "builtin", "params", "material")


class MeshAttributes(TypedDict):
    name: NotRequired[MeshName | None]
    """Name of the mesh."""
    class_: NotRequired[str | None]
    """Defaults class of the mesh."""
    content_type: NotRequired[str | None]
    """Media type of the file."""
    file: NotRequired[DepPath | None]
    """The mesh file."""
    scale: NotRequired[Vec3]
    """Scaling along each axis."""
    inertia: NotRequired[Inertia]
    """How the inertia is computed from the mesh."""
    smoothnormal: NotRequired[bool]
    """Whether vertex normals are averaged without leaving out large angles."""
    maxhullvert: NotRequired[int]
    """Most vertices the convex hull may have."""
    vertex: NotRequired[tuple[tuple[float, float, float], ...] | None]
    """Vertex positions given directly."""
    normal: NotRequired[tuple[tuple[float, float, float], ...] | None]
    """Vertex normals given directly."""
    texcoord: NotRequired[tuple[tuple[float, float], ...] | None]
    """Texture coordinates given directly."""
    face: NotRequired[tuple[tuple[int, int, int], ...] | None]
    """Vertex indices of each triangle."""
    facetexcoord: NotRequired[tuple[tuple[int, int, int], ...] | None]
    """Texture coordinate indices of each triangle."""
    refpos: NotRequired[Vec3]
    """Reference position that the vertices are moved by."""
    refquat: NotRequired[Vec4]
    """Reference orientation that the vertices are rotated by."""
    material: NotRequired[MaterialName | None]
    """Fallback material of the geoms that use the mesh."""


class MeshBase(XMLModel, ABC):
    """Base class from which other mesh classes are built from."""

    tag = "mesh"

    attributes = _mesh_attr
    compiler_asset_dir = "meshdir"
    """The compiler setting naming the folder the file is looked for in."""
    _mjt_obj: ClassVar[mujoco.mjtObj | None] = mujoco.mjtObj.mjOBJ_MESH

    name: MeshName | None = Field(default=None, strict=True)
    """Name of the mesh, used for referencing. If omitted, the mesh name equals the file name without the path and extension."""

    class_: str | None = None
    """Defaults class for setting unspecified attributes (only scale in this case)."""

    content_type: str | None = None
    """If the file attribute is specified, then this sets the Media Type (formerly known as MIME type) of the file to be loaded. Any filename extensions will be overloaded. Currently model/vnd.mujoco.msh, model/obj, and model/stl are supported."""

    file: DepPath | None = None
    """The file from which the mesh will be loaded. The path is determined as described in the meshdir attribute of compiler. The file extension must be "stl", "msh", or "obj" (not case sensitive) specifying the file type. If the file name is omitted, the vertex attribute becomes required."""

    scale: Vec3 = np.array((1, 1, 1))
    """This attribute specifies the scaling that will be applied to the vertex data along each coordinate axis. Negative values are allowed, resulting in flipping the mesh along the corresponding axis."""

    inertia: Inertia = Inertia.LEGACY
    """This attribute controls how the mesh is used when mass and inertia are inferred from geometry. The default value is legacy for backward compatibility, but convex is recommended.

    - convex: Use the mesh's convex hull to compute volume and inertia, assuming uniform density.
    - exact: Compute volume and inertia exactly, even for non-convex meshes. This algorithm requires a well-oriented, watertight mesh and will error otherwise.
    - legacy: Use the legacy algorithm, leads to volume overcounting for non-convex meshes. Though currently the default to avoid breakages, it is not recommended.
    - shell: Assume mass is concentrated on the surface of the mesh. Use the mesh's surface to compute the inertia, assuming uniform surface density.
    """

    smoothnormal: bool = False
    """Controls the automatic generation of vertex normals when normals are not given explicitly. If true, smooth normals are generated by averaging the face normals at each vertex, with weight proportional to the face area. If false, faces at large angles relative to the average normal are excluded from the average. In this way, sharp edges (as in cube edges) are not smoothed."""

    maxhullvert: int = -1
    """Maximum number of vertices in a mesh's convex hull. Currently this is implemented by asking qhull to terminate after maxhullvert vertices. The default value of -1 means "unlimited". Positive values must be larger than 3."""

    vertex: tuple[tuple[float, float, float], ...] | None = None
    """Vertex 3D position data. You can specify position data in the XML using this attribute, or using a binary file, but not both."""

    normal: tuple[tuple[float, float, float], ...] | None = None
    """Vertex 3D normal data. If specified, the number of normals must equal the number of vertices. The model compiler normalizes the normals automatically."""

    texcoord: tuple[tuple[float, float], ...] | None = None
    """2D texture coordinates, which are numbers between 0 and 1. If facetexcoord is omitted, the number of texture coordinate pairs must equal the number of vertices."""

    face: tuple[tuple[int, int, int], ...] | None = None
    """Faces of the mesh. Each face is a sequence of 3 vertex indices, in counter-clockwise order. The indices must be integers between 0 and nvert-1."""

    facetexcoord: tuple[tuple[int, int, int], ...] | None = None
    """Texture coordinate indices for each face corner, corresponding to face. Each index must be an integer between 0 and ntexcoord-1. If omitted, texture coordinates are assumed to be per-vertex and indexed by face."""

    refpos: Vec3 = np.array((0, 0, 0))
    """Reference position relative to which the 3D vertex coordinates are defined. This vector is subtracted from the positions."""

    refquat: Vec4 = np.array((1, 0, 0, 0))
    """Reference orientation relative to which the 3D vertex coordinates and normals are defined. The conjugate of this quaternion is used to rotate the positions and normals. The model compiler normalizes the quaternion automatically."""

    material: MaterialName | None = Field(default=None, strict=True)
    """Fallback material for mesh geoms that do not specify their own material."""

    @model_validator(mode="after")
    def validate_file(self) -> Self:
        # make the file extension lowercase
        if self.file is not None and self.file.suffix.lower() not in [
            ".stl",
            ".msh",
            ".obj",
        ]:
            msg = f'Mesh {self.name}: Invalid file suffix ({self.file.suffix}). Must be ".stl", ".msh", or ".obj".'
            logger.error(msg)
            raise ValueError(msg)

        file_provided = self.file is not None
        vertex_provided = self.vertex is not None

        # a procedural builtin shape (sphere/cone/etc.) carries its geometry via `params`,
        # computed from its own dedicated fields -- file/vertex are mutually exclusive with
        # `builtin` in the real schema (`exclusive builtin file`, `exclusive builtin vertex`),
        # not required alongside it
        if getattr(self, "builtin", "none") != "none":
            if file_provided or vertex_provided:
                msg = f"Mesh {self.name}: file/vertex cannot be combined with a builtin shape ({file_provided=}, {vertex_provided=})."
                logger.error(msg)
                raise ValueError(msg)
            return self

        # a plugin makes the geometry, so neither is needed (MuJoCo accepts a vertex beside one), and a default entry is no mesh
        if self._in_default or getattr(self, "plugin", None) is not None:
            return self

        # otherwise (a plain file/vertex mesh), assert that exactly one of the two is defined
        if not (file_provided ^ vertex_provided):
            msg = f"Mesh {self.name}: One of file or vertex may be provided ({file_provided=}, {vertex_provided=})."
            logger.error(msg)
            raise ValueError(msg)
        return self

    @classmethod
    def _xml_variant(cls, attrs: Mapping[str, str]) -> object:
        return attrs.get("builtin", "none")

    @classmethod
    def _xml_unpack(cls, name: str, text: str) -> dict[str, Any]:
        """Reads `params` as the shape's own fields in the order `non_xml_fields` lists them, which is the order each `params` property packs them in."""
        if name != "params":
            return super()._xml_unpack(name, text)
        return dict(
            zip(cls.non_xml_fields, (float(item) for item in text.split()), strict=True)
        )

    @overload
    @classmethod
    def decompose_mesh(
        cls,
        path: Path,
        threshold: float = 0.05,
        max_convex_hulls: int = -1,
        vertex: Literal[False] = False,
        save_dir: DepPath = ...,
        save_preview: Path | None = None,
        **kwargs: Any,
    ) -> list[Self]: ...

    @classmethod
    @overload
    def decompose_mesh(
        cls,
        path: Path,
        threshold: float = 0.05,
        max_convex_hulls: int = -1,
        vertex: Literal[True] = ...,
        save_dir: None = None,
        save_preview: Path | None = None,
        **kwargs: Any,
    ) -> list[Self]: ...

    @classmethod
    def decompose_mesh(
        cls,
        path: Path,
        threshold: float = 0.05,
        max_convex_hulls: int = -1,
        vertex: bool = False,
        save_dir: DepPath | None = None,
        save_preview: Path | None = None,
        **kwargs: Any,
    ) -> list[Self]:
        """Loads a mesh using trimesh before decomposing it using [CoACD](https://github.com/SarahWeiii/CoACD).

        This comes at the cost of file space, import speed, and runtime (especially for calculating minimum geometric distances).

        Note:
            This may be a good method to wrap in a memory cache as it can be expensive. It is also recommended to use `vertex=False` and `save_dir` if running Monte Carlo.

        Args:
            path (Path): Path to the input STL/OBJ file.
            threshold (float, optional): Surface distance threshold (lower = more parts/more accurate). Defaults to 0.05.
            max_convex_hulls (int, optional): Hard limit on number of hulls. -1 for no limit.
            vertex (bool, optional): If True, the generated meshes will be the vertex type (this is not really suitable for multi-run jobs since the XML file becomes quite large). If False, the save_as parameter becomes required and will save
            save_dir (DepPath, optional): Required when vertex is False. Where to save resulting mesh files if vertex is False. Mesh files are saved with the format `f"{path.stem}_{i}{[path.suffix]}"`.
            save_preview (Path, optional): Where to save a preview of the generated meshes. The meshes are filled with a random color. Example is `Path("mesh_decomposed.obj")`.
            **kwargs (Any): Keyword arguments to pass to CoACD.

        Returns:
            list[Mesh]: Resulting mesh objects.

        Raises:
            ValueError: If `vertex` is False and there is no `save_dir`.
            ModuleNotFoundError: If `coacd` is not installed.
            TypeError: If the file does not load as one triangle mesh, or a part has no color visuals.


        Example:
            Default settings (threshold=0.05, max_convex_hulls=-1), using a Modified [Utah Teapot](https://graphics.cs.utah.edu/teapot/), the historic model developed at the University of Utah

        | Base Model | Without | With   |
        | :--------- | :------ | :----- |
        | N/A        | 61 KB   | 123 KB |
        | ![Utah Teapot mesh](https://raw.githubusercontent.com/Hydrowelder/mujoco-mojo/refs/heads/master/docs/assets/mesh/teapot_original.webp) | ![Its single convex hull](https://raw.githubusercontent.com/Hydrowelder/mujoco-mojo/refs/heads/master/docs/assets/mesh/teapot_without_coacd.webp) | ![Its CoACD parts](https://raw.githubusercontent.com/Hydrowelder/mujoco-mojo/refs/heads/master/docs/assets/mesh/teapot_with_coacd.webp) |


        """
        import trimesh
        import trimesh.visual

        # make sure inputs are valid and mkdir
        if save_dir is None and not vertex:
            msg = f"Mesh {path.stem}: save_dir is required when vertex=False."
            logger.exception(msg)
            raise ValueError(msg)

        try:
            import coacd
        except ModuleNotFoundError:
            msg = "The `coacd` package is required for mesh decomposition. Install with `uv add mujoco-mojo[cad]` or `pip install mujoco-mojo[cad]`"
            logger.exception(msg)
            raise ModuleNotFoundError(msg)

        logger.info(f"Decomposing {path} with {threshold=} and {max_convex_hulls=}")

        # load the original mesh
        t_mesh = trimesh.load(path, force="mesh")
        if not isinstance(t_mesh, trimesh.Trimesh):
            msg = f"Mesh {path.stem}: expected a single triangle mesh, but loaded a {type(t_mesh).__name__}."
            logger.error(msg)
            raise TypeError(msg)

        # prepare the CoACD mesh
        coacd_mesh = coacd.Mesh(t_mesh.vertices, t_mesh.faces)

        # decompose, one at a time, since CoACD runs outside Python's global lock and a caller's threads may get here together
        with _COACD_LOCK:
            result = coacd.run_coacd(
                mesh=coacd_mesh,
                threshold=threshold,
                max_convex_hull=max_convex_hulls,
                **kwargs,
            )

        # convert meshes into Mesh objects
        decomposed_mojo_meshes = []
        base_name = path.stem

        if vertex:
            for i, (verts, faces) in enumerate(result):
                part_mesh = cls(
                    name=MeshName(f"{base_name}_{i}"),
                    vertex=tuple(map(tuple, verts.tolist())),
                    face=tuple(map(tuple, faces.tolist())),
                    inertia=Inertia.CONVEX,  # Guaranteed convex by CoACD
                )
                decomposed_mojo_meshes.append(part_mesh)
        else:
            if save_dir is None:
                raise ValueError("save_dir is required to write the parts")
            save_dir.mkdir(parents=True, exist_ok=True)

            # save meshes to dir
            for i, (vs, fs) in enumerate(result):
                # construct mesh and export
                name = f"{base_name}_{i}"
                export_path = save_dir / f"{name}{path.suffix}"

                part_trimesh = trimesh.Trimesh(vs, fs)
                with whole_file(export_path) as draft:
                    part_trimesh.export(draft)

                # create mojo mesh
                decomposed_mojo_meshes.append(
                    cls(
                        name=MeshName(f"{base_name}_{i}"),
                        file=export_path,
                        inertia=Inertia.CONVEX,
                    )
                )

        if save_preview is not None:
            scene = trimesh.Scene()
            rng = np.random.default_rng(42)
            for i, (vs, fs) in enumerate(result):
                p = trimesh.Trimesh(vs, fs)

                # a fresh trimesh always has color visuals, this narrows the type
                if not isinstance(p.visual, trimesh.visual.ColorVisuals):
                    raise TypeError("The part has no color visuals")
                p.visual.vertex_colors[:, :3] = (rng.random(3) * 255).astype(np.uint8)
                scene.add_geometry(p)
            scene.export(save_preview)
            logger.info(f"Saved decomposition preview to {save_preview}")
        return decomposed_mojo_meshes


class Mesh(MeshBase):
    """This element creates a mesh asset, which can then be referenced from geoms. If the referencing geom type is mesh the mesh is instantiated in the model, otherwise a geometric primitive is automatically fitted to it; see the geom element below.

    MuJoCo works with triangulated meshes. They can be loaded from binary STL files, OBJ files or MSH files with custom format described below, or vertex and face data specified directly in the XML. Software such as MeshLab can be used to convert from other mesh formats to STL or OBJ. While any collection of triangles can be loaded as a mesh and rendered, collision detection works with the convex hull of the mesh as explained in Collision detection. For collisions, nearly coplanar hull faces (whose normals are within 0.01 rad) are merged into flat polygons, and hull vertices slightly protruding from such a polygon are ignored, so the collision shape can be slightly smaller than the convex hull. The mesh appearance (including texture mapping) is controlled by the material and rgba attributes of the referencing geom, similarly to height fields.

    Meshes can have explicit texture coordinates instead of relying on the automated texture mapping mechanism. When provided, these explicit coordinates have priority. Note that texture coordinates can be specified with OBJ files and MSH files, as well as explicitly in the XML with the texcoord attribute, but not via STL files. These mechanism cannot be mixed. So if you have an STL mesh, the only way to add texture coordinates to it is to convert to one of the other supported formats.

    Poorly designed meshes can display rendering artifacts. In particular, the shadow mapping mechanism relies on having some distance between front and back-facing triangle faces. If the faces are repeated, with opposite normals as determined by the vertex order in each triangle, this causes shadow aliasing. The solution is to remove the repeated faces (which can be done in MeshLab) or use a better designed mesh. Flipped faces are checked by MuJoCo for meshes specified as OBJ or XML and an error message is returned.

    The size of the mesh is determined by the 3D coordinates of the vertex data in the mesh file, multiplied by the components of the scale attribute below. Scaling is applied separately for each coordinate axis. Note that negative scaling values can be used to flip the mesh; this is a legitimate operation. The size parameters of the referencing geoms are ignored, similarly to height fields. We also provide a mechanism to translate and rotate the 3D coordinates, using the attributes refpos and refquat.

    A mesh can also be defined without faces (a point cloud essentially). In that case the convex hull is constructed automatically.This makes it easy to construct simple shapes directly in the XML. For example, a pyramid can be created as follows:

    ```xml
    <asset>
        <mesh name="tetrahedron" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
    </asset>
    ```

    Positioning and orienting is complicated by the fact that vertex data in the source asset are often relative to coordinate frames whose origin is not inside the mesh. In contrast, MuJoCo expects the origin of a geom's local frame to coincide with the geometric center of the shape. We resolve this discrepancy by pre-processing the mesh in the compiler, so that it is centered around (0,0,0) and its principal axes of inertia are the coordinate axes. We save the translation and rotation offsets applied to the source asset in mjModel.mesh_pos and mjModel.mesh_quat; these are required if one reads vertex data from the source and needs to re-apply the transform. These offsets are then composed with the referencing geom's position and orientation; see also the mesh attribute of geom below. Fortunately most meshes used in robot models are designed in a coordinate frame centered at the joint. This makes the corresponding MJCF model intuitive: we set the body frame at the joint, so that the joint position is (0,0,0) in the body frame, and simply reference the mesh. Below is an MJCF model fragment of a forearm, containing all the information needed to put the mesh where one would expect it to be. The body position is specified relative to the parent body, namely the upper arm (not shown). It is offset by 35 cm which is the typical length of the human upper arm. If the mesh vertex data were not designed in the above convention, we would have to use the geom position and orientation (or the refpos, refquat mechanism) to compensate, but in practice this is rarely needed.

    ```xml
    <asset>
        <mesh file="forearm.stl"/>
    </asset>

    <body pos="0 0 0.35"/>
        <joint type="hinge" axis="1 0 0"/>
        <geom type="mesh" mesh="forearm"/>
    </body>
    ```

    The inertial computation mentioned above is part of an algorithm used not only to center and align the mesh, but also to infer the mass and inertia of the body to which it is attached. This is done by computing the centroid of the triangle faces, connecting each face with the centroid to form a triangular pyramid, computing the mass and signed inertia of all pyramids (considered solid, or hollow if shellinertia is true) and accumulating them. The sign ensures that pyramids on the outside of the surfaces are subtracted, as can occur with concave geometries. This algorithm can be found in section 1.3.8 of Computational Geometry in C (Second Edition) by Joseph O'Rourke.

    The full list of processing steps applied by the compiler to each mesh is as follows:

    1. For STL meshes, remove any repeated vertices and re-index the faces if needed. If the mesh is not STL, we assume that the desired vertices and faces have already been generated and do not apply removal or re-indexing;
    2. If vertex normals are not provided, generate normals automatically, using a weighted average of the surrounding face normals. If sharp edges are encountered, the renderer uses the face normals to preserve the visual information about the edge, unless smoothnormal is true. Note that normals cannot be provided with STL meshes;
    3. Scale, translate and rotate the vertices and normals, re-normalize the normals in case of scaling. Save these transformations in mjModel.mesh_{pos, quat, scale}.
    4. Construct the convex hull if specified;
    5. Find the centroid of all triangle faces, and construct the union-of-pyramids representation. Triangles whose area is too small (below the mjMINVAL value of 1E-14) result in compile error;
    6. Compute the center of mass and inertia matrix of the union-of-pyramids. Use eigenvalue decomposition to find the principal axes of inertia. Center and align the mesh, saving the translational and rotational offsets for subsequent geom-related computations.
    """

    builtin: Literal["none"] = "none"
    """The built-in shape, `none` for a mesh read from a file or given as data."""

    xml_ignored_attributes = ("builtin",)
    """The attributes that are left out of the XML."""

    children = ("plugin",)
    """The fields written as child elements."""

    # MJCF has no such attribute, only `Proximity` reads it
    non_xml_fields = ("cad_file",)
    """The fields that are not written to the XML."""

    plugin: Plugin | None = None
    """Associate this mesh with an engine plugin. Either plugin or instance are required."""

    cad_file: DepPath | None = None
    """The CAD file the mesh was made from, which `ProximityType.CAD_TO_CAD` measures to, finding it by the mesh's `name` in a state from `prep_for_sim`. `new_from_cad` sets it. A file set by hand has to be in the same frame as the mesh's own vertices, before `refpos`, `refquat` and `scale`. It is not written to XML, but like `file` a `DepPath` is bundled with the model's assets."""

    @classmethod
    def new_from_trimesh(
        cls,
        mesh: trimesh.Trimesh | trimesh.Scene,
        **kwargs: Unpack[MeshAttributes],
    ) -> Self:
        """Creates a Mesh instance from a trimesh object.

        Automatically extracts vertices, faces, and (if present) normals/texcoords.

        Returns:
            The new mesh.

        Raises:
            TypeError: If `mesh` does not come to a single mesh.

        """
        import trimesh
        import trimesh.visual

        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.to_mesh()

        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(f"Expected a mesh, not {type(mesh).__name__}")
        mesh.process(validate=True)
        mesh.fill_holes()

        # mandatory geometry data
        extracted_data: dict[str, Any] = {
            "vertex": tuple(map(tuple, mesh.vertices.tolist())),
            "face": tuple(map(tuple, mesh.faces.tolist())),
        }

        # extract normals (if they exist and weren't provided)
        if "normal" not in kwargs:
            # only pull if the count matches
            v_normals = getattr(mesh, "vertex_normals", None)
            if v_normals is not None and len(v_normals) == len(mesh.vertices):
                extracted_data["normal"] = tuple(map(tuple, v_normals.tolist()))

        # extract texture coordinates (if they exist and weren't provided)
        if "texcoord" not in kwargs:
            if isinstance(mesh.visual, trimesh.visual.TextureVisuals):
                uvs = mesh.visual.uv
                if uvs is not None and len(uvs) == len(mesh.vertices):
                    extracted_data["texcoord"] = tuple(map(tuple, uvs.tolist()))

        # merge kwargs
        final_attrs = {**extracted_data, **kwargs}

        return cls(**final_attrs)

    @classmethod
    def new_from_cad(
        cls,
        source: Path | TopoDS_Shape,
        us: UnitSystem,
        tolerance: float | None = None,
        save_dir: Path | None = None,
        **kwargs: Unpack[MeshAttributes],
    ) -> Self:
        """Creates a Mesh from a CAD file or an OpenCASCADE shape, meshing its surfaces.

        Every part goes into the one mesh, placed where the file or shape puts it. Needs the `cad` extra (`pip install mujoco-mojo[cad]`).

        MuJoCo treats the result as any other mesh, so collisions use its convex hull, which fills in holes and hollows.

        Args:
            source (Path | TopoDS_Shape): Path to a STEP (`.step`, `.stp`), IGES (`.iges`, `.igs`) or BREP (`.brep`, `.brp`) file, or any OpenCASCADE shape, such as the `wrapped` attribute of a build123d part. A shape needs a `name` and a `save_dir`, where it is written as `<name>.brep`.
            us (UnitSystem): The model's unit system. A STEP or IGES file's own length unit is converted to it. A BREP file and a shape record no unit, and are read as millimeters, as is a STEP file that declares none. Correct a missing or wrong unit with `scale`, such as `scale=(25.4, 25.4, 25.4)` for one in inches.
            tolerance (float, optional): How closely the mesh follows curved surfaces (OpenCASCADE's linear deflection), in the model's length unit and before `scale`, such as `0.1 * us.millimeter`. A smaller value makes more triangles. It is a target and not a strict limit, since the middle of a triangle can sit nearly twice as far off. It sets the fit of the mesh, which collisions and the mesh algorithms of `Proximity` work from, and has no effect on `ProximityType.CAD_TO_CAD`, which measures the CAD shape. Defaults to 0.01 mm.
            save_dir (Path, optional): Where to write the mesh, as `<name>.obj`. Without it the vertices go into the XML, which grows large for a detailed part. A relative one starts from the working directory, so give an absolute one if the model sets `meshdir` or `assetdir`, which bundling puts in front of a relative path.
            **kwargs (MeshAttributes): Standard MuJoCo mesh attributes. `name` defaults to the file's name.

        Returns:
            The new mesh.

        Raises:
            ValueError: If a shape is given without a `name` and a `save_dir`, or no surfaces could be meshed.

        Example:
            ```python
            mojo.Mesh.new_from_cad(Path("bracket.step"), us=mojo_model.us, save_dir=Path("meshes"))
            ```

        """
        import trimesh

        from mujoco_mojo.utils.cad import read_shape, tessellated, write_brep

        if isinstance(source, Path):
            name = kwargs.get("name") or MeshName(source.stem)
            path = source
        else:
            name = kwargs.get("name")
            if name is None or save_dir is None:
                msg = "A shape has no file of its own, so give `new_from_cad` a `name` and a `save_dir` to write it to."
                logger.error(msg)
                raise ValueError(msg)
            path = save_dir / f"{name}.brep"
            write_brep(source, path)

        # the shape is in millimeters, as is the deflection
        deflection = 0.01 if tolerance is None else tolerance / float(us.millimeter)
        vertices, triangles = tessellated(read_shape(path), deflection)
        if len(triangles) == 0:
            msg = f"Mesh {name}: no surfaces could be meshed."
            logger.error(msg)
            raise ValueError(msg)

        # in meters, which the tolerances of trimesh for merging points and dropping slivers are made for
        mesh = trimesh.Trimesh(vertices / 1000, triangles, process=False)

        # each CAD face is meshed on its own, so the seams are joined to close the surface, which leaves faces of no area that MuJoCo refuses
        mesh.merge_vertices()
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.remove_unreferenced_vertices()

        mesh.apply_scale(float(us.meter))

        attributes: MeshAttributes = {**kwargs, "name": name}

        if save_dir is None:
            attributes["vertex"] = tuple(
                (x, y, z) for x, y, z in mesh.vertices.tolist()
            )
            attributes["face"] = tuple((a, b, c) for a, b, c in mesh.faces.tolist())
        else:
            save_dir.mkdir(parents=True, exist_ok=True)
            export_path = DepPath(save_dir / f"{name}.obj")

            with whole_file(export_path) as draft:
                mesh.export(
                    draft,
                    include_normals=False,
                    include_color=False,
                    include_texture=False,
                )
            attributes["file"] = export_path

        cad_mesh = cls(**attributes)
        # absolute, since a trial may run from another folder
        cad_mesh.cad_file = DepPath(path.resolve())
        return cad_mesh

    @classmethod
    def new_frustum(
        cls,
        radius_bottom: float,
        radius_top: float,
        height: float,
        sections: int = 32,
        wall_thickness: float = 0.0,
        engine: BooleanEngineType = None,
        base_at_zero: bool = True,
        **kwargs: Unpack[MeshAttributes],
    ) -> Self:
        """Generates a conical frustum (tapered cylinder).

        Args:
            radius_bottom (float): Radius at z = -height/2.
            radius_top (float): Radius at z = +height/2.
            height (float): Total height of the frustum.
            sections (int): Number of radial segments.
            wall_thickness (float): Thickness of the walls (makes a hollow frustum if not equal to zero).
            engine (BooleanEngineType): Which engine to use for boolean subtraction (only used for hollow volumes, recommended to use "manifold" but requires `manifold3d`).
            base_at_zero (bool): Whether or not to shift the volume so it sits on z=0 instead of underground.
            **kwargs (MeshAttributes): Standard MuJoCo mesh attributes (name, inertia, etc.)

        Returns:
            The new mesh.

        Example:
            ![Two frustums](https://raw.githubusercontent.com/Hydrowelder/mujoco-mojo/refs/heads/master/docs/assets/mesh/frustums.webp)

            Two frustums generated using this method. The red frustum has its wall thickness set to 0 and its bottom radius is greater than the top. The cyan frustum has a non-zero wall thickness and a larger top radius than the bottom resulting in a hollow volume. The cyan frustum has more sections than the red.

        """
        import trimesh

        # create the outer mesh
        mesh = trimesh.creation.cylinder(radius=1.0, height=height, sections=sections)

        def taper_mesh(m: trimesh.Trimesh, r_b: float, r_t: float) -> None:
            verts = m.vertices.copy()
            # Dynamically find the midpoint of the specific mesh's height extent
            z_ext = m.bounds[:, 2]
            z_mid = (z_ext[1] - z_ext[0]) / 4

            mask_top = verts[:, 2] > z_mid
            mask_bottom = verts[:, 2] < -z_mid

            verts[mask_top, :2] *= r_t
            verts[mask_bottom, :2] *= r_b
            m.vertices = verts

        taper_mesh(mesh, radius_bottom, radius_top)

        if wall_thickness != 0:
            inner = trimesh.creation.cylinder(
                radius=1.0, height=height + 0.02, sections=sections
            )
            taper_mesh(
                inner, radius_bottom - wall_thickness, radius_top - wall_thickness
            )

            # perform boolean subtraction to make it hollow
            # Note: This requires the 'manifold' or 'blender' engine installed for trimesh,
            # otherwise it falls back to a simpler but less robust internal boolean.
            mesh = mesh.difference(inner, engine=engine)

        if base_at_zero:
            mesh.apply_translation([0, 0, height / 2])
        return cls.new_from_trimesh(mesh, **kwargs)

    @classmethod
    def new_hollow_box(
        cls,
        width: float,
        depth: float,
        height: float,
        wall_thickness: float = 0.02,
        engine: BooleanEngineType = None,
        base_at_zero: bool = True,
        **kwargs: Unpack[MeshAttributes],
    ) -> Self:
        """Generates an open-top box with physical wall thickness (concave bin).

        Args:
            width (float): Total outer dimension along X.
            depth (float): Total outer dimension along Y.
            height (float): Total outer dimension along Z.
            wall_thickness (float): Thickness of the walls and bottom floor.
            engine (BooleanEngineType): Engine to use for boolean subtraction.
            base_at_zero (bool): Shift volume so it sits on z=0 instead of underground.
            **kwargs (MeshAttributes): Standard MuJoCo mesh attributes (name, inertia, etc.)

        Returns:
            The new mesh.

        """
        import trimesh

        # outer box centered at (0, 0, 0)
        outer = trimesh.creation.box(extents=(width, depth, height))

        # inner cutout box
        inner = trimesh.creation.box(
            extents=(width - (2 * wall_thickness), depth - (2 * wall_thickness), height)
        )

        # shift the inner tool up by the floor thickness
        inner.apply_translation([0, 0, wall_thickness])

        mesh = outer.difference(inner, engine=engine)

        if base_at_zero:
            mesh.apply_translation([0, 0, height / 2])

        return cls.new_from_trimesh(mesh, **kwargs)


class MeshSphere(MeshBase):
    """Repeated subdivisions of a unit icosahedron ("icosphere").

    ![Sphere mesh](https://raw.githubusercontent.com/google-deepmind/mujoco/refs/heads/main/doc/images/XMLreference/s.png)
    """

    builtin: Literal["sphere"] = "sphere"
    """The built-in shape of this mesh."""

    attributes = _builtin_mesh_attr
    non_xml_fields = ("subdivision",)
    """The fields that are not written to the XML."""

    subdivision: int
    """integer in [0-4]: The number of subdivisions to apply to icosahedron faces."""

    @field_validator("subdivision")
    @classmethod
    def validate_subdivision(cls, v: int) -> int:
        """Requires a subdivision level from 0 to 4."""
        if not 0 <= v <= 4:
            msg = "subdivision must be in [0, 4]"
            logger.error(msg)
            raise ValueError(msg)
        return v

    @property
    def params(self) -> tuple[int]:
        """Packs `subdivision` into the single `params` attribute real MuJoCo actually expects for a procedural mesh (the per-shape fields above are mojo's own friendlier surface)."""
        return (self.subdivision,)


class MeshHemisphere(MeshBase):
    """Quad-projected hemisphere.

    ![Hemisphere mesh](https://raw.githubusercontent.com/google-deepmind/mujoco/refs/heads/main/doc/images/XMLreference/h.png)
    """

    builtin: Literal["hemisphere"] = "hemisphere"
    """The built-in shape of this mesh."""

    attributes = _builtin_mesh_attr
    non_xml_fields = ("resolution",)
    """The fields that are not written to the XML."""

    resolution: int
    """integer in [0-10]: Equator discretization of one hemisphere quadrant."""

    @field_validator("resolution")
    @classmethod
    def validate_resolution(cls, v: int) -> int:
        """Requires a resolution from 0 to 10."""
        if not 0 <= v <= 10:
            msg = "resolution must be in [0, 10]"
            logger.error(msg)
            raise ValueError(msg)
        return v

    @property
    def params(self) -> tuple[int]:
        """Packs `resolution` into the single `params` attribute real MuJoCo actually expects for a procedural mesh (the per-shape fields above are mojo's own friendlier surface)."""
        return (self.resolution,)


class MeshCone(MeshBase):
    """Cone mesh from top and bottom polygons.

    ![Cone mesh](https://raw.githubusercontent.com/google-deepmind/mujoco/refs/heads/main/doc/images/XMLreference/c.png)
    """

    builtin: Literal["cone"] = "cone"
    """The built-in shape of this mesh."""

    attributes = _builtin_mesh_attr
    non_xml_fields = ("nvert", "radius")
    """The fields that are not written to the XML."""

    nvert: int
    """integer >= 3: The number of vertices in the polygon."""

    radius: float
    """real in [0, 1]: The radius of the top face."""

    @field_validator("nvert")
    @classmethod
    def validate_nvert(cls, v: int) -> int:
        """Requires at least 3 vertices."""
        if v < 3:
            msg = "nvert must be >= 3"
            logger.error(msg)
            raise ValueError(msg)
        return v

    @field_validator("radius")
    @classmethod
    def validate_radius(cls, v: float) -> float:
        """Requires a radius from 0 to 1."""
        if not 0 <= v <= 1:
            msg = "radius must be in [0, 1]"
            logger.error(msg)
            raise ValueError(msg)
        return v

    @property
    def params(self) -> tuple[int, float]:
        """Packs `nvert`/`radius` into the single `params` attribute real MuJoCo actually expects for a procedural mesh (the per-shape fields above are mojo's own friendlier surface)."""
        return (self.nvert, self.radius)


class MeshSupersphere(MeshBase):
    """Supersphere (superellipsoid) shape.

    ![Supersphere mesh](https://raw.githubusercontent.com/google-deepmind/mujoco/refs/heads/main/doc/images/XMLreference/ss.png)
    """

    builtin: Literal["supersphere"] = "supersphere"
    """The built-in shape of this mesh."""

    attributes = _builtin_mesh_attr
    non_xml_fields = ("resolution", "e", "n")
    """The fields that are not written to the XML."""

    resolution: int
    """integer >= 3: Longitude and latitude discretization."""

    e: float
    """real >= 0: The 'east-west' exponent."""

    n: float
    """real >= 0: The 'north-south' exponent."""

    @field_validator("resolution")
    @classmethod
    def validate_resolution(cls, v: int) -> int:
        """Requires a resolution of at least 3."""
        if v < 3:
            msg = "resolution must be >= 3"
            logger.error(msg)
            raise ValueError(msg)
        return v

    @field_validator("e", "n")
    @classmethod
    def validate_non_negative(cls, v: float) -> float:
        """Rejects a negative exponent."""
        if v < 0:
            msg = "must be >= 0"
            logger.error(msg)
            raise ValueError(msg)
        return v

    @property
    def params(self) -> tuple[int, float, float]:
        """Packs `resolution`/`e`/`n` into the single `params` attribute real MuJoCo actually expects for a procedural mesh (the per-shape fields above are mojo's own friendlier surface)."""
        return (self.resolution, self.e, self.n)


class MeshTorus(MeshBase):
    """Supertorus (generalized torus) shape.

    ![Torus mesh](https://raw.githubusercontent.com/google-deepmind/mujoco/refs/heads/main/doc/images/XMLreference/st.png)
    """

    builtin: Literal["supertorus"] = "supertorus"
    """The built-in shape of this mesh."""

    attributes = _builtin_mesh_attr
    non_xml_fields = ("resolution", "radius", "s", "t")
    """The fields that are not written to the XML."""

    resolution: int
    """integer >= 3: Discretization of both circumferences."""

    radius: float
    """real in (0, 1]: Minor radius of the torus."""

    s: float
    """real > 0: The 'squareness' of minor sections."""

    t: float
    """real > 0: The 'squareness' of major sections."""

    @field_validator("resolution")
    @classmethod
    def validate_resolution(cls, v: int) -> int:
        """Requires a resolution of at least 3."""
        if v < 3:
            msg = "resolution must be >= 3"
            logger.error(msg)
            raise ValueError(msg)
        return v

    @field_validator("radius")
    @classmethod
    def validate_radius(cls, v: float) -> float:
        """Requires a radius above 0 and at most 1."""
        if not 0 < v <= 1:
            msg = "radius must be in (0, 1]"
            logger.error(msg)
            raise ValueError(msg)
        return v

    @field_validator("s", "t")
    @classmethod
    def validate_positive(cls, v: float) -> float:
        """Requires a positive value."""
        if v <= 0:
            msg = "must be > 0"
            logger.error(msg)
            raise ValueError(msg)
        return v

    @property
    def params(self) -> tuple[int, float, float, float]:
        """Packs `resolution`/`radius`/`s`/`t` into the single `params` attribute real MuJoCo actually expects for a procedural mesh (the per-shape fields above are mojo's own friendlier surface)."""
        return (self.resolution, self.radius, self.s, self.t)


class MeshWedge(MeshBase):
    """Slice of a unit spherical shell.

    ![Wedge mesh](https://raw.githubusercontent.com/google-deepmind/mujoco/refs/heads/main/doc/images/XMLreference/w.png)
    """

    builtin: Literal["wedge"] = "wedge"
    """The built-in shape of this mesh."""

    attributes = _builtin_mesh_attr
    non_xml_fields = ("res_phi", "res_theta", "fov_phi", "fov_theta", "gamma")
    """The fields that are not written to the XML."""

    res_phi: int
    """integer >= 0: Vertical resolution of the slice."""

    res_theta: int
    """integer >= 0: Horizontal resolution of the slice."""

    fov_phi: float
    """real in (0, 180]: Horizontal field of view (degrees)."""

    fov_theta: float
    """real in (0, 90]: Vertical field of view (degrees)."""

    gamma: float
    """real in [0, 1]: Foveal deformation of the discretization."""

    @field_validator("res_phi", "res_theta")
    @classmethod
    def validate_non_negative(cls, v: int) -> int:
        """Rejects a negative resolution."""
        if v < 0:
            msg = "must be >= 0"
            logger.error(msg)
            raise ValueError(msg)
        return v

    @field_validator("fov_phi")
    @classmethod
    def validate_fov_phi(cls, v: float) -> float:
        """Requires `fov_phi` above 0 and at most 180 degrees."""
        if not 0 < v <= 180:
            msg = "fov_phi must be in (0, 180]"
            logger.error(msg)
            raise ValueError(msg)
        return v

    @field_validator("fov_theta")
    @classmethod
    def validate_fov_theta(cls, v: float) -> float:
        """Requires `fov_theta` above 0 and at most 90 degrees."""
        if not 0 < v <= 90:
            msg = "fov_theta must be in (0, 90]"
            logger.error(msg)
            raise ValueError(msg)
        return v

    @field_validator("gamma")
    @classmethod
    def validate_gamma(cls, v: float) -> float:
        """Requires `gamma` from 0 to 1."""
        if not 0 <= v <= 1:
            msg = "gamma must be in [0, 1]"
            logger.error(msg)
            raise ValueError(msg)
        return v

    @property
    def params(self) -> tuple[int, int, float, float, float]:
        """Packs `res_phi`/`res_theta`/`fov_phi`/`fov_theta`/`gamma` into the single `params` attribute real MuJoCo actually expects for a procedural mesh (the per-shape fields above are mojo's own friendlier surface)."""
        return (self.res_phi, self.res_theta, self.fov_phi, self.fov_theta, self.gamma)


class MeshPlate(MeshBase):
    """A rectangular plate with given resolution in each dimension. This mesh is designed to be used by the tactile sensor, which reports data at the vertices."""

    builtin: Literal["plate"] = "plate"
    """The built-in shape of this mesh."""

    attributes = _builtin_mesh_attr
    non_xml_fields = ("res_x", "res_y")
    """The fields that are not written to the XML."""

    res_x: int
    """integer > 0: Horizontal resolution of the plate."""

    res_y: int
    """integer > 0: Vertical resolution of the plate."""

    @field_validator("res_x", "res_y")
    @classmethod
    def validate_positive(cls, v: int) -> int:
        """Requires a positive resolution."""
        if v <= 0:
            msg = "must be > 0"
            logger.error(msg)
            raise ValueError(msg)
        return v

    @property
    def params(self) -> tuple[int, int]:
        """Packs `res_x`/`res_y` into the single `params` attribute real MuJoCo actually expects for a procedural mesh (the per-shape fields above are mojo's own friendlier surface)."""
        return (self.res_x, self.res_y)


class _MeshCountSpacing(MeshBase, ABC):
    """Shared fields of the builtin meshes that are generated from a vertex count and a spacing along each axis. A concrete class sets `builtin` and `attributes` itself, since `builtin` has a different literal value in each."""

    count: tuple[int, int, int]
    """3 integers: Number of vertices along each axis."""

    spacing: Vec3
    """3 reals: Spacing along each axis."""


class _MeshCountSpacingDim(_MeshCountSpacing, ABC):
    """Builtin meshes generated from a count, a spacing, and an optional dimensionality."""

    non_xml_fields = ("count", "spacing", "dim")

    dim: Literal[2, 3] = 3
    """Mesh dimensionality. If 3 (default), creates a volumetric tetrahedral mesh. If 2, creates a triangulated 2D surface mesh. A mesh without volume changes a `legacy` inertia (including an explicit one) to `shell`."""

    @property
    def params(self) -> tuple[float, ...]:
        """Packs `count`/`spacing`/`dim` into the single `params` attribute real MuJoCo actually expects for a procedural mesh (the per-shape fields above are mojo's own friendlier surface)."""
        return (*self.count, *(float(v) for v in self.spacing), self.dim)

    @classmethod
    def _xml_unpack(cls, name: str, text: str) -> dict[str, Any]:
        if name != "params":
            return super()._xml_unpack(name, text)
        c0, c1, c2, s0, s1, s2, dim = (float(item) for item in text.split())
        return {
            "count": (int(c0), int(c1), int(c2)),
            "spacing": [s0, s1, s2],
            "dim": int(dim),
        }


class _MeshCountSpacingFlat(_MeshCountSpacing, ABC):
    """Builtin meshes generated from a count and a spacing that are always 2D surfaces, so they have no `dim`."""

    non_xml_fields = ("count", "spacing")

    @property
    def params(self) -> tuple[float, ...]:
        """Packs `count`/`spacing` into the single `params` attribute real MuJoCo actually expects for a procedural mesh (the per-shape fields above are mojo's own friendlier surface)."""
        return (*self.count, *(float(v) for v in self.spacing))

    @classmethod
    def _xml_unpack(cls, name: str, text: str) -> dict[str, Any]:
        if name != "params":
            return super()._xml_unpack(name, text)
        c0, c1, c2, s0, s1, s2 = (float(item) for item in text.split())
        return {"count": (int(c0), int(c1), int(c2)), "spacing": [s0, s1, s2]}

    @model_validator(mode="after")
    def validate_count(self) -> Self:
        if self.count[0] <= 0 or self.count[1] <= 0:
            msg = "count must be positive along the first two axes"
            logger.error(msg)
            raise ValueError(msg)
        if self.count[2] != 1:
            msg = "count[2] must be 1"
            logger.error(msg)
            raise ValueError(msg)
        return self


class _MeshShell(_MeshCountSpacingDim, ABC):
    """Builtin meshes that are a grid projected onto a shape."""

    @model_validator(mode="after")
    def validate_count(self) -> Self:
        if any(c < 2 for c in self.count):
            msg = "count must be at least 2 along every axis"
            logger.error(msg)
            raise ValueError(msg)
        return self


class MeshGrid(_MeshCountSpacingDim):
    """A regular grid of vertices. If `dim` is 3 (default), creates a volumetric tetrahedral mesh. If `dim` is 2, creates a triangulated 2D surface mesh."""

    builtin: Literal["grid"] = "grid"
    """The built-in shape of this mesh."""
    attributes = _builtin_mesh_attr

    @model_validator(mode="after")
    def validate_count(self) -> Self:
        """Requires positive counts."""
        if any(c <= 0 for c in self.count):
            msg = "count must be positive"
            logger.error(msg)
            raise ValueError(msg)
        for axis, c in enumerate(self.count):
            if axis >= self.dim and c != 1:
                msg = "count must be 1 along the axes beyond dim"
                logger.error(msg)
                raise ValueError(msg)
            # MuJoCo reports "Failed to create grid mesh" for a single vertex along an axis within dim
            if axis < self.dim and c < 2:
                msg = "count must be at least 2 along the axes within dim"
                logger.error(msg)
                raise ValueError(msg)
        return self


class MeshBox(_MeshShell):
    """A procedural box mesh. If `dim` is 3 (default), creates a volumetric tetrahedral mesh. If `dim` is 2, creates a triangular surface mesh."""

    builtin: Literal["box"] = "box"
    """The built-in shape of this mesh."""
    attributes = _builtin_mesh_attr


class MeshCylinder(_MeshShell):
    """A procedural cylinder mesh. If `dim` is 3 (default), creates a volumetric tetrahedral mesh. If `dim` is 2, creates a triangular surface mesh."""

    builtin: Literal["cylinder"] = "cylinder"
    """The built-in shape of this mesh."""
    attributes = _builtin_mesh_attr


class MeshEllipsoid(_MeshShell):
    """A procedural ellipsoid mesh. If `dim` is 3 (default), creates a volumetric tetrahedral mesh. If `dim` is 2, creates a triangular surface mesh."""

    builtin: Literal["ellipsoid"] = "ellipsoid"
    """The built-in shape of this mesh."""
    attributes = _builtin_mesh_attr


class MeshSquare(_MeshCountSpacingFlat):
    """A 2D triangulated square surface mesh. `count` is the number of vertices along the x and y axes (the last must be 1). Because it has no volume, a `legacy` mesh inertia (including an explicit one) is changed to `shell`."""

    builtin: Literal["square"] = "square"
    """The built-in shape of this mesh."""
    attributes = _builtin_mesh_attr


class MeshDisc(_MeshCountSpacingFlat):
    """A 2D triangulated disc surface mesh. `count` is the number of vertices along the radial and angular directions (the last must be 1). Because it has no volume, a `legacy` mesh inertia (including an explicit one) is changed to `shell`."""

    builtin: Literal["disc"] = "disc"
    """The built-in shape of this mesh."""
    attributes = _builtin_mesh_attr


AnyMesh = Annotated[
    MeshSphere
    | MeshHemisphere
    | MeshCone
    | MeshSupersphere
    | MeshTorus
    | MeshWedge
    | MeshPlate
    | MeshGrid
    | MeshBox
    | MeshCylinder
    | MeshEllipsoid
    | MeshSquare
    | MeshDisc
    | Mesh,
    Field(discriminator="builtin"),
]

if __name__ == "__main__":
    MeshPlate(res_x=1, res_y=2)

    Mesh.decompose_mesh(path=Path())
    breakpoint()
