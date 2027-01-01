# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""The root `<mujoco>` element of a model."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self
from xml.etree.ElementTree import Element, ParseError

import mujoco
import numpy as np
from defusedxml import ElementTree
from pydantic import Field, SerializerFunctionWrapHandler, model_serializer

import mujoco_mojo.utils.utils as utils
from mujoco_mojo.mj_state import MjState
from mujoco_mojo.mjcf.custom import Custom
from mujoco_mojo.mjcf.defaults import DEFAULT_ANGLE, DEFAULT_EULERSEQ
from mujoco_mojo.mjcf.dependency_path import DepPath
from mujoco_mojo.mjcf.extension import Extension
from mujoco_mojo.mjcf.mujoco_attr.actuator import Actuator
from mujoco_mojo.mjcf.mujoco_attr.asset import Asset
from mujoco_mojo.mjcf.mujoco_attr.asset_attr.mesh import Mesh
from mujoco_mojo.mjcf.mujoco_attr.body import Body, WorldBody
from mujoco_mojo.mjcf.mujoco_attr.body_attr.geom import AnyGeom, GeomMesh
from mujoco_mojo.mjcf.mujoco_attr.compiler import Compiler
from mujoco_mojo.mjcf.mujoco_attr.contact import Contact
from mujoco_mojo.mjcf.mujoco_attr.default import Default
from mujoco_mojo.mjcf.mujoco_attr.deformable import Deformable
from mujoco_mojo.mjcf.mujoco_attr.equality import Equality
from mujoco_mojo.mjcf.mujoco_attr.keyframe import Keyframe
from mujoco_mojo.mjcf.mujoco_attr.keyframe_attr.key import Key
from mujoco_mojo.mjcf.mujoco_attr.keyframe_attr.key_state import KeyVector
from mujoco_mojo.mjcf.mujoco_attr.option import Option
from mujoco_mojo.mjcf.mujoco_attr.sensor import Sensor
from mujoco_mojo.mjcf.mujoco_attr.size import Size
from mujoco_mojo.mjcf.mujoco_attr.statistic import Statistic
from mujoco_mojo.mjcf.mujoco_attr.tendon import Tendon
from mujoco_mojo.mjcf.mujoco_attr.visual import Visual
from mujoco_mojo.mjcf.pose import PoseQuat
from mujoco_mojo.mjcf.pose_context import HasPose, PoseContext
from mujoco_mojo.mjcf.xml_include import expand_includes
from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.mjcf.xml_reader import read_xml
from mujoco_mojo.typing import Angle, EulerSeq, KeyName, ModelName
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.utils import is_empty_list, to_pretty_xml

if TYPE_CHECKING:
    from mujoco_mojo.mjcf.meta.frame import Frame
    from mujoco_mojo.stochas import UnitSystem

logger = get_logger(__name__)

__all__ = ["Mujoco"]


def _compiler_setting(root: Element, name: str) -> str | None:
    """The value every `compiler` element of a document gives for the attribute `name`, or `None` if none does."""
    values = {c.attrib[name] for c in root.findall("compiler") if name in c.attrib}
    if len(values) > 1:
        msg = f"Inconsistent compiler {name} settings: {sorted(values)}. All compiler tags must match."
        logger.error(msg)
        raise ValueError(msg)
    return next(iter(values), None)


def _fill_key_elements(
    element: Element, resolved: Mapping[str, Mapping[KeyVector, np.ndarray]]
) -> None:
    """Sets the vectors in `resolved` on the `key` elements of the same name in `element`."""
    for key_element in element.iter("key"):
        vectors = resolved.get(key_element.get("name", ""))
        if vectors is None:
            continue
        for vector, values in vectors.items():
            key_element.set(vector, " ".join(map(str, values.tolist())))


def _key_id(model: mujoco.MjModel, key: KeyName | int) -> int:
    """The ID of `key`, given by name or by index, raising when `model` has no such key."""
    if isinstance(key, int):
        if not 0 <= key < model.nkey:
            msg = f"The model has {model.nkey} keys, so it has no key {key}."
            logger.error(msg)
            raise ValueError(msg)
        return key

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, key)
    if key_id == -1:
        msg = f"The model has no key named '{key}'."
        logger.error(msg)
        raise ValueError(msg)
    return key_id


def _geoms_of(parent: Body | Frame) -> Iterator[AnyGeom]:
    """The geoms of a body or frame, those in its frames included."""
    yield from parent.geoms
    for frame in parent.frames:
        yield from _geoms_of(frame)


def _with_compiler_dir(path: Path, directory: Path | None, strippath: bool) -> Path:
    """Completes a file name the way MuJoCo does: `strippath` removes any directory from it, an absolute path is then used as it is, and otherwise the compiler directory goes in front of it.

    A relative `directory` is relative to the working directory, which is where every `DepPath` is resolved from.

    Returns:
        The completed path.

    """
    if strippath:
        path = Path(path.name)
    if path.is_absolute() or directory is None:
        return path
    return directory / path


def _drop_unset(value: object, data: Any) -> None:
    """Removes from `data`, the dump of `value`, every field that was left alone."""
    if isinstance(value, XMLModel):
        for name in type(value).model_fields:
            if name not in data:
                continue
            if value._is_unset(name):
                del data[name]
            else:
                _drop_unset(value.__dict__[name], data[name])
    elif isinstance(value, list):
        for item, dumped in zip(value, data, strict=False):
            _drop_unset(item, dumped)


class Mujoco(XMLModel):
    """The unique top-level element, identifying the XML file as an MJCF model file."""

    tag = "mujoco"

    attributes = ("model",)
    xml_ignored_attributes = (
        "{http://www.w3.org/2001/XMLSchema-instance}noNamespaceSchemaLocation",
        "{http://www.w3.org/2001/XMLSchema-instance}schemaLocation",
    )
    """An editor's hint for where the schema is, which MuJoCo skips."""
    children = (
        "options",
        "compilers",
        "sizes",
        "statistics",
        "defaults",
        "assets",
        "worldbody",
        "deformables",
        "contacts",
        "equalities",
        "tendons",
        "actuators",
        "sensors",
        "keyframes",
        "visuals",
        "customs",
        "extensions",
    )
    """The fields written as child elements."""
    non_xml_fields = ("plugin_libraries",)
    """The fields that are not written to the XML."""

    model: ModelName | None = Field(default=None, strict=True)
    """The name of the model. This name is shown in the title bar of simulate.cc."""

    worldbody: WorldBody = Field(default_factory=WorldBody)
    """World body of the model. There can be only one. An empty one is not written to the XML."""

    options: list[Option] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Simulation options."""

    compilers: list[Compiler] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Compiler options."""

    sizes: list[Size] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Size parameter options."""

    statistics: list[Statistic] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Model statistic overrides."""

    assets: list[Asset] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Assets definitions in the model."""

    deformables: list[Deformable] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Deformables elements definitions in the model."""

    contacts: list[Contact] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Contact elements definitions in the model."""

    equalities: list[Equality] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Equality constraint definition grouping."""

    tendons: list[Tendon] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Tendon definition grouping."""

    actuators: list[Actuator] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Actuator definition grouping."""

    sensors: list[Sensor] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Sensor definition grouping."""

    keyframes: list[Keyframe] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Keyframe definition grouping."""

    visuals: list[Visual] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Visual definition grouping."""

    defaults: list[Default] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Default classes, which give elements the values they do not set themselves."""

    customs: list[Custom] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Custom definitions grouping."""

    extensions: list[Extension] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Extension definitions grouping."""

    plugin_libraries: list[Path] = Field(
        default_factory=list,
        exclude_if=is_empty_list,
    )
    """Shared libraries (`.so`, `.dll`, or `.dylib`) that provide the engine plugins this model names. Mojo only, so they are not written to the XML. A trial records each one's checksum in `plugins.json`. They are loaded by `load_plugin_libraries`, or when the model is compiled if the `general.load_plugin_libraries` setting is on."""

    @property
    def _layered(self) -> bool:
        """Whether one value can override another, through a default class or a repeated settings section, so that setting MuJoCo's own default means something."""
        sections = (
            self.compilers,
            self.options,
            self.sizes,
            self.statistics,
            self.visuals,
        )
        return bool(self.defaults) or any(len(section) > 1 for section in sections)

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler) -> Any:
        """Saves a layered model without what it left alone, which reading it back would otherwise count as set, so that it overrode what is under it."""
        data = handler(self)
        if self._layered:
            _drop_unset(self, data)
        return data

    def to_xml(
        self,
        compiler_degrees: Angle,
        compiler_eulerseq: EulerSeq,
        exclude_default: bool = True,
        keep_set: bool = False,
    ) -> Element:
        """The model as an XML element."""
        element = super().to_xml(
            compiler_degrees=compiler_degrees,
            compiler_eulerseq=compiler_eulerseq,
            exclude_default=exclude_default,
            keep_set=keep_set or self._layered,
        )
        # every model has a world body, so an empty one says nothing
        for world in element.findall("worldbody"):
            if not len(world):
                element.remove(world)
        return element

    def load_plugin_libraries(self) -> None:
        """Loads the libraries in `plugin_libraries` into MuJoCo, so the model can be compiled with the plugins they provide.

        Loading a library runs its code, so only list libraries you trust. Each library is loaded once per process.

        Raises:
            FileNotFoundError: A listed library is not a file.

        """
        from mujoco_mojo.utils.plugins import load_plugin_libraries

        load_plugin_libraries(self.plugin_libraries)

    def _prepare_plugins(self) -> None:
        """Loads `plugin_libraries` before a compile when the `general.load_plugin_libraries` setting is on."""
        if self.plugin_libraries:
            from mujoco_mojo.utils.plugins import load_plugin_libraries_if_allowed

            load_plugin_libraries_if_allowed(self)

    @property
    def compiler_degree_settings(self) -> Angle:
        """The unified Angle setting. If no compiler sets one, uses the Compiler class default."""
        unique = {c.angle for c in self.compilers if "angle" in c.model_fields_set}
        if len(unique) > 1:
            msg = f"Inconsistent compiler angle settings: {unique}. All compiler tags must match."
            logger.error(msg)
            raise ValueError(msg)

        return next(iter(unique), DEFAULT_ANGLE)

    @property
    def compiler_eulerseq_settings(self) -> EulerSeq:
        """The Euler sequence that the compiler settings give the model."""
        unique = {
            c.eulerseq for c in self.compilers if "eulerseq" in c.model_fields_set
        }
        if len(unique) > 1:
            msg = f"Inconsistent compiler eulerseq settings: {unique}. All compiler tags must match."
            logger.error(msg)
            raise ValueError(msg)

        return next(iter(unique), DEFAULT_EULERSEQ)

    def write_xml(self, file: Path, exclude_default: bool = True) -> str:
        """Writes the MuJoCo model to an XML file.

        A key with `states` needs the compiled model to lay its vectors out, so when one has them the model is compiled from `file` once it is written, and the file is written again with the vectors filled in.

        Args:
            file (Path): Filepath to save XML.
            exclude_default (bool, optional): Wheter or not to include default values. Values equal to None are always ignored. Attributes which are literals (such as Geom.type) are always included. Defaults to True.

        Returns:
            str: Prettified XML text.

        """
        return self._write_xml(file, exclude_default)[0]

    def _write_xml(
        self, file: Path, exclude_default: bool = True
    ) -> tuple[str, mujoco.MjModel | None]:
        """Writes the model as `write_xml` does, and returns the XML with the model compiled to lay out the keys' states, or `None` when no key has states and nothing was compiled."""
        element = self.to_xml(
            exclude_default=exclude_default,
            compiler_degrees=self.compiler_degree_settings,
            compiler_eulerseq=self.compiler_eulerseq_settings,
        )
        xml = utils.to_pretty_xml(element)
        file.write_text(xml, encoding="utf-8")
        if not self._has_key_states():
            return xml, None

        # compiled from the file, not the text, so assets written relative to it are found
        self._prepare_plugins()
        model = mujoco.MjModel.from_xml_path(str(file))
        _fill_key_elements(element, self._resolve_keys(model))
        xml = utils.to_pretty_xml(element)
        file.write_text(xml, encoding="utf-8")
        return xml, model

    def _keys(self) -> list[Key]:
        return [key for keyframe in self.keyframes for key in keyframe.keys]

    def _has_key_states(self) -> bool:
        return any(key.states for key in self._keys())

    @property
    def initial_key(self) -> Key | None:
        """The key marked `initial`, which `prep_for_sim` starts the simulation from, or `None` if no key is."""
        marked = [key for key in self._keys() if key.initial]
        if len(marked) > 1:
            msg = f"Only one key can be initial, but {', '.join(repr(k.name) for k in marked)} are."
            logger.error(msg)
            raise ValueError(msg)
        return marked[0] if marked else None

    def _resolve_keys(
        self, model: mujoco.MjModel
    ) -> dict[str, dict[KeyVector, np.ndarray]]:
        """Writes the vectors each key's `states` give into that key's row of `model` (`key_qpos`, `key_qvel`, and so on) and returns them by key name."""
        resolved: dict[str, dict[KeyVector, np.ndarray]] = {}
        for key in self._keys():
            if not key.states:
                continue
            if key.name is None:
                raise ValueError("A key with states needs a name")
            key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, key.name)
            vectors = key.resolve(model)
            for vector, values in vectors.items():
                getattr(model, f"key_{vector}")[key_id] = values
            resolved[key.name] = vectors
        return resolved

    @classmethod
    def from_xml(cls, source: str | Path, *, strict: bool = True) -> Self:
        """Reads a model from MJCF, the inverse of `write_xml`.

        A relative file in the XML (a mesh, a texture) is completed the way MuJoCo finds it, with the compiler's `meshdir`, `texturedir`, `assetdir` and `strippath` and then the folder of the file, so it points at the file wherever you run from. XML text has no folder, so there a relative path stays relative to the working directory like every `DepPath`.

        `actuator`, `sensor`, `tendon`, and `equality` keep the order of the XML, so their ids, `ctrl`, and `sensordata` match it. A section that mixes kinds is read as several, so `actuators[0]` may hold only the first of them. Elsewhere elements are grouped by kind, so the order of different kinds within a `body` is not kept, which changes ids.

        `<default>` classes are kept, so an element holds only what the XML sets on it. Reading a value it takes from its class gives MuJoCo's built-in one.

        An `<include>` is replaced by what its file holds, found the way MuJoCo finds it, so the model is written back as one file.

        Args:
            source: The XML text if it is a `str`, or the file to read if it is a `Path`.
            strict: Whether an element or attribute that Mojo has no model for (a misspelled one, for instance) raises. With `strict=False` it is dropped and a warning is logged.

        Returns:
            The model.

        Raises:
            ValueError: If the XML is not well formed, is not a `mujoco` element, includes a file that cannot be read, or in strict mode has something Mojo cannot read. The message lists everything.

        """
        base: Path | None = None
        try:
            if isinstance(source, Path):
                root = ElementTree.parse(source).getroot()
                base = source.resolve().parent
            else:
                root = ElementTree.fromstring(source)
        except ParseError as error:
            msg = f"The XML is not well formed: {error}."
            if isinstance(source, str) and not source.lstrip().startswith("<"):
                msg += " A str is read as XML text, so pass a Path to read a file."
            logger.error(msg)
            raise ValueError(msg) from error

        expand_includes(root, source if isinstance(source, Path) else None)
        angle = _compiler_setting(root, "angle")
        eulerseq = _compiler_setting(root, "eulerseq")
        model = read_xml(
            cls,
            root,
            angle=DEFAULT_ANGLE if angle is None else Angle(angle),
            eulerseq=DEFAULT_EULERSEQ if eulerseq is None else EulerSeq(eulerseq),
            strict=strict,
        )
        if base is not None:
            model._complete_asset_paths(base)
        return model

    def _compiler_asset_dirs(self) -> tuple[Path | None, Path | None, bool]:
        """The effective `meshdir`, `texturedir`, and `strippath` across every compiler element, with `assetdir` standing in for whichever of the two directories is unset (the specific directory wins, as in MuJoCo)."""
        meshdir = texturedir = assetdir = None
        strippath = False
        for compiler in self.compilers:
            meshdir = compiler.meshdir or meshdir
            texturedir = compiler.texturedir or texturedir
            assetdir = compiler.assetdir or assetdir
            strippath = strippath or compiler.strippath
        return meshdir or assetdir, texturedir or assetdir, strippath

    def bundle_assets(self, target_dir: Path, rel_to_xml: Path) -> bool:
        """Bundles the model's `DepPath` assets (see `XMLModel.bundle_assets`), finding each file the way MuJoCo does.

        MuJoCo looks for a mesh, height field, skin, or flexcomp file in `meshdir`, and for a texture file in `texturedir` (`assetdir` sets both), after `strippath` removes any directory from the file name. A relative file name given as a `DepPath` is therefore completed with the matching compiler directory first, with a relative directory taken relative to the working directory like every `DepPath`.

        Bundled files are written with explicit paths relative to the XML, so once anything is bundled `meshdir`, `texturedir`, `assetdir`, and `strippath` are cleared. Left in the XML they would be put in front of those paths again, and MuJoCo would look in the wrong place.

        Returns:
            Whether any asset was bundled.

        """
        self._complete_asset_paths()

        bundled = super().bundle_assets(target_dir, rel_to_xml)
        if bundled:
            self._clear_compiler_asset_dirs()
        return bundled

    def _complete_asset_paths(self, base: Path | None = None) -> None:
        """Puts the compiler directory in front of every `DepPath` that MuJoCo would look for in one (see `bundle_assets`), then `base` in front of what is still relative, since MuJoCo reads a relative file from the folder of the model file.

        Without a `base`, nothing is changed when the compiler sets no directory and no `strippath`.
        """
        meshdir, texturedir, strippath = self._compiler_asset_dirs()
        if base is None and not (
            strippath or meshdir is not None or texturedir is not None
        ):
            return
        directories = {"meshdir": meshdir, "texturedir": texturedir}
        for obj in self._iter_tree():
            for attr in obj.attributes:
                value = getattr(obj, attr, None)
                if not isinstance(value, DepPath):
                    continue
                completed = value
                if obj.compiler_asset_dir is not None:
                    completed = _with_compiler_dir(
                        value, directories[obj.compiler_asset_dir], strippath
                    )
                    # likely meant from the working directory, as a relative `save_dir` is
                    if base is None and value.is_file() and not completed.is_file():
                        logger.warning(
                            f"{value} exists, but the compiler's asset directory goes in front of a relative file, giving {completed}, which does not. Give an absolute path (for a generated mesh, an absolute `save_dir`)."
                        )
                if base is not None and not completed.is_absolute():
                    completed = base / completed
                if completed != value:
                    setattr(obj, attr, DepPath(completed))

    def _clear_compiler_asset_dirs(self) -> None:
        cleared = []
        for compiler in self.compilers:
            for name in ("meshdir", "texturedir", "assetdir"):
                if getattr(compiler, name) is not None:
                    setattr(compiler, name, None)
                    cleared.append(name)
            if compiler.strippath:
                compiler.strippath = False
                cleared.append("strippath")
        if cleared:
            logger.info(
                f"Bundled assets are written with explicit paths, so {', '.join(cleared)} "
                "were removed from the compiler."
            )

    def to_mj_spec(self) -> mujoco.MjSpec:
        """Creates an MjSpec from the Mujoco instance. A key with `states` is laid out by compiling the model first, so its vectors are in the spec."""
        element = self.to_xml(
            compiler_degrees=self.compiler_degree_settings,
            compiler_eulerseq=self.compiler_eulerseq_settings,
        )
        self._prepare_plugins()
        if self._has_key_states():
            model = mujoco.MjModel.from_xml_string(to_pretty_xml(element))
            _fill_key_elements(element, self._resolve_keys(model))
        return mujoco.MjSpec.from_string(to_pretty_xml(element))

    def to_mj_model(self) -> mujoco.MjModel:
        """Creates an MjModel from the Mujoco instance, with the vectors of each key's `states` in its keyframe arrays."""
        self._prepare_plugins()
        model = mujoco.MjModel.from_xml_string(
            to_pretty_xml(
                self.to_xml(
                    compiler_degrees=self.compiler_degree_settings,
                    compiler_eulerseq=self.compiler_eulerseq_settings,
                )
            )
        )
        self._resolve_keys(model)
        self.cache_ids(model)
        return model

    @property
    def pose_context(self) -> PoseContext:
        """Builds a PoseContext from the current worldbody tree."""
        return PoseContext(self.worldbody)

    def local_pose(
        self,
        frame: HasPose,
        relative_to: HasPose,
    ) -> PoseQuat:
        """Returns the pose of `frame` expressed in `relative_to`'s coordinate system.

        Always walks the live worldbody tree, so the result reflects the current
        state of the model regardless of any modifications since the last call.
        """
        return self.pose_context.local_pose(frame, relative_to)

    def _warn_open_cad_meshes(self, state: MjState) -> None:
        """Warns about each CAD mesh with gaps that MuJoCo takes the mass or inertia of a body from, which an `inertial` on the body replaces."""
        if not state.cad_meshes:
            return
        import trimesh

        # a geom's `mass` does not count, since the center of mass and inertia tensor still come from the mesh
        used = {
            geom.mesh
            for body in self.worldbody.walk_bodies()
            if body.inertial is None
            for geom in _geoms_of(body)
            if isinstance(geom, GeomMesh)
        }
        model = state.model
        for name in state.cad_meshes:
            # not `Mesh.get_id`, which raises for a mesh that `discardvisual` removed
            mesh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, name)
            if name not in used or mesh_id < 0:
                continue
            vertices = model.mesh_vertadr[mesh_id]
            faces = model.mesh_faceadr[mesh_id]
            surface = trimesh.Trimesh(
                model.mesh_vert[vertices : vertices + model.mesh_vertnum[mesh_id]],
                model.mesh_face[faces : faces + model.mesh_facenum[mesh_id]],
                process=False,
            )
            if not surface.is_watertight:
                logger.warning(
                    f"Mesh {name}: the surface is not watertight, so a mass or inertia that MuJoCo takes from it will be off."
                )

    def prep_for_sim(
        self,
        save_path: Path | None = None,
        *,
        unit_system: UnitSystem | None = None,
        key: KeyName | int | None = None,
    ) -> MjState:
        """Creates an MjState (MjModel + MjData) from the Mujoco instance.

        The simulation starts from the key marked `initial`, or from the model's default state when no key is.

        Args:
            save_path: Where to write the model's XML, which is then compiled from that file. Without one the model is compiled from text.
            unit_system: The model's unit system, attached so that telemetry channels emit concrete unit strings instead of abstract Pint dimension expressions.
            key: A key to start from in place of the initial one: its name, or its index in the compiled model (what a viewer's key picker gives).

        Returns:
            The state.

        """
        initial = self.initial_key
        self._prepare_plugins()
        if save_path:
            _, model = self._write_xml(save_path)
            if model is None:
                model = mujoco.MjModel.from_xml_path(str(save_path))
            self.cache_ids(model)
        else:
            model = self.to_mj_model()

        data = mujoco.MjData(model)
        start = key if key is not None else (initial.name if initial else None)
        if start is not None:
            mujoco.mj_resetDataKeyframe(model, data, _key_id(model, start))
        mujoco.mj_forward(model, data)
        mujoco.mj_rnePostConstraint(model, data)
        state = MjState(model, data)
        state.model_dir = Path(save_path).parent if save_path else None
        state.cad_meshes = {
            mesh.name: mesh
            for asset in self.assets
            for mesh in asset.meshes
            if isinstance(mesh, Mesh) and mesh.name and mesh.cad_file
        }
        self._warn_open_cad_meshes(state)
        state.us = unit_system
        if unit_system is None:
            logger.warning(
                "No unit system declared on this model. Telemetry metadata will use "
                "abstract Pint dimension strings ([length], [mass]) instead of concrete "
                "units. Set mojo_model.us = UnitSystem.si() (or fps(), ips(), cgs()) "
                "to resolve this."
            )
        return state
