# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ProximityMixin class."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest import mock

import mujoco
import numpy as np
import pytest

import mujoco_mojo as mojo
from mujoco_mojo.mj_state import MjState
from mujoco_mojo.runtime.signal_manager import SignalManager
from mujoco_mojo.utils.dataframe import MojoDataFrame
from mujoco_mojo.utils.proximity import Proximity
from mujoco_mojo.utils.proximity_mixin import ProximityMixin
from mujoco_mojo.visualization import LineConfig

# ============================================================================
# Fixtures
# ============================================================================


@dataclass
class ModelWithGeoms:
    mujoco_model: mojo.Mujoco
    teapot_in_cup_geom: mojo.GeomMesh
    teapot_below_cup_geom: mojo.GeomMesh
    ball_above_cup_geom: mojo.GeomMesh
    cup_geom: mojo.GeomMesh
    teapot_in_cup_site: mojo.SiteMesh
    """A SiteMesh sharing teapot_in_cup_geom's mesh - exercises Proximityable's GeomMesh | SiteMesh union (MuJoCo 3.13.0's <site type="mesh"> support) alongside the existing GeomMesh-only cases. Its pose is explicitly set (in `_model_with_geoms`) to the mesh's baked `mesh_pos`/`mesh_quat` centering/alignment offset, which MuJoCo composes into any referencing geom's pose but never into a site's - without that correction this site and teapot_in_cup_geom would not actually coincide, no matter how "identical" their MJCF poses look."""

    def compile(self) -> mojo.MjState:
        # copy assets to shared dir
        workdir = Path(__file__).parent / "proximity_test_model"
        workdir.mkdir(exist_ok=True, parents=True)
        (workdir / ".gitignore").write_text("*")
        asset_dir = workdir / "assets"
        rel_to_xml = Path(os.path.relpath(asset_dir, workdir))
        self.mujoco_model.bundle_assets(target_dir=asset_dir, rel_to_xml=rel_to_xml)

        return self.mujoco_model.prep_for_sim(save_path=workdir / "mojo_model.xml")


@dataclass
class CompiledModel(ModelWithGeoms):
    state: mojo.MjState

    @classmethod
    def from_model_with_geoms(cls, model_with_geoms: ModelWithGeoms) -> CompiledModel:
        return cls(state=model_with_geoms.compile(), **vars(model_with_geoms))


MESHES_DIR = mojo.DepPath(__file__).parent.parent / "meshes"

# these meshes were not made from CAD files, so `CAD_TO_CAD` is tested in `proximity_cad_test.py`
MESH_ALGORITHMS = [
    algo for algo in mojo.ProximityType if algo != mojo.ProximityType.CAD_TO_CAD
]


def _teapot_mesh_file() -> mojo.DepPath:
    """Return path to teapot.stl mesh file."""
    mesh_path = MESHES_DIR / "teapot.stl"
    assert mesh_path.exists(), f"Mesh file not found: {mesh_path}"
    return mesh_path


@pytest.fixture
def teapot_mesh_file() -> mojo.DepPath:
    return _teapot_mesh_file()


def _ball_mesh_file() -> mojo.DepPath:
    """Return path to ball.stl mesh file."""
    mesh_path = MESHES_DIR / "ball.stl"
    assert mesh_path.exists(), f"Mesh file not found: {mesh_path}"
    return mesh_path


@pytest.fixture
def ball_mesh_file() -> mojo.DepPath:
    return _ball_mesh_file()


def _cup_mesh_file() -> mojo.DepPath:
    """Return path to cup.stl mesh file."""
    mesh_path = MESHES_DIR / "cup.stl"
    assert mesh_path.exists(), f"Mesh file not found: {mesh_path}"
    return mesh_path


@pytest.fixture
def cup_mesh_file() -> mojo.DepPath:
    return _cup_mesh_file()


def _model_with_geoms(
    _ball_mesh_file: mojo.DepPath,
    _cup_mesh_file: mojo.DepPath,
    _teapot_mesh_file: mojo.DepPath,
) -> ModelWithGeoms:
    meshes: list[mojo.AnyMesh] = [
        ball_mesh := mojo.Mesh(
            name=mojo.MeshName("ball_mesh"),
            file=_ball_mesh_file,
            scale=np.ones(3) * 0.5,
        ),
        teapot_mesh := mojo.Mesh(
            name=mojo.MeshName("teapot_mesh"),
            file=_teapot_mesh_file,
            scale=np.ones(3) * 2,
        ),
        cup_mesh := mojo.Mesh(
            name=mojo.MeshName("cup_mesh"),
            file=_cup_mesh_file,
        ),
    ]
    assert ball_mesh.name and cup_mesh.name and teapot_mesh.name

    cup = mojo.Body(
        name=mojo.BodyName("cup_body"),
        pose=mojo.PoseQuat(pos=np.array((0.0, 0.0, 0.0))),
        geoms=[
            cup_geom := mojo.GeomMesh(
                name=mojo.GeomName("cup_geom"),
                mesh=cup_mesh.name,
                rgba=mojo.utils.Color.CYAN_500.with_alpha(0.2),
            )
        ],
    )

    teapot_in_cup = mojo.Body(
        name=mojo.BodyName("teapot_in_cup"),
        pose=mojo.PoseQuat(pos=np.array((0.0, 0.3, 1.0))),
        geoms=[
            teapot_in_cup_geom := mojo.GeomMesh(
                name=mojo.GeomName("teapot_in_cup_geom"),
                mesh=teapot_mesh.name,
                rgba=mojo.utils.Color.ROSE_500.rgba,
            )
        ],
        sites=[
            teapot_in_cup_site := mojo.SiteMesh(
                name=mojo.SiteName("teapot_in_cup_site"),
                mesh=teapot_mesh.name,
            )
        ],
    )

    teapot_below_cup = mojo.Body(
        name=mojo.BodyName("teapot_below_cup"),
        pose=mojo.PoseQuat(pos=np.array((0.0, 0.0, -1.0))),
        geoms=[
            teapot_below_cup_geom := mojo.GeomMesh(
                name=mojo.GeomName("teapot_below_cup_geom"),
                mesh=teapot_mesh.name,
                rgba=mojo.utils.Color.AMBER_500.rgba,
            )
        ],
    )

    ball_above_cup = mojo.Body(
        name=mojo.BodyName("ball_above_cup"),
        pose=mojo.PoseQuat(pos=np.array((0.0, 0.0, 2.3))),
        geoms=[
            ball_above_cup_geom := mojo.GeomMesh(
                name=mojo.GeomName("ball_above_cup_geom"),
                mesh=ball_mesh.name,
                rgba=mojo.utils.Color.EMERALD_500.rgba,
            )
        ],
    )

    mujoco_mjcf = mojo.Mujoco(
        options=[mojo.Option(timestep=0.001, gravity=np.array((0.0, 0.0, -9.81)))],
        worldbody=mojo.WorldBody(
            bodies=[cup, teapot_in_cup, teapot_below_cup, ball_above_cup]
        ),
        assets=[mojo.Asset(meshes=meshes)],
    )

    # compile once to discover geometry-derived facts (bounding spheres below,
    # and teapot_in_cup_site's pose correction) before the real/final compile
    _init_state = mujoco_mjcf.prep_for_sim()
    _rgba = mojo.utils.Color.WHITE.with_alpha(0.05)

    # MuJoCo centers/aligns every mesh asset to its own center-of-mass and
    # principal axes of inertia, and composes that offset into the pose of any
    # *geom* referencing it (mjModel.mesh_pos/mesh_quat) - but never into a
    # *site* referencing the same mesh, since sites carry no mass/inertia. So
    # teapot_in_cup_geom and teapot_in_cup_site, despite sharing a body, mesh and
    # MJCF pose, do NOT end up at the same compiled world pose unless that
    # offset is copied onto the site explicitly, as done here.
    _teapot_mesh_id = _init_state.model.geom_dataid[
        teapot_in_cup_geom.get_id(_init_state.model)
    ]
    teapot_in_cup_site.pose = mojo.PoseQuat(
        pos=_init_state.model.mesh_pos[_teapot_mesh_id].copy(),
        quat=_init_state.model.mesh_quat[_teapot_mesh_id].copy(),
    )

    viz_targets = [
        (cup_geom, cup.name),
        (teapot_in_cup_geom, teapot_in_cup.name),
        (teapot_below_cup_geom, teapot_below_cup.name),
        (ball_above_cup_geom, ball_above_cup.name),
    ]

    bounding_spheres: list[mojo.AnySite] = []
    for geom, b_name in viz_targets:
        rad, local_centroid = geom.vertex_max_norm(_init_state.model)
        world_centroid = geom.rt_pos(_init_state) + (
            geom.rt_xmat(_init_state) @ local_centroid
        )
        bounding_spheres.append(
            mojo.SiteSphere(
                name=mojo.SiteName(f"{b_name}_bounding_sphere"),
                size=rad,
                rgba=_rgba,
                pose=mojo.PoseQuat(pos=world_centroid),  # Centered on the volume
            )
        )

    assert mujoco_mjcf.worldbody
    mujoco_mjcf.worldbody.sites = bounding_spheres

    return ModelWithGeoms(
        mujoco_model=mujoco_mjcf,
        teapot_in_cup_geom=teapot_in_cup_geom,
        teapot_below_cup_geom=teapot_below_cup_geom,
        ball_above_cup_geom=ball_above_cup_geom,
        cup_geom=cup_geom,
        teapot_in_cup_site=teapot_in_cup_site,
    )


@pytest.fixture
def model_with_geoms(
    ball_mesh_file: mojo.DepPath,
    cup_mesh_file: mojo.DepPath,
    teapot_mesh_file: mojo.DepPath,
) -> ModelWithGeoms:
    return _model_with_geoms(ball_mesh_file, cup_mesh_file, teapot_mesh_file)


def _compiled_model(_model_with_geoms: ModelWithGeoms) -> CompiledModel:
    """Compile model and create MuJoCo data, returning geom references too."""
    return CompiledModel.from_model_with_geoms(_model_with_geoms)


@pytest.fixture
def compiled_model(model_with_geoms: ModelWithGeoms) -> CompiledModel:
    """Compile model and create MuJoCo data, returning geom references too."""
    return _compiled_model(model_with_geoms)


# ============================================================================
# Basic Functionality Tests
# ============================================================================


def test_proximity_type_enum() -> None:
    """Test mojo.ProximityType enum values."""
    assert mojo.ProximityType.SPHERE_TO_SPHERE == 0
    assert mojo.ProximityType.CONVEX_HULL == 1
    assert mojo.ProximityType.VERTEX_TO_FACE == 2
    assert mojo.ProximityType.FACE_TO_FACE == 3
    assert mojo.ProximityType.CAD_TO_CAD == 4

    # Test enum names
    assert mojo.ProximityType.SPHERE_TO_SPHERE.name == "SPHERE_TO_SPHERE"
    assert mojo.ProximityType.CONVEX_HULL.name == "CONVEX_HULL"


# ============================================================================
# Proximity Calculation Tests
# ============================================================================


def force_sphere_to_sphere(
    compiled_model: CompiledModel, algorithm: mojo.ProximityType
) -> None:
    dist, _p1, _p2, prox_type = mojo.utils.Proximity(
        volume_1=compiled_model.cup_geom,
        volume_2=compiled_model.teapot_in_cup_geom,
        dist_max=-np.inf,
        fine_method=algorithm,
    ).get_proximity(compiled_model.state)
    assert isinstance(dist, (float, np.floating))
    assert dist >= 0.0
    assert prox_type == mojo.ProximityType.SPHERE_TO_SPHERE


def test_convex_hull_proximity(compiled_model: CompiledModel) -> None:
    """Test convex hull proximity calculation."""
    proximity = mojo.utils.Proximity(
        volume_1=compiled_model.teapot_in_cup_geom,
        volume_2=compiled_model.cup_geom,
        dist_max=1.0,
    )

    dist, p1, p2, prox_type = proximity.get_convex_hull_proximity(compiled_model.state)

    assert isinstance(dist, (float, np.floating))
    assert p1.shape == (3,)
    assert p2.shape == (3,)
    assert prox_type == mojo.ProximityType.CONVEX_HULL


def test_convex_hull_proximity_rejects_site_mesh(compiled_model: CompiledModel) -> None:
    """CONVEX_HULL's narrowphase uses MuJoCo's native mj_geomDistance, which only supports geoms (a SiteMesh's id lives in a separate namespace) - it should raise rather than silently measure against the wrong geom."""
    proximity = mojo.utils.Proximity(
        volume_1=compiled_model.cup_geom,
        volume_2=compiled_model.teapot_in_cup_site,
        # teapot_in_cup overlaps the cup, so the sphere-to-sphere broadphase
        # can't short-circuit before reaching the geom-only narrowphase this
        # is actually testing
        dist_max=1.0,
    )

    with pytest.raises(TypeError, match="mj_geomDistance"):
        proximity.get_convex_hull_proximity(compiled_model.state)


def test_vertex_to_face_proximity_with_site_mesh_matches_equivalent_geom(
    compiled_model: CompiledModel,
) -> None:
    """A SiteMesh gives the same VERTEX_TO_FACE distance as a GeomMesh at the identical compiled pose/mesh (teapot_in_cup_geom and teapot_in_cup_site share a body and mesh, and teapot_in_cup_site's pose is corrected to coincide with the geom's compiled pose - see its docstring on ModelWithGeoms) - proves the trimesh-based narrowphase (unlike CONVEX_HULL's) is actually correct for sites, not just shape-checked."""
    geom_proximity = mojo.utils.Proximity(
        volume_1=compiled_model.cup_geom,
        volume_2=compiled_model.teapot_in_cup_geom,
        dist_max=1.0,
    )
    site_proximity = mojo.utils.Proximity(
        volume_1=compiled_model.cup_geom,
        volume_2=compiled_model.teapot_in_cup_site,
        dist_max=1.0,
    )

    geom_dist, _, _, _ = geom_proximity.get_vertex_to_face_proximity(
        compiled_model.state
    )
    site_dist, _, _, _ = site_proximity.get_vertex_to_face_proximity(
        compiled_model.state
    )

    assert site_dist == pytest.approx(geom_dist, abs=1e-6)


def test_vertex_to_face_proximity(compiled_model: CompiledModel) -> None:
    """Test vertex-to-face proximity calculation."""
    proximity = mojo.utils.Proximity(
        volume_1=compiled_model.teapot_in_cup_geom,
        volume_2=compiled_model.cup_geom,
        dist_max=1.0,
    )

    # Test with fromto
    dist, p1, p2, prox_type = proximity.get_vertex_to_face_proximity(
        compiled_model.state
    )

    assert isinstance(dist, (float, np.floating))
    assert p1.shape == (3,)
    assert p2.shape == (3,)
    assert prox_type == mojo.ProximityType.VERTEX_TO_FACE


def test_face_to_face_proximity(compiled_model: CompiledModel) -> None:
    """Test face-to-face proximity calculation."""
    proximity = mojo.utils.Proximity(
        volume_1=compiled_model.teapot_in_cup_geom,
        volume_2=compiled_model.cup_geom,
        dist_max=1.0,
    )

    # Test with fromto
    dist, p1, p2, prox_type = proximity.get_face_to_face_proximity(compiled_model.state)
    assert isinstance(dist, (float, np.floating))
    assert p1.shape == (3,)
    assert p2.shape == (3,)
    assert prox_type == mojo.ProximityType.FACE_TO_FACE


def test_sphere_to_sphere_proximity(compiled_model: CompiledModel) -> None:
    """Test sphere-to-sphere (broadphase only) proximity calculation."""
    proximity = mojo.utils.Proximity(
        volume_1=compiled_model.teapot_in_cup_geom,
        volume_2=compiled_model.cup_geom,
        dist_max=1.0,
        fine_method=mojo.ProximityType.SPHERE_TO_SPHERE,
    )

    # Test with fromto
    dist, p1, p2, prox_type = proximity.get_proximity(compiled_model.state)
    assert isinstance(dist, (float, np.floating))
    assert p1.shape == (3,)
    assert p2.shape == (3,)
    assert prox_type == mojo.ProximityType.SPHERE_TO_SPHERE


def test_get_proximity_dispatcher(compiled_model: CompiledModel) -> None:
    """Test get_proximity dispatcher method."""
    # Test each algorithm type returns correct mojo.ProximityType
    for algo in MESH_ALGORITHMS:
        proximity = mojo.utils.Proximity(
            volume_1=compiled_model.teapot_in_cup_geom,
            volume_2=compiled_model.cup_geom,
            dist_max=1.0,
            fine_method=algo,
        )
        dist, p1, p2, prox_type = proximity.get_proximity(compiled_model.state)
        assert prox_type == algo, (
            f"{algo.name}: returned prox_type ({prox_type.name}) does not match commanded {algo.name}"
        )
        assert isinstance(dist, (float, np.floating))
        assert dist >= 0.0
        assert p1.shape == (3,)
        assert p2.shape == (3,)


def test_proximity_reciprocity(compiled_model: CompiledModel) -> None:
    """Test that A -> B distance is identical to B -> A distance, and that contact points (p1, p2) are correctly swapped."""
    geom_a = compiled_model.teapot_below_cup_geom
    geom_b = compiled_model.cup_geom
    for algo in MESH_ALGORITHMS:
        # Query A to B
        dist_ab, p1_ab, p2_ab, _ = mojo.utils.Proximity(
            volume_1=geom_a,
            volume_2=geom_b,
            dist_max=10.0,
            fine_method=algo,
        ).get_proximity(compiled_model.state)

        # Query B to A
        dist_ba, p1_ba, p2_ba, _ = mojo.utils.Proximity(
            volume_1=geom_b,
            volume_2=geom_a,
            dist_max=10.0,
            fine_method=algo,
        ).get_proximity(compiled_model.state)

        # Assert Distance Reciprocity
        assert dist_ab == pytest.approx(dist_ba), (
            f"{algo.name}: Distance is not reciprocal! A->B: {dist_ab}, B->A: {dist_ba}"
        )

        # Assert Point Reciprocity
        # p1 on A (A->B) must match p2 on A (B->A)
        # p2 on B (A->B) must match p1 on B (B->A)
        assert np.allclose(p1_ab, p2_ba, atol=1e-7), (
            f"{algo.name}: Contact points not swapped correctly for p1. p1_ab: {p1_ab}, p2_ba: {p2_ba}"
        )
        assert np.allclose(p2_ab, p1_ba, atol=1e-7), (
            f"{algo.name}: Contact points not swapped correctly for p2. p2_ab: {p2_ab}, p1_ba: {p1_ba}"
        )


# ============================================================================
# Broadphase Cutoff Tests
# ============================================================================


def test_broadphase_cutoff(compiled_model: CompiledModel) -> None:
    """Test that broadphase cutoff (dist_max) works correctly."""
    for algo in MESH_ALGORITHMS:
        force_sphere_to_sphere(compiled_model, algo)


# ============================================================================
# Algorithm Comparison Tests
# ============================================================================


def test_algorithm_distance_ordering(compiled_model: CompiledModel) -> None:
    """Test that different proximity algorithms produce consistent relative distances.

    Generally, stricter algorithms (vertex-to-face, face-to-face) should produce larger or equal distances compared to broader approximations (sphere-to-sphere, convex hull).
    """
    # Get distances from all algorithms
    results: dict[mojo.ProximityType, float] = {}
    for algo in MESH_ALGORITHMS:
        dist, p1, p2, prox_type = mojo.utils.Proximity(
            volume_1=compiled_model.teapot_below_cup_geom,
            volume_2=compiled_model.teapot_in_cup_geom,
            dist_max=10.0,
            fine_method=algo,
        ).get_proximity(compiled_model.state)
        assert prox_type == algo, (
            f"{algo.name}: returned prox_type ({prox_type.name}) does not match commanded {algo.name}"
        )
        assert dist >= 0
        assert p1.shape == (3,)
        assert p2.shape == (3,)
        results[algo] = float(dist)

    # Sort by algo.value then check for monotonically increasing
    sorted_results = sorted(results.items(), key=lambda x: x[0].value)
    for i in range(len(sorted_results) - 1):
        current_algo, current_dist = sorted_results[i]
        next_algo, next_dist = sorted_results[i + 1]

        assert next_dist >= current_dist, (
            f"Accuracy Hierarchy Violation: {next_algo.name} ({next_dist}) is less than {current_algo.name} ({current_dist})."
        )
        # this is mainly a rule of thumb, i dont know how long I will keep this test


def test_fromto_returns_valid_points(compiled_model: CompiledModel) -> None:
    """Test that fromto parameter returns valid closest points."""
    # Test each algorithm with fromto=True
    for algo in MESH_ALGORITHMS:
        dist, p1, p2, prox_type = mojo.utils.Proximity(
            volume_1=compiled_model.teapot_below_cup_geom,
            volume_2=compiled_model.cup_geom,
            dist_max=np.inf,
            fine_method=algo,
        ).get_proximity(compiled_model.state)

        assert prox_type == algo, (
            f"{algo.name}: returned prox_type ({prox_type.name}) does not match commanded {algo.name}"
        )
        # Verify points are valid (not NaN)
        assert not np.any(np.isnan(p1)), f"{algo.name}: p1 contains NaN {p1=}"
        assert not np.any(np.isnan(p2)), f"{algo.name}: p2 contains NaN {p2=}"

        # Verify points have correct shape
        assert p1.shape == (3,), f"{algo.name}: p1 has wrong shape {p1=}"
        assert p2.shape == (3,), f"{algo.name}: p2 has wrong shape {p2=}"

        # Distance should be non-negative
        assert dist >= 0, f"{algo.name}: distance is negative {dist=}"


# ============================================================================
# Mesh Data Extraction Tests
# ============================================================================


def test_local_verts_faces_extraction(compiled_model: CompiledModel) -> None:
    """Test that local vertices and faces are correctly extracted from mesh."""
    # Bake proximity to extract mesh data
    compiled_model.teapot_in_cup_geom.bake_proximity(
        compiled_model.state.model, mojo.ProximityType.VERTEX_TO_FACE
    )

    # Verify extracted data
    assert compiled_model.teapot_in_cup_geom._local_verts is not None
    assert compiled_model.teapot_in_cup_geom._local_faces is not None

    verts = compiled_model.teapot_in_cup_geom._local_verts
    faces = compiled_model.teapot_in_cup_geom._local_faces

    # Check shapes
    assert verts.ndim == 2
    assert verts.shape[1] == 3, "Vertices should be 3D points"
    assert len(verts) > 0, "Mesh should have vertices"

    assert faces.ndim == 2
    assert faces.shape[1] == 3, "Faces should be triangles"
    assert len(faces) > 0, "Mesh should have faces"

    # Verify face indices are within vertex range
    max_vertex_idx = verts.shape[0]
    assert np.all(faces < max_vertex_idx), "Face indices out of bounds"
    assert np.all(faces >= 0), "Face indices should be non-negative"


def test_baked_mesh_properties(compiled_model: CompiledModel) -> None:
    """Test that baked trimesh has correct properties."""
    # Bake proximity
    compiled_model.teapot_in_cup_geom.bake_proximity(
        compiled_model.state.model, mojo.ProximityType.VERTEX_TO_FACE
    )

    # Check trimesh properties
    mesh = compiled_model.teapot_in_cup_geom._baked_mesh
    assert mesh is not None
    assert len(mesh.vertices) > 0
    assert len(mesh.faces) > 0

    # trimesh uses 'is_empty' to signal a mesh with no geometry
    assert not mesh.is_empty, "Trimesh should contain geometry"

    # If you want to be extra thorough about MuJoCo-compatible geometry:
    assert mesh.is_winding_consistent, "Mesh faces should have consistent orientation"


# ============================================================================
# Caching Tests
# ============================================================================


def test_proximity_caching(compiled_model: CompiledModel) -> None:
    """Test that proximity calculations are cached properly."""
    proximity = mojo.utils.Proximity(
        volume_1=compiled_model.teapot_in_cup_geom,
        volume_2=compiled_model.cup_geom,
        dist_max=10.0,
    )
    # First call should bake
    assert compiled_model.teapot_in_cup_geom._baked_query is None
    dist1, _p1, _p2, _ = proximity.get_vertex_to_face_proximity(compiled_model.state)

    # After first call, should be cached
    assert compiled_model.teapot_in_cup_geom._baked_query is not None

    # Second call should use cache
    dist2, _p1, _p2, _ = proximity.get_vertex_to_face_proximity(compiled_model.state)

    # Results should be identical
    assert np.isclose(dist1, dist2)


def _nudge(state: MjState, geom: mojo.GeomMesh | mojo.SiteMesh | mojo.Body) -> None:
    """Moves a geom a little along y, as a forward pass would after it moved."""
    assert isinstance(geom, mojo.GeomMesh)
    state.data.geom_xpos[geom.get_id(state.model), 1] += 0.01


def test_get_proximity_only_measures_again_once_something_moved(
    compiled_model: CompiledModel,
) -> None:
    """get_proximity() should only run the underlying calculation once for where the volumes are, regardless of how many times it's called (e.g. once for telemetry, once as a runtime input)."""
    proximity = mojo.utils.Proximity(
        volume_1=compiled_model.teapot_in_cup_geom,
        volume_2=compiled_model.cup_geom,
        dist_max=10.0,
        fine_method=mojo.ProximityType.CONVEX_HULL,
    )

    with mock.patch.object(
        Proximity,
        "get_convex_hull_proximity",
        wraps=proximity.get_convex_hull_proximity,
    ) as spy:
        dist1, p1_1, p2_1, type1 = proximity.get_proximity(compiled_model.state)
        dist2, p1_2, p2_2, type2 = proximity.get_proximity(compiled_model.state)

    spy.assert_called_once()
    assert dist1 == dist2
    assert np.array_equal(p1_1, p1_2)
    assert np.array_equal(p2_1, p2_2)
    assert type1 == type2

    # the time alone changes nothing about the distance, and a move does
    with mock.patch.object(
        Proximity,
        "get_convex_hull_proximity",
        wraps=proximity.get_convex_hull_proximity,
    ) as spy:
        compiled_model.state.data.time += 1.0
        proximity.get_proximity(compiled_model.state)
        spy.assert_not_called()

        _nudge(compiled_model.state, compiled_model.cup_geom)
        proximity.get_proximity(compiled_model.state)
        spy.assert_called_once()

        # a turn in place, which leaves the position as it was
        cup = compiled_model.cup_geom.get_id(compiled_model.state.model)
        rotation = compiled_model.state.data.geom_xmat[cup].reshape(3, 3)
        rotation[:] = rotation @ np.diag([-1.0, -1.0, 1.0])
        proximity.get_proximity(compiled_model.state)

    assert spy.call_count == 2


def test_calc_time_is_the_latest_calculation_and_not_a_cached_read(
    compiled_model: CompiledModel,
) -> None:
    proximity = mojo.utils.Proximity(
        volume_1=compiled_model.teapot_in_cup_geom,
        volume_2=compiled_model.cup_geom,
        dist_max=10.0,
        fine_method=mojo.ProximityType.CONVEX_HULL,
    )
    assert np.isnan(proximity.calc_time)

    proximity.get_proximity(compiled_model.state)
    calculated = proximity.calc_time
    assert 0 < calculated < 60

    # a read of the cached result leaves it alone
    proximity.get_proximity(compiled_model.state)
    assert proximity.calc_time == calculated

    _nudge(compiled_model.state, compiled_model.cup_geom)
    proximity.get_proximity(compiled_model.state)
    assert proximity.calc_time != calculated


def test_radius_caching(compiled_model: CompiledModel) -> None:
    """Test that bounding radius is cached."""
    # Initially NaN
    assert np.isnan(compiled_model.teapot_in_cup_geom._rad)

    # After baking, should be set
    compiled_model.teapot_in_cup_geom.bake_proximity(
        compiled_model.state.model, mojo.ProximityType.CONVEX_HULL
    )
    assert not np.isnan(compiled_model.teapot_in_cup_geom._rad)
    assert compiled_model.teapot_in_cup_geom._rad > 0

    cached_rad = compiled_model.teapot_in_cup_geom._rad

    # After another bake, should remain the same
    compiled_model.teapot_in_cup_geom.bake_proximity(
        compiled_model.state.model, mojo.ProximityType.CONVEX_HULL
    )
    assert compiled_model.teapot_in_cup_geom._rad == cached_rad


# ============================================================================
# Visualization Tests
# ============================================================================


def test_get_visuals_returns_line_config(compiled_model: CompiledModel) -> None:
    """get_visuals() returns a LineConfig between the closest points on two geoms."""
    proximity = mojo.utils.Proximity(
        volume_1=compiled_model.teapot_in_cup_geom,
        volume_2=compiled_model.cup_geom,
        dist_max=10.0,
        visualize=True,
    )

    result = proximity.get_visuals(compiled_model.state)

    assert result is not None
    assert isinstance(result, LineConfig)
    # both endpoints should be finite 3D positions
    assert result.pos1.shape == (3,)
    assert result.pos2.shape == (3,)
    assert np.all(np.isfinite(result.pos1))
    assert np.all(np.isfinite(result.pos2))


def test_get_visuals_scales_the_width_of_the_line(
    compiled_model: CompiledModel,
) -> None:
    """The line's radius follows the model's mean size and the pair's width scale."""

    def width(width_scale: float | None) -> float:
        proximity = mojo.utils.Proximity(
            volume_1=compiled_model.teapot_in_cup_geom,
            volume_2=compiled_model.cup_geom,
            dist_max=10.0,
            width_scale=width_scale,
        )
        line = proximity.get_visuals(compiled_model.state)
        assert line is not None
        return line.width

    assert width(3.0) == pytest.approx(3.0 * width(1.0))
    assert width(1.0) > 0


def test_get_visuals_returns_none_when_disabled(compiled_model: CompiledModel) -> None:
    """get_visuals() returns None when visualize=False."""
    proximity = mojo.utils.Proximity(
        volume_1=compiled_model.teapot_in_cup_geom,
        volume_2=compiled_model.cup_geom,
        dist_max=10.0,
        visualize=False,
    )

    assert proximity.get_visuals(compiled_model.state) is None


def test_get_visuals_uses_cached_result_on_same_timestep(
    compiled_model: CompiledModel,
) -> None:
    """get_visuals() reuses the cached proximity result within the same timestep."""
    proximity = mojo.utils.Proximity(
        volume_1=compiled_model.teapot_in_cup_geom,
        volume_2=compiled_model.cup_geom,
        dist_max=10.0,
        visualize=True,
    )

    result1 = proximity.get_visuals(compiled_model.state)
    result2 = proximity.get_visuals(compiled_model.state)

    assert result1 is not None
    assert result2 is not None
    # pos1/pos2 should be identical since the same cached values are reused
    assert np.allclose(result1.pos1, result2.pos1)
    assert np.allclose(result1.pos2, result2.pos2)


# ============================================================================
# Contact Force Tests
# ============================================================================

# two unit-cube mesh geoms - place them 0.15 apart so they overlap by 0.05 in X
# (each cube spans ±0.1 in X from its body origin)
_CUBE_VERTS = "0.1 0.1 0.1  0.1 0.1 -0.1  0.1 -0.1 0.1  0.1 -0.1 -0.1  -0.1 0.1 0.1  -0.1 0.1 -0.1  -0.1 -0.1 0.1  -0.1 -0.1 -0.1"

_CONTACT_XML = f"""
<mujoco>
    <option gravity="0 0 0"/>
    <asset>
        <mesh name="cube" vertex="{_CUBE_VERTS}"/>
    </asset>
    <worldbody>
        <body name="b1" pos="0 0 0">
            <freejoint/>
            <geom name="g1" type="mesh" mesh="cube" mass="1"/>
        </body>
        <body name="b2" pos="0.15 0 0">
            <freejoint/>
            <geom name="g2" type="mesh" mesh="cube" mass="1"/>
        </body>
    </worldbody>
</mujoco>
"""

_SEPARATED_XML = f"""
<mujoco>
    <option gravity="0 0 0"/>
    <asset>
        <mesh name="cube" vertex="{_CUBE_VERTS}"/>
    </asset>
    <worldbody>
        <body name="b1" pos="0 0 0">
            <freejoint/>
            <geom name="g1" type="mesh" mesh="cube" mass="1"/>
        </body>
        <body name="b2" pos="1 0 0">
            <freejoint/>
            <geom name="g2" type="mesh" mesh="cube" mass="1"/>
        </body>
    </worldbody>
</mujoco>
"""


def _contact_state() -> MjState:
    model = mujoco.MjModel.from_xml_string(_CONTACT_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return MjState(model, data)


def _separated_state() -> MjState:
    model = mujoco.MjModel.from_xml_string(_SEPARATED_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return MjState(model, data)


def _cube_proximity(dist_max: float = 10.0) -> Proximity:
    return Proximity(
        volume_1=mojo.GeomMesh(name=mojo.GeomName("g1"), mesh=mojo.MeshName("cube")),
        volume_2=mojo.GeomMesh(name=mojo.GeomName("g2"), mesh=mojo.MeshName("cube")),
        dist_max=dist_max,
    )


# --- hulls further apart than dist_max ---


def test_convex_hull_past_dist_max_reports_the_hull_distance_and_points() -> None:
    """The cubes are 0.8 m apart, further than `dist_max`, but their bounding spheres are not, so the hulls are measured in full."""
    state = _separated_state()
    proximity = _cube_proximity(dist_max=0.7)

    dist, p1, p2, prox_type = proximity.get_proximity(state)

    assert prox_type == mojo.ProximityType.CONVEX_HULL
    assert dist == pytest.approx(0.8)
    assert p1[0] == pytest.approx(0.1)
    assert p2[0] == pytest.approx(0.9)
    assert np.linalg.norm(p2 - p1) == pytest.approx(dist)


# --- the convex hull coarse method ---


def _staged(dist_max: float, coarse_dist_max: float) -> Proximity:
    """A face to face pair over the cubes, which are 0.8 m apart, with bounding spheres about 0.65 m apart."""
    return Proximity(
        volume_1=mojo.GeomMesh(name=mojo.GeomName("g1"), mesh=mojo.MeshName("cube")),
        volume_2=mojo.GeomMesh(name=mojo.GeomName("g2"), mesh=mojo.MeshName("cube")),
        fine_method=mojo.ProximityType.FACE_TO_FACE,
        dist_max=dist_max,
        coarse_method=mojo.ProximityType.CONVEX_HULL,
        coarse_dist_max=coarse_dist_max,
    )


@pytest.mark.parametrize(
    ("dist_max", "coarse_dist_max", "expected_type", "expected_dist"),
    [
        # the hulls are within dist_max, so the triangles are searched
        pytest.param(0.9, 1.0, mojo.ProximityType.FACE_TO_FACE, 0.8, id="close"),
        # the spheres are within dist_max but the hulls are not, so the hull stands in
        pytest.param(0.7, 1.0, mojo.ProximityType.CONVEX_HULL, 0.8, id="hull gate"),
        # the spheres are between the two cutoffs
        pytest.param(0.1, 0.7, mojo.ProximityType.CONVEX_HULL, 0.8, id="between"),
        # the spheres are past both
        pytest.param(
            0.1,
            0.5,
            mojo.ProximityType.SPHERE_TO_SPHERE,
            1 - 0.2 * np.sqrt(3),
            id="far",
        ),
    ],
)
def test_a_convex_hull_coarse_method_stands_in_until_the_hulls_are_close(
    dist_max: float,
    coarse_dist_max: float,
    expected_type: mojo.ProximityType,
    expected_dist: float,
) -> None:
    state = _separated_state()
    proximity = _staged(dist_max, coarse_dist_max)

    dist, p1, p2, prox_type = proximity.get_proximity(state)

    assert prox_type == expected_type
    assert dist == pytest.approx(expected_dist)
    assert np.linalg.norm(p2 - p1) == pytest.approx(expected_dist)
    # the triangles are only built into something searchable when they are searched
    searched = proximity._mesh_volumes()[0]._baked_manager is not None
    assert searched == (expected_type == mojo.ProximityType.FACE_TO_FACE)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {
                "fine_method": mojo.ProximityType.FACE_TO_FACE,
                "coarse_method": mojo.ProximityType.CONVEX_HULL,
            },
            "at least `dist_max`",
        ),
        (
            {
                "fine_method": mojo.ProximityType.FACE_TO_FACE,
                "coarse_method": mojo.ProximityType.CONVEX_HULL,
                "coarse_dist_max": 0.5,
            },
            "at least `dist_max`",
        ),
        (
            {
                "fine_method": mojo.ProximityType.CONVEX_HULL,
                "coarse_method": mojo.ProximityType.CONVEX_HULL,
                "coarse_dist_max": 2.0,
            },
            "not CONVEX_HULL",
        ),
        (
            {
                "fine_method": mojo.ProximityType.SPHERE_TO_SPHERE,
                "coarse_method": mojo.ProximityType.CONVEX_HULL,
                "coarse_dist_max": 2.0,
            },
            "not SPHERE_TO_SPHERE",
        ),
        ({"coarse_dist_max": 2.0}, "only applies"),
        ({"coarse_method": mojo.ProximityType.FACE_TO_FACE}, "Input should be"),
    ],
)
def test_a_coarse_method_that_could_not_work_is_refused(
    kwargs: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Proximity(
            volume_1=mojo.GeomMesh(
                name=mojo.GeomName("g1"), mesh=mojo.MeshName("cube")
            ),
            volume_2=mojo.GeomMesh(
                name=mojo.GeomName("g2"), mesh=mojo.MeshName("cube")
            ),
            dist_max=1.0,
            **kwargs,
        )


def test_a_convex_hull_coarse_method_refuses_a_site(
    compiled_model: CompiledModel,
) -> None:
    with pytest.raises(ValueError, match="only supports geoms"):
        Proximity(
            volume_1=compiled_model.teapot_in_cup_site,
            volume_2=compiled_model.cup_geom,
            dist_max=1.0,
            fine_method=mojo.ProximityType.FACE_TO_FACE,
            coarse_method=mojo.ProximityType.CONVEX_HULL,
            coarse_dist_max=1.0,
        )


# --- baking ---


@pytest.mark.parametrize(
    "algorithm",
    [mojo.ProximityType.VERTEX_TO_FACE, mojo.ProximityType.FACE_TO_FACE],
)
def test_a_volume_is_baked_once_however_many_steps_and_pairs_measure_it(
    monkeypatch: pytest.MonkeyPatch, algorithm: mojo.ProximityType
) -> None:
    baked: list[tuple[str | None, mojo.ProximityType]] = []
    original = ProximityMixin.bake_proximity

    def counting(
        self: ProximityMixin, model: mujoco.MjModel, kind: mojo.ProximityType
    ) -> None:
        baked.append((self._proximity_name(), kind))
        original(self, model, kind)

    monkeypatch.setattr(ProximityMixin, "bake_proximity", counting)
    state = _separated_state()
    first = _cube_proximity()
    first.fine_method = algorithm
    # a second pair over the same volumes, taking turns with the first
    second = Proximity(
        volume_1=first.volume_1,
        volume_2=first.volume_2,
        dist_max=10.0,
        fine_method=mojo.ProximityType.FACE_TO_FACE,
    )

    # off to the side, so the cubes are measured again and stay as far apart
    for _ in range(3):
        _nudge(state, second.volume_2)
        first.get_proximity(state)
        second.get_proximity(state)

    assert len(baked) == len(set(baked))
    assert {kind for _, kind in baked} == {algorithm, mojo.ProximityType.FACE_TO_FACE}

    # what was baked cannot be pickled, so it is dropped before a model goes to another process and built again there
    first._mesh_volumes()[0].clear_unpickleable()
    _nudge(state, first.volume_2)
    dist, *_ = first.get_proximity(state)

    assert dist == pytest.approx(0.8)


# --- switching a pair off ---


def test_inactive_proximity_is_not_logged_drawn_or_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An inactive pair posts nothing, draws no line and skips the calculation, and measures again when switched back on."""
    state = _separated_state()
    proximity = _cube_proximity()
    sm = SignalManager(export_path=tmp_path / "tel.parquet")
    posted: list[float] = []
    monkeypatch.setattr(sm, "post", lambda value, column: posted.append(value))
    proximity.request(sm, channels=["dist"])

    sm.record(state)
    assert len(posted) == 1
    assert proximity.get_visuals(state) is not None
    measured = proximity._last_result

    proximity.active = False
    posted.clear()
    state.data.time += 0.1
    _nudge(state, proximity.volume_2)
    sm.record(state)
    assert posted == []
    assert proximity.get_visuals(state) is None
    # nothing was calculated for where the volume moved to
    assert proximity._last_result is measured

    proximity.active = True
    sm.record(state)
    assert len(posted) == 1
    assert proximity._last_result is not measured


def test_a_read_between_steps_is_not_kept_for_the_next_one() -> None:
    """`mj_step` moves the time on and not yet the positions, so a result kept by time was served to the next sample."""
    state = _separated_state()
    proximity = _cube_proximity()
    state.data.qvel[6] = 1.0  # the second cube moves away along x
    mujoco.mj_step(state.model, state.data)
    before, *_ = proximity.get_proximity(state)
    assert before == pytest.approx(0.8)

    mujoco.mj_forward(state.model, state.data)
    after, *_ = proximity.get_proximity(state)
    assert after == pytest.approx(0.8 + state.model.opt.timestep)


def test_a_method_changed_while_nothing_moves_takes_effect() -> None:
    state = _separated_state()
    proximity = _cube_proximity()
    assert proximity.get_proximity(state)[3] == mojo.ProximityType.CONVEX_HULL

    proximity.fine_method = mojo.ProximityType.SPHERE_TO_SPHERE
    assert proximity.get_proximity(state)[3] == mojo.ProximityType.SPHERE_TO_SPHERE


# --- bodies ---

# every cube is 0.2 across. The walls stand 1 either side of the origin and the ball is 0.5 from it, 0.3 from the nearer one. The drawn slab passes 0.05 under the ball, and the child body is around it
_BODIES_XML = """
<mujoco>
    <asset>
        <mesh name="cube" vertex="-0.1 -0.1 -0.1  0.1 -0.1 -0.1  0.1 0.1 -0.1  -0.1 0.1 -0.1  -0.1 -0.1 0.1  0.1 -0.1 0.1  0.1 0.1 0.1  -0.1 0.1 0.1"/>
        <mesh name="slab" vertex="-1 -0.1 -0.1  1 -0.1 -0.1  1 0.1 -0.1  -1 0.1 -0.1  -1 -0.1 0.1  1 -0.1 0.1  1 0.1 0.1  -1 0.1 0.1"/>
    </asset>
    <default>
        <default class="drawn">
            <geom contype="0" conaffinity="0"/>
        </default>
    </default>
    <worldbody>
        <body name="walls">
            <geom class="drawn" name="slab" type="mesh" mesh="slab" pos="0 0 -0.25"/>
            <geom type="mesh" mesh="cube" pos="-1 0 0"/>
            <frame pos="1 0 0">
                <geom name="right" type="mesh" mesh="cube"/>
            </frame>
            <geom type="sphere" size="0.05" pos="0 2 0"/>
            <body name="child" pos="0.5 0 0">
                <geom type="mesh" mesh="cube"/>
            </body>
        </body>
        <body name="ball" pos="0.5 0 0">
            <freejoint/>
            <geom name="ball_geom" type="mesh" mesh="cube"/>
        </body>
        <body name="picture" pos="0.5 1 0">
            <geom class="drawn" type="mesh" mesh="cube"/>
        </body>
        <body name="bare" pos="5 0 0">
            <geom type="sphere" size="0.1"/>
        </body>
        <body name="grouped" pos="0.5 -1 0">
            <geom name="grouped_geom" type="mesh" mesh="cube" contype="2" conaffinity="2"/>
        </body>
    </worldbody>
</mujoco>
"""


def _bodies_state() -> MjState:
    model = mujoco.MjModel.from_xml_string(_BODIES_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return MjState(model, data)


def _body(name: str) -> mojo.Body:
    return mojo.Body(name=mojo.BodyName(name))


def _body_proximity(
    first: str = "walls",
    second: str = "ball",
    fine_method: mojo.ProximityType = mojo.ProximityType.CONVEX_HULL,
) -> Proximity:
    return Proximity(
        volume_1=_body(first),
        volume_2=_body(second),
        dist_max=10.0,
        fine_method=fine_method,
    )


@pytest.mark.parametrize(
    "fine_method",
    [
        mojo.ProximityType.CONVEX_HULL,
        mojo.ProximityType.VERTEX_TO_FACE,
        mojo.ProximityType.FACE_TO_FACE,
    ],
)
def test_a_body_measures_its_mesh_geoms_whatever_they_collide_with(
    fine_method: mojo.ProximityType,
) -> None:
    """The nearest is the slab, which cannot collide. The child body is nearer still and does not count."""
    state = _bodies_state()
    proximity = _body_proximity(fine_method=fine_method)

    dist, p1, _, prox_type = proximity.get_proximity(state)

    assert prox_type == fine_method
    assert dist == pytest.approx(0.05)
    assert p1[2] == pytest.approx(-0.15)
    assert proximity.name == "walls_to_ball"


def test_a_body_only_measures_the_geoms_which_could_be_nearest() -> None:
    state = _bodies_state()
    proximity = _body_proximity()

    proximity.get_proximity(state)

    # the spheres of both walls are further off than the slab itself
    assert len(proximity._geom_pairs) == 1


def test_a_body_can_be_measured_against_a_geom() -> None:
    state = _bodies_state()
    proximity = Proximity(
        volume_1=mojo.GeomMesh(
            name=mojo.GeomName("ball_geom"), mesh=mojo.MeshName("cube")
        ),
        volume_2=_body("walls"),
        dist_max=10.0,
    )

    assert proximity.get_proximity(state)[0] == pytest.approx(0.05)


def test_a_body_is_measured_again_once_it_moves() -> None:
    state = _bodies_state()
    proximity = _body_proximity()
    result = proximity.get_proximity(state)
    assert proximity.get_proximity(state) is result

    # the ball rises, away from the slab under it
    state.data.qpos[2] += 0.1
    mujoco.mj_forward(state.model, state.data)

    assert proximity.get_proximity(state)[0] == pytest.approx(0.15)


def test_a_method_changed_on_a_body_pair_takes_effect() -> None:
    """The pairs of geoms made for the earlier method are not reused."""
    state = _bodies_state()
    proximity = _body_proximity()

    for method in (
        mojo.ProximityType.CONVEX_HULL,
        mojo.ProximityType.FACE_TO_FACE,
        mojo.ProximityType.CONVEX_HULL,
    ):
        proximity.fine_method = method
        assert proximity.get_proximity(state)[3] == method


@pytest.mark.parametrize(
    ("name", "expected"),
    [("right", True), ("slab", False), ("grouped_geom", False)],
)
def test_geoms_can_collide_as_their_masks_allow(name: str, expected: bool) -> None:
    state = _bodies_state()
    geom, ball = (
        mojo.GeomMesh(name=mojo.GeomName(each), mesh=mojo.MeshName("cube"))
        for each in (name, "ball_geom")
    )

    assert geom.can_collide_with(state, ball) is expected
    assert ball.can_collide_with(state, geom) is expected


@pytest.mark.parametrize(
    ("second", "message"),
    [
        (_body("bare"), "to have a mesh geom"),
        (
            mojo.GeomMesh(name=mojo.GeomName("right"), mesh=mojo.MeshName("cube")),
            "same geom in both volumes",
        ),
    ],
)
def test_a_body_pair_which_cannot_be_measured_is_refused(
    second: mojo.Body | mojo.GeomMesh, message: str
) -> None:
    state = _bodies_state()
    proximity = Proximity(volume_1=_body("walls"), volume_2=second, dist_max=10.0)

    with pytest.raises(ValueError, match=message):
        proximity.get_proximity(state)


def test_the_methods_for_two_meshes_refuse_a_body() -> None:
    with pytest.raises(TypeError, match="only `get_proximity` measures"):
        _body_proximity().get_convex_hull_proximity(_bodies_state())


# --- names and labels ---

# a geom and a site which share a name, on cubes 0.8 apart
_SHARED_NAME_XML = """
<mujoco>
    <asset>
        <mesh name="cube" vertex="-0.1 -0.1 -0.1  0.1 -0.1 -0.1  0.1 0.1 -0.1  -0.1 0.1 -0.1  -0.1 -0.1 0.1  0.1 -0.1 0.1  0.1 0.1 0.1  -0.1 0.1 0.1"/>
    </asset>
    <worldbody>
        <geom name="box" type="mesh" mesh="cube"/>
        <body pos="1 0 0">
            <site name="box" type="mesh" mesh="cube"/>
        </body>
    </worldbody>
</mujoco>
"""


def test_a_geom_and_a_site_with_the_same_name_are_told_apart(tmp_path: Path) -> None:
    model = mujoco.MjModel.from_xml_string(_SHARED_NAME_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    state = MjState(model, data)
    proximity = Proximity(
        volume_1=mojo.GeomMesh(name=mojo.GeomName("box"), mesh=mojo.MeshName("cube")),
        volume_2=mojo.SiteMesh(name=mojo.SiteName("box"), mesh=mojo.MeshName("cube")),
        dist_max=10.0,
        fine_method=mojo.ProximityType.FACE_TO_FACE,
    )
    sm = SignalManager(export_path=tmp_path / "tel.parquet")

    proximity.request(sm, channels=["fromto"])
    sm.record(state)
    dist, p1, p2, _ = proximity.get_proximity(state)

    assert dist == pytest.approx(0.8)
    assert (p1[0], p2[0]) == (pytest.approx(0.1), pytest.approx(0.9))
    assert {name for name in sm._column_metadata if name.endswith(":x")} == {
        "Proximities/box_to_box/fromto/box_geom:x",
        "Proximities/box_to_box/fromto/box_site:x",
    }


def test_a_name_replaces_the_one_made_from_the_volumes(tmp_path: Path) -> None:
    proximity = _cube_proximity()
    proximity.name = "door_gap"
    sm = SignalManager(export_path=tmp_path / "tel.parquet")

    proximity.request(sm, channels=["dist"])
    sm.record(_separated_state())

    assert "Proximities/door_gap:dist" in sm._column_metadata


@pytest.mark.parametrize("name", ["left/right", "gap:x"])
def test_a_name_which_cannot_be_part_of_a_column_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="cannot contain"):
        Proximity(
            volume_1=_body("walls"), volume_2=_body("ball"), dist_max=1.0, name=name
        )


def _line_label(proximity: Proximity, state: MjState) -> str:
    line = proximity.get_visuals(state)
    assert line is not None
    scene = mujoco.MjvScene(state.model, maxgeom=1)
    line.draw_in_scene(scene)
    return str(scene.geoms[0].label)


@pytest.mark.parametrize(("label", "drawn"), [(None, ""), ("door gap", "door gap")])
def test_a_label_is_drawn_with_the_clearance_line(
    label: str | None, drawn: str
) -> None:
    proximity = _cube_proximity()
    proximity.label = label

    assert _line_label(proximity, _separated_state()) == drawn


def test_a_label_function_is_called_with_the_state_as_the_line_is_drawn() -> None:
    state = _separated_state()
    proximity = _cube_proximity()
    proximity.label = lambda state: f"{proximity.get_proximity(state)[0]:.2f} m"

    proximity.get_proximity(state)

    assert _line_label(proximity, state) == "0.80 m"


# --- telemetry metadata ---


def test_proximity_request_tags_builtin_dimension_metadata(tmp_path: Path) -> None:
    """request() tags dist/fromto as length and prox_type as dimensionless codes labeled by `ProximityType`."""
    state = _separated_state()
    proximity = _cube_proximity()
    sm = SignalManager(export_path=tmp_path / "tel.parquet")

    proximity.request(sm, channels=["dist", "fromto", "prox_type"])
    sm.record(state)

    pair = proximity.name
    assert sm._column_metadata[f"Proximities/{pair}:dist"].model_dump() == {
        "description": "Minimum distance between volumes g1 and g2",
        "dimension": "[length]",
        "transform_type": "scalar",
    }
    assert sm._column_metadata[f"Proximities/{pair}/fromto/g1:x"].model_dump() == {
        "description": "Position of the nearest point on volume g1 of pair g1_to_g2, in the world frame",
        "dimension": "[length]",
        "transform_type": "point",
    }
    assert sm._column_metadata[f"Proximities/{pair}:prox_type"].model_dump() == {
        "description": "Proximity algorithm used to compute the distance between volumes g1 and g2, as an integer code",
        "dimension": "[]",
        "transform_type": "scalar",
        "enumeration_map": {
            "SPHERE_TO_SPHERE": 0,
            "CONVEX_HULL": 1,
            "VERTEX_TO_FACE": 2,
            "FACE_TO_FACE": 3,
            "CAD_TO_CAD": 4,
        },
    }
    # the labels cover every member, so a new ProximityType cannot go unlabeled
    emap = sm._column_metadata[f"Proximities/{pair}:prox_type"].enumeration_map
    assert emap == {member.name: member.value for member in mojo.ProximityType}


@pytest.mark.parametrize(
    "us, unit, per_second",
    [
        pytest.param(None, "s", 1.0, id="no unit system"),
        pytest.param(mojo.UnitSystem.si(), "s", 1.0, id="seconds"),
        pytest.param(
            mojo.UnitSystem(length="m", mass="kg", time="ms"),
            "ms",
            1000.0,
            id="milliseconds",
        ),
    ],
)
def test_calc_time_is_logged_in_the_models_time_unit(
    tmp_path: Path, us: mojo.UnitSystem | None, unit: str, per_second: float
) -> None:
    """Tagged with the unit it is logged in, so converting the data to seconds gives back what was measured."""
    state = _separated_state()
    state.us = us
    proximity = _cube_proximity()
    sm = SignalManager(export_path=tmp_path / "tel.parquet")

    proximity.request(sm, channels=["calc_time"])
    # a calculation that takes half a second
    with mock.patch("mujoco_mojo.utils.proximity.perf_counter", side_effect=[1.0, 1.5]):
        sm.record(state)
    sm.close()

    assert proximity.calc_time == pytest.approx(0.5 * per_second)
    name = f"Proximities/{proximity.name}:calc_time"
    df = MojoDataFrame.read_parquet(sm.export_path)
    assert MojoDataFrame.read_column_metadata(sm.export_path)[name].unit == unit
    assert df[name][0] == pytest.approx(proximity.calc_time)
    converted = df.mojo.with_unit_system(mojo.UnitSystem.si(), path=sm.export_path)
    assert converted[name][0] == pytest.approx(0.5)


def test_proximity_request_metadata_override(tmp_path: Path) -> None:
    """A caller-supplied metadata dict extends the built-in default for a channel."""
    state = _separated_state()
    proximity = _cube_proximity()
    sm = SignalManager(export_path=tmp_path / "tel.parquet")

    proximity.request(sm, channels={"dist": {"display_name": "Pair Distance"}})
    sm.record(state)

    pair = proximity.name
    assert sm._column_metadata[f"Proximities/{pair}:dist"].model_dump() == {
        "description": "Minimum distance between volumes g1 and g2",
        "dimension": "[length]",
        "transform_type": "scalar",
        "display_name": "Pair Distance",
    }


if __name__ == "__main__":
    ball_path = _ball_mesh_file()
    cup_path = _cup_mesh_file()
    teapot_path = _teapot_mesh_file()

    print(f"Loading meshes from: {ball_path.parent}")

    model_desc = _model_with_geoms(ball_path, cup_path, teapot_path)
    model = _compiled_model(model_desc)

    print("Model compiled successfully. Running proximity test...")

    # test_convex_hull_proximity(model)
    # test_vertex_to_face_proximity(model)
    # test_face_to_face_proximity(model)
    # test_sphere_to_sphere_proximity(model)
    # test_get_proximity_dispatcher(model)
    # test_invalid_proximity_algorithm_raises_error(model)
    # test_broadphase_cutoff(model)
    # test_algorithm_distance_ordering(model)
    test_fromto_returns_valid_points(model)
    # test_local_verts_faces_extraction(model)

    print("Test complete.")
