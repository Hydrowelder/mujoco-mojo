<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# Proximity

!!! abstract

    **Proximity** measures the shortest distance between two meshes while a model runs. It logs the distance and draws it as a line between the two nearest points, so you can see how close they get without having to touch.

    <figure markdown="span">
        <video autoplay controls muted loop playsinline width="80%">
            <source src="proximity.mp4" type="video/mp4">
        </video>
        <figcaption>Six balls falling through six rings with each pair measured a different way. Above each pair is its method, the distance in centimeters, its error and how long the calculation took.</figcaption>
    </figure>

    <!-- proximity.mp4 is made by running proximity_example.py, which runs it with record=True (set MUJOCO_GL=egl if there is no display) -->

---

## Choosing a Method

Each volume is a **mesh**, which is a surface built from flat triangles, used by a `GeomMesh` or a `SiteMesh`, or a [`Body`](#measuring-a-body) made of meshes. The `fine_method` of a pair sets how the distance between them is measured, and you can change it mid-run, to `CAD_TO_CAD` too if both meshes came from CAD (such as STEP, IGES, or BREP). From roughest to most exact, the choices are:

| Method                  | How it measures                             | Meshed?          | Benefits                                     | Drawbacks                                           | Use it when                            |
| ----------------------- | ------------------------------------------- | ---------------- | -------------------------------------------- | --------------------------------------------------- | -------------------------------------- |
| `SPHERE_TO_SPHERE`      | A sphere around each mesh                   | :material-check: | Fastest                                      | Reads low unless the meshes are round               | A rough warning is enough              |
| `CONVEX_HULL` (default) | Each mesh as if shrink-wrapped              | :material-check: | Very fast                                    | Holes and hollows count as solid                    | No hole or hollow matters              |
| [CoACD pieces][coacd]   | `CONVEX_HULL` on each convex piece          | :material-check: | Holes stay open, for collisions too          | The mesh has to be split, and holes read small      | A mesh with a hole has to collide      |
| `VERTEX_TO_FACE`        | Corners of each mesh to the other's surface | :material-check: | Measures into holes and hollows              | Slow, and can read high where two edges are closest | Rarely, since `FACE_TO_FACE` is better |
| `FACE_TO_FACE`          | One mesh surface to the other               | :material-check: | Measures into holes and hollows, and is fast | Slower than `CONVEX_HULL`                           | A mesh has a hole or hollow            |
| [`CAD_TO_CAD`][cad]     | The original CAD shapes                     | :material-close: | Exact                                        | Slower, and needs the CAD                           | The small error of a mesh is too much  |

A **meshed** method works from a faceted mesh, which only approximate a round surface, so there it is only as accurate as the mesh is fine.

---

## Measuring a Pair

The example on this page drops six balls through six rings. Five pairs use one method each, with the ball's contacts turned off so it can fall through, and one more ring is [split with CoACD][coacd]. Each ball is also shifted slightly toward the camera instead of falling straight through the center of the ring.

In the runtime function, make a [`Proximity`][mujoco_mojo.utils.proximity.Proximity] from two volumes and register it with the [`RuntimeManager`][mujoco_mojo.runtime.runtime_manager.RuntimeManager]. Call `request` to log it to the trial's telemetry:

``` python
proximities = [
    mojo.utils.Proximity(
        volume_1=ball,
        volume_2=ring,
        dist_max=0.1,
        fine_method=fine_method,
    ).register_to_rm()
    for ball, ring, fine_method in zip(scene.balls, scene.rings, FINE_METHODS)
]
for proximity in proximities:
    proximity.request(channels=["dist", "fromto", "prox_type"])
```

The `channels` are what gets logged, under `Proximities/<volume_1>_to_<volume_2>`, or under `Proximities/<name>` if you give the pair a `name`:

- `dist` is the distance, in the model's distance unit.
- `fromto` is the nearest point on each volume, in the model's distance unit relative to the world origin.
- `prox_type` is the method that gave the distance.
- `calc_time` is how long the calculation took on your computer, in the model's time unit.

You can also read a pair at any step, which is how a runtime acts on a distance. Mojo only calculates a pair again once one of its volumes has moved or rotated, so reading it twice costs almost nothing. Right after `rm.step`, a read measures the positions from before the step, as `state.data.xpos` does. The example compares each reading with the true distance, which a ball and a ring have a formula for:

``` python
for proximity in [*proximities, split_ring_pair]:
    distance, _, _, _ = proximity.get_proximity(state)
    error = distance - true_distance(state, proximity)
    name = (
        "CoACD" if proximity is split_ring_pair else proximity.fine_method.name
    )
    print(
        f"{name}: {distance * 100:.2f} cm, error {error * 100:+.2e} cm, {proximity.calc_time * 1000:.2f} ms"
    )
```

The run ends with each ball level with its ring, 8.31 cm from it. `CAD_TO_CAD` gets that exactly and the two mesh surface methods come within a millimeter. `CONVEX_HULL` and `SPHERE_TO_SPHERE` both read zero.

---

## Measuring Only When Close

`dist_max` sets how close two meshes have to be before the `fine_method` runs. Further apart than that, the `coarse_method` gives the distance. By default it is a quick estimate from a sphere around each. In the example `dist_max` is 0.1 m, so the video's labels say "estimate" until the balls get near their rings.

A sphere is a poor estimate of a long or thin mesh, so for `VERTEX_TO_FACE`, `FACE_TO_FACE` and `CAD_TO_CAD` between two geoms the `coarse_method` can be `CONVEX_HULL`:

``` python
# the face to face pair again: the mesh surfaces are only measured once the hulls are within 10 cm, and until then the hulls stand in, out to 60 cm
staged = mojo.utils.Proximity(
    volume_1=scene.balls[3],
    volume_2=scene.rings[3],
    fine_method=mojo.ProximityType.FACE_TO_FACE,
    dist_max=0.1,
    coarse_method=mojo.ProximityType.CONVEX_HULL,
    coarse_dist_max=0.6,
)
distance, _, _, used = staged.get_proximity(state)
print(f"{used.name}: {distance * 100:.2f} cm")
```

The distance this pair reports is then:

$$
\text{distance} =
\begin{cases}
d_\text{sphere} & \text{if } d_\text{sphere} > \texttt{coarse\_dist\_max} \\
d_\text{hull} & \text{else if } d_\text{hull} > \texttt{dist\_max} \\
d_\text{fine} & \text{otherwise}
\end{cases}
$$

where $d_\text{fine}$ comes from the `fine_method`.

---

## Measuring a Body

A volume can also be a `Body`, for a shape made of several meshes. The pair gives the smallest distance between any of its mesh geoms and the other volume, with one line and one set of signals named after the body. Child bodies are not included.

---

## Splitting a Mesh with CoACD

MuJoCo collides a mesh as its convex hull, which fills any hole. In this example a ring in one piece acts as a solid disk, so nothing passes through it and `CONVEX_HULL` reads zero through the hole. [CoACD](https://github.com/SarahWeiii/CoACD) splits a mesh into pieces that are each nearly convex, which MuJoCo then collides one by one. Use it when a mesh with a hole or hollow has to collide correctly. If you only need the distance, `FACE_TO_FACE` takes a single pair and reads closer.

CoACD comes with the [`cad` extra](#measuring-cad-shapes). `Mesh.decompose_mesh` splits an STL or OBJ file into a mesh for each piece. It takes a few seconds, so cache the result if your analysis does not vary the geometry:

``` python
@functools.cache
def _split_once(mesh_file: Path) -> tuple[mojo.Mesh, ...]:
    # a folder of its own, since trials in other processes split the same file
    folder = mojo.DepPath(tempfile.mkdtemp(dir=mesh_file.parent))
    # finer than the default, whose pieces reach further into the hole
    return tuple(mojo.Mesh.decompose_mesh(mesh_file, save_dir=folder, threshold=0.045))


def shared_ring_pieces(cad_dir: Path) -> list[mojo.Mesh]:
    """The convex pieces of the ring mesh that `cad_meshes` saved, split once in each process."""
    return [mesh.model_copy() for mesh in _split_once(cad_dir / "ring.obj")]


```

Give the body a geom for each piece's mesh, and give the pair the [body](#measuring-a-body):

``` python
# the split ring is a body with a geom for each piece, so the pair is given the body
split_ring_pair = mojo.utils.Proximity(
    volume_1=scene.ball, volume_2=scene.split_ring, dist_max=0.1
).register_to_rm()
split_ring_pair.request(channels=["dist", "fromto", "prox_type"])
```

The ball above the split ring keeps its contacts and still falls through the hole. Level with the ring, the 12 pieces read 7.58 cm where the true distance is 8.31 cm, since each piece's hull reaches a little into the hole. A smaller `threshold` makes more pieces that follow the shape more closely, at the cost of increased runtime.

---

## Drawing and Switching Off

Each registered pair can be drawn as a line in the viewer (see [Reloaded](../reloaded/reloaded.md)) and in videos recorded with `show_proximities=True`.

- `visualize=False` hides a pair's line.
- `label` writes text at the middle of a pair's line. It is a string, or a function of the `MjState` that returns one, called each time the line is drawn. `pair.label = lambda state: f"{pair.get_proximity(state)[0]:.3f} m"` shows the distance.
- The `visualization.clearance_line` setting is the color, and an empty string turns all the lines off.
- `visualization.clearance_line_width_scale` sets the width of every line, and `width_scale` sets it for one pair.

A pair costs a calculation every step. When you no longer need one, set `active` to `False` and it is not measured, drawn or logged until you set it back:

``` python
for proximity in [*proximities, split_ring_pair]:
    proximity.active = False
```

---

## Measuring CAD Shapes

`CAD_TO_CAD` needs the `cad` extra:

=== "`uv` (recommended)"

    ``` bash linenums="0"
    uv add mujoco-mojo[cad]
    ```

=== "`pip`"

    ``` bash linenums="0"
    pip install mujoco-mojo[cad]
    ```

Make each mesh from a [STEP](https://occt3d.com/dev/doc/overview/html/occt_user_guides__step.html), [IGES](https://occt3d.com/dev/doc/overview/html/occt_user_guides__iges.html) or [BREP](https://occt3d.com/dev/doc/overview/html/specification__brep_format.html) file with `Mesh.new_from_cad`, which reads them with OpenCASCADE. Parasolid, ACIS and the native files of CAD programs are not read, so export one of those three.

It also takes any OpenCASCADE shape in place of a file, such as the `wrapped` attribute of a build123d part, so you can draw or import a shape however you like. A shape needs a `name` and a `save_dir`, where it is kept as a BREP file.

The example draws its own two files first:

``` python
def write_step(shape: TopoDS_Shape, path: Path) -> Path:
    """Saves a CAD shape, whose lengths are in millimeters, as a STEP file."""
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_StepModelType.STEPControl_AsIs)
    writer.Write(str(path))
    return path


def cad_meshes(us: mojo.UnitSystem, cad_dir: Path) -> tuple[mojo.Mesh, mojo.Mesh]:
    """The meshes of the ring and the ball, made from STEP files. The files are drawn here so the example needs none, and with STEP files of your own you skip that."""
    millimeters = 1000  # in a meter
    ring_step = write_step(
        BRepPrimAPI_MakeTorus(
            RING_MAJOR * millimeters, RING_MINOR * millimeters
        ).Shape(),
        cad_dir / "ring.step",
    )
    ball_step = write_step(
        BRepPrimAPI_MakeSphere(BALL_RADIUS * millimeters).Shape(),
        cad_dir / "ball.step",
    )

    # each mesh keeps the path of its file, which `CAD_TO_CAD` measures to. The tolerance is how closely the triangles follow the surface, which only the mesh depends on
    # the ring's mesh is also saved, as `ring.obj`, for CoACD to split
    ring = mojo.Mesh.new_from_cad(
        ring_step, us=us, tolerance=10 * us.millimeter, save_dir=cad_dir
    )
    ball = mojo.Mesh.new_from_cad(ball_step, us=us, tolerance=2.5 * us.millimeter)
    return ring, ball


```

Then make the pair with `fine_method=mojo.ProximityType.CAD_TO_CAD`, as for any other. Mojo finds the CAD file behind each mesh for you, and a shape inside another solid one reads zero.

The model needs a unit system (`mojo_model.us`), the same one you give `new_from_cad`. BREP files and shapes record no unit and are read as millimeters, as is a STEP file that states none. Correct a wrong unit with `scale`.

IGES files often hold only surfaces, not solids, so a shape inside one of those reads the distance to its surface.

MuJoCo still draws and collides the mesh, filling in its holes and hollows as for any other. `tolerance` sets how closely that mesh follows curved surfaces, which matters to the other methods but not to `CAD_TO_CAD`.

Running a trial copies the CAD files into the job with the meshes, so the originals are not needed afterward. A CAD file that no longer matches its mesh, for instance because it changed, is refused on the first measurement.

`new_from_cad` meshes the file every time it is called, which in a Monte Carlo is every trial, and a detailed shape takes a while. Cache the result so each process meshes it once:

``` python
@functools.cache
def _meshed_once(cad_dir: Path) -> tuple[mojo.Mesh, mojo.Mesh]:
    return cad_meshes(mojo.UnitSystem.si(), cad_dir)


def shared_cad_meshes(cad_dir: Path) -> list[mojo.Mesh]:
    """The meshes of `cad_meshes`, made once in each process however many trials ask for them."""
    # copies, since bundling a trial rewrites the paths of the meshes it is given
    return [mesh.model_copy() for mesh in _meshed_once(cad_dir)]


```

Hand out copies as this does, because bundling rewrites the paths of the mesh it is given and a later job would not find the files. For a detailed mesh, also give `new_from_cad` a `save_dir`, so its vertices are not written into every trial's XML.

!!! warning "Exact is slow"

    The more faces a CAD shape has, the longer it takes. The ball and ring have one face each and take about 2 ms a step, ten times as long as `FACE_TO_FACE`, and a detailed shape takes far longer. Use `dist_max` and a `CONVEX_HULL` coarse method so it only runs when the meshes are close.

---

## All Code

Running the example needs the [`cad` extra](#measuring-cad-shapes), since it makes meshes from CAD files and splits one with CoACD.

??? example "All Code"

    ``` python
    import functools
    import tempfile
    from pathlib import Path
    from typing import Any

    import numpy as np
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeTorus
    from OCP.STEPControl import STEPControl_StepModelType, STEPControl_Writer
    from OCP.TopoDS import TopoDS_Shape

    import mujoco_mojo as mojo
    import mujoco_mojo.runtime as rt

    FINE_METHODS = (
        mojo.ProximityType.SPHERE_TO_SPHERE,
        mojo.ProximityType.CONVEX_HULL,
        mojo.ProximityType.VERTEX_TO_FACE,
        mojo.ProximityType.FACE_TO_FACE,
        mojo.ProximityType.CAD_TO_CAD,
    )
    """One pair is made for each, from the roughest to the most exact."""

    SPLIT_PLACE = 2
    """Where the ring split with CoACD stands among the others, just after the `CONVEX_HULL` one."""

    SPACING = 2.2
    """How far apart the pairs of a row are, in meters, along x."""

    ROW_DROP = 2.2
    """How far the second row of pairs is below the first, in meters."""

    BALL_HEIGHT = 1.0
    """How far above its ring a ball starts, in meters."""

    RING_MAJOR = 0.5
    """How far the middle of the ring's tube is from its axis, in meters."""

    RING_MINOR = 0.15
    """The radius of the ring's tube, in meters."""

    BALL_RADIUS = 0.15
    """The radius of the ball, in meters."""


    def place(index: int) -> tuple[float, float]:
        """Where the `index`th ring is in x and z: three across the top and three below them."""
        return (index % 3 - 1) * SPACING, -(index // 3) * ROW_DROP


    def true_distance(state: mojo.MjState, proximity: mojo.utils.Proximity) -> float:
        """The distance between the ball and the ring as the shapes are defined, a sphere and a torus, which has a formula. The meshes only approximate them, so this is what a measurement should come to."""
        # each shape is drawn about its own origin, which is where its body is. Its geom sits at the mesh's center of mass, a hair off that
        ball, ring = (
            state.data.xpos[
                volume.get_id(state.model)
                if isinstance(volume, mojo.Body)
                else state.model.geom_bodyid[volume.get_id(state.model)]
            ]
            for volume in (proximity.volume_1, proximity.volume_2)
        )
        offset = ball - ring
        # the ring lies flat, so its axis is z, and the distance to a torus is the distance to the circle through its tube less the tube's radius
        to_circle = np.hypot(np.hypot(offset[0], offset[1]) - RING_MAJOR, offset[2])
        return max(0.0, to_circle - RING_MINOR - BALL_RADIUS)


    class Scene(mojo.UserData):
        """The rings and the balls, in the order of `FINE_METHODS`, and the ring split into pieces with the ball above it, so the runtime can find them."""

        rings: list[mojo.GeomMesh]
        balls: list[mojo.GeomMesh]
        split_ring: mojo.Body
        ball: mojo.GeomMesh
        """The ball above `split_ring`."""


    def write_step(shape: TopoDS_Shape, path: Path) -> Path:
        """Saves a CAD shape, whose lengths are in millimeters, as a STEP file."""
        writer = STEPControl_Writer()
        writer.Transfer(shape, STEPControl_StepModelType.STEPControl_AsIs)
        writer.Write(str(path))
        return path


    def cad_meshes(us: mojo.UnitSystem, cad_dir: Path) -> tuple[mojo.Mesh, mojo.Mesh]:
        """The meshes of the ring and the ball, made from STEP files. The files are drawn here so the example needs none, and with STEP files of your own you skip that."""
        millimeters = 1000  # in a meter
        ring_step = write_step(
            BRepPrimAPI_MakeTorus(
                RING_MAJOR * millimeters, RING_MINOR * millimeters
            ).Shape(),
            cad_dir / "ring.step",
        )
        ball_step = write_step(
            BRepPrimAPI_MakeSphere(BALL_RADIUS * millimeters).Shape(),
            cad_dir / "ball.step",
        )

        # each mesh keeps the path of its file, which `CAD_TO_CAD` measures to. The tolerance is how closely the triangles follow the surface, which only the mesh depends on
        # the ring's mesh is also saved, as `ring.obj`, for CoACD to split
        ring = mojo.Mesh.new_from_cad(
            ring_step, us=us, tolerance=10 * us.millimeter, save_dir=cad_dir
        )
        ball = mojo.Mesh.new_from_cad(ball_step, us=us, tolerance=2.5 * us.millimeter)
        return ring, ball




    @functools.cache
    def _meshed_once(cad_dir: Path) -> tuple[mojo.Mesh, mojo.Mesh]:
        return cad_meshes(mojo.UnitSystem.si(), cad_dir)


    def shared_cad_meshes(cad_dir: Path) -> list[mojo.Mesh]:
        """The meshes of `cad_meshes`, made once in each process however many trials ask for them."""
        # copies, since bundling a trial rewrites the paths of the meshes it is given
        return [mesh.model_copy() for mesh in _meshed_once(cad_dir)]




    @functools.cache
    def _split_once(mesh_file: Path) -> tuple[mojo.Mesh, ...]:
        # a folder of its own, since trials in other processes split the same file
        folder = mojo.DepPath(tempfile.mkdtemp(dir=mesh_file.parent))
        # finer than the default, whose pieces reach further into the hole
        return tuple(mojo.Mesh.decompose_mesh(mesh_file, save_dir=folder, threshold=0.045))


    def shared_ring_pieces(cad_dir: Path) -> list[mojo.Mesh]:
        """The convex pieces of the ring mesh that `cad_meshes` saved, split once in each process."""
        return [mesh.model_copy() for mesh in _split_once(cad_dir / "ring.obj")]




    def generate(
        mojo_model: mojo.MojoModel, *args: Any, cad_dir: Path, **kwargs: Any
    ) -> mojo.MojoModel:
        """Two rows of rings fixed in place, a ball above each that falls through its hole, and a camera that watches all of them."""
        mojo_model.us = mojo.UnitSystem.si()
        mojo_model.mjcf.worldbody = mojo.WorldBody(
            lights=[
                mojo.Light(
                    name=mojo.LightName("sun"),
                    type=mojo.LightType.DIRECTIONAL,
                    dir=np.array((-0.4, 0.4, -0.8)),
                )
            ]
        )

        # a dark gradient sky, the same as the berthing example's
        sky = mojo.TextureBuiltIn(
            name=mojo.TextureName("sky"),
            type=mojo.TextureType.SKYBOX,
            builtin=mojo.TextureBuiltInType.GRADIENT,
            width=16,
            height=16,
            rgb1=mojo.utils.Color.SLATE_700.rgb,
            rgb2=mojo.utils.Color.SLATE_950.rgb,
        )
        mojo_model.mjcf.assets.append(mojo.Asset(textures=[sky]))

        # every pair shares these meshes. The split ring is made of the pieces CoACD gets from the whole one
        ring_mesh, ball_mesh = shared_cad_meshes(cad_dir)
        piece_meshes = shared_ring_pieces(cad_dir)
        mojo_model.mjcf.assets.append(
            mojo.Asset(meshes=[ring_mesh, ball_mesh, *piece_meshes])
        )
        rings: list[list[mojo.GeomMesh]] = []
        ring_bodies: list[mojo.Body] = []
        balls: list[mojo.GeomMesh] = []
        tags = [method.name.lower() for method in FINE_METHODS]
        tags.insert(SPLIT_PLACE, "coacd")
        for index, tag in enumerate(tags):
            split = tag == "coacd"
            ring: list[mojo.GeomMesh] = []
            for number, mesh in enumerate(piece_meshes if split else [ring_mesh]):
                mesh_name = mojo.required(mesh.name)
                # each piece gets a shade of its own, to show where they meet
                color = (
                    mojo.utils.Color.random_between(
                        mojo.utils.Color.ROSE_200,
                        mojo.utils.Color.ROSE_800,
                        mid=mojo.utils.Color.ROSE_500,
                        seed=mesh_name,
                    )
                    if split
                    else mojo.utils.Color.ROSE_500.rgba
                )
                ring.append(
                    mojo.GeomMesh(
                        name=mojo.GeomName(f"ring_{tag}_{number}"),
                        mesh=mesh_name,
                        mass=1,
                        rgba=color,
                    )
                )
            # MuJoCo collides a mesh as its convex hull, which fills the hole, so a ball with contacts would land on a ring in one piece and never get through. Turning its contacts off lets it fall through. The split ring keeps its hole, so its ball keeps its contacts
            ball = mojo.GeomMesh(
                name=mojo.GeomName(f"ball_{tag}"),
                mesh=mojo.required(ball_mesh.name),
                mass=1,
                contype=int(split),
                conaffinity=int(split),
                rgba=mojo.utils.Color.CYAN_500.rgba,
            )
            x, z = place(index)
            ring_bodies.append(
                mojo.Body(
                    name=mojo.BodyName(f"ring_{tag}"),
                    pose=mojo.PoseQuat(pos=np.array((x, 0, z))),
                    geoms=ring,
                )
            )
            mojo_model.mjcf.worldbody.bodies.extend(
                [
                    ring_bodies[-1],
                    mojo.Body(
                        name=mojo.BodyName(f"ball_{tag}"),
                        # off the axis toward the camera, so the line to the nearest point of the ring is on the near side
                        pose=mojo.PoseQuat(
                            pos=np.array((x - 0.04, -0.11, z + BALL_HEIGHT))
                        ),
                        geoms=[ball],
                        freejoints=[mojo.FreeJoint()],
                    ),
                ]
            )
            rings.append(ring)
            balls.append(ball)

        # from well above the planes of the rings, so the holes open up and the lines through them show, and far enough back to see both rows and follow each ball from its start to well below its ring
        # a narrow view from far away, since a wide one stretches the pairs at the edges
        # look_at leaves the picture turned a quarter turn, so the roll turns it back upright
        target = np.array((0, 0, -0.55))
        mojo_model.mjcf.worldbody.cameras.append(
            mojo.Camera(
                name=mojo.CameraName("side"),
                fovy=22,
                pose=mojo.PoseQuat.look_at(
                    target=target,
                    eye=target + np.array((0, -11.7, 5.49)),
                    roll=-90,
                ),
            )
        )

        # room for a recorder larger than the default 640 by 480
        mojo_model.mjcf.visuals.append(
            mojo.Visual(global_=mojo.VisualGlobal(offwidth=1280, offheight=960))
        )

        rings.pop(SPLIT_PLACE)
        its_ball = balls.pop(SPLIT_PLACE)
        mojo_model.user_data = Scene(
            rings=[ring[0] for ring in rings],
            balls=balls,
            split_ring=ring_bodies[SPLIT_PLACE],
            ball=its_ball,
        )
        return mojo_model




    def runtime(
        mojo_model: mojo.MojoModel,
        runtime_manager: rt.RuntimeManager,
        state: mojo.MjState,
        *args: Any,
        record: bool = False,
        **kwargs: Any,
    ) -> mojo.MojoModel:
        """Measures the distance between each ball and its ring as the balls fall through them, and films it when `record` is set."""
        with runtime_manager as rm:
            scene = mojo_model.get_user_data(Scene)

            proximities = [
                mojo.utils.Proximity(
                    volume_1=ball,
                    volume_2=ring,
                    dist_max=0.1,
                    fine_method=fine_method,
                ).register_to_rm()
                for ball, ring, fine_method in zip(scene.balls, scene.rings, FINE_METHODS)
            ]
            for proximity in proximities:
                proximity.request(channels=["dist", "fromto", "prox_type"])

            # the split ring is a body with a geom for each piece, so the pair is given the body
            split_ring_pair = mojo.utils.Proximity(
                volume_1=scene.ball, volume_2=scene.split_ring, dist_max=0.1
            ).register_to_rm()
            split_ring_pair.request(channels=["dist", "fromto", "prox_type"])

            if record:
                film(state, proximities, split_ring_pair)

            # dropped from 1 m, each ball is level with its ring at about 0.45 s, and a film runs on to about 0.8 m below it
            while state.data.time < (0.6 if record else 0.45):
                rm.step(state)

            for proximity in [*proximities, split_ring_pair]:
                distance, _, _, _ = proximity.get_proximity(state)
                error = distance - true_distance(state, proximity)
                name = (
                    "CoACD" if proximity is split_ring_pair else proximity.fine_method.name
                )
                print(
                    f"{name}: {distance * 100:.2f} cm, error {error * 100:+.2e} cm, {proximity.calc_time * 1000:.2f} ms"
                )

            # the face to face pair again: the mesh surfaces are only measured once the hulls are within 10 cm, and until then the hulls stand in, out to 60 cm
            staged = mojo.utils.Proximity(
                volume_1=scene.balls[3],
                volume_2=scene.rings[3],
                fine_method=mojo.ProximityType.FACE_TO_FACE,
                dist_max=0.1,
                coarse_method=mojo.ProximityType.CONVEX_HULL,
                coarse_dist_max=0.6,
            )
            distance, _, _, used = staged.get_proximity(state)
            print(f"{used.name}: {distance * 100:.2f} cm")

            for proximity in [*proximities, split_ring_pair]:
                proximity.active = False

        return mojo_model


    ```

---

!!! success

    You can now measure how close two meshes get, log it, act on it during a run, and stop measuring when it no longer matters.

[cad]: #measuring-cad-shapes
[coacd]: #splitting-a-mesh-with-coacd
