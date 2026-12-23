# Proximity

!!! abstract

    **Proximity** measures the shortest distance between two mesh volumes while a model runs, logs it, and draws it as a line between the two nearest points. It answers "how close do these two parts get?" without waiting for them to touch, so a runtime can act on a clearance that must stay above zero or a gap that is closing. It also measures concave shapes, which MuJoCo's own collision and distance queries treat as filled in.

    <figure markdown="span">
        <video autoplay controls muted loop playsinline width="80%">
            <source src="proximity.mp4" type="video/mp4">
        </video>
        <figcaption>The four pairs from the example below, at quarter speed. Each thin line joins the nearest points on a ball and its ring and moves as the ball falls. Above each pair is the algorithm measuring it, the distance it gives in centimeters, its error against the true distance, and the time the step's calculation took. The convex hull reads zero for the whole time the ball is inside the ring.</figcaption>
    </figure>

    <!-- proximity.mp4 is made by running proximity_example.py, which runs it with record=True (set MUJOCO_GL=egl if there is no display) -->

---

## Measuring a Pair

A pair is two **mesh** volumes: a `GeomMesh` or a `SiteMesh`. MuJoCo's builtin meshes work too, which MuJoCo generates when it compiles the model, so there are no mesh files to ship. This model has a row of four rings (`MeshTorus`) fixed in place, and above each a ball (`MeshSphere`) that starts 1.5 m up and falls through its hole. Each pair is measured with a different algorithm, so they can be compared:

``` python
def generate(mojo_model: mojo.MojoModel, *args, **kwargs) -> mojo.MojoModel:
    """A row of rings fixed in place, a ball above each that falls through its hole, and a camera that watches all of them."""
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

    # MuJoCo generates these meshes, so there are no mesh files to ship, and every pair shares them
    ring_mesh = mojo.MeshTorus(
        name=mojo.MeshName("ring"),
        resolution=24,
        radius=0.3,
        s=1,
        t=1,
        scale=np.array((0.5, 0.5, 0.5)),
    )
    ball_mesh = mojo.MeshSphere(
        name=mojo.MeshName("ball"),
        subdivision=2,
        scale=np.array((0.15, 0.15, 0.15)),
    )
    mojo_model.mjcf.assets.append(mojo.Asset(meshes=[ring_mesh, ball_mesh]))
    assert ring_mesh.name
    assert ball_mesh.name

    rings: list[mojo.GeomMesh] = []
    balls: list[mojo.GeomMesh] = []
    for index, algorithm in enumerate(ALGORITHMS):
        tag = algorithm.name.lower()
        ring = mojo.GeomMesh(
            name=mojo.GeomName(f"ring_{tag}"),
            mesh=ring_mesh.name,
            mass=1,
            rgba=mojo.utils.Color.ROSE_500.rgba,
        )
        # MuJoCo collides a mesh as its convex hull, which fills the hole, so a ball with contacts would land on the ring and never get through. Turning its contacts off lets it fall through the hole, where the distance is the interesting part
        ball = mojo.GeomMesh(
            name=mojo.GeomName(f"ball_{tag}"),
            mesh=ball_mesh.name,
            mass=1,
            contype=0,
            conaffinity=0,
            rgba=mojo.utils.Color.CYAN_500.rgba,
        )
        x = column(index)
        mojo_model.mjcf.worldbody.bodies.extend(
            [
                mojo.Body(
                    name=mojo.BodyName(f"ring_{tag}"),
                    pose=mojo.PoseQuat(pos=np.array((x, 0, 0))),
                    geoms=[ring],
                ),
                mojo.Body(
                    name=mojo.BodyName(f"ball_{tag}"),
                    # off the axis toward the camera, so the line to the nearest point of the ring is on the near side
                    pose=mojo.PoseQuat(pos=np.array((x - 0.04, -0.11, 1.5))),
                    geoms=[ball],
                    freejoints=[mojo.FreeJoint()],
                ),
            ]
        )
        rings.append(ring)
        balls.append(ball)

    # from well above the plane of the rings, so the holes open up and the lines through them show, and far enough back to see the whole row and follow each ball from its start to well below its ring
    # look_at leaves the picture turned a quarter turn, so the roll turns it back upright
    mojo_model.mjcf.worldbody.cameras.append(
        mojo.Camera(
            name=mojo.CameraName("side"),
            fovy=32,
            pose=mojo.PoseQuat.look_at(
                target=np.array((0, 0, 0.65)),
                eye=np.array((0, -5.0, 3.0)),
                roll=-90,
            ),
        )
    )

    # room for a recorder wider than the default 640 by 480
    mojo_model.mjcf.visuals.append(
        mojo.Visual(global_=mojo.VisualGlobal(offwidth=1280, offheight=480))
    )

    mojo_model.user_data = Scene(rings=rings, balls=balls)
    return mojo_model


```

MuJoCo collides a mesh as its convex hull, which fills the hole in, so a ball with contacts would land on its ring. The balls' contacts are turned off (`contype=0` and `conaffinity=0`) to let them fall through, and they are measured all the same, since proximity does not use contacts. The model also has a camera, a sky and a light, which only the video uses.

Inside the runtime function, make a [`Proximity`][mujoco_mojo.utils.proximity.Proximity] from each pair of volumes and register it with the [`RuntimeManager`][mujoco_mojo.runtime.runtime_manager.RuntimeManager], which draws it. Then `request` logs it to the trial's telemetry, and `channels` picks what is logged: `dist` (the distance), `fromto` (the nearest point on each volume) and `prox_type` (the algorithm that produced the distance).

``` python
proximities = [
    mojo.utils.Proximity(
        volume_1=ball, volume_2=ring, dist_max=0.6, algorithm=algorithm
    ).register_to_rm()
    for ball, ring, algorithm in zip(scene.balls, scene.rings, ALGORITHMS)
]
for proximity in proximities:
    proximity.request(channels=["dist", "fromto", "prox_type"])
```

The distance is logged every step as `Proximities/<pair>:dist`, the nearest points as `Proximities/<pair>/fromto/<volume>:x` (and `y`, `z`, for each volume), and the algorithm as `Proximities/<pair>:prox_type`. A pair is named `<volume_1>_to_<volume_2>`, such as `ball_face_to_face_to_ring_face_to_face`, so the four pairs here are logged separately.

You can also read a pair yourself at any step, which is how a runtime acts on a distance, and `calc_time` is how long its latest calculation took. A ball and a ring are a sphere and a torus, which have a formula for the distance between them, so the example works out the true distance (`true_distance`) to take each measurement's error from. The model's unit system is set to SI, which the telemetry's units follow, and the example prints centimeters:

``` python
for proximity in proximities:
    distance, _, _, _ = proximity.get_proximity(state)
    error = distance - true_distance(state, proximity)
    print(
        f"{proximity.algorithm.name}: {distance * 100:.1f} cm, error {error * 100:+.1f} cm, {proximity.calc_time * 1000:.2f} ms"
    )
```

The run stops at 0.55 s, when every ball is level with its ring, and prints the distance, error and time of each pair. The two surface algorithms agree on 8.3 cm, measured from the ball to the inside of the ring's tube, to within a millimeter, which is how well a mesh follows the shape it was made from. The convex hull and the bounding spheres both say `0.0`, an error of 8.4 cm, since the ball is inside the disc that fills the ring and inside the sphere around it.

---

## Algorithm and Range

The `algorithm` decides how the distance is measured, and the four of them are the four panels of the video, from the cheapest to the most exact.

`SPHERE_TO_SPHERE` uses only the bounding spheres of the two meshes, which is fast, and short of the real distance whenever the shapes are not round. `CONVEX_HULL` is the default, and works between the **convex hulls** of the meshes. That is exact for convex shapes such as spheres, cylinders and boxes, and fast, so it is the one to use unless a part is concave. `VERTEX_TO_FACE` and `FACE_TO_FACE` work from the meshes' triangles, so they measure to the actual surface of a concave part, at a cost that grows with the number of triangles. The last line of each label in the video is the `calc_time`. On this ring, `VERTEX_TO_FACE` takes tens of milliseconds a step and `FACE_TO_FACE` about 8 ms, against well under 1 ms for the hull, so use one of them only on the pairs that need it. [`ProximityType`][mujoco_mojo.typing.ProximityType] describes each.

A convex hull treats a concave part as if it were filled in: the hull of a ring is a solid disc, and a ball inside a cup reads as touching it. That is the second panel of the video: once the ball is over the ring its distance reaches zero and stays there while the ball falls through, and its error is the clearance the ring really has. The hull is also what MuJoCo's own distance query works from, so this is the case where Mojo measures what MuJoCo cannot.

The `algorithm` is an ordinary field that is read on every step, so a runtime can also change it while a run goes, for instance to measure with the cheap one until a part gets close.

`dist_max` is how far apart two volumes can be and still get an exact distance. When their bounding spheres are further apart than that, Mojo returns the sphere-to-sphere estimate whatever the `algorithm` is and skips the rest, which is cheap and all you need when you only care about a part getting close. A closer pair gets its exact distance. The `prox_type` channel says which you got.

In the example `dist_max` is 0.6 m. For the first 0.17 s or so the balls are further than that from their rings, so every pair is the estimate, and the label in the video says so.

---

## Drawing, Cost and Switching Off

Each registered pair is drawn as a line between its nearest points, in the viewer (see [Reloaded](../reloaded/reloaded.md)) and in videos recorded with `show_proximities=True`. Set `visualize=False` on a pair to hide its line. The color is the `visualization.clearance_line` setting, and setting it to an empty string turns the lines off everywhere. The `visualization.clearance_line_width_scale` setting makes every line thicker or thinner, and `width_scale` on a pair overrides it for that pair.

A pair that is drawn or logged costs a distance calculation every step, though it is calculated once per step however many times it is read. When a pair stops mattering, set its `active` flag to `False`. It is then no longer measured, drawn or logged, so it costs nothing, and setting `active` back to `True` starts it again. A direct call to `get_proximity` still works either way.

``` python
for proximity in proximities:
    proximity.active = False
```

---

??? example "All Code"

    ``` python
    import numpy as np

    import mujoco_mojo as mojo
    import mujoco_mojo.runtime as rt

    ALGORITHMS = (
        mojo.ProximityType.SPHERE_TO_SPHERE,
        mojo.ProximityType.CONVEX_HULL,
        mojo.ProximityType.VERTEX_TO_FACE,
        mojo.ProximityType.FACE_TO_FACE,
    )
    """One pair is made for each, from the cheapest to the most exact."""

    SPACING = 1.8
    """How far apart the pairs are, in meters, along x."""


    RING_MAJOR = 0.5
    """How far the middle of the ring's tube is from its axis, in meters: the torus mesh's unit major radius times its scale."""

    RING_MINOR = 0.15
    """The radius of the ring's tube, in meters: the torus mesh's `radius` of 0.3 times its scale."""

    BALL_RADIUS = 0.15
    """The radius of the ball, in meters: the sphere mesh's unit radius times its scale."""


    def column(index: int) -> float:
        """Where the `index`th pair is along x, centered on the origin."""
        return (index - (len(ALGORITHMS) - 1) / 2) * SPACING


    def true_distance(state: mojo.MjState, proximity: mojo.utils.Proximity) -> float:
        """The distance between the ball and the ring as the shapes are defined, a sphere and a torus, which has a formula. The meshes only approximate them, so this is what a measurement should come to."""
        offset = proximity.volume_1.rt_pos(state) - proximity.volume_2.rt_pos(state)
        # the ring lies flat, so its axis is z, and the distance to a torus is the distance to the circle through its tube less the tube's radius
        to_circle = np.hypot(np.hypot(offset[0], offset[1]) - RING_MAJOR, offset[2])
        return max(0.0, to_circle - RING_MINOR - BALL_RADIUS)


    class Scene(mojo.UserData):
        """The rings and the balls, in the order of `ALGORITHMS`, so the runtime can find them."""

        rings: list[mojo.GeomMesh]
        balls: list[mojo.GeomMesh]


    def generate(mojo_model: mojo.MojoModel, *args, **kwargs) -> mojo.MojoModel:
        """A row of rings fixed in place, a ball above each that falls through its hole, and a camera that watches all of them."""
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

        # MuJoCo generates these meshes, so there are no mesh files to ship, and every pair shares them
        ring_mesh = mojo.MeshTorus(
            name=mojo.MeshName("ring"),
            resolution=24,
            radius=0.3,
            s=1,
            t=1,
            scale=np.array((0.5, 0.5, 0.5)),
        )
        ball_mesh = mojo.MeshSphere(
            name=mojo.MeshName("ball"),
            subdivision=2,
            scale=np.array((0.15, 0.15, 0.15)),
        )
        mojo_model.mjcf.assets.append(mojo.Asset(meshes=[ring_mesh, ball_mesh]))
        assert ring_mesh.name
        assert ball_mesh.name

        rings: list[mojo.GeomMesh] = []
        balls: list[mojo.GeomMesh] = []
        for index, algorithm in enumerate(ALGORITHMS):
            tag = algorithm.name.lower()
            ring = mojo.GeomMesh(
                name=mojo.GeomName(f"ring_{tag}"),
                mesh=ring_mesh.name,
                mass=1,
                rgba=mojo.utils.Color.ROSE_500.rgba,
            )
            # MuJoCo collides a mesh as its convex hull, which fills the hole, so a ball with contacts would land on the ring and never get through. Turning its contacts off lets it fall through the hole, where the distance is the interesting part
            ball = mojo.GeomMesh(
                name=mojo.GeomName(f"ball_{tag}"),
                mesh=ball_mesh.name,
                mass=1,
                contype=0,
                conaffinity=0,
                rgba=mojo.utils.Color.CYAN_500.rgba,
            )
            x = column(index)
            mojo_model.mjcf.worldbody.bodies.extend(
                [
                    mojo.Body(
                        name=mojo.BodyName(f"ring_{tag}"),
                        pose=mojo.PoseQuat(pos=np.array((x, 0, 0))),
                        geoms=[ring],
                    ),
                    mojo.Body(
                        name=mojo.BodyName(f"ball_{tag}"),
                        # off the axis toward the camera, so the line to the nearest point of the ring is on the near side
                        pose=mojo.PoseQuat(pos=np.array((x - 0.04, -0.11, 1.5))),
                        geoms=[ball],
                        freejoints=[mojo.FreeJoint()],
                    ),
                ]
            )
            rings.append(ring)
            balls.append(ball)

        # from well above the plane of the rings, so the holes open up and the lines through them show, and far enough back to see the whole row and follow each ball from its start to well below its ring
        # look_at leaves the picture turned a quarter turn, so the roll turns it back upright
        mojo_model.mjcf.worldbody.cameras.append(
            mojo.Camera(
                name=mojo.CameraName("side"),
                fovy=32,
                pose=mojo.PoseQuat.look_at(
                    target=np.array((0, 0, 0.65)),
                    eye=np.array((0, -5.0, 3.0)),
                    roll=-90,
                ),
            )
        )

        # room for a recorder wider than the default 640 by 480
        mojo_model.mjcf.visuals.append(
            mojo.Visual(global_=mojo.VisualGlobal(offwidth=1280, offheight=480))
        )

        mojo_model.user_data = Scene(rings=rings, balls=balls)
        return mojo_model




    def runtime(
        mojo_model: mojo.MojoModel,
        runtime_manager: rt.RuntimeManager,
        state: mojo.MjState,
        *args,
        record: bool = False,
        **kwargs,
    ) -> mojo.MojoModel:
        """Measures the distance between each ball and its ring as the balls fall through them, and films it when `record` is set."""
        with runtime_manager as rm:
            scene = mojo_model.get_user_data(Scene)

            proximities = [
                mojo.utils.Proximity(
                    volume_1=ball, volume_2=ring, dist_max=0.6, algorithm=algorithm
                ).register_to_rm()
                for ball, ring, algorithm in zip(scene.balls, scene.rings, ALGORITHMS)
            ]
            for proximity in proximities:
                proximity.request(channels=["dist", "fromto", "prox_type"])

            if record:
                film(state, proximities)

            # dropped from 1.5 m, each ball is level with its ring at about 0.55 s, and a film runs on to about 0.9 m below it
            while state.data.time < (0.7 if record else 0.55):
                rm.step(state)

            for proximity in proximities:
                distance, _, _, _ = proximity.get_proximity(state)
                error = distance - true_distance(state, proximity)
                print(
                    f"{proximity.algorithm.name}: {distance * 100:.1f} cm, error {error * 100:+.1f} cm, {proximity.calc_time * 1000:.2f} ms"
                )

            for proximity in proximities:
                proximity.active = False

        return mojo_model


    ```

---

!!! success

    You can now measure how close any two mesh parts get, including a concave one, log it, read it during a run, and stop measuring when it no longer matters.
