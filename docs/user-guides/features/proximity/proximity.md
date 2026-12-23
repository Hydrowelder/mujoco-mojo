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

!!! note "Install Required"

    `Proximity` itself needs nothing extra. The example on this page, and making a mesh from a STEP file with `Mesh.new_from_cad`, need the `cad` extra, which adds the `cascadio` and `cadquery-ocp-novtk` packages. Install it with `uv add mujoco-mojo[cad]` or `pip install mujoco-mojo[cad]`.

---

## Measuring a Pair

A pair is two **mesh** volumes: a `GeomMesh` or a `SiteMesh`. A mesh can be made from a STEP file with `Mesh.new_from_cad`. MuJoCo's builtin meshes work too, which MuJoCo generates when it compiles the model, so there are no mesh files to ship. This model has a row of four rings (`MeshTorus`) fixed in place, and above each a ball (`MeshSphere`) that starts 1.5 m up and falls through its hole. Each pair is measured with a different algorithm, so they can be compared:

``` python
--8<-- "docs/user-guides/features/proximity/proximity_example.py:model"
```

MuJoCo collides a mesh as its convex hull, which fills the hole in, so a ball with contacts would land on its ring. The balls' contacts are turned off (`contype=0` and `conaffinity=0`) to let them fall through, and they are measured all the same, since proximity does not use contacts. The model also has a camera, a sky and a light, which only the video uses.

Inside the runtime function, make a [`Proximity`][mujoco_mojo.utils.proximity.Proximity] from each pair of volumes and register it with the [`RuntimeManager`][mujoco_mojo.runtime.runtime_manager.RuntimeManager], which draws it. Then `request` logs it to the trial's telemetry, and `channels` picks what is logged: `dist` (the distance), `fromto` (the nearest point on each volume) and `prox_type` (the algorithm that produced the distance).

``` python
--8<-- "docs/user-guides/features/proximity/proximity_example.py:pair"
```

The distance is logged every step as `Proximities/<pair>:dist`, the nearest points as `Proximities/<pair>/fromto/<volume>:x` (and `y`, `z`, for each volume), and the algorithm as `Proximities/<pair>:prox_type`. A pair is named `<volume_1>_to_<volume_2>`, such as `ball_face_to_face_to_ring_face_to_face`, so the four pairs here are logged separately.

You can also read a pair yourself at any step, which is how a runtime acts on a distance, and `calc_time` is how long its latest calculation took. A ball and a ring are a sphere and a torus, which have a formula for the distance between them, so the example works out the true distance (`true_distance`) to take each measurement's error from. The model's unit system is set to SI, which the telemetry's units follow, and the example prints centimeters:

``` python
--8<-- "docs/user-guides/features/proximity/proximity_example.py:read"
```

The run stops at 0.55 s, when every ball is level with its ring, and prints the distance, error and time of each pair. The two surface algorithms agree on 8.3 cm, measured from the ball to the inside of the ring's tube, to within a millimeter, which is how well a mesh follows the shape it was made from. The convex hull and the bounding spheres both say `0.00`, an error of 8.4 cm, since the ball is inside the disc that fills the ring and inside the sphere around it.

Each line also gives the distance that OpenCASCADE works out on the sphere and torus as CAD shapes, whose surfaces are not broken into triangles, so its error is only the rounding of the arithmetic, around `1e-13` cm. This is not one of `Proximity`'s algorithms: the example calls OpenCASCADE itself. The shapes have to be put where MuJoCo put the meshes, which `cad_location` works out. The cost grows with the number of faces on the CAD shapes. These have one each and take about 2 ms, ten times as long as `FACE_TO_FACE`, and a part with many faces takes far longer.

``` python
--8<-- "docs/user-guides/features/proximity/proximity_example.py:cad"
```

---

## Algorithm and Range

The `algorithm` decides how the distance is measured, and the four of them are the four panels of the video, from the roughest to the most exact.

`SPHERE_TO_SPHERE` uses only the bounding spheres of the two meshes, which is fast, and short of the real distance whenever the shapes are not round. `CONVEX_HULL` is the default, and works between the **convex hulls** of the meshes. That is exact for convex shapes such as spheres, cylinders and boxes, and fast, so it is the one to use unless a part is concave. `VERTEX_TO_FACE` and `FACE_TO_FACE` work from the meshes' triangles, so they measure to the actual surface of a concave part, at a cost that grows with the number of triangles. The last line of each label in the video is the `calc_time`. On this ring, `VERTEX_TO_FACE` takes tens of milliseconds a step and `FACE_TO_FACE` about 0.2 ms, against well under 0.1 ms for the hull, so `FACE_TO_FACE` is the one to reach for on a concave part. [`ProximityType`][mujoco_mojo.typing.ProximityType] describes each.

A convex hull treats a concave part as if it were filled in: the hull of a ring is a solid disc, and a ball inside a cup reads as touching it. That is the second panel of the video: once the ball is over the ring its distance reaches zero and stays there while the ball falls through, and its error is the clearance the ring really has. The hull is also what MuJoCo's own distance query works from, so this is the case where Mojo measures what MuJoCo cannot.

The `algorithm` is an ordinary field that is read on every step, so a runtime can also change it while a run goes, for instance to measure with the cheap one until a part gets close.

`dist_max` is how far apart two volumes can be and still get an exact distance. When their bounding spheres are further apart than that, Mojo returns the sphere-to-sphere estimate whatever the `algorithm` is and skips the rest, which is cheap and all you need when you only care about a part getting close. A closer pair gets its exact distance. The `prox_type` channel says which you got.

In the example `dist_max` is 0.6 m. For the first 0.17 s or so the balls are further than that from their rings, so every pair is the estimate, and the label in the video says so.

Spheres are a poor estimate of a long or thin part, so `VERTEX_TO_FACE` and `FACE_TO_FACE` can also have the hull stand in for them. Set `fallback` to `CONVEX_HULL` and give it a `fallback_dist_max`, the sphere-to-sphere cutoff for the hull. A pair then gets the sphere estimate past `fallback_dist_max`, the hull distance while the hulls are more than `dist_max` apart, and the `algorithm` once they are closer. A hull is never further away than the surface inside it, so nothing closer than `dist_max` is missed. A fallback needs two geoms, since a hull cannot be measured to a site.

``` python
--8<-- "docs/user-guides/features/proximity/proximity_example.py:fallback"
```

At the end of the run the ball is inside the ring, where the hulls overlap, so this prints a `FACE_TO_FACE` distance.

---

## Drawing, Cost and Switching Off

Each registered pair is drawn as a line between its nearest points, in the viewer (see [Reloaded](../reloaded/reloaded.md)) and in videos recorded with `show_proximities=True`. Set `visualize=False` on a pair to hide its line. The color is the `visualization.clearance_line` setting, and setting it to an empty string turns the lines off everywhere. The `visualization.clearance_line_width_scale` setting makes every line thicker or thinner, and `width_scale` on a pair overrides it for that pair.

A pair that is drawn or logged costs a distance calculation every step, though it is calculated once per step however many times it is read. When a pair stops mattering, set its `active` flag to `False`. It is then no longer measured, drawn or logged, so it costs nothing, and setting `active` back to `True` starts it again. A direct call to `get_proximity` still works either way.

``` python
--8<-- "docs/user-guides/features/proximity/proximity_example.py:stop"
```

---

??? example "All Code"

    ``` python
    --8<-- "docs/user-guides/features/proximity/proximity_example.py:example"
    ```

---

!!! success

    You can now measure how close any two mesh parts get, including a concave one, log it, read it during a run, and stop measuring when it no longer matters.
