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
--8<-- "docs/user-guides/features/proximity/proximity_example.py:pair"
```

The `channels` are what gets logged, under `Proximities/<volume_1>_to_<volume_2>`, or under `Proximities/<name>` if you give the pair a `name`:

- `dist` is the distance, in the model's distance unit.
- `fromto` is the nearest point on each volume, in the model's distance unit relative to the world origin.
- `prox_type` is the method that gave the distance.
- `calc_time` is how long the calculation took on your computer, in the model's time unit.

You can also read a pair at any step, which is how a runtime acts on a distance. Mojo only calculates a pair again once one of its volumes has moved or rotated, so reading it twice costs almost nothing. Right after `rm.step`, a read measures the positions from before the step, as `state.data.xpos` does. The example compares each reading with the true distance, which a ball and a ring have a formula for:

``` python
--8<-- "docs/user-guides/features/proximity/proximity_example.py:read"
```

The run ends with each ball level with its ring, 8.31 cm from it. `CAD_TO_CAD` gets that exactly and the two mesh surface methods come within a millimeter. `CONVEX_HULL` and `SPHERE_TO_SPHERE` both read zero.

---

## Measuring Only When Close

`dist_max` sets how close two meshes have to be before the `fine_method` runs. Further apart than that, the `coarse_method` gives the distance. By default it is a quick estimate from a sphere around each. In the example `dist_max` is 0.1 m, so the video's labels say "estimate" until the balls get near their rings.

A sphere is a poor estimate of a long or thin mesh, so for `VERTEX_TO_FACE`, `FACE_TO_FACE` and `CAD_TO_CAD` between two geoms the `coarse_method` can be `CONVEX_HULL`:

``` python
--8<-- "docs/user-guides/features/proximity/proximity_example.py:coarse"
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
--8<-- "docs/user-guides/features/proximity/proximity_example.py:coacd"
```

Give the body a geom for each piece's mesh, and give the pair the [body](#measuring-a-body):

``` python
--8<-- "docs/user-guides/features/proximity/proximity_example.py:body"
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
--8<-- "docs/user-guides/features/proximity/proximity_example.py:stop"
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
--8<-- "docs/user-guides/features/proximity/proximity_example.py:cad"
```

Then make the pair with `fine_method=mojo.ProximityType.CAD_TO_CAD`, as for any other. Mojo finds the CAD file behind each mesh for you, and a shape inside another solid one reads zero.

The model needs a unit system (`mojo_model.us`), the same one you give `new_from_cad`. BREP files and shapes record no unit and are read as millimeters, as is a STEP file that states none. Correct a wrong unit with `scale`.

IGES files often hold only surfaces, not solids, so a shape inside one of those reads the distance to its surface.

MuJoCo still draws and collides the mesh, filling in its holes and hollows as for any other. `tolerance` sets how closely that mesh follows curved surfaces, which matters to the other methods but not to `CAD_TO_CAD`.

Running a trial copies the CAD files into the job with the meshes, so the originals are not needed afterward. A CAD file that no longer matches its mesh, for instance because it changed, is refused on the first measurement.

`new_from_cad` meshes the file every time it is called, which in a Monte Carlo is every trial, and a detailed shape takes a while. Cache the result so each process meshes it once:

``` python
--8<-- "docs/user-guides/features/proximity/proximity_example.py:cache"
```

Hand out copies as this does, because bundling rewrites the paths of the mesh it is given and a later job would not find the files. For a detailed mesh, also give `new_from_cad` a `save_dir`, so its vertices are not written into every trial's XML.

!!! warning "Exact is slow"

    The more faces a CAD shape has, the longer it takes. The ball and ring have one face each and take about 2 ms a step, ten times as long as `FACE_TO_FACE`, and a detailed shape takes far longer. Use `dist_max` and a `CONVEX_HULL` coarse method so it only runs when the meshes are close.

---

## All Code

Running the example needs the [`cad` extra](#measuring-cad-shapes), since it makes meshes from CAD files and splits one with CoACD.

??? example "All Code"

    ``` python
    --8<-- "docs/user-guides/features/proximity/proximity_example.py:example"
    ```

---

!!! success

    You can now measure how close two meshes get, log it, act on it during a run, and stop measuring when it no longer matters.

[cad]: #measuring-cad-shapes
[coacd]: #splitting-a-mesh-with-coacd
