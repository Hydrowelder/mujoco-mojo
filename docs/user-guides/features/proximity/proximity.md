# Proximity

!!! abstract

    **Proximity** measures the shortest distance between two parts while a model runs. It logs the distance and draws it as a line between the two nearest points, so you can see how close parts get without them having to touch.

    <figure markdown="span">
        <video autoplay controls muted loop playsinline width="80%">
            <source src="proximity.mp4" type="video/mp4">
        </video>
        <figcaption>Five balls falling through five rings at quarter speed, each pair measured a different way. Above each pair is its method, the distance in centimeters, its error and how long the calculation took.</figcaption>
    </figure>

    <!-- proximity.mp4 is made by running proximity_example.py, which runs it with record=True (set MUJOCO_GL=egl if there is no display) -->

---

## Choosing a Method

Both parts must be **meshes**, which are surfaces built from flat triangles, used by a `GeomMesh` or a `SiteMesh`. The `fine_method` of a pair sets how the distance between them is measured, and you can change it mid-run, to `CAD_TO_CAD` too if both meshes came from STEP files. From roughest to most exact, the choices are:

| Method                  | How it measures                             | Meshed?          | Benefits                                     | Drawbacks                                           | Use it when                            |
| ----------------------- | ------------------------------------------- | ---------------- | -------------------------------------------- | --------------------------------------------------- | -------------------------------------- |
| `SPHERE_TO_SPHERE`      | A sphere around each part                   | :material-check: | Fastest                                      | Reads low unless the parts are round                | A rough warning is enough              |
| `CONVEX_HULL` (default) | Each part as if shrink-wrapped              | :material-check: | Very fast                                    | Holes and hollows count as solid                    | No hole or hollow matters              |
| `VERTEX_TO_FACE`        | Corners of each mesh to the other's surface | :material-check: | Measures into holes and hollows              | Slow, and can read high where two edges are closest | Rarely, since `FACE_TO_FACE` is better |
| `FACE_TO_FACE`          | One mesh surface to the other               | :material-check: | Measures into holes and hollows, and is fast | Slower than `CONVEX_HULL`                           | A part has a hole or hollow            |
| [`CAD_TO_CAD`][cad]     | The original CAD shapes                     | :material-close: | Exact                                        | Slower, and needs STEP files                        | The small error of a mesh is too much  |

A **meshed** method works from a faceted mesh, which only approximate a round surface, so there it is only as accurate as the mesh is fine.

---

## Measuring a Pair

The example on this page drops five balls through five rings, one pair for each method, with the balls' contacts turned off so they can fall through. Each ball is also shifted slightly toward the camera instead of falling straight through the center of the ring.

In the runtime function, make a [`Proximity`][mujoco_mojo.utils.proximity.Proximity] from two volumes and register it with the [`RuntimeManager`][mujoco_mojo.runtime.runtime_manager.RuntimeManager]. Call `request` to log it to the trial's telemetry:

``` python
--8<-- "docs/user-guides/features/proximity/proximity_example.py:pair"
```

The `channels` are what gets logged, under `Proximities/<volume_1>_to_<volume_2>`:

- `dist` is the distance, in the model's distance unit.
- `fromto` is the nearest point on each volume, in the model's distance unit relative to the world origin.
- `prox_type` is the method that gave the distance.
- `calc_time` is how long the calculation took on your computer, in the model's time unit.

You can also read a pair at any step, which is how a runtime acts on a distance. Mojo calculates a pair at most once per time step, so reading it again in the same step costs almost nothing. The example compares each reading with the true distance, which a ball and a ring have a formula for:

``` python
--8<-- "docs/user-guides/features/proximity/proximity_example.py:read"
```

The run ends with each ball level with its ring, 8.31 cm from it. `CAD_TO_CAD` gets that exactly and the two mesh surface methods come within a millimeter. `CONVEX_HULL` and `SPHERE_TO_SPHERE` both read zero.

---

## Measuring Only When Close

`dist_max` sets how close two parts have to be before the `fine_method` runs. Further apart than that, the `coarse_method` gives the distance. By default it is a quick estimate from a sphere around each part. In the example `dist_max` is 0.1 m, so the video's labels say "estimate" until the balls get near their rings.

A sphere is a poor estimate of a long or thin part, so for `VERTEX_TO_FACE`, `FACE_TO_FACE` and `CAD_TO_CAD` between two geoms the `coarse_method` can be `CONVEX_HULL`:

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

## Drawing and Switching Off

Each registered pair can be drawn as a line in the viewer (see [Reloaded](../reloaded/reloaded.md)) and in videos recorded with `show_proximities=True`.

- `visualize=False` hides a pair's line.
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

Make each mesh from a STEP file with `Mesh.new_from_cad`. STEP is the only CAD format taken (AP203, AP214 and parts of AP242, as [OpenCASCADE reads them](https://occt3d.com/dev/doc/overview/html/occt_user_guides__step.html)). The example draws its own two files first:

``` python
--8<-- "docs/user-guides/features/proximity/proximity_example.py:cad"
```

Then make the pair with `fine_method=mojo.ProximityType.CAD_TO_CAD`, as for any other. Mojo finds the CAD file behind each mesh for you, and a part inside another solid part reads zero.

The model needs a unit system (`mojo_model.us`), the same one you give `new_from_cad`. A STEP file that states no unit is read as millimeters, which you can correct with `scale`.

MuJoCo still draws and collides the mesh, filling in its holes and hollows as for any other. `tolerance` sets how closely that mesh follows curved surfaces, which matters to the other methods but not to `CAD_TO_CAD`.

Running a trial copies the STEP files into the job with the meshes, so the originals are not needed afterward. A STEP file that no longer matches its mesh, for instance because it changed, is refused on the first measurement.

`new_from_cad` meshes the file every time it is called, which in a Monte Carlo is every trial, and a detailed part takes a while. Cache the result so each process meshes it once:

``` python
--8<-- "docs/user-guides/features/proximity/proximity_example.py:cache"
```

Hand out copies as this does, because bundling rewrites the paths of the mesh it is given and a later job would not find the files. For a detailed part, also give `new_from_cad` a `save_dir`, so its vertices are not written into every trial's XML.

!!! warning "Exact is slow"

    The more faces a CAD shape has, the longer it takes. The ball and ring have one face each and take about 2 ms a step, ten times as long as `FACE_TO_FACE`, and a detailed part takes far longer. Use `dist_max` and a `CONVEX_HULL` coarse method so it only runs when the parts are close.

---

## All Code

Running the example needs the [`cad` extra](#measuring-cad-shapes), since its meshes come from STEP files.

??? example "All Code"

    ``` python
    --8<-- "docs/user-guides/features/proximity/proximity_example.py:example"
    ```

---

!!! success

    You can now measure how close two parts get, log it, act on it during a run, and stop measuring when it no longer matters.

[cad]: #measuring-cad-shapes
