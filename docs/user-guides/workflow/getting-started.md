<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# Getting Started

!!! abstract

    **MuJoCo Mojo** is a high-level Python framework designed to turn static MuJoCo simulations into robust, scalable, and stochastic experiment pipelines.

---

## Installation

Install `mujoco-mojo` using your preferred package manager. We recommend `uv` for speed and dependency management.

=== "`uv` (recommended)"

    ``` bash linenums="0"
    uv add mujoco-mojo
    ```

=== "`pip`"

    ``` bash linenums="0"
    pip install mujoco-mojo
    ```

!!! tip "Optional Extras"

    Some features require extra packages:

    - `mujoco-mojo[optimize]` for Optuna-based optimization
    - `mujoco-mojo[cad]` for meshes from CAD files, exact distances between them and CoACD mesh decomposition (see [Proximity](../features/proximity/proximity.md))
    - `mujoco-mojo[sensai]` for the SensAI assistant in the Dojo and Reloaded
    - `mujoco-mojo[examples]` for everything the examples that ship with Mojo need to run (see [Examples](../examples/examples.md))
    - `mujoco-mojo[docs]` to build this documentation on your own machine (see [Reading the Docs Offline](#reading-the-docs-offline))

    Install `mujoco-mojo[all]` to get all of them.

---

## Reading the Docs Offline

This documentation ships with the package, so you can read the version that matches what you have installed without leaving your machine:

``` bash linenums="0"
mujoco-mojo docs serve
```

Open the address it prints. The first time, it builds the site for your version into your user cache folder (`~/.cache/mujoco-mojo/docs/v<version>` on Linux), which takes a moment and needs the `docs` extra (`pip install mujoco-mojo[docs]`). After that it serves the saved copy at once, with no extra packages.

- [`mujoco-mojo docs build`](../../reference/cli.md#mujoco-mojo-docs-build) builds without serving. Add `--rebuild` to build again.
- [`mujoco-mojo docs list`](../../reference/cli.md#mujoco-mojo-docs-list) shows which versions are built and where, including sites that older installs built.
- [`mujoco-mojo docs serve --version 2.7.1`](../../reference/cli.md#mujoco-mojo-docs-serve) serves one of them.

The package carries the pages, the search, and the API reference. Two things need a connection:

- Screenshots and other large images link to GitHub at the tag of your version, so they only show when you are online.
- Links to other projects' documentation, such as Python's and pydantic's, are only made if you were online when the site was built.

---

## Core Concepts

Before writing code, it is helpful to understand the three pillars of a Mojo project:

- **The MojoModel:** This is your "Source of Truth." It contains the `mjcf` object (your model) and the `stochas` object (distributions and random variables).
- This class relies upon `pydantic` V2 to statically type and validate entries.
- **The Generate-Runtime Pattern:** Mojo separates Generation (building the XML and sampling random values) from **Runtime** (the physics loop where forces and logic are applied).

???+ example "Example: Generate and Runtime Functions"

    ``` python
    import mujoco_mojo as mojo
    import mujoco_mojo.runtime as rt

    def generate(mojo_model: mojo.MojoModel, *args, **kwargs) -> mojo.MojoModel:
        # Add geoms, sites, and sample distributions here
        return mojo_model

    def runtime(
        mojo_model: mojo.MojoModel,
        runtime_manager: rt.RuntimeManager,
        state: mojo.MjState,
        *args,
        **kwargs,
    ):
        # Step the physics and apply logic here
        while state.data.time < 10.0:
            runtime_manager.step(state)
    ```

- **Request-Based Telemetry:** You don't (_have to_) manually log data. Instead, you "Request" that specific geoms, sites, or custom forces be tracked by the [`SignalManager`][mujoco_mojo.runtime.signal_manager.SignalManager].

---

## The MJCF Object Model

The `mojo.mjcf` object is designed to be isomorphic to the MuJoCo XML schema.

???+ quote "You Can Do It!"

    If you know how to write an XML file, you know how to use `mojo.mjcf`.

    It is recommended to reference the official [XML Reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html) for specifics on the XML schema.

- `<worldbody>` becomes `mojo.WorldBody()`.
- `<body name="box">` becomes `mojo.Body(name=mojo.BodyName("box"))`.
- Names such as [`mojo.BodyName`][mujoco_mojo.typing.BodyName] are really strings, typed this way so your type checker catches mix-ups, such as a `BodyName` where a `SiteName` is needed.
- Attributes like `pos` and `rgba` are strictly typed using NumPy arrays and Pydantic validation.

This design ensures that there is "no magic". You are simply building a MuJoCo model using a strongly-typed Python API instead of a fragile string-based XML file.

???+ warning "Warning: Default Values"

    Some attributes in this package make use of default values. Wherever possible, the default values match what is stated in the [XML Reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html#xml-reference){:target="_blank"}.

    The `to_xml` method found in all `XMLModel` (which is most objects in `mujoco_mojo.mjcf`) has an argument (`exclude_default`) which will omit serializing fields set as default.

    If your use case depends on a default value, pin it instead. MuJoCo may change its defaults and this package may fall behind, which would leave you using a "default" that is no longer the default.

---

## Random Values and Distributions

Mojo treats stochasticity as a first-class citizen. Instead of using `np.random` directly, you define a **Distribution** and sample it through the [`MojoModel`][mujoco_mojo.mojo_model.MojoModel].

???+ note "Note: Extra Reading"

    For additional details on the stochastic tools provided, see the [`stochas` documentation](https://hydrowelder.github.io/stochas/)

???+ example "Example: Sampling a Distribution with `MojoModel`"

    ``` python
    stiffness = mojo_model.sample_dist(
        mojo.TruncatedNormalDistribution(
            name=mojo.DistName("spring_stiffness"),
            nominal=100,
            mu=100,
            sigma=20,
            low=0,
        )
    )
    ```

### Why use Mojo's sampling?

- **Reproducibility:** Every draw is anchored to a global seed.
- **Named Values:** Every random draw is saved as a `NamedValue`. This means your results database automatically knows exactly what "spring_stiffness" was used for Trial #42.
- It also helps to ensure you do not accidentally overwrite or modify a value.
- **Global Overrides:** You can run a job and tell Mojo to ignore the distribution and force a specific `NamedValue` for testing.

---

## MuJoCo Syntax Highlighting

MuJoCo does not currently ship first-party Python typing stubs. To enable proper autocomplete and static type checking (Pylance, Pyright, or ty), generate local stubs using `pybind11-stubgen`.

> Thanks to the work by [@kevinzakka](https://github.com/google-deepmind/mujoco/issues/1292#issuecomment-1874138201) and [@mluogh-xdof](https://github.com/google-deepmind/mujoco/issues/1292#issuecomment-3208219200) for figuring all this out!

1. From your project root, generate stubs into a local `typings/` directory:

   ```bash linenums="0"
   pybind11-stubgen mujoco -o typings/ --numpy-array-wrap-with-annotated
   pybind11-stubgen mujoco.viewer -o typings/ --numpy-array-wrap-with-annotated
   pybind11-stubgen mujoco.studio -o typings/ --numpy-array-wrap-with-annotated
   pybind11-stubgen mujoco.studio.dear_imgui.dear_imgui -o typings/ --numpy-array-wrap-with-annotated
   ```

1. Copy in Studio's Python modules, which `pybind11-stubgen` leaves out. Without them your type checker cannot resolve imports such as `mujoco.studio.app`:

   ```bash linenums="0"
   python -c "import pathlib, shutil, mujoco.studio as s; shutil.copytree(pathlib.Path(s.__file__).parent, 'typings/mujoco/studio', ignore=shutil.ignore_patterns('*.so', '*.pyd', '__pycache__', 'assets'), dirs_exist_ok=True)"
   ```

   After upgrading MuJoCo, delete `typings/` and run these again.

1. Then point your type checker at them in `pyproject.toml`. Pylance in VSCode picks up `typings/` on its own, but a checker run from the command line or a pre-commit hook needs to be told. For Pyright:

   ```toml title="pyproject.toml"
   [tool.pyright]
   stubPath = "typings"
   venvPath = "."
   venv = ".venv"

   ```

For ty, which finds a `.venv` in the project root on its own:

   ```toml title="pyproject.toml"
   [tool.ty.environment]
   extra-paths = ["typings"]
   ```

---

!!! tip "Tip: Scaffold a New Project"

    Before diving into the generate script, run [`mujoco-mojo init`](../../reference/cli.md#mujoco-mojo-init) in a new directory to get a working project skeleton (`simulation.py`, `scripts/run.sh`, and `scripts/reloaded.sh`) pre-wired and ready to edit.

    ``` bash linenums="0"
    mujoco-mojo init
    ```

    See the [Initializing a Project](init.md) guide for details.

!!! success

    This concludes our basic overview of the core concepts to MuJoCo Mojo. The next guide will cover how to get started with assembling your first model with the [generate script](generate-script.md).
