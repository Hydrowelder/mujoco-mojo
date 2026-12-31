<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# mujoco\_mojo.mjcf

The `mujoco_mojo.mjcf` subpackage provides the complete Python object model
for the MuJoCo XML schema.  It mirrors the official XML structure closely, so
the best reference is the upstream documentation:

[MuJoCo XML Reference :material-open-in-new:](https://mujoco.readthedocs.io/en/stable/XMLreference.html){ .md-button .md-button--primary target=_blank }

The descriptions of the elements and attributes are from that reference, Copyright 2021 DeepMind Technologies Limited, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/){target=_blank}. They are converted to Markdown and American spelling, and Mojo adds notes of its own.

All `mjcf` types are re-exported from the top-level `mujoco_mojo` namespace,
so you rarely need to import directly from `mujoco_mojo.mjcf`.

``` python
import mujoco_mojo as mojo

body = mojo.Body(name=mojo.BodyName("my_body"))
```

??? info "Info: Implemented MJCF Tags"

    --8<-- "scripts/generated/implemented_mjcf_tags.md"
