<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# About

**MuJoCo Mojo**[^1] was developed by David Gable to add additional analytical capability to the [MuJoCo](https://mujoco.org/){target:"\_blank"} physics engine. More of David Gable's work is on [the author's website](https://www.david-gable.com/){target:"\_blank"}.

!!! info "Disclaimer & Attribution"

    **MuJoCo Mojo** is an independently developed open-source toolbox. It is **not** affiliated with, sponsored by, or endorsed by **Google DeepMind** or the official **MuJoCo** development team.

    MuJoCo® is a registered trademark of Google LLC. All MJCF schemas and MuJoCo-related terminology used within this project are for compatibility and documentation purposes only.

## Links

The source code is on [GitHub](https://github.com/Hydrowelder/mujoco-mojo){target:"\_blank"} and the package is on [PyPI](https://pypi.org/project/mujoco-mojo/){target:"\_blank"}. Every release and what changed in it is listed in the [changelog](changelog.md).

## License

MuJoCo Mojo is released under the [Apache License 2.0](https://github.com/Hydrowelder/mujoco-mojo/blob/master/LICENSE){target:"\_blank"}. Some of its contents belong to others:

- The descriptions of the MJCF elements and attributes, in the docstrings of `mujoco_mojo.mjcf`, come from MuJoCo's [XML reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html){target:"\_blank"}, Copyright 2021 DeepMind Technologies Limited, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/){target:"\_blank"}. They are converted to Markdown and American spelling, and Mojo adds notes of its own.
- The teapot mesh and its pictures are a Modified [Utah Teapot](https://graphics.cs.utah.edu/teapot/){target:"\_blank"}, the historic model developed at the University of Utah.

## How to cite

If MuJoCo Mojo helped with work you publish, please cite it. Add the version you used, which `mujoco-mojo --version` prints.

``` bibtex linenums="0"
@software{gable_mujoco_mojo,
  author  = {Gable, David},
  title   = {{MuJoCo Mojo}},
  year    = {2026},
  url     = {https://github.com/Hydrowelder/mujoco-mojo},
  license = {Apache-2.0}
}
```

## Data and AI

The Dojo is served from your own machine and loads its pages from the package, so using it sends nothing to other sites. SensAI, the optional AI assistant, is an opt-in feature, the same is true for the optional embedding model that searches the docs and your signals by meaning. Nothing is downloaded or run for either until you choose it. Once SensAI is on, your questions and the job details it needs to answer them go to the model provider you configured, using your own key. See the [SensAI guide](user-guides/features/sensai/sensai.md) for how to set it up.

Generative AI was also used to develop MuJoCo Mojo itself, mainly Claude Sonnet 5.5 through [Claude Code](https://claude.com/claude-code){target:"\_blank"}. The author directed the work and provided oversight of the feature development and testing.

## Getting help

Questions and ideas are welcome in [GitHub Discussions](https://github.com/Hydrowelder/mujoco-mojo/discussions){target:"\_blank"}. A bug is best reported as a [GitHub issue](https://github.com/Hydrowelder/mujoco-mojo/issues){target:"\_blank"} with your Mojo and MuJoCo versions, a short script that shows it, and the `mojo.log` from the trial that failed. To contribute code or documentation, see [CONTRIBUTING.md](https://github.com/Hydrowelder/mujoco-mojo/blob/master/CONTRIBUTING.md){target:"\_blank"}, and to report a security problem, see the [security policy](https://github.com/Hydrowelder/mujoco-mojo/blob/master/SECURITY.md){target:"\_blank"}.

--8<-- "src/mujoco_mojo/utils/layers/dojo/templates/static/dist/THIRD_PARTY_LICENSES.md"

[^1]: In case you were wondering, the lines in the **MuJoCo Mojo** logo are right-side up and upside-down "M"s.
