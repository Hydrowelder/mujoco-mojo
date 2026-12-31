<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# Initializing a New Project

!!! abstract

    The [`mujoco-mojo init`](../../reference/cli.md#mujoco-mojo-init) command scaffolds a new project in the current directory, providing ready-to-run starter files for Monte Carlo campaigns or optimization studies.

---

## Usage

``` bash linenums="0"
mujoco-mojo init [--optimizer]
```

With no flags, the command generates a standard Monte Carlo project. Pass `--optimizer` to include an `objective` function stub for use with [`mujoco-mojo run optimization`](../../reference/cli.md#mujoco-mojo-run-optimization).

---

## Generated Files

Running [`mujoco-mojo init`](../../reference/cli.md#mujoco-mojo-init) produces these files in the current directory:

| File                      | Purpose                                                                                    |
| ------------------------- | ------------------------------------------------------------------------------------------ |
| `simulation.py`           | Simulation stubs: [`UserData`][mujoco_mojo.mojo_model.UserData], `generate`, and `runtime` |
| `scripts/run.sh`          | Pre-configured shell script to launch the campaign                                         |
| `scripts/reloaded.sh`     | Shell script to open the interactive viewer                                                |
| `post_process.py`         | The records Trendify plots: the inputs and what the job measured                           |
| `scripts/post_process.sh` | Shell script that runs the Trendify command line on the workdir                            |
| `AGENTS.md`               | Tells coding assistants where the Mojo guides are (see below)                              |

The shell scripts are made executable and move to the project folder, the one above `scripts/`, before running anything. So they can be called from any working directory, and the workdir, the project settings and the files Reloaded watches are the same as if you ran the commands from the project folder. An existing `post_process.py` or `scripts/post_process.sh` is left alone, since a project often has its own.

It also creates a `.mujoco-mojo/` folder holding the project's settings file (`settings.toml`) and a schema that gives TOML-aware editors completion for it. If you have no global settings file yet, `init` asks whether to create one with the defaults. See [Where the Project File Lives](running-jobs/running-jobs.md#where-the-project-file-lives) for how project settings are found.

### Plotting the Results

After the job has run, `bash scripts/post_process.sh` plots a histogram of each input of the job, and how its metrics and requirements came out. For an optimization, it plots each trial's objective score, a table of the trials, and how the inputs drawn from distributions correlate with the metrics and requirements. See [Post-Processing](post-processing.md).

### For Coding Assistants

`AGENTS.md` is the file that coding assistants such as Codex, Cursor, GitHub Copilot and Claude Code read for instructions about a project. The one `init` writes says where the Mojo docs are, so an assistant that has never seen Mojo can read them instead of guessing. [`mujoco-mojo docs path`](../../reference/cli.md#mujoco-mojo-docs-path) prints the folder: it holds the pages of this site as markdown, for the version you have installed, and works without a network connection. The images are left out.

If the project already has an `AGENTS.md`, `init` leaves it alone and prints the text to add to it. Claude Code reads `CLAUDE.md` instead of `AGENTS.md` when both exist, so a project with a `CLAUDE.md` needs the line `@AGENTS.md` in it. `init` tells you when that applies.

### Choosing the Viewer

`reloaded.sh` does not name a viewer. Reloaded takes it from the `reloaded.ui` setting, which defaults to the right one for the machine you run it on:

| Your MuJoCo build                            | Default viewer                |
| -------------------------------------------- | ----------------------------- |
| Can serve the browser viewer                 | `web` (in a browser)          |
| Cannot (for example the 4.0.0 Windows wheel) | `opengl` (the classic window) |

A machine reached over SSH gets the browser viewer when it is available, which is the better experience over a network link. Because nothing is written into the script, the same project works on your desktop and on a remote machine. To pin a viewer, set `reloaded.ui` in your settings, or add `-ui studio`, `-ui web`, or `-ui opengl` to the command in `scripts/reloaded.sh`.

---

## Monte Carlo (default)

``` bash linenums="0"
mujoco-mojo init
```

`simulation.py` will contain stubs for `generate` and `runtime`. `scripts/run.sh` will call [`mujoco-mojo run monte-carlo`](../../reference/cli.md#mujoco-mojo-run-monte-carlo).

---

## Optimization

``` bash linenums="0"
mujoco-mojo init --optimizer
```

`simulation.py` will additionally contain an `objective` stub. `scripts/run.sh` will call [`mujoco-mojo run optimization`](../../reference/cli.md#mujoco-mojo-run-optimization).

---

## Next Steps

After running `init`, fill in your `generate` and `runtime` functions, then launch your campaign:

``` bash linenums="0"
bash scripts/run.sh
```

!!! tip

    Use `scripts/reloaded.sh` during development to get rapid visual feedback on your model without running a full campaign.

    ``` bash linenums="0"
    bash scripts/reloaded.sh
    ```
