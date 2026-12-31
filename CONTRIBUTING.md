<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# Contributing to MuJoCo Mojo

Thanks for your interest in MuJoCo Mojo. Bug reports, questions, documentation fixes and code are all welcome. For a question or an idea, start a thread in [Discussions](https://github.com/Hydrowelder/mujoco-mojo/discussions). For a bug, open an [issue](https://github.com/Hydrowelder/mujoco-mojo/issues) with your Mojo and MuJoCo versions, a short script that shows it, and the `mojo.log` from the section that failed. For a larger change, please open an issue or discussion first, so the approach can be agreed before you spend time on it.

## Setting up

You need Python 3.12 to 3.14, [uv](https://docs.astral.sh/uv/) and, to work on the Dojo's web pages, Node.js.

```bash
git clone https://github.com/Hydrowelder/mujoco-mojo.git
cd mujoco-mojo
uv sync --locked --group dev --extra all
uv tool install pre-commit
pre-commit install --hook-type pre-commit --hook-type pre-push
```

Install both hook types. The commit hooks lint, format and type check, and rebuild what is generated. The push hooks bundle the docs source that ships in the package.

The Dojo's web pages are TypeScript in `frontend/`. Run `npm ci` there once. Edit the TypeScript and rebuild with `npm run build`; never edit the compiled files in `src/mujoco_mojo/utils/layers/dojo/templates/static/dist/`.

## Checking your change

Run these before opening a pull request. CI runs the same checks.

```bash
uv run pytest
pre-commit run --all-files
```

In `frontend/`, for a change to the Dojo's web pages, also run `npm run typecheck`, `npm run lint`, `npm test` and `npm run build`. A change to the TypeScript or the templates needs the rebuilt `static/dist/` committed with it, and CI fails when it is stale.

A few things the checks enforce:

- Ruff must pass for formatting and linting, and `ty` must pass for types. Fix a type error at its cause rather than suppressing it.
- Warnings are errors in the test suite, so a new warning fails the build.
- A bug fix or a change in behavior needs a test. Tests sit under `tests/`, and the Dojo's TypeScript tests sit beside the module they cover.

## Files you should not edit by hand

Some files are written by a script or a hook, and a hand edit is overwritten and fails CI. Change the source instead and let the hook regenerate the file.

- `src/mujoco_mojo/docs_source/`, the docs bundled in the package. Edit the page in `docs/`.
- `docs/reference/cli.md`, which is written from the command line's own help text.
- `src/mujoco_mojo/utils/layers/dojo/templates/static/dist/`, the build of the Dojo's frontend.
- The abstract and keywords in `CITATION.cff`, which come from `pyproject.toml`.
- The MJCF tags checklist in `scripts/generated/`.

If a hook rewrites a file and stops your commit, stage the result and commit again.

## Documentation and the changelog

A new feature needs a guide page in `docs/user-guides/`. Code in a guide lives in a runnable `*_example.py` file next to the page and is included with `--8<--`, so the examples are tested by being run. Write keys in guides as `++ctrl+s++`.

Add a short line under `## [Unreleased]` in `CHANGELOG.md` for any change a user can see, in the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format the file already uses. One line is enough, with the detail left to the docs. Mark a change `**Breaking:**` only when it breaks Mojo's own behavior, not when it brings the MJCF model closer to MuJoCo's schema.

## Style

- Use American English in code, comments and docs.
- Prefer a Pydantic `BaseModel` for a class, then a dataclass. Use a plain class only for a framework subclass, a protocol or an exception.
- When one MJCF object refers to another by name, pass the other object's `.name` and do not retype the string.

## Pull requests

Changes reach `master` through a pull request, and `master` also requires signed commits. Branch from `master`, keep each pull request to one change, and say in the description what changed and why. The pull request template has a checklist for the points above.

If a large part of a contribution was written with a generative AI tool, please say so in the pull request. You are responsible for what you submit, which means you have read it and run it, and you can explain and maintain it.

## License

By contributing, you agree that your contribution is licensed under the project's [Apache License 2.0](LICENSE).
