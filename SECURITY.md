<!--
SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>

SPDX-License-Identifier: Apache-2.0
-->

# Security Policy

## Reporting a vulnerability

Please do not report a vulnerability in a public issue or discussion. Report it privately through [GitHub's private vulnerability reporting](https://github.com/Hydrowelder/mujoco-mojo/security/advisories/new) for this repository, with the version of Mojo you used, what you found, and the steps to reproduce it.

A fix is released as a new version, and its changelog entry says it is a security fix.

## Supported versions

Only the latest release on [PyPI](https://pypi.org/project/mujoco-mojo/) receives security fixes.

## What is in scope

MuJoCo Mojo runs a local web server (the Dojo) and reads files that can come from someone else, so these are the areas where a report matters most:

- The Dojo's server, including anything that lets a request from another machine, or from a web page open in your browser, read or write files or settings it should not.
- SensAI, which stores model provider keys in your settings and sends your questions and job details to the provider you configure.
- Reading model files, Signal Lab graphs, expressions and saved configurations, where a crafted file should never be able to run code.

A vulnerability in a dependency, such as MuJoCo itself, is best reported to that project. Please tell us as well if Mojo's use of it makes the problem worse.
