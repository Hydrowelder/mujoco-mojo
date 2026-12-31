// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the one place that says where the tests find what they read outside frontend/: the Jinja templates and the
// committed build, both part of the Python package

import { resolve } from "node:path";

export const TEMPLATES_DIR = resolve(import.meta.dirname, "../../src/mujoco_mojo/utils/layers/dojo/templates");
export const DIST_DIR = resolve(TEMPLATES_DIR, "static/dist");
