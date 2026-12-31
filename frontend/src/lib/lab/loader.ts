// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the Signal Lab's editor (lib/lab/editor/), fetched on its own so it is not part of the trial viewer's bundle

import { fetchedOnce } from "../shared/loading/fetched-once";
import type { NodeSpec } from "./editor/catalog";

let installed = false;

export const loadLab = fetchedOnce(async () => {
  const { install } = await import("./editor/bridge");
  // the node types, which the server writes into the page
  const nodes = document.getElementById("lab-editor-nodes")?.textContent;
  install(JSON.parse(nodes ?? "[]") as NodeSpec[]);
  installed = true;
});

// whether the canvas can be built at once, with no spinner
export const labReady = (): boolean => installed;
