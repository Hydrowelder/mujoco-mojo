// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// mermaid, fetched from a CDN the first time there is a diagram to draw. it is several megabytes and only draws
// diagrams, which show as their source without it

import { cdnScript } from "../loading/cdn";
import { fetchedOnce } from "../loading/fetched-once";

const script = cdnScript("mermaid");

export const loadMermaid = fetchedOnce(() => script.add());

// whether diagrams can be drawn
export async function canDrawDiagrams(): Promise<boolean> {
  if (window.mermaid) return true;
  try {
    await script.reach();
    return true;
  } catch {
    return false;
  }
}
