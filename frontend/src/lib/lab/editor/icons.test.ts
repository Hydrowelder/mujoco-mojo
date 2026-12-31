// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { TEMPLATES_DIR } from "../../../test-paths";
import { ICONS } from "./icons";

const template = readFileSync(resolve(TEMPLATES_DIR, "partials/trial_viewer/_signal_lab.html"), "utf-8");

// the paths a button draws, as one
function drawn(button: string): string {
  const from = template.indexOf(`data-tour="${button}"`);
  const body = template.slice(from, template.indexOf("</button>", from));
  return [...body.matchAll(/\sd="([^"]+)"/g)].map((found) => found[1]).join("");
}

describe("the menu icons the canvas also has buttons for", () => {
  it.each([
    ["add", "Add node"],
    ["fit", "Fit view"],
    ["format", "Format nodes"],
  ] as const)("draws %s as the %s button does", (name, button) => {
    expect(ICONS[name]).toBe(drawn(button));
  });
});
