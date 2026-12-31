// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { describe, expect, it, vi } from "vitest";

import { showLabel } from "./show-label";

// KaTeX that writes what it was asked to typeset
const load = () =>
  Promise.resolve({
    render: (tex: string, element: HTMLElement) => {
      element.textContent = `[${tex}]`;
    },
  });

describe("showLabel", () => {
  it("shows the words as text and each formula typeset", async () => {
    const element = document.createElement("p");
    showLabel(element, "<b> $x$ and $$y^2$$", load);
    await vi.waitFor(() => expect(element.textContent).toBe("<b> [x] and [y^2]"));
    expect(element.querySelector("b")).toBeNull();
  });

  it("replaces what it showed before", () => {
    const element = document.createElement("p");
    showLabel(element, "first", load);
    showLabel(element, "from $5 to $10", load);
    expect(element.textContent).toBe("from $5 to $10");
  });
});
