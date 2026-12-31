// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";

import { LEAVING_EVENT, goTo } from "./leave";

describe("going to another page from a script", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("goes, unless the leaving is taken over", () => {
    const events = new EventTarget();
    const page = { location: { href: "/mosaic" }, dispatchEvent: (event: Event) => events.dispatchEvent(event) };
    vi.stubGlobal("window", page);

    goTo("/mosaic/trial_1");
    expect(page.location.href).toBe("/mosaic/trial_1");

    let asked = "";
    events.addEventListener(LEAVING_EVENT, (event) => {
      event.preventDefault();
      asked = (event as CustomEvent<string>).detail;
    });
    goTo("/mosaic/trial_2");
    expect(asked).toBe("/mosaic/trial_2");
    expect(page.location.href).toBe("/mosaic/trial_1");
  });
});
