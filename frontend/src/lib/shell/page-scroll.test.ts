// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { readFileSync, readdirSync } from "node:fs";
import { resolve } from "node:path";

import { afterEach, describe, expect, it } from "vitest";

import { TEMPLATES_DIR } from "../../test-paths";
import { PAGE_SCROLLS_ATTRIBUTE, pageScrollY, scrollPageInBody, scrollPageTo } from "./page-scroll";

afterEach(() => {
  scrollPageInBody(false);
  window.scrollTo(0, 0);
});

describe("what scrolls the page", () => {
  it("is handed to the body and back, keeping the place", () => {
    scrollPageTo({ top: 300 });

    scrollPageInBody(true);
    expect(document.documentElement.hasAttribute(PAGE_SCROLLS_ATTRIBUTE)).toBe(true);
    expect(document.body.scrollTop).toBe(300);
    expect(window.scrollY).toBe(0);
    expect(pageScrollY()).toBe(300);

    scrollPageTo({ top: 120 });
    expect(document.body.scrollTop).toBe(120);

    scrollPageInBody(false);
    expect(window.scrollY).toBe(120);
    expect(pageScrollY()).toBe(120);
  });
});

// the window does not scroll while a sidebar is docked on the right, so a menu placed by its
// scroll would land in the wrong place
describe("the page's scroll is read through page-scroll alone", () => {
  const sources = [TEMPLATES_DIR, resolve(import.meta.dirname, "../..")].flatMap((root) =>
    readdirSync(root, { recursive: true, encoding: "utf-8" })
      .filter((path) => /\.(html|ts)$/.test(path) && !/static\/dist|\.test\.ts$|page-scroll\.ts$/.test(path))
      .map((path) => resolve(root, path)),
  );

  it("by every template and script", () => {
    expect(sources.length).toBeGreaterThan(50);
    for (const path of sources) {
      const source = readFileSync(path, "utf-8");
      expect(source, path).not.toMatch(/window\.(scroll(X|Y|To|By)\b|page[XY]Offset)|documentElement\.scroll(Top|Height)/);
    }
  });
});
