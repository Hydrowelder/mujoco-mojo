// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
// the docs site's link that opens GRAVITY, and the script behind it
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { runInThisContext } from "node:vm";
import { beforeAll, describe, expect, it } from "vitest";

const DOCS = resolve(import.meta.dirname, "../../../../docs");
const read = (path: string): string => readFileSync(resolve(DOCS, path), "utf-8");

// whether the press was taken over, rather than left to the browser
function press(selector: string): boolean {
  const event = new MouseEvent("click", { bubbles: true, cancelable: true });
  document.querySelector(selector)!.dispatchEvent(event);
  return event.defaultPrevented;
}

describe("the link to GRAVITY", () => {
  beforeAll(() => {
    // the frame's page is only read here, so its script, which is not run, is no error
    (window as unknown as { happyDOM: { settings: { handleDisabledFileLoadingAsSuccess: boolean } } }).happyDOM.settings.handleDisabledFileLoadingAsSuccess = true;
    runInThisContext(read("javascripts/gravity-link.js"));
  });

  it("opens the game over the page, and no other link does", () => {
    document.body.innerHTML = `<a id="anchor" href="#gravity">gravity</a><a id="play" class="gravity-play" href="#"><em>play</em></a>`;
    expect(press("#anchor")).toBe(false);
    expect(document.querySelector("iframe")).toBeNull();
    expect(press("#play em")).toBe(true);
    expect(document.querySelector("iframe")!.srcdoc).toContain("gravity/gravity.js");
  });

  it("is on the page that ends the rocket example, with its script on the site", () => {
    expect(read("user-guides/examples/vlr/runtime.md")).toContain("{ .gravity-play }");
    expect(read("../mkdocs.yml")).toContain("javascripts/gravity-link.js");
  });
});
