// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";

import { showDiagram } from "./mermaid";
import { canDrawDiagrams, MERMAID_INTEGRITY, MERMAID_SCRIPT } from "./mermaid-loader";

vi.mock("../../shell/theme-colors", () => ({ themeColor: () => "#000000" }));
// no script is fetched here: each test sets what it would have set
vi.mock("./mermaid-loader", async (original) => ({ ...(await original<typeof import("./mermaid-loader")>()), loadMermaid: () => Promise.resolve() }));

// what the CDN's script would set, drawing every source as the same SVG
function fakeMermaid() {
  const render = vi.fn((_id: string, _source: string) => Promise.resolve({ svg: '<svg viewBox="0 0 40 20" style="max-width: 40px"></svg>' }));
  window.mermaid = { initialize: () => {}, render };
  return render;
}

// a code block as initSensAICodeBlocks leaves it: the source in an editor, with its copy button
function block(): HTMLElement {
  const el = document.createElement("div");
  el.innerHTML = '<div class="cm-editor"></div><button></button>';
  return el;
}

afterEach(() => {
  delete window.mermaid;
  vi.unstubAllGlobals();
});

describe("canDrawDiagrams", () => {
  it("says whether the script can be had, without fetching it", async () => {
    const fetchIt = vi.fn().mockResolvedValue({ ok: false, status: 404 });
    vi.stubGlobal("fetch", fetchIt);
    expect(await canDrawDiagrams()).toBe(false);

    window.mermaid = { initialize: () => {}, render: () => Promise.reject(new Error("unused")) };
    expect(await canDrawDiagrams()).toBe(true);
    expect(fetchIt.mock.calls.map((call) => call[0] as string)).toEqual(["/mojo-libraries/mermaid.min.js", MERMAID_SCRIPT]);
  });

  it("names the version and the hash of the file it takes from the CDN", () => {
    expect(MERMAID_SCRIPT).toMatch(/^https:\/\/cdn\.jsdelivr\.net\/npm\/mermaid@\d+\.\d+\.\d+\//);
    expect(MERMAID_INTEGRITY).toMatch(/^sha384-[A-Za-z0-9+/]{64}$/);
  });
});

describe("showDiagram", () => {
  it("draws the diagram in place of the source, at its own size, and keeps the copy button", async () => {
    fakeMermaid();
    const el = block();

    await showDiagram(el, "graph TD; a-->b");

    const svg = el.querySelector(".sensai-mermaid svg")!;
    expect([svg.getAttribute("width"), svg.getAttribute("height")]).toEqual(["40", "20"]);
    expect(el.querySelector(".cm-editor")).toBeNull();
    expect(el.querySelector("button")).not.toBeNull();
  });

  it.each(['graph TD; a@{ img: "https://example.com/x.png" }', "graph TD; a[<img src=x>]", "graph TD; style a fill:url(https://example.com/x)"])(
    "leaves %s as its source, since it asks for an address",
    async (source) => {
      const render = fakeMermaid();
      const el = block();

      await showDiagram(el, source);

      expect(render).not.toHaveBeenCalled();
      expect(el.querySelector(".cm-editor")).not.toBeNull();
    },
  );

  it("leaves the source when mermaid refuses it", async () => {
    window.mermaid = { initialize: () => {}, render: () => Promise.reject(new Error("parse error")) };
    const el = block();

    await showDiagram(el, "not a diagram");

    expect(el.querySelector(".cm-editor")).not.toBeNull();
    expect(el.querySelector(".sensai-mermaid")).toBeNull();
  });
});
