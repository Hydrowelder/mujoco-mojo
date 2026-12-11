import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// a script tag the loader made, which a test settles by hand
type Tag = EventTarget & { src: string; remove(): void };

// a stand-in for the page that keeps the tags added to its head and loads nothing, as litegraph-loader.test.ts has
let head: Tag[];
let page: { MathJax?: unknown };

beforeEach(() => {
  head = [];
  page = {};
  const createElement = (): Tag => {
    const tag: Tag = Object.assign(new EventTarget(), {
      src: "",
      remove: () => {
        head = head.filter((t) => t !== tag);
      },
    });
    return tag;
  };
  vi.stubGlobal("document", { createElement, head: { appendChild: (tag: Tag) => head.push(tag) } });
  vi.stubGlobal("window", page);
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});

// a fresh copy of the loader, since it remembers a load that worked
const freshLoader = () => import("./mathjax-loader");

describe("loadMathJax", () => {
  it("configures MathJax before its script runs, and waits for it to start", async () => {
    const { loadMathJax, MATHJAX_SCRIPT } = await freshLoader();
    let done = false;
    const loading = loadMathJax().then(() => (done = true));

    expect(head.map((t) => t.src)).toEqual([MATHJAX_SCRIPT]);
    expect(page.MathJax).toEqual({
      startup: { typeset: false },
      tex: { packages: { "[-]": ["require", "autoload"] } },
    });

    let started = () => {};
    page.MathJax = { startup: { promise: new Promise<void>((resolve) => (started = resolve)) } };
    head[0]!.dispatchEvent(new Event("load"));
    await Promise.resolve();
    expect(done).toBe(false);
    started();
    await loading;
    expect(done).toBe(true);
  });

  it("takes off a script that failed, with its settings, so the next call tries again", async () => {
    const { loadMathJax } = await freshLoader();
    const first = loadMathJax();
    head[0]!.dispatchEvent(new Event("error"));
    await expect(first).rejects.toThrow("could not load");
    expect(head).toEqual([]);
    expect("MathJax" in page).toBe(false);

    void loadMathJax();
    expect(head).toHaveLength(1);
  });
});
