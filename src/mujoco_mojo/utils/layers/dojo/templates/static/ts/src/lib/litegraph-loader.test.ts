import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// a tag the loader made, which a test settles by hand
type Tag = EventTarget & { tagName: string; rel: string; href: string; src: string; remove(): void };

// a stand-in for the page that keeps the tags added to its head and loads nothing (happy-dom would fetch them from a
// server that is not there), so each test says how the browser got on with each tag
let head: Tag[];

beforeEach(() => {
  head = [];
  const createElement = (tagName: string): Tag => {
    const tag: Tag = Object.assign(new EventTarget(), {
      tagName,
      rel: "",
      href: "",
      src: "",
      remove: () => {
        head = head.filter((t) => t !== tag);
      },
    });
    return tag;
  };
  vi.stubGlobal("document", { createElement, head: { appendChild: (tag: Tag) => head.push(tag) } });
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});

// a fresh copy of the loader, since it remembers a load that worked
const freshLoader = () => import("./litegraph-loader");

const tag = (name: string): Tag | undefined => head.find((t) => t.tagName === name);
const settle = (t: Tag | undefined, outcome: "load" | "error") => t?.dispatchEvent(new Event(outcome));

describe("loadLiteGraph", () => {
  it("adds LiteGraph's script and stylesheet, and settles once both have loaded", async () => {
    const { loadLiteGraph, LITEGRAPH_SCRIPT, LITEGRAPH_STYLE } = await freshLoader();
    let done = false;
    const loading = loadLiteGraph().then(() => (done = true));

    expect(tag("script")?.src).toBe(LITEGRAPH_SCRIPT);
    expect(tag("link")?.href).toBe(LITEGRAPH_STYLE);
    expect(tag("link")?.rel).toBe("stylesheet");

    settle(tag("script"), "load");
    await Promise.resolve();
    expect(done).toBe(false);
    settle(tag("link"), "load");
    await loading;
    expect(done).toBe(true);
  });

  it("loads it once, however often the lab opens", async () => {
    const { loadLiteGraph } = await freshLoader();
    const first = loadLiteGraph();
    settle(tag("script"), "load");
    settle(tag("link"), "load");
    await first;

    await loadLiteGraph();
    expect(head).toHaveLength(2);
  });

  it("takes its tags off after a failure, so opening the lab again tries afresh", async () => {
    const { loadLiteGraph } = await freshLoader();
    const failed = loadLiteGraph();
    settle(tag("link"), "load");
    settle(tag("script"), "error");
    await expect(failed).rejects.toThrow(/litegraph\.js/);
    expect(head).toEqual([]);

    const retried = loadLiteGraph();
    expect(head).toHaveLength(2);
    settle(tag("script"), "load");
    settle(tag("link"), "load");
    await expect(retried).resolves.toBeUndefined();
  });
});
