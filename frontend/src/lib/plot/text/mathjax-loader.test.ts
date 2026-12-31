// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { CDN } from "../../generated/cdn.generated";

// a script tag the loader made, which a test settles by hand
type Tag = EventTarget & { src: string; integrity?: string; remove(): void };

// a stand-in for the page that keeps the tags added to its head and loads nothing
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
  // the CDN answers and the user has no copy of their own
  vi.stubGlobal("fetch", vi.fn((address: string) => Promise.resolve({ ok: !address.startsWith("/"), status: 200 })));
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});

// a fresh copy of the loader, since it remembers a load that worked
const freshLoader = () => import("./mathjax-loader");

// the tag is added once the CDN has answered
const tagAdded = () => vi.waitFor(() => expect(head).toHaveLength(1));

describe("loadMathJax", () => {
  it("configures MathJax before its script runs, and waits for it to start", async () => {
    const { loadMathJax } = await freshLoader();
    let done = false;
    const loading = loadMathJax().then(() => (done = true));
    await tagAdded();

    expect(head.map((t) => [t.src, t.integrity])).toEqual([[CDN.mathjax.url, CDN.mathjax.files["tex-svg.js"]]]);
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
    await tagAdded();
    head[0]!.dispatchEvent(new Event("error"));
    await expect(first).rejects.toThrow("could not load");
    expect(head).toEqual([]);
    expect("MathJax" in page).toBe(false);

    void loadMathJax();
    await tagAdded();
  });

  it("adds nothing when the CDN cannot be reached", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("offline")));
    const { loadMathJax } = await freshLoader();

    await expect(loadMathJax()).rejects.toThrow("offline");

    expect(head).toEqual([]);
    expect("MathJax" in page).toBe(false);
  });

  it("takes the file from the address the settings give", async () => {
    Object.assign(page, { __mojoCdn: { mathjax_url: "https://mirror.example/tex.js" } });
    const { loadMathJax } = await freshLoader();
    void loadMathJax();
    await tagAdded();

    expect(head[0]!.src).toBe("https://mirror.example/tex.js");
  });
});
