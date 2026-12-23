// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { drawNoteText, formulaDrawing, MATH_SIZE } from "./note-draw";
import type { Formula } from "./plot-text";

vi.mock("./mathjax-loader", () => ({ loadMathJax: () => Promise.resolve() }));

// what MathJax makes: a container holding an SVG whose viewBox is in thousandths of the font size
function container(markup: string): Element {
  const holder = document.createElement("div");
  holder.innerHTML = markup;
  return holder;
}

const SVG = '<svg viewBox="0 -700 2000 1000"><path fill="currentColor" d="M0 0"/></svg>';

const sources: string[] = [];

class LoadedImage {
  onload: (() => void) | null = null;
  onerror: (() => void) | null = null;
  set src(value: string) {
    sources.push(decodeURIComponent(value));
    queueMicrotask(() => this.onload?.());
  }
}

const formula = (tex: string, display = false): Formula => ({ source: `$${tex}$`, tex, display });

beforeEach(() => {
  sources.length = 0;
  vi.stubGlobal("Image", LoadedImage);
  window.MathJax = { tex2svg: () => container(SVG) };
});

afterEach(() => {
  vi.unstubAllGlobals();
  delete window.MathJax;
});

describe("formulaDrawing", () => {
  it("has nothing while the formula is typeset, then its size, and says when it is ready", async () => {
    const ready = vi.fn();

    expect(formulaDrawing(formula("a_1"), "#123456", ready)).toBeNull();
    await vi.waitFor(() => expect(ready).toHaveBeenCalledTimes(1));
    const drawing = formulaDrawing(formula("a_1"), "#123456", ready);

    // 2000 by 1000 thousandths of the size, with the baseline 700 below the top
    expect(drawing?.box.width).toBe(2 * MATH_SIZE);
    expect(drawing?.box.height).toBe(MATH_SIZE);
    expect(drawing?.box.baseline).toBeCloseTo(0.7 * MATH_SIZE);
    expect(sources[0]).toContain('fill="#123456"');
    expect(sources[0]).not.toContain("currentColor");
    expect(ready).toHaveBeenCalledTimes(1);
  });

  it("draws a formula again in a new color, once, for each color", async () => {
    const ready = vi.fn();
    formulaDrawing(formula("b_2"), "#111111", ready);
    await vi.waitFor(() => expect(ready).toHaveBeenCalledTimes(1));

    expect(formulaDrawing(formula("b_2"), "#222222", ready)).toBeNull();
    await vi.waitFor(() => expect(ready).toHaveBeenCalledTimes(2));

    expect(sources).toHaveLength(2);
  });

  it("gives up on TeX that MathJax drew as an error, and on no MathJax", async () => {
    const ready = vi.fn();
    window.MathJax = { tex2svg: () => container('<svg viewBox="0 0 1 1" data-mjx-error="bad"></svg>') };

    formulaDrawing(formula("\\bad{"), "#000000", ready);
    await new Promise((done) => setTimeout(done, 5));
    expect(formulaDrawing(formula("\\bad{"), "#000000", ready)).toBeNull();

    window.MathJax = {};
    formulaDrawing(formula("c_3"), "#000000", ready);
    await new Promise((done) => setTimeout(done, 5));
    expect(formulaDrawing(formula("c_3"), "#000000", ready)).toBeNull();
    expect(ready).not.toHaveBeenCalled();
  });
});

describe("drawNoteText", () => {
  function fakeContext() {
    const calls: Array<[string, ...unknown[]]> = [];
    return {
      calls,
      ctx: {
        font: "",
        textAlign: "",
        textBaseline: "",
        fillStyle: "",
        measureText: (text: string) => ({ width: text.length * 6 }),
        fillText: (...args: unknown[]) => calls.push(["fillText", ...args]),
        drawImage: (...args: unknown[]) => calls.push(["drawImage", ...args.slice(1)]),
      } as unknown as CanvasRenderingContext2D,
    };
  }

  it("draws plain words and says how tall they are, without asking for MathJax", () => {
    const { ctx, calls } = fakeContext();
    window.MathJax = {
      tex2svg: () => {
        throw new Error("no math here");
      },
    };

    const height = drawNoteText(ctx, "two words", { left: 16, top: 30, width: 200, ink: "#000000", onReady: () => {} });

    expect(height).toBe(14);
    expect(calls).toEqual([
      ["fillText", "two", 16, 41],
      ["fillText", "words", 40, 41],
    ]);
  });

  it("draws a formula as typed until it is ready, then as its image", async () => {
    const { ctx, calls } = fakeContext();
    const ready = vi.fn();
    const style = { left: 0, top: 0, width: 300, ink: "#abcdef", onReady: ready };

    drawNoteText(ctx, "so $d_4$", style);
    expect(calls.map(([name]) => name)).toEqual(["fillText", "fillText"]);

    await vi.waitFor(() => expect(ready).toHaveBeenCalled());
    calls.length = 0;
    drawNoteText(ctx, "so $d_4$", style);

    expect(calls[1]?.[0]).toBe("drawImage");
    // the words' 11 above their baseline is more than the formula's 9.8, so it sits that much lower
    const [x, y, width, height] = calls[1]!.slice(1) as number[];
    expect([x, width, height]).toEqual([18, 2 * MATH_SIZE, MATH_SIZE]);
    expect(y).toBeCloseTo(11 - 0.7 * MATH_SIZE);
  });
});
