import { describe, expect, it } from "vitest";

import { layoutNote, type Measure } from "./note-layout";

// six pixels a character, and a formula as wide as its TeX has characters
const PLAIN: Measure = { text: (words) => words.length * 6, math: () => null, diagram: () => null };
const WITH_MATH: Measure = {
  ...PLAIN,
  math: (formula) => ({ width: formula.tex.length * 6, height: formula.display ? 30 : 20, baseline: formula.display ? 18 : 14 }),
};

const texts = (text: string, width: number, measure: Measure = PLAIN) =>
  layoutNote(text, width, measure).items.flatMap((item) => (item.kind === "text" ? [[item.text, item.x, item.y]] : []));

describe("layoutNote with a mermaid block", () => {
  const NOTE = "see\n```mermaid\ngraph TD\n  a-->b\n```\nbelow";

  it("sets the diagram on lines of its own, shrunk to the width and centered", () => {
    const sized: Measure = { ...PLAIN, diagram: (source) => ({ width: source === "graph TD\n  a-->b" ? 400 : 0, height: 100 }) };

    const layout = layoutNote(NOTE, 200, sized);

    expect(layout.items).toEqual([
      { kind: "text", text: "see", x: 0, y: 11 },
      { kind: "diagram", source: "graph TD\n  a-->b", x: 0, y: 14, width: 200, height: 50 },
      { kind: "text", text: "below", x: 0, y: 14 + 53 + 11 },
    ]);
    expect(layoutNote(NOTE, 600, sized).items[1]).toMatchObject({ x: 100, width: 400, height: 100 });
  });

  it("sets one that cannot be drawn as the lines it was typed in, with no math in them", () => {
    const layout = layoutNote("```mermaid\ngraph TD\n$x$\n```", 200, WITH_MATH);

    expect(layout.items.map((item) => (item.kind === "text" ? item.text : item.kind))).toEqual(["```mermaid", "graph", "TD", "$x$", "```"]);
  });
});

describe("layoutNote", () => {
  it("sets words one after another with a space between, and wraps at the width", () => {
    // a space is 6 and "aaa" is 18, so two words take 42
    expect(texts("aaa bbb ccc", 45)).toEqual([
      ["aaa", 0, 11],
      ["bbb", 24, 11],
      ["ccc", 0, 25],
    ]);
  });

  it("starts a line at each newline, and leaves a line for a blank one", () => {
    const layout = layoutNote("a\n\nb", 100, PLAIN);

    expect(layout.items).toEqual([
      { kind: "text", text: "a", x: 0, y: 11 },
      { kind: "text", text: "b", x: 0, y: 39 },
    ]);
    expect(layout.height).toBe(42);
  });

  it("is as tall as the lines it takes", () => {
    expect(layoutNote("", 100, PLAIN).height).toBe(0);
    expect(layoutNote("aaa bbb", 100, PLAIN).height).toBe(14);
    expect(layoutNote("aaa bbb ccc", 45, PLAIN).height).toBe(28);
  });

  it("sets an inline formula on the baseline of the words around it", () => {
    const layout = layoutNote("is $x^2$ here", 300, WITH_MATH);

    const math = layout.items.find((item) => item.kind === "math");
    expect(math).toMatchObject({ x: 18, y: 0, width: 18, height: 20 });
    // the formula rises 14 above its baseline, which makes the line's room above 14 and not 11
    expect(layout.items.filter((item) => item.kind === "text").map((item) => item.y)).toEqual([14, 14]);
    expect(layout.height).toBe(20);
  });

  it("keeps a sign that follows a formula against it", () => {
    const layout = layoutNote("$x$, then", 300, WITH_MATH);

    expect(layout.items).toMatchObject([
      { kind: "math", x: 0 },
      { kind: "text", text: ",", x: 6 },
      { kind: "text", text: "then", x: 18 },
    ]);
  });

  it("wraps a formula as one piece", () => {
    const layout = layoutNote("aaaa $abcdefgh$", 60, WITH_MATH);

    expect(layout.items).toMatchObject([
      { kind: "text", text: "aaaa", x: 0 },
      { kind: "math", x: 0, y: 14 },
    ]);
  });

  it("centers a display formula on a line of its own", () => {
    const layout = layoutNote("before $$abcd$$ after", 100, WITH_MATH);

    expect(layout.items).toMatchObject([
      { kind: "text", text: "before", x: 0, y: 11 },
      { kind: "math", x: 38, width: 24, height: 30 },
      { kind: "text", text: "after", x: 0 },
    ]);
    // 14 for the first line, the formula's 30, then 14
    expect(layout.height).toBe(58);
  });

  it("sets a formula with no drawing as it was typed", () => {
    expect(texts("so $x^2$ and $$y$$", 300)).toEqual([
      ["so", 0, 11],
      ["$x^2$", 18, 11],
      ["and", 54, 11],
      ["$$y$$", 78, 11],
    ]);
  });

  it("leaves a price as words", () => {
    expect(texts("from $5 to $10", 300, WITH_MATH).map(([words]) => words)).toEqual(["from", "$5", "to", "$10"]);
  });
});
