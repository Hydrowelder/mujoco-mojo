// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { mathUnit, plotHasMath, prettyUnit, typesetLabel, typesetPlot } from "./labels";

describe("prettyUnit", () => {
  it.each([
    ["kg*m**2/s**2", "kg·m<sup>2</sup>/s<sup>2</sup>"],
    // the way UnitDescriptor names a unit it composed
    ["kg * (m / s) ** 2", "kg·(m/s)<sup>2</sup>"],
    ["rad/s^2", "rad/s<sup>2</sup>"],
    ["s**-1", "s<sup>-1</sup>"],
    ["m**(1/2)", "m<sup>1/2</sup>"],
    ["N*m*s/rad", "N·m·s/rad"],
    ["ft*pound_force/s", "ft·pound_force/s"],
    ["m", "m"],
  ])("writes %s as %s", (unit, shown) => {
    expect(prettyUnit(unit)).toBe(shown);
  });
});

describe("mathUnit", () => {
  it.each([
    ["s^-12", "$\\mathrm{s^{-12}}$"],
    ["m**(1/2)", "$\\mathrm{m^{1/2}}$"],
    // a bare `_` would be a subscript
    ["ft*pound_force", "$\\mathrm{ft{\\cdot}pound\\_force}$"],
    // a backslash would start a TeX command
    ["a\\b*c", "$\\mathrm{a{\\backslash}b{\\cdot}c}$"],
    ["rad/s", "rad/s"],
  ])("writes %s as %s", (unit, shown) => {
    expect(mathUnit(unit)).toBe(shown);
  });
});

describe("typesetLabel", () => {
  it("leaves words with no math as they are", () => {
    expect(typesetLabel("Box 1 energy (J)")).toBe("Box 1 energy (J)");
  });

  it("keeps plotly from reading prices as math, by writing `$` as its entity", () => {
    expect(typesetLabel("from $5 to $10")).toBe("from &#36;5 to &#36;10");
  });

  it("is one formula holding the words around the math, since plotly drops any text outside it", () => {
    expect(typesetLabel("energy $E_k$ of box_1")).toBe("$\\text{energy }{E_k}\\text{ of box_1}$");
  });

  it("sets $$...$$ in display style", () => {
    expect(typesetLabel("$$\\sum x$$")).toBe("${\\displaystyle \\sum x}$");
  });

  it("turns the markup of a unit into TeX", () => {
    expect(typesetLabel("$x$ (kg·m<sup>2</sup>)")).toBe("${x}\\text{ (kg}{\\cdot}\\text{m}{}^{\\text{2}}\\text{)}$");
  });

  it("stacks the lines of a label, dropping its other markup", () => {
    expect(typesetLabel('<b>$y$</b><br><span style="opacity: 0.6;">[Frame: a]</span>')).toBe(
      "$\\begin{gathered}{y}\\\\\\text{[Frame: a]}\\end{gathered}$",
    );
  });

  it("keeps braces, `<` and a stray `$` from breaking the formula", () => {
    expect(typesetLabel("$x$ {a} < $5")).toBe("${x}\\text{ \\{a\\} }<\\text{ ＄5}$");
  });

  it("draws a backslash in the words as a symbol, so it cannot start a TeX command", () => {
    expect(typesetLabel("$x$ a\\b")).toBe("${x}\\text{ a}{\\backslash}\\text{b}$");
    expect(typesetLabel("$x$ \\href{u}{v}")).toBe("${x}\\text{ }{\\backslash}\\text{href\\{u\\}\\{v\\}}$");
  });
});

describe("a plot's labels", () => {
  const plot = (text: string) => ({
    traces: [{ name: text }, {}],
    layout: {
      title: { text },
      xaxis: { title: { text } },
      yaxis2: { title: { text } },
      polar: { radialaxis: { title: { text } }, angularaxis: { title: { text } } },
      annotations: [{ text }],
      shapes: [{ type: "line" }],
    },
  });

  it("need MathJax when any one of them has math", () => {
    expect(plotHasMath([], { title: { text: "a" }, annotations: [{ text: "$x$" }] })).toBe(true);
    expect(plotHasMath([{ name: "from $5 to $10" }], { title: null })).toBe(false);
  });

  it("are all typeset", () => {
    const { traces, layout } = plot("$x$");
    typesetPlot(traces, layout);
    expect({ traces, layout }).toEqual(plot("${x}$"));
  });
});
