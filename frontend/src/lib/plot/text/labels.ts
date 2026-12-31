// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the words on a plot: units written with real exponents, and `$...$` math made ready for plotly. when a plotly
// label holds math it typesets only the math and drops the text around it, so such a label is rewritten as one
// formula that holds the words too

// a unit such as `kg*m**2/s^2` in plotly's own markup, which needs no math typesetting
export function prettyUnit(unit: string): string {
  return unit
    .replace(/\s+/g, "")
    .replace(
      /(?:\*\*|\^)(?:\(([^()]*)\)|(-?\d+(?:\.\d+)?))/g,
      (_, grouped: string | undefined, plain: string | undefined) => `<sup>${grouped ?? plain}</sup>`,
    )
    .replace(/\*/g, "·");
}

// the same unit as math, for matplotlib, which draws trendify's images. one with no product or exponent reads the
// same without it, so it is left as it is
export function mathUnit(unit: string): string {
  const pretty = prettyUnit(unit);
  if (!/<sup>|·/.test(pretty)) return pretty;
  const tex = pretty
    // a backslash starts a command in TeX, so it is drawn as the symbol, and the other signs are escaped
    .replace(/[\\_%#&]/g, (char) => (char === "\\" ? "{\\backslash}" : `\\${char}`))
    .replace(/<sup>(.*?)<\/sup>/g, "^{$1}")
    .replace(/·/g, "{\\cdot}");
  return `$\\mathrm{${tex}}$`;
}

// `$$...$$`, or `$...$` under the rules SensAI's chat has, which keep prices out: the opening `$` has no space
// after it, and the closing one has none before it and no digit after it
const MATH = /\$\$([^$]+)\$\$|\$(?!\s)([^$]+?)(?<!\s)\$(?!\d)/g;

// the markup and signs that cannot stay among the words of a formula. plotly turns `<` and `>` into TeX commands
// wherever they are, so they have to be outside `\text`
const NOT_WORDS = /(<su[bp]>[^<]*<\/su[bp]>|<\/?(?:b|i|em|sup|sub|span)\b[^>]*>|·|&lt;|&gt;|<|>)/i;

// a brace is escaped. a backslash would start a command, so the words are closed before it and it is drawn as the
// symbol, then the words go on
function escapeInWords(char: string): string {
  return char === "\\" ? "}{\\backslash}\\text{" : `\\${char}`;
}

function wordsAsTex(words: string): string {
  return words
    .split(NOT_WORDS)
    .map((part, i) => {
      if (i % 2 === 0) {
        // a `$` in the formula would end it early, so one left in the words is swapped for a lookalike
        return part && `\\text{${part.replace(/[\\{}]/g, escapeInWords).replaceAll("$", "＄")}}`;
      }
      const script = /^<su([bp])>([^<]*)/i.exec(part);
      if (script) return `{}${script[1]!.toLowerCase() === "p" ? "^" : "_"}{\\text{${script[2]}}}`;
      if (part === "·") return "{\\cdot}";
      return part.length > 1 && part.startsWith("<") ? "" : part;
    })
    .join("");
}

export interface Formula {
  // as typed, with its `$`
  source: string;
  tex: string;
  display: boolean;
}

// `text` as its words and its formulas, in order
export function splitMath(text: string): Array<string | Formula> {
  const parts: Array<string | Formula> = [];
  let end = 0;
  for (const found of text.matchAll(MATH)) {
    const [source, display, inline] = found;
    parts.push(text.slice(end, found.index), { source, tex: display ?? inline!, display: display !== undefined });
    end = found.index + source.length;
  }
  parts.push(text.slice(end));
  return parts;
}

function lineAsTex(line: string): string {
  return splitMath(line)
    .map((part) => {
      if (typeof part === "string") return wordsAsTex(part);
      return part.display ? `{\\displaystyle ${part.tex}}` : `{${part.tex}}`;
    })
    .join("");
}

const hasMath = (text: string): boolean => text.search(MATH) !== -1;

// one label as plotly needs it once MathJax is on the page
export function typesetLabel(text: string): string {
  // the entity shows as `$` but keeps plotly from taking two prices for math
  if (!hasMath(text)) return text.replaceAll("$", "&#36;");
  const lines = text.split(/<br\s*\/?>/i).map(lineAsTex);
  return lines.length === 1 ? `$${lines[0]}$` : `$\\begin{gathered}${lines.join("\\\\")}\\end{gathered}$`;
}

interface Titled {
  title?: { text?: string } | null;
}

interface LabeledLayout extends Titled {
  annotations?: Array<{ text?: string }>;
  polar?: { radialaxis?: Titled; angularaxis?: Titled };
}

// puts every label that can hold typed words through `change`: legend names, the plot and axis titles, and the
// text of notes and shapes
function mapLabels(traces: object[], layout: object, change: (text: string) => string): void {
  for (const trace of traces as Array<{ name?: string }>) {
    if (trace.name) trace.name = change(trace.name);
  }
  const labeled = layout as LabeledLayout;
  const axes = Object.entries(layout)
    .filter(([key]) => /^[xy]axis\d*$/.test(key))
    .map(([, axis]) => axis as Titled);
  const holders = [
    labeled.title,
    labeled.polar?.radialaxis?.title,
    labeled.polar?.angularaxis?.title,
    ...axes.map((axis) => axis.title),
    ...(labeled.annotations ?? []),
  ];
  for (const holder of holders) {
    if (holder?.text) holder.text = change(holder.text);
  }
}

// whether any label of the plot has math, so whether MathJax is needed to draw it
export function plotHasMath(traces: object[], layout: object): boolean {
  let found = false;
  mapLabels(traces, layout, (text) => {
    found ||= hasMath(text);
    return text;
  });
  return found;
}

// rewrites the plot's labels in place for a page that has MathJax
export function typesetPlot(traces: object[], layout: object): void {
  mapLabels(traces, layout, typesetLabel);
}
