// where the words and formulas of a Signal Lab note go, so the canvas can draw them. the sizes are asked of `measure`,
// which keeps this free of a canvas and of MathJax

import { splitMath, type Formula } from "./plot-text";

// what a typeset formula takes, with how far its baseline is from its top
export interface MathBox {
  width: number;
  height: number;
  baseline: number;
}

export interface Measure {
  text(text: string): number;
  // null while a formula has no drawing, which is then set as the words it was typed in
  math(formula: Formula): MathBox | null;
}

export type Placed =
  | { kind: "text"; text: string; x: number; y: number }
  | { kind: "math"; formula: Formula; x: number; y: number; width: number; height: number };

export interface NoteLayout {
  items: Placed[];
  height: number;
}

type Token =
  | { kind: "word"; text: string; spaceBefore: boolean }
  | { kind: "formula"; formula: Formula; spaceBefore: boolean }
  | { kind: "display"; formula: Formula; spaceBefore: boolean }
  | { kind: "break" };

const TEXT_ASCENT = 11;
const TEXT_DESCENT = 3;

function tokens(text: string): Token[] {
  const found: Token[] = [];
  let spaced = false;
  for (const part of splitMath(text)) {
    if (typeof part !== "string") {
      found.push({ kind: part.display ? "display" : "formula", formula: part, spaceBefore: spaced });
      spaced = false;
      continue;
    }
    part.split("\n").forEach((paragraph, i) => {
      if (i > 0) {
        found.push({ kind: "break" });
        spaced = false;
      }
      for (const piece of paragraph.match(/\S+|\s+/g) ?? []) {
        if (/^\s/.test(piece)) {
          spaced = true;
        } else {
          found.push({ kind: "word", text: piece, spaceBefore: spaced });
          spaced = false;
        }
      }
    });
  }
  return found;
}

// a line's room above and below its baseline, which a tall formula widens
interface Line {
  items: Array<{ place: (top: number, ascent: number) => Placed; ascent: number; descent: number }>;
}

export function layoutNote(text: string, width: number, measure: Measure, lineHeight = 14): NoteLayout {
  const space = measure.text(" ");
  const lines: Line[] = [];
  let line: Line = { items: [] };
  let x = 0;

  const finish = (keepEmpty: boolean) => {
    if (line.items.length || keepEmpty) lines.push(line);
    line = { items: [] };
    x = 0;
  };

  const add = (
    size: number,
    spaceBefore: boolean,
    ascent: number,
    descent: number,
    place: (left: number) => (top: number, ascent: number) => Placed,
  ) => {
    let gap = spaceBefore && line.items.length ? space : 0;
    if (line.items.length && x + gap + size > width) {
      finish(false);
      gap = 0;
    }
    line.items.push({ place: place(x + gap), ascent, descent });
    x += gap + size;
  };

  for (const token of tokens(text)) {
    if (token.kind === "break") {
      finish(true);
      continue;
    }
    const box = token.kind === "word" ? null : measure.math(token.formula);
    if (token.kind === "display" && box) {
      finish(false);
      line.items.push({
        place: (top, ascent) => ({
          kind: "math",
          formula: token.formula,
          x: Math.max(0, (width - box.width) / 2),
          y: top + ascent - box.baseline,
          width: box.width,
          height: box.height,
        }),
        ascent: box.baseline,
        descent: box.height - box.baseline,
      });
      finish(false);
      continue;
    }
    if (token.kind === "formula" && box) {
      add(
        box.width,
        token.spaceBefore,
        box.baseline,
        box.height - box.baseline,
        (left) => (top, ascent) => ({
          kind: "math",
          formula: token.formula,
          x: left,
          y: top + ascent - box.baseline,
          width: box.width,
          height: box.height,
        }),
      );
      continue;
    }
    // a word, or a formula that has no drawing yet, which shows as it was typed
    const shown = token.kind === "word" ? token.text : token.formula.source;
    add(measure.text(shown), token.spaceBefore, TEXT_ASCENT, TEXT_DESCENT, (left) => (top, ascent) => ({
      kind: "text",
      text: shown,
      x: left,
      y: top + ascent,
    }));
  }
  finish(false);

  const items: Placed[] = [];
  let top = 0;
  for (const row of lines) {
    const ascent = Math.max(TEXT_ASCENT, ...row.items.map((i) => i.ascent));
    const descent = Math.max(TEXT_DESCENT, ...row.items.map((i) => i.descent));
    items.push(...row.items.map((i) => i.place(top, ascent)));
    top += Math.max(lineHeight, ascent + descent);
  }
  return { items, height: top };
}
