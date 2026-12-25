// draws a Signal Lab note's text on the canvas, with its `$...$` and `$$...$$` as math and its ```mermaid blocks as
// diagrams. KaTeX in the Dojo makes MathML, which a canvas cannot take, so a formula is typeset to SVG by MathJax (the
// one the plots use, fetched when a note first has math), and drawn as an image once that has loaded. until then it
// shows as it was typed. a diagram is drawn the same way from mermaid's SVG, and takes no room until it is made

import { loadMathJax } from "./mathjax-loader";
import { drawDiagram, isDarkTheme } from "./mermaid";
import { layoutNote, type MathBox } from "./note-layout";
import type { Formula } from "./plot-text";

export const NOTE_FONT = "12px Arial";
// MathJax sizes its SVG in thousandths of this
export const MATH_SIZE = 14;
// the formulas kept, so a canvas that redraws every frame typesets each only once
const KEPT = 300;

type Drawing = { status: "loading" } | { status: "failed" } | { status: "ready"; box: MathBox; image: HTMLImageElement };

const drawings = new Map<string, Drawing>();

// the formula as the SVG's parts need it, in the color it will be drawn in
async function typeset(formula: Formula, color: string): Promise<Drawing> {
  try {
    await loadMathJax();
    const container = window.MathJax?.tex2svg?.(formula.tex, { display: formula.display });
    const svg = container?.querySelector("svg");
    // a mistake in the TeX is drawn by MathJax as an error message, which is shown as typed instead
    if (!container || !svg || container.querySelector("[data-mjx-error]")) return { status: "failed" };
    const [, top = 0, wide = 0, high = 0] = (svg.getAttribute("viewBox") ?? "").split(/\s+/).map(Number);
    if (!(wide > 0 && high > 0)) return { status: "failed" };
    const scale = MATH_SIZE / 1000;
    const box = { width: wide * scale, height: high * scale, baseline: -top * scale };
    svg.setAttribute("width", `${box.width}px`);
    svg.setAttribute("height", `${box.height}px`);
    svg.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    svg.setAttribute("xmlns:xlink", "http://www.w3.org/1999/xlink");
    const source = new XMLSerializer().serializeToString(svg).replaceAll("currentColor", color);
    return { status: "ready", box, image: await imageOf(source) };
  } catch {
    return { status: "failed" };
  }
}

// an SVG's source as an image, which is what a canvas can draw
async function imageOf(source: string): Promise<HTMLImageElement> {
  const image = new Image();
  await new Promise<void>((done, fail) => {
    image.onload = () => done();
    image.onerror = () => fail(new Error("the drawing did not load"));
    image.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(source)}`;
  });
  return image;
}

async function diagram(source: string): Promise<Drawing> {
  try {
    const drawn = await drawDiagram(source);
    if (!drawn) return { status: "failed" };
    const image = await imageOf(new XMLSerializer().serializeToString(drawn.svg));
    return { status: "ready", box: { width: drawn.width, height: drawn.height, baseline: drawn.height }, image };
  } catch {
    return { status: "failed" };
  }
}

// the drawing kept under `key`, made by `make` the first time. `onMade` is called when that is over
function kept(key: string, make: () => Promise<Drawing>, onMade: (made: Drawing) => void): Drawing {
  let found = drawings.get(key);
  if (!found) {
    if (drawings.size >= KEPT) drawings.clear();
    found = { status: "loading" };
    drawings.set(key, found);
    void make().then((made) => {
      drawings.set(key, made);
      onMade(made);
    });
  }
  return found;
}

// the drawing of a formula, or null while it is being made or when it cannot be. `onReady` is called when it is made
export function formulaDrawing(formula: Formula, color: string, onReady: () => void): { box: MathBox; image: HTMLImageElement } | null {
  const key = `${color}|${formula.display ? 1 : 0}|${formula.tex}`;
  const found = kept(key, () => typeset(formula, color), (made) => {
    if (made.status === "ready") onReady();
  });
  return found.status === "ready" ? found : null;
}

// the drawing of a mermaid diagram in the theme showing, which is "loading" while it is made
function diagramDrawing(source: string, onReady: () => void): Drawing {
  // one that cannot be drawn takes room for its words, so that needs a redraw too
  return kept(`diagram|${isDarkTheme()}|${source}`, () => diagram(source), onReady);
}

export interface NoteStyle {
  left: number;
  top: number;
  width: number;
  ink: string;
  onReady: () => void;
}

// draws `text` from (`left`, `top`) in `ink`, wrapped to `width`, and says how tall it came out
export function drawNoteText(ctx: CanvasRenderingContext2D, text: string, style: NoteStyle): number {
  ctx.font = NOTE_FONT;
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillStyle = style.ink;
  const images = new Map<Formula | string, HTMLImageElement>();
  const layout = layoutNote(text, style.width, {
    diagram: (source) => {
      const drawing = diagramDrawing(source, style.onReady);
      if (drawing.status === "failed") return null;
      if (drawing.status === "loading") return { width: 0, height: 0 };
      images.set(source, drawing.image);
      return drawing.box;
    },
    text: (words) => ctx.measureText(words).width,
    math: (formula) => {
      const drawing = formulaDrawing(formula, style.ink, style.onReady);
      if (drawing) images.set(formula, drawing.image);
      return drawing?.box ?? null;
    },
  });
  for (const item of layout.items) {
    if (item.kind === "text") {
      ctx.fillText(item.text, style.left + item.x, style.top + item.y);
    } else {
      const image = images.get(item.kind === "diagram" ? item.source : item.formula);
      if (image) ctx.drawImage(image, style.left + item.x, style.top + item.y, item.width, item.height);
    }
  }
  return layout.height;
}
