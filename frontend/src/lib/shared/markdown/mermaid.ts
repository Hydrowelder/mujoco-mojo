// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// draws mermaid diagrams as SVG, for SensAI's replies and the Signal Lab's notes

import { loadMermaid } from "./mermaid-loader";
import { themeColor } from "../../shell/theme-colors";

export interface Diagram {
  svg: SVGSVGElement;
  width: number;
  height: number;
}

// a font of the machine's own, since a drawing on the canvas is an image, which cannot use the page's fonts. a reply
// uses it too, so that mermaid measures the words in the font they are drawn in
const FONT = "Arial, sans-serif";

// a diagram can ask for a picture or a style by address, which would be a request to wherever it names, and it
// can come from a lab someone else made or from a model. one that asks is left as the words it was typed in
const ASKS_FOR_AN_ADDRESS = /<img\b|\bimg\s*:|url\s*\(/i;

let drawn = 0;

export const isDarkTheme = (): boolean => document.documentElement.classList.contains("dark");

function settings(dark: boolean): object {
  return {
    startOnLoad: false,
    securityLevel: "strict",
    // a mistake is shown as the source, not as mermaid's own drawing of an error
    suppressErrorRendering: true,
    // labels as SVG text, which a canvas can draw
    htmlLabels: false,
    theme: "base",
    look: "classic",
    fontFamily: FONT,
    themeVariables: {
      darkMode: dark,
      fontFamily: FONT,
      background: themeColor("surface"),
      primaryColor: themeColor("well"),
      primaryTextColor: themeColor("ink-strong"),
      primaryBorderColor: themeColor("accent-500"),
      secondaryColor: themeColor("surface-sunken"),
      tertiaryColor: themeColor("surface"),
      lineColor: themeColor("ink-secondary"),
      textColor: themeColor("ink-strong"),
    },
    // what a diagram's own settings cannot change
    secure: [
      "secure",
      "securityLevel",
      "startOnLoad",
      "maxTextSize",
      "maxEdges",
      "suppressErrorRendering",
      "htmlLabels",
      "fontFamily",
      "altFontFamily",
      "themeCSS",
      "themeVariables",
    ],
  };
}

// the diagram `source` describes, in the colors of the theme showing, or null when it cannot be drawn
export async function drawDiagram(source: string): Promise<Diagram | null> {
  if (ASKS_FOR_AN_ADDRESS.test(source)) return null;
  try {
    await loadMermaid();
    const mermaid = window.mermaid;
    if (!mermaid) return null;
    mermaid.initialize(settings(isDarkTheme()));
    const { svg } = await mermaid.render(`mojo-mermaid-${++drawn}`, source);
    const holder = document.createElement("div");
    // codeql[js/xss-through-dom] mermaid sanitizes the SVG at securityLevel "strict", which a diagram cannot change
    holder.innerHTML = svg;
    const element = holder.querySelector("svg");
    const [, , width = 0, height = 0] = (element?.getAttribute("viewBox") ?? "").split(/[\s,]+/).map(Number);
    if (!element || !(width > 0 && height > 0)) return null;
    // mermaid asks for the width of whatever holds it, and an image needs a size of its own
    element.setAttribute("width", String(width));
    element.setAttribute("height", String(height));
    element.style.removeProperty("max-width");
    return { svg: element, width, height };
  } catch {
    return null;
  }
}

const DRAWN = "data-diagram";

let watching = false;

// diagrams already on the page are drawn again when the theme is switched, since their colors are written into them
function watchTheme(): void {
  if (watching) return;
  watching = true;
  let dark = isDarkTheme();
  new MutationObserver(() => {
    if (isDarkTheme() === dark) return;
    dark = isDarkTheme();
    for (const holder of document.querySelectorAll<HTMLElement>(`[${DRAWN}]`)) {
      void drawDiagram(holder.getAttribute(DRAWN) ?? "").then((diagram) => {
        if (diagram) holder.replaceChildren(diagram.svg);
      });
    }
  }).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
}

// draws the diagram in `block` in place of its source, which stays when it cannot be drawn
export async function showDiagram(block: HTMLElement, source: string): Promise<void> {
  const diagram = await drawDiagram(source);
  if (!diagram) return;
  const holder = document.createElement("div");
  holder.className = "sensai-mermaid";
  holder.setAttribute(DRAWN, source);
  holder.replaceChildren(diagram.svg);
  block.querySelector(".cm-editor")?.remove();
  block.appendChild(holder);
  watchTheme();
}
