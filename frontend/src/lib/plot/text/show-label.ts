// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// a title, label or note shown outside the plot, with each formula typeset by KaTeX as it is in SensAI's replies.
// apart from lib/plot/text/labels.ts so that pages which only draw plots do not take the KaTeX loader with it

import { loadKatex, showMath, type Katex } from "../../shared/markdown/math";
import { splitMath } from "./labels";

export function showLabel(element: HTMLElement, text: string, load: () => Promise<Katex> = loadKatex): void {
  const shown = splitMath(text).map((part) => {
    if (typeof part === "string") return part;
    const formula = document.createElement("span");
    // the source shows until KaTeX has loaded
    formula.textContent = part.source;
    void showMath(formula, part.tex, load);
    return formula;
  });
  element.replaceChildren(...shown);
}
