// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the box a frame's title size is typed or stepped in, shown where the menu was

import { FRAME_FONT_MAX, FRAME_FONT_MIN } from "./geometry";

const STEP = 2;

// `preview` shows a size as it is typed. Enter calls `done`
export function fontPanel(current: number, preview: (size: number) => void, done: () => void): HTMLElement {
  const panel = document.createElement("label");
  panel.className = "lab-font";
  const wrap = document.createElement("span");
  wrap.className = "input-number-wrap";
  const box = document.createElement("input");
  box.type = "text";
  box.inputMode = "numeric";
  box.className = "input-number";
  box.value = String(current);
  box.setAttribute("aria-label", "Title font size");
  // the arrow keys step it (lib/shell/number-step.ts)
  box.dataset["step"] = String(STEP);
  box.dataset["min"] = String(FRAME_FONT_MIN);
  box.dataset["max"] = String(FRAME_FONT_MAX);

  // a size part way through being typed is left alone
  box.addEventListener("input", () => {
    const size = Number(box.value);
    if (size >= FRAME_FONT_MIN && size <= FRAME_FONT_MAX) preview(size);
  });
  box.addEventListener("change", () => {
    const typed = Number(box.value.trim() || current);
    const size = Number.isFinite(typed) ? Math.min(FRAME_FONT_MAX, Math.max(FRAME_FONT_MIN, typed)) : current;
    box.value = String(size);
    preview(size);
  });
  box.addEventListener("keydown", (event) => {
    if (event.key !== "Enter") return;
    box.dispatchEvent(new Event("change"));
    done();
  });

  wrap.append(box);
  panel.append("Title size", wrap);
  return panel;
}
