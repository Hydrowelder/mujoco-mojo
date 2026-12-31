// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the color of a node or frame, picked as a signal's is in the Plot Editor (the color_picker macro): the plot's
// swatches, iro's wheel and a typed code

import "../../shared/widgets/color-picker";
import { PLOT_COLORS } from "../../generated/plot-config.generated";
import { cssColorHex, themeColor } from "../../shell/theme-colors";

const WIDTH = 200;
const BOX_HEIGHT = 115;
const HEX = /^#[0-9a-f]{6}$/i;

// `preview` shows each color as it is chosen, and `shown` says the CSS color on screen, which is what the box holds
// while no color is picked. whether a choice is kept is for whoever closes the panel
export function colorPanel(current: string, preview: (color: string | null) => void, shown: () => string): HTMLElement {
  const panel = document.createElement("div");
  panel.className = "lab-colors";
  let color = HEX.test(current) ? current : "";
  const onScreen = (): string => {
    const hex = color || cssColorHex(shown());
    return HEX.test(hex) ? hex : "";
  };
  // set while the wheel is moved to what is on screen, which is not a choice
  let following = false;

  const swatches = document.createElement("div");
  swatches.className = "lab-swatches";
  const code = document.createElement("input");
  code.className = "input-color";
  code.dataset["tour"] = "Color code";
  code.spellcheck = false;
  const hash = document.createElement("span");
  hash.textContent = "#";
  const sample = document.createElement("span");
  sample.className = "lab-sample";
  const typed = document.createElement("label");
  typed.className = "lab-code";
  typed.append(hash, code, sample);
  const wheel = document.createElement("div");
  wheel.className = "lab-wheel";

  // what the box and sample hold, leaving alone a code being typed
  const fill = (typed: boolean) => {
    const hex = onScreen();
    if (!typed) code.value = hex.replace("#", "");
    sample.style.background = hex;
  };

  const show = (next: string, typed = false) => {
    color = next;
    preview(next || null);
    fill(typed);
    for (const swatch of swatches.children) swatch.classList.toggle("lab-current", (swatch as HTMLElement).title === next);
  };

  for (const value of PLOT_COLORS) {
    const swatch = document.createElement("button");
    swatch.type = "button";
    swatch.title = value;
    swatch.setAttribute("aria-label", `Color ${value}`);
    swatch.style.background = value;
    swatch.addEventListener("click", () => {
      picker?.color.set(value);
      show(value);
    });
    swatches.append(swatch);
  }

  code.addEventListener("input", () => {
    const next = `#${code.value.replace(/[^a-f0-9]/gi, "").slice(0, 6)}`.toLowerCase();
    if (!HEX.test(next)) return;
    // the color is held before the wheel moves, so its change is not taken for another choice
    show(next, true);
    picker?.color.set(next);
  });

  const reset = document.createElement("button");
  reset.type = "button";
  reset.className = "btn btn-secondary text-xs";
  reset.textContent = "Default color";
  reset.addEventListener("click", () => {
    show("");
    const hex = onScreen();
    if (!hex) return;
    following = true;
    picker?.color.set(hex);
    following = false;
  });

  panel.append(swatches, wheel, typed, reset);
  const picker = window.mojoCreateColorPicker?.(wheel, WIDTH, BOX_HEIGHT, onScreen() || themeColor("accent-500"));
  picker?.on("color:change", (next) => {
    if (!following && next.hexString !== color) show(next.hexString);
  });

  fill(false);
  return panel;
}
