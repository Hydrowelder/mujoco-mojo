// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the arrow keys on a number box. a box opts in with `data-step` (how far one press goes), and may give `data-min` and
// `data-max`; holding shift goes ten steps at a time. it is for the `input-number` boxes that are `type="text"`, since
// they take typed values and cannot use the browser's own stepping

import { trimZeros } from "../shared/format";

const BIG_STEP = 10;

export interface StepOptions {
  step: number;
  min?: number | undefined;
  max?: number | undefined;
}

const decimals = (value: number): number => {
  const [, fraction = ""] = String(value).split(".");
  return fraction.length;
};

const finite = (text: string): number | null => {
  const trimmed = text.trim();
  if (!trimmed) return null;
  const value = Number(trimmed);
  return Number.isFinite(value) ? value : null;
};

// what the box reads after a press, or null when the key does nothing. an empty box starts from its placeholder when
// that is a number (the automatic value), else from its least value, else from zero
export function steppedValue(
  text: string,
  placeholder: string,
  direction: 1 | -1,
  { step, min, max }: StepOptions,
  big = false,
): string | null {
  if (!(step > 0)) return null;
  const from = finite(text) ?? finite(placeholder) ?? min ?? 0;
  const places = Math.max(decimals(step), decimals(from));
  const moved = from + direction * step * (big ? BIG_STEP : 1);
  const clamped = Math.min(max ?? Infinity, Math.max(min ?? -Infinity, moved));
  return trimZeros(clamped.toFixed(places));
}

const readNumber = (el: HTMLElement, name: string): number | undefined => {
  const value = finite(el.dataset[name] ?? "");
  return value === null ? undefined : value;
};

// listens on `root` for the arrow keys, so a box drawn later steps too. the value is written with an `input` and a
// `change` event, which is what `x-model` and `@change` listen to
export function installNumberStep(root: Document | HTMLElement): () => void {
  const onKeyDown = (event: Event) => {
    const e = event as KeyboardEvent;
    const el = e.target;
    if (!(el instanceof HTMLInputElement) || el.dataset["step"] === undefined || el.readOnly || el.disabled) return;
    if ((e.key !== "ArrowUp" && e.key !== "ArrowDown") || e.ctrlKey || e.metaKey || e.altKey) return;
    const next = steppedValue(
      el.value,
      el.placeholder,
      e.key === "ArrowUp" ? 1 : -1,
      { step: readNumber(el, "step") ?? 0, min: readNumber(el, "min"), max: readNumber(el, "max") },
      e.shiftKey,
    );
    if (next === null) return;
    e.preventDefault();
    el.value = next;
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
  };
  root.addEventListener("keydown", onKeyDown);
  return () => root.removeEventListener("keydown", onKeyDown);
}
