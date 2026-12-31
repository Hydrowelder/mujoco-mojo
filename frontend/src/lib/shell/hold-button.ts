// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// a danger button that has to be held: `x-hold="<expression>"` runs the expression once the button (or Enter or Space
// on it, when it has the focus) has been held for HOLD_MS, and a solid copy of the button with a white label is
// revealed left to right meanwhile. letting go early drains it again. the confirm dialog's own button is held the
// same way but is driven by the store (store.ts), since Enter held anywhere confirms it

// how long a danger button is held to confirm, shared with the confirm dialog
export const HOLD_MS = 800;

// how long the fill takes to drain when the button is let go, and how long a finished fill is kept before it resets
const DRAIN_MS = 200;
const RESET_MS = 300;

const EMPTY = "inset(0 100% 0 0)";
const FULL = "inset(0 0 0 0)";

// the layout properties the copy of the label needs from the button, so the two line up
const LAYOUT = [
  "display",
  "alignItems",
  "justifyContent",
  "gap",
  "paddingTop",
  "paddingRight",
  "paddingBottom",
  "paddingLeft",
] as const;

type Timer = ReturnType<typeof setTimeout>;

export function installHoldButton(
  el: HTMLElement,
  onConfirm: () => void,
  cleanup: (fn: () => void) => void,
  holdMs: number = HOLD_MS,
): void {
  el.classList.add("btn-hold", "relative", "overflow-hidden", "select-none");
  if (!el.title) el.title = "Hold to confirm";

  const fill = el.ownerDocument.createElement("span");
  fill.className = "hold-fill";
  fill.setAttribute("aria-hidden", "true");
  // alpine must not run the copy's own bindings a second time
  fill.setAttribute("x-ignore", "");
  fill.style.clipPath = EMPTY;
  for (const node of Array.from(el.childNodes)) fill.append(node.cloneNode(true));
  el.append(fill);

  // taken when a hold starts, since the button's classes are in place by then
  const matchLayout = () => {
    const style = el.ownerDocument.defaultView?.getComputedStyle(el);
    if (!style) return;
    for (const key of LAYOUT) fill.style[key] = style[key];
  };

  let holding = false;
  let done: Timer | null = null;
  let reset: Timer | null = null;

  const clearTimers = () => {
    if (done !== null) clearTimeout(done);
    if (reset !== null) clearTimeout(reset);
    done = null;
    reset = null;
  };

  const start = () => {
    if (holding) return;
    holding = true;
    clearTimers();
    matchLayout();
    fill.style.transition = `clip-path ${holdMs}ms linear`;
    fill.style.clipPath = FULL;
    done = setTimeout(() => {
      done = null;
      // the fill stays full while whatever the button did takes effect, then empties out of sight
      reset = setTimeout(() => {
        holding = false;
        fill.style.transition = "none";
        fill.style.clipPath = EMPTY;
      }, RESET_MS);
      onConfirm();
    }, holdMs);
  };

  const release = () => {
    // a finished hold has nothing left to let go of
    if (!holding || done === null) return;
    clearTimers();
    holding = false;
    fill.style.transition = `clip-path ${DRAIN_MS}ms ease-out`;
    fill.style.clipPath = EMPTY;
  };

  const onPointerDown = (e: PointerEvent) => {
    if (e.button !== 0) return;
    // no focus ring, text selection or drag from the press
    e.preventDefault();
    start();
  };
  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key !== "Enter" && e.key !== " ") return;
    e.preventDefault();
    if (!e.repeat) start();
  };
  const onKeyUp = (e: KeyboardEvent) => {
    if (e.key === "Enter" || e.key === " ") release();
  };
  const onContextMenu = (e: Event) => e.preventDefault();

  el.addEventListener("pointerdown", onPointerDown);
  el.addEventListener("pointerup", release);
  el.addEventListener("pointerleave", release);
  el.addEventListener("pointercancel", release);
  el.addEventListener("keydown", onKeyDown);
  el.addEventListener("keyup", onKeyUp);
  el.addEventListener("blur", release);
  el.addEventListener("contextmenu", onContextMenu);

  cleanup(() => {
    clearTimers();
    el.removeEventListener("pointerdown", onPointerDown);
    el.removeEventListener("pointerup", release);
    el.removeEventListener("pointerleave", release);
    el.removeEventListener("pointercancel", release);
    el.removeEventListener("keydown", onKeyDown);
    el.removeEventListener("keyup", onKeyUp);
    el.removeEventListener("blur", release);
    el.removeEventListener("contextmenu", onContextMenu);
    fill.remove();
  });
}
