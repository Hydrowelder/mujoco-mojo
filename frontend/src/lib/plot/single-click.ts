// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// holds a click on a chart's point until it is clear no double-click follows, which plotly takes to zoom back out

// the time in which plotly is told to count a second click as a double-click, which a click is held a little longer than
export const DOUBLE_CLICK_MS = 300;
export const CLICK_WAIT_MS = DOUBLE_CLICK_MS + 50;

export function singleClick(wait = CLICK_WAIT_MS) {
  let pending: ReturnType<typeof setTimeout> | undefined;
  let ignoring = false;
  const drop = () => {
    if (pending !== undefined) clearTimeout(pending);
    pending = undefined;
  };
  return {
    // runs `action` after the wait, in place of any still held
    click(action: () => void) {
      if (ignoring) return;
      drop();
      pending = setTimeout(() => {
        pending = undefined;
        action();
      }, wait);
    },
    // plotly reports the double-click and then, in the same turn, its second click too, so both are dropped
    doubleClick() {
      drop();
      ignoring = true;
      setTimeout(() => {
        ignoring = false;
      }, 0);
    },
  };
}
