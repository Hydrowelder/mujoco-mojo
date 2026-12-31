// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// a signal picker has a row for every signal, and building every picker's rows at once freezes the page. an open one
// is built a slice at a time, and the others are built ahead once the page has loaded, so that each opens at once

export const PICKER_SLICE = 20;

// the longest an open picker's next slice waits for the browser to be idle, in ms
export const OPEN_WAIT_MS = 200;

// the pickers in the order they are built
export const PICKERS = ["y", "x", "refFrame", "refFrameOrigin", "nodeCol", "nodeQuat", "nodeOrigin"] as const;

export type Picker = (typeof PICKERS)[number];

// how many rows of each picker are built, Infinity once all of them are
export type PickerRows = Record<Picker, number>;

export function noPickerRows(): PickerRows {
  return { y: 0, x: 0, refFrame: 0, refFrameOrigin: 0, nodeCol: 0, nodeQuat: 0, nodeOrigin: 0 };
}

// the picker to build rows of next: an open one first, else the first unfinished, and none once all are whole
export function nextPicker(built: PickerRows, isOpen: (picker: Picker) => boolean): Picker | null {
  const unfinished = PICKERS.filter((picker) => built[picker] !== Infinity);
  return unfinished.find(isOpen) ?? unfinished[0] ?? null;
}

// Infinity rather than the total once every row is built, so that rows added later are shown too
export function nextSlice(built: number, total: number): number {
  const next = built + PICKER_SLICE;
  return next >= total ? Infinity : next;
}

// resolves when the browser is idle, or after `atMost` ms for work someone is waiting on
export function whenIdle(atMost?: number): Promise<void> {
  return new Promise((resolve) => {
    // Safari has no requestIdleCallback
    if (typeof requestIdleCallback !== "function") setTimeout(resolve, 0);
    else requestIdleCallback(() => resolve(), atMost === undefined ? {} : { timeout: atMost });
  });
}
