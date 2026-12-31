// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// undo history for the plot config: a stack of JSON snapshots and the index of
// the current one

export interface History {
  stack: string[];
  index: number;
}

// the history after recording `snapshot` as the newest state, or null when it
// is the state already current (so nothing changes). recording after an undo
// discards the undone states ahead of the index, and the oldest snapshot drops
// off once the stack outgrows `max`. a `fold`ed snapshot takes the place of the
// current one instead (never of the first), so changes made in steps undo as one
export function pushSnapshot(history: History, snapshot: string, max: number, fold = false): History | null {
  if (history.stack[history.index] === snapshot) return null;
  const stack = history.stack.slice(0, history.index + (fold && history.index > 0 ? 0 : 1));
  stack.push(snapshot);
  if (stack.length > max) stack.shift();
  return { stack, index: stack.length - 1 };
}
