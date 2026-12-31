// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// where a Python line can be folded. a line followed by lines indented more is the head of a block, folded from the end of
// the head to the end of the block's last line. Python is nested by its indentation, and a call's arguments by brackets that
// the formatter indents the same way, which the stream parser that colors the code knows nothing about

import type { EditorState, Line } from "@codemirror/state";

export interface FoldRange {
  from: number;
  to: number;
}

const leadingSpaces = (text: string): number => text.length - text.trimStart().length;

const isBlank = (text: string): boolean => text.trim() === "";

// the range to fold for the line `from` is on, or null when no deeper line follows it
export function indentFoldRange(state: EditorState, from: number): FoldRange | null {
  const doc = state.doc;
  const head = doc.lineAt(from);
  if (isBlank(head.text)) return null;
  const indent = leadingSpaces(head.text);
  let last: Line | null = null;
  for (let n = head.number + 1; n <= doc.lines; n++) {
    const line = doc.line(n);
    if (isBlank(line.text)) continue;
    if (leadingSpaces(line.text) <= indent) break;
    last = line;
  }
  return last ? { from: head.to, to: last.to } : null;
}
