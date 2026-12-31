// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { EditorState } from "@codemirror/state";
import { describe, expect, it } from "vitest";

import { indentFoldRange } from "./indent-fold";

const CODE = [
  "def records(df):", // 0
  "    tags = []", // 1
  "", // 2
  "    return [", // 3
  "        Format2D(", // 4
  "            tags=tags,", // 5
  "", // 6
  "            title=1,", // 7
  "        ),", // 8
  "    ]", // 9
].join("\n");

function state(): EditorState {
  return EditorState.create({ doc: CODE });
}

// the text a fold from the line `n` (counting from 0) takes out of view
function folded(n: number): string | null {
  const s = state();
  const range = indentFoldRange(s, s.doc.line(n + 1).from);
  return range ? s.sliceDoc(range.from, range.to) : null;
}

describe("indentFoldRange", () => {
  it("folds a block from the end of its head to the end of its last line", () => {
    expect(folded(4)).toBe("\n            tags=tags,\n\n            title=1,");
  });

  it("folds a whole function body, blank lines inside it included", () => {
    const body = folded(0);

    expect(body?.startsWith("\n    tags = []\n\n    return [")).toBe(true);
    expect(body?.endsWith("        ),\n    ]")).toBe(true);
  });

  it("stops where the indent comes back to the head's", () => {
    expect(folded(3)).toBe("\n        Format2D(\n            tags=tags,\n\n            title=1,\n        ),");
  });

  it("leaves a line with nothing deeper after it alone", () => {
    expect(folded(1)).toBeNull();
    expect(folded(5)).toBeNull();
    expect(folded(9)).toBeNull();
  });

  it("leaves a blank line alone", () => {
    expect(folded(2)).toBeNull();
  });

  it("starts from the head's line wherever in it the position is", () => {
    const s = state();
    const line = s.doc.line(5);

    expect(indentFoldRange(s, line.to - 1)).toEqual(indentFoldRange(s, line.from));
  });
});
