// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, describe, expect, it } from "vitest";

import { EditorState, EditorView } from "./codemirror";
import { indentedWrapping } from "./wrap-indent";

const views: EditorView[] = [];

afterEach(() => {
  views.splice(0).forEach((view) => view.destroy());
  document.body.innerHTML = "";
});

function editor(doc: string): EditorView {
  const view = new EditorView({
    state: EditorState.create({ doc, extensions: [indentedWrapping] }),
    parent: document.body,
  });
  views.push(view);
  return view;
}

// CodeMirror ends the style it writes with a semicolon
const styles = (view: EditorView) =>
  [...view.contentDOM.querySelectorAll(".cm-line")].map((line) => line.getAttribute("style")?.replace(/;$/, "") ?? null);

const indented = (columns: number) =>
  `padding-left: calc(var(--cm-line-padding-left, 6px) + ${columns}ch); text-indent: -${columns}ch`;

describe("indentedWrapping", () => {
  it("wraps long lines", () => {
    expect(editor("a").lineWrapping).toBe(true);
  });

  it("starts the wrapped rows of a line under its indentation", () => {
    const view = editor("def f():\n    x = 1\n        y = 2\nz");

    expect(styles(view)).toEqual([null, indented(4), indented(8), null]);
  });

  it("counts a tab as the columns it takes up", () => {
    expect(styles(editor("\tx"))).toEqual([indented(4)]);
  });

  it("follows the text as it changes", () => {
    const view = editor("x");

    view.dispatch({ changes: { from: 0, insert: "  " } });

    expect(styles(view)).toEqual([indented(2)]);
  });
});
