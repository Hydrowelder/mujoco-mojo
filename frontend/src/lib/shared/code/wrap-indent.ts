// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// word wrap that keeps a line's indentation: the rows a long line wraps onto start under its first character, as if they
// were tabbed over, with nothing added to the text. CodeMirror's own wrapping starts them at the left edge. imports
// CodeMirror, so the editors that use it fetch it on first use

import {
  Decoration,
  EditorView,
  RangeSetBuilder,
  ViewPlugin,
  countColumn,
  type DecorationSet,
  type Extension,
  type ViewUpdate,
} from "./codemirror";

// the left padding an indented line keeps ahead of its own: CodeMirror's for a line, unless a theme that pads its lines
// otherwise says so in this property
const LINE_PADDING = "var(--cm-line-padding-left, 6px)";

function hangingIndents(view: EditorView): DecorationSet {
  const builder = new RangeSetBuilder<Decoration>();
  // a fold can leave two visible ranges on one line, which is only decorated once
  let done = 0;
  for (const { from, to } of view.visibleRanges) {
    for (let pos = from; pos <= to; ) {
      const line = view.state.doc.lineAt(pos);
      const blank = line.text.length - line.text.trimStart().length;
      const columns = countColumn(line.text, view.state.tabSize, blank);
      if (columns > 0 && line.number > done) {
        // the padding moves every row over, and the negative indent brings the first one back
        const style = `padding-left: calc(${LINE_PADDING} + ${columns}ch); text-indent: -${columns}ch`;
        builder.add(line.from, line.from, Decoration.line({ attributes: { style } }));
      }
      done = line.number;
      pos = line.to + 1;
    }
  }
  return builder.finish();
}

const hangingIndentPlugin = ViewPlugin.fromClass(
  class {
    decorations: DecorationSet;

    constructor(view: EditorView) {
      this.decorations = hangingIndents(view);
    }

    update(update: ViewUpdate) {
      if (update.docChanged || update.viewportChanged) this.decorations = hangingIndents(update.view);
    }
  },
  { decorations: (plugin) => plugin.decorations },
);

export const indentedWrapping: Extension = [
  EditorView.lineWrapping,
  hangingIndentPlugin,
  // the negative indent is inherited, and would shift the text inside a widget that is a box of its own
  EditorView.baseTheme({ ".cm-line *": { textIndent: "0" } }),
];
