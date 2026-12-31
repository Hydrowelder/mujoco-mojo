// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// a read-only CodeMirror view of a code block in a SensAI reply, colored by the language its fence names. sensai.ts
// imports this module on first use, so CodeMirror only loads once a reply has code

import {
  EditorState,
  EditorView,
  StreamLanguage,
  classHighlighter,
  foldGutter,
  foldKeymap,
  foldService,
  highlightActiveLine,
  highlightActiveLineGutter,
  keymap,
  lineNumbers,
  pythonMode,
  syntaxHighlighting,
} from "./codemirror";
import { codeLanguage } from "./language";
import { indentFoldRange } from "./indent-fold";
import { indentedWrapping } from "./wrap-indent";

export function showCode(parent: HTMLElement, code: string, lang: string): EditorView {
  const extensions = [
    EditorView.editable.of(false),
    EditorState.readOnly.of(true),
    // classes, not colors: _sensai.html colors them with theme tokens, so a block reads in dark mode too and follows
    // the toggle with no reconfiguring here
    syntaxHighlighting(classHighlighter),
  ];
  const language = codeLanguage(lang);
  if (language) extensions.unshift(language);
  return new EditorView({ state: EditorState.create({ doc: code, extensions }), parent });
}

// a tool call's request or result, read only: long lines wrap, and JSON is colored and its objects and lists fold
export function showToolText(parent: HTMLElement, text: string, json: boolean): EditorView {
  const extensions = [
    EditorView.editable.of(false),
    EditorState.readOnly.of(true),
    // not editable, so the content is not focusable on its own, and the fold keys need focus
    EditorView.contentAttributes.of({ tabindex: "0" }),
    indentedWrapping,
    syntaxHighlighting(classHighlighter),
  ];
  const language = json ? codeLanguage("json") : null;
  if (language) extensions.push(language, foldGutter(), keymap.of(foldKeymap));
  return new EditorView({ state: EditorState.create({ doc: text, extensions }), parent });
}

// a whole Python script, read only, as the trial viewer's Python tab shows it: with line numbers and a gutter to fold the
// blocks by their indentation (the fold keys and the active line work too, since the content takes focus). its colors are
// CSS like a chat block's, so it follows the light/dark toggle
export function showScript(parent: HTMLElement, code: string): EditorView {
  return new EditorView({
    state: EditorState.create({
      doc: code,
      extensions: [
        EditorView.editable.of(false),
        EditorState.readOnly.of(true),
        // not editable, so the content is not focusable on its own, and the fold keys need focus
        EditorView.contentAttributes.of({ tabindex: "0", "aria-label": "Trendify script" }),
        // fills its box, whose height a handle drags
        EditorView.theme({ "&": { height: "100%" }, ".cm-scroller": { overflow: "auto" } }),
        indentedWrapping,
        StreamLanguage.define(pythonMode),
        syntaxHighlighting(classHighlighter),
        lineNumbers(),
        foldGutter(),
        foldService.of((state, from) => indentFoldRange(state, from)),
        highlightActiveLine(),
        highlightActiveLineGutter(),
        keymap.of(foldKeymap),
      ],
    }),
    parent,
  });
}
