// a read-only CodeMirror view of a code block in a SensAI reply, colored by the language its fence names. sensai.ts
// imports this module on first use, so CodeMirror only loads once a reply has code

import { EditorState, EditorView, classHighlighter, syntaxHighlighting } from "./codemirror";
import { codeLanguage } from "./code-language";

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
