// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// what markdown rendered by lib/shared/markdown/render.ts needs once it is on the page. SensAI's replies and the Signal
// Lab's notes both come through here, and are styled by styles/rendered-markdown.css

import type { DojoStore } from "../../../models";
import { addCopyButton } from "../code/block";
import { fetchedOnce } from "../loading/fetched-once";
import { renderMath } from "./math";
import { installTables } from "../widgets/table-columns";

export const loadCodeView = fetchedOnce(() => import("../code/view"));

// turns each code block placeholder in `container` that has not been done into a read-only editor with a copy
// button, and says whether it did any (so what holds it can be measured again). each is marked at once, so two
// calls close together do not both do it, and the marks are taken off if CodeMirror could not be fetched, which
// leaves the placeholders for a later call to try again
export async function initCodeBlocks(container: HTMLElement): Promise<boolean> {
  const blocks = [...container.querySelectorAll<HTMLElement>(".sensai-cm-block:not([data-cm-init])")];
  if (blocks.length === 0) return false;
  for (const el of blocks) el.setAttribute("data-cm-init", "1");
  let codeView: Awaited<ReturnType<typeof loadCodeView>>;
  try {
    codeView = await loadCodeView();
  } catch {
    for (const el of blocks) el.removeAttribute("data-cm-init");
    return false;
  }
  const diagrams: Promise<void>[] = [];
  for (const el of blocks) {
    try {
      const code = decodeURIComponent(el.getAttribute("data-code") ?? "");
      const rawLang = el.getAttribute("data-lang");
      const lang = rawLang ? decodeURIComponent(rawLang) : "";
      codeView.showCode(el, code, lang);
      addCopyButton(el, code, (text) => (Alpine.store("dojo") as DojoStore).copyText(text, "Code copied"));
      // a mermaid block shows its source until the diagram takes its place, and keeps it when there can be none
      if (lang.trim().toLowerCase() === "mermaid") {
        // the drawing code comes with the first diagram
        diagrams.push(import("./mermaid").then(({ showDiagram }) => showDiagram(el, code)).catch(() => {}));
      }
    } catch { /* the block's data-code or data-lang is malformed */ }
  }
  await Promise.all(diagrams);
  return true;
}

// what is being built, with the element each was asked for
const building = new Map<Promise<unknown>, HTMLElement>();

// resolves once everything being built inside `root` is on the page, or null when nothing is
export function markdownBuilding(root: HTMLElement): Promise<unknown> | null {
  const work = [...building].filter(([, el]) => root.contains(el)).map(([promise]) => promise);
  return work.length > 0 ? Promise.allSettled(work) : null;
}

// `grown` is called after each part that makes the text taller than it first was, and `tableName` says what each
// table's column widths are kept under, if they are
export function hydrateMarkdown(
  container: HTMLElement,
  grown: () => void,
  tableName?: (table: HTMLTableElement) => string,
): void {
  installTables(container, tableName);
  const work = Promise.all([
    initCodeBlocks(container).then((built) => {
      if (built) grown();
    }),
    renderMath(container).then((typeset) => {
      if (typeset) grown();
    }),
  ]);
  // a message with no code or math has nothing to wait for
  if (!container.querySelector(".sensai-cm-block, .sensai-math")) return;
  building.set(work, container);
  const done = () => void building.delete(work);
  void work.then(done, done);
}
