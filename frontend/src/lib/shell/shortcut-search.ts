// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the search box of a keyboard shortcuts panel (`data-shortcuts`): rows that do not match are hidden, and so are the
// groups left with none

// what a row says, with the keys spelled out as its hover text has them
const words = (row: Element): string =>
  [row.textContent, ...[...row.querySelectorAll("[title]")].map((el) => el.getAttribute("title"))].join(" ");

export function filterShortcuts(panel: Element, query: string): void {
  const sought = query.toLowerCase().split(/\s+/).filter(Boolean);
  let any = false;
  for (const group of panel.querySelectorAll<HTMLElement>("[data-shortcut-group]")) {
    const heading = group.querySelector("[data-shortcut-heading]")?.textContent ?? "";
    let shown = false;
    for (const row of group.querySelectorAll<HTMLElement>("[data-shortcut]")) {
      const held = `${heading} ${words(row)}`.toLowerCase();
      row.hidden = !sought.every((word) => held.includes(word));
      shown ||= !row.hidden;
    }
    group.hidden = !shown;
    any ||= shown;
  }
  const none = panel.querySelector<HTMLElement>("[data-shortcut-none]");
  if (none) none.hidden = any;
}

export function installShortcutSearch(root: Document): () => void {
  const onInput = (event: Event) => {
    const box = event.target as HTMLInputElement;
    const panel = box.dataset["shortcutSearch"] === undefined ? null : box.closest("[data-shortcuts]");
    if (panel) filterShortcuts(panel, box.value);
  };
  root.addEventListener("input", onInput);
  return () => root.removeEventListener("input", onInput);
}
