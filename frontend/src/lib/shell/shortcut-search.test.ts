// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { installShortcutSearch } from "./shortcut-search";

const row = (does: string, keys: string, spelled = keys) =>
  `<div data-shortcut><span>${does}</span><kbd title="${spelled}">${keys}</kbd></div>`;
const group = (heading: string, rows: string) =>
  `<div data-shortcut-group><p data-shortcut-heading>${heading}</p>${rows}</div>`;

let remove: () => void;

beforeEach(() => {
  document.body.innerHTML = `<div data-shortcuts><input data-shortcut-search>
    ${group("Nodes", row("Group the selected nodes", "Ctrl+G") + row("Bypass nodes", "⌘/", "Command+/"))}
    ${group("Lab", row("Save lab", "Ctrl+S"))}
    <p data-shortcut-none hidden></p></div>`;
  remove = installShortcutSearch(document);
});

afterEach(() => remove());

const search = (text: string) => {
  const box = document.querySelector<HTMLInputElement>("input")!;
  box.value = text;
  box.dispatchEvent(new Event("input", { bubbles: true }));
};
const shown = () =>
  [...document.querySelectorAll<HTMLElement>("[data-shortcut]")]
    .filter((el) => !el.hidden && !el.parentElement!.hidden)
    .map((el) => el.querySelector("span")!.textContent);

describe("searching the shortcuts", () => {
  it("keeps the rows that hold every word, by what they do or their keys", () => {
    search("ctrl sav");
    expect(shown()).toEqual(["Save lab"]);

    search("command");
    expect(shown()).toEqual(["Bypass nodes"]);
  });

  it("keeps a whole group by its heading", () => {
    search("nodes");
    expect(shown()).toEqual(["Group the selected nodes", "Bypass nodes"]);
  });

  it("says when nothing matches, and shows everything once cleared", () => {
    const none = document.querySelector<HTMLElement>("[data-shortcut-none]")!;

    search("zzz");
    expect(shown()).toEqual([]);
    expect(none.hidden).toBe(false);

    search("");
    expect(shown()).toHaveLength(3);
    expect(none.hidden).toBe(true);
  });
});
