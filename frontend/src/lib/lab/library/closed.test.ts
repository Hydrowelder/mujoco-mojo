// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { CLOSED_LIMIT, rememberClosed, reopenClosed, type ClosedLabTab } from "./closed";
import type { LabTab } from "./tabs";

function tab(id: string, over: Partial<LabTab> = {}): LabTab {
  return { id, name: id, graph: null, savedState: null, dirty: false, viewport: null, ...over };
}

const ids = (tabs: LabTab[]): string[] => tabs.map((t) => t.id);

describe("rememberClosed", () => {
  it("keeps the closed tabs with where they were, the latest last", () => {
    const tabs = [tab("a"), tab("b"), tab("c")];

    const closed = rememberClosed([], tabs, new Set(["c", "a"]));

    expect(closed.map((c) => [c.tab.id, c.index])).toEqual([
      ["a", 0],
      ["c", 2],
    ]);
  });

  it("keeps a copy, so a tab the page goes on changing does not change what was kept", () => {
    const open = tab("a", { graph: { nodes: [] } });

    const [kept] = rememberClosed([], [open], new Set(["a"]));
    open.name = "changed";

    expect(kept?.tab.name).toBe("a");
    expect(kept?.tab).not.toBe(open);
  });

  it("leaves out a blank tab, which has nothing to bring back", () => {
    const blank = tab("blank", { name: "" });

    expect(rememberClosed([], [blank, tab("a")], new Set(["blank", "a"])).map((c) => c.tab.id)).toEqual(["a"]);
    expect(rememberClosed([], [tab("draft", { name: "", dirty: true })], new Set(["draft"]))).toHaveLength(1);
  });

  it("forgets the oldest past the limit", () => {
    let closed: ClosedLabTab[] = [];
    for (let i = 0; i < CLOSED_LIMIT + 3; i++) closed = rememberClosed(closed, [tab(`t${i}`)], new Set([`t${i}`]));

    expect(closed).toHaveLength(CLOSED_LIMIT);
    expect(closed[0]?.tab.id).toBe("t3");
    expect(closed.at(-1)?.tab.id).toBe(`t${CLOSED_LIMIT + 2}`);
  });
});

describe("reopenClosed", () => {
  const closed: ClosedLabTab[] = [
    { tab: tab("old"), index: 0 },
    { tab: tab("late"), index: 1 },
  ];

  it("puts the latest closed tab back where it was", () => {
    const back = reopenClosed([tab("a"), tab("b")], "a", closed);

    expect(ids(back?.tabs ?? [])).toEqual(["a", "late", "b"]);
    expect(back?.tab.id).toBe("late");
    expect(back?.closed.map((c) => c.tab.id)).toEqual(["old"]);
  });

  it("puts it at the end when the strip is shorter than it was", () => {
    const back = reopenClosed([tab("a")], "a", [{ tab: tab("far"), index: 9 }]);

    expect(ids(back?.tabs ?? [])).toEqual(["a", "far"]);
  });

  it("takes the place of the blank tab that is showing", () => {
    const back = reopenClosed([tab("a"), tab("blank", { name: "" })], "blank", closed);

    expect(ids(back?.tabs ?? [])).toEqual(["a", "late"]);
  });

  it("does nothing when no tab was closed", () => {
    expect(reopenClosed([tab("a")], "a", [])).toBeNull();
  });
});
