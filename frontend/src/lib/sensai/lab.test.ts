// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { labTabFor, makeBlankLabTab, type LabTab } from "../lab/schemas";
import {
  LAB_OPEN_EVENT,
  LAB_READ_EVENT,
  LAB_UPDATE_EVENT,
  applyLabUpdate,
  labSignature,
  loadLabTabs,
  openLabInViewer,
  openLabOf,
  persistLabTabs,
  readOpenLab,
  sendLabUpdate,
  type LabReadDetail,
  type LabUpdateDetail,
} from "./lab";

const node = (id: number, pos: object = [10, 20], properties: object = {}) => ({
  id,
  type: "Filters/low_pass",
  pos,
  size: [200, 60],
  properties,
});
const graph = (...nodes: object[]) => ({ nodes, links: [] });

const before = graph(node(1));
const after = graph(node(1), node(2));

// a tab holding a saved lab, as it is after being shown
function savedTab(name = "speed"): LabTab {
  return { ...labTabFor(name, before), savedState: JSON.stringify(before) };
}

describe("labSignature", () => {
  it("is the same for one graph written two ways", () => {
    const loaded = graph(node(1, [10.2, 20], { a: 1, b: 2 }));
    const serialized = graph({ ...node(1, { 0: 10, 1: 20 }, { b: 2, a: 1 }), color: "#000", size: [220, 90] });
    expect(labSignature(serialized)).toBe(labSignature(loaded));
  });

  it.each([
    ["a moved node", graph(node(1, [90, 20]))],
    ["a changed setting", graph(node(1, [10, 20], { alpha: 0.5 }))],
    ["an added node", after],
    ["a renamed node", graph({ ...node(1), title: "Smooth" })],
    ["a renamed input", graph({ ...node(1), inputs: [{ label: "speed" }] })],
    ["a new wire", { nodes: [node(1)], links: [[1, 1, 0, 2, 0, "series"]] }],
  ])("changes with %s", (_what, changed) => {
    expect(labSignature(changed)).not.toBe(labSignature(before));
  });
});

describe("applyLabUpdate", () => {
  it("changes the tab the message was sent with, and leaves the showing tab alone", () => {
    const tab = savedTab();
    const tabs = [tab, makeBlankLabTab()];
    const update = { tab_id: tab.id, name: "speed", graph: after };

    const applied = applyLabUpdate(tabs, tabs[1]!.id, update, openLabOf(tab));

    expect(applied).toEqual({ tab, previous: before, activate: false });
    expect(tabs).toHaveLength(2);
    expect(tab).toMatchObject({ graph: after, dirty: true, savedState: JSON.stringify(before) });
    expect(tab.arrange).toBeUndefined();
  });

  it("gives a tab that was never shown the old graph as its saved state", () => {
    const tab = labTabFor("speed", before);
    applyLabUpdate([tab], tab.id, { tab_id: tab.id, name: "speed", graph: after }, openLabOf(tab));
    expect(tab.savedState).toBe(JSON.stringify(before));
  });

  it("opens a copy when the tab was edited while SensAI worked", () => {
    const tab = savedTab();
    const sent = openLabOf(tab);
    const edited = graph(node(1, [300, 20]));
    tab.graph = edited;
    const tabs = [tab];

    const applied = applyLabUpdate(tabs, tab.id, { tab_id: tab.id, name: "speed", graph: after }, sent);

    expect(applied.activate).toBe(true);
    expect(tab.graph).toBe(edited);
    expect(tabs[1]).toMatchObject({ name: "speed copy", graph: after, savedState: "", dirty: true });
    expect(tabs[1]!.arrange).toBeUndefined();
  });

  it("gives the tab the name SensAI chose", () => {
    const tab = savedTab();
    applyLabUpdate([tab], tab.id, { tab_id: tab.id, name: "arm/speed", graph: after }, openLabOf(tab));
    expect(tab.name).toBe("arm/speed");
  });

  it("keeps a name the tab was given while SensAI worked", () => {
    const tab = savedTab();
    const sent = openLabOf(tab);
    tab.name = "mine";
    applyLabUpdate([tab], tab.id, { tab_id: tab.id, name: "speed", graph: after }, sent);
    expect(tab.name).toBe("mine");
  });

  it("names a copy as SensAI chose", () => {
    const tab = savedTab();
    const sent = openLabOf(tab);
    tab.graph = graph(node(1, [300, 20]));
    const tabs = [tab];

    applyLabUpdate(tabs, tab.id, { tab_id: tab.id, name: "arm/speed", graph: after }, sent);

    expect(tabs[1]!.name).toBe("arm/speed");
  });

  it("puts a new lab in a new tab, unsaved and to be laid out", () => {
    const tab = savedTab();
    const tabs = [tab];

    const applied = applyLabUpdate(tabs, tab.id, { tab_id: null, name: "force", graph: after }, openLabOf(tab));

    expect(tabs).toHaveLength(2);
    expect(applied.activate).toBe(true);
    expect(applied.tab).toMatchObject({ name: "force", savedState: "", dirty: true, arrange: true });
    expect(tab.graph).toBe(before);
  });

  it("builds a new lab in the blank tab that is showing", () => {
    const blank = makeBlankLabTab();
    const tabs = [blank];

    const applied = applyLabUpdate(tabs, blank.id, { tab_id: null, name: "force", graph: after }, openLabOf(blank));

    expect(tabs).toHaveLength(1);
    expect(applied.tab.id).toBe(blank.id);
    expect(blank).toMatchObject({ name: "force", graph: after, dirty: true, arrange: true });
  });

  it("lays out a blank tab that was filled in place", () => {
    const blank = makeBlankLabTab();
    applyLabUpdate([blank], blank.id, { tab_id: blank.id, name: "", graph: after }, openLabOf(blank));
    expect(blank).toMatchObject({ savedState: "", dirty: true, arrange: true });
  });

  describe("a step that follows another of the same message", () => {
    const moved = graph(node(1, [300, 40]));
    const grown = graph(node(1), node(2, [50, 60]));

    it("takes over a tab whose nodes were only laid out again", () => {
      const tab = savedTab();
      const sent = { tab_id: tab.id, name: "speed", graph: before };
      tab.graph = moved;

      const applied = applyLabUpdate([tab], tab.id, { tab_id: tab.id, name: "speed", graph: grown }, sent, {
        name: "speed",
        arrange: false,
      });

      expect(applied.activate).toBe(false);
      expect(tab.graph).toEqual(graph(node(1, [300, 40]), node(2, [50, 60])));
    });

    it("lays the tab out again as it grows when it was built by the message", () => {
      const tab = savedTab();
      const sent = { tab_id: tab.id, name: "speed", graph: before };
      tab.graph = moved;

      applyLabUpdate([tab], tab.id, { tab_id: tab.id, name: "speed", graph: grown }, sent, {
        name: "speed",
        arrange: true,
      });

      expect(tab.graph).toBe(grown);
      expect(tab.arrange).toBe(true);
    });

    it("still opens a copy when the user changed what a node does", () => {
      const tab = savedTab();
      const sent = { tab_id: tab.id, name: "speed", graph: before };
      tab.graph = graph(node(1, [10, 20], { alpha: 0.5 }));
      const tabs = [tab];

      const applied = applyLabUpdate(tabs, tab.id, { tab_id: tab.id, name: "speed", graph: grown }, sent, {
        name: "speed",
        arrange: false,
      });

      expect(applied.activate).toBe(true);
      expect(tabs).toHaveLength(2);
    });

    it("takes the new name over only from the name the last step gave", () => {
      const tab = savedTab("force");
      const sent = { tab_id: tab.id, name: "force", graph: before };
      applyLabUpdate([tab], tab.id, { tab_id: tab.id, name: "speed", graph: grown }, sent, {
        name: "force",
        arrange: false,
      });
      expect(tab.name).toBe("speed");

      const renamed = savedTab("mine");
      applyLabUpdate(
        [renamed],
        renamed.id,
        { tab_id: renamed.id, name: "speed", graph: grown },
        { tab_id: renamed.id, name: "mine", graph: before },
        { name: "force", arrange: false },
      );
      expect(renamed.name).toBe("mine");
    });
  });

  it("opens a new tab when the tab it was for has been closed", () => {
    const tab = savedTab("other");
    const tabs = [tab];

    applyLabUpdate(tabs, tab.id, { tab_id: "gone", name: "speed", graph: after }, null);

    expect(tabs[1]).toMatchObject({ name: "speed", graph: after });
    expect(tab.graph).toBe(before);
  });
});

describe("reading and sending without a trial viewer", () => {
  beforeEach(() => localStorage.clear());

  it("reads the active tab from storage", () => {
    const tab = savedTab();
    persistLabTabs([makeBlankLabTab(), tab], tab.id);
    expect(readOpenLab()).toEqual({ tab_id: tab.id, name: "speed", graph: before });
  });

  it("writes the lab into the stored tabs and makes a new one active", () => {
    const tab = savedTab();
    persistLabTabs([tab], tab.id);

    const applied = sendLabUpdate({ tab_id: null, name: "force", graph: after }, readOpenLab());

    const stored = loadLabTabs();
    expect(stored.tabs.map((t) => t.name)).toEqual(["speed", "force"]);
    expect(stored.activeId).toBe(applied.tab_id);
    expect(applied).toEqual({ tab_id: stored.tabs[1]!.id, name: "force", graph: after });
  });

  it("keeps a single tab when none was stored", () => {
    sendLabUpdate({ tab_id: null, name: "force", graph: after }, readOpenLab());
    expect(loadLabTabs().tabs.map((t) => t.name)).toEqual(["force"]);
  });
});

describe("with a trial viewer listening", () => {
  const listeners: Array<[string, EventListener]> = [];
  function listen(type: string, handler: (event: Event) => void): void {
    window.addEventListener(type, handler);
    listeners.push([type, handler]);
  }
  afterEach(() => {
    for (const [type, handler] of listeners.splice(0)) window.removeEventListener(type, handler);
  });
  beforeEach(() => localStorage.clear());

  it("takes its tab from the viewer", () => {
    const lab = { tab_id: "live", name: "speed", graph: before };
    listen(LAB_READ_EVENT, (e) => ((e as CustomEvent<LabReadDetail>).detail.lab = lab));
    expect(readOpenLab()).toBe(lab);
  });

  it("leaves storage to the viewer", () => {
    const applied = { tab_id: "live", name: "force", graph: after };
    listen(LAB_UPDATE_EVENT, (e) => ((e as CustomEvent<LabUpdateDetail>).detail.applied = applied));

    expect(sendLabUpdate({ tab_id: null, name: "force", graph: after }, null)).toBe(applied);
    expect(localStorage.length).toBe(0);
  });

  it("says whether the lab could be opened", () => {
    const lab = { tab_id: "live", name: "speed", graph: before };
    expect(openLabInViewer(lab)).toBe(false);
    listen(LAB_OPEN_EVENT, (e) => e.preventDefault());
    expect(openLabInViewer(lab)).toBe(true);
  });
});
