// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom

import { beforeEach, describe, expect, it } from "vitest";

import {
  canMoveLab,
  labList,
  loadLabListOpen,
  movedFolderState,
  movedMessage,
  renamedMessage,
  renameLabRefs,
  renameLabTab,
  trashTimeLeft,
  renamePlotTab,
  saveLabListOpen,
  tipPlace,
} from "./list";
import { LAB_LIST_WIDTH } from "../../shell/sidebar-width";

const variable = () => document.documentElement.style.getPropertyValue("--lab-list-width");

beforeEach(() => {
  localStorage.clear();
  document.documentElement.removeAttribute("style");
  window.innerWidth = 1600;
});

describe("dragging a saved lab", () => {
  it("moves it only somewhere else, and never a folder into itself", () => {
    const lab = { path: "arm/tip", folder: false };
    expect(canMoveLab(lab, "arm")).toBe(false);
    expect(canMoveLab(lab, "")).toBe(true);
    expect(canMoveLab(lab, "leg")).toBe(true);
    const folder = { path: "arm", folder: true };
    expect(canMoveLab(folder, "arm")).toBe(false);
    expect(canMoveLab(folder, "arm/old")).toBe(false);
    expect(canMoveLab(folder, "")).toBe(false);
    expect(canMoveLab(folder, "army")).toBe(true);
  });
});

describe("following a moved lab", () => {
  const moved = { speed: "arm/speed" };

  it("renames its signals, as keys and as values, and only its own", () => {
    const config = { yAxes: { "Lab/speed/out": {}, "Lab/speedy/out": {} }, xAxis: { col: "Lab/speed/out" } };
    expect(renameLabRefs(config, moved)).toEqual({
      yAxes: { "Lab/arm/speed/out": {}, "Lab/speedy/out": {} },
      xAxis: { col: "Lab/arm/speed/out" },
    });
  });

  it("renames the template a node was picked from", () => {
    const graph = { nodes: [{ type: "Template/template_ref", properties: { name: "speed" }, widgets_values: ["speed"] }] };
    expect(renameLabRefs(graph, moved).nodes[0]).toMatchObject({
      properties: { name: "arm/speed" },
      widgets_values: ["arm/speed"],
    });
  });

  it("leaves what does not refer to it as the same object", () => {
    const graph = { nodes: [{ type: "Signal/signal_in", properties: { column: "time", name: "speed" } }] };
    expect(renameLabRefs(graph, moved)).toBe(graph);
  });

  it("keeps an unchanged lab tab unchanged", () => {
    const graph = { nodes: [{ properties: { column: "Lab/speed/out" } }] };
    const tab = { name: "speed", graph, savedState: JSON.stringify(graph) };
    renameLabTab(tab, moved);
    expect(tab.name).toBe("arm/speed");
    expect(tab.savedState).toBe(JSON.stringify(tab.graph));
  });

  it("still saves a moved lab's tab over it", () => {
    const tab = { name: "speed", savedAs: "speed", graph: null, savedState: null };
    renameLabTab(tab, moved);
    expect(tab.savedAs).toBe("arm/speed");
  });

  it("carries a plot tab and its history along", () => {
    const config = { yAxes: { "Lab/speed/out": {} } };
    const tab = {
      config,
      filterFingerprints: { "Lab/speed/out": "[]" },
      historyStack: [JSON.stringify(config)],
      savedSnapshot: JSON.stringify(config),
    };
    renamePlotTab(tab, moved);
    expect(tab.filterFingerprints).toEqual({ "Lab/arm/speed/out": "[]" });
    expect(tab.historyStack[0]).toBe(JSON.stringify(tab.config));
    expect(tab.savedSnapshot).toBe(JSON.stringify(tab.config));
  });

  it("says what moved and what was updated with it", () => {
    expect(movedMessage(moved, "arm", [], [])).toBe('Moved "speed" to "arm"');
    expect(movedMessage({ a: "x/a", b: "x/b" }, "x", ["c"], ["p", "q"])).toBe(
      'Moved 2 labs to "x". Updated 1 lab and 2 profiles that referred to them',
    );
    expect(movedMessage({}, "", [], [])).toBe("Moved the folder to the top");
  });

  it("says what was renamed", () => {
    expect(renamedMessage("a", "b", { a: "b" }, [], ["p"])).toBe('Renamed "a" to "b". Updated 1 profile that referred to it');
    expect(renamedMessage("arm", "leg", {}, [], [])).toBe('Renamed "arm" to "leg"');
  });

  it("keeps a moved folder, and those in it, as open or shut as it was", () => {
    const collapsed = { a: true, "a/b": false, ab: true };

    expect(movedFolderState(collapsed, "a", "x/y")).toEqual({ "x/y": true, "x/y/b": false, ab: true });
  });
});

describe("a row's tooltip", () => {
  it("opens toward the room there is", () => {
    expect(tipPlace({ top: 100, right: 280, bottom: 130 }, 800)).toBe("left: 288px; top: 100px");
    expect(tipPlace({ top: 700, right: 280, bottom: 730 }, 800)).toBe("left: 288px; bottom: 70px");
  });
});

describe("the saved labs sidebar", () => {
  it("is shown until the user hides it, and stays as it was left", () => {
    expect(loadLabListOpen()).toBe(true);
    saveLabListOpen(false);
    expect(loadLabListOpen()).toBe(false);
    saveLabListOpen(true);
    expect(loadLabListOpen()).toBe(true);
  });

  it("starts at the width it was last given", () => {
    localStorage.setItem(LAB_LIST_WIDTH.key, "320");
    labList().init();
    expect(variable()).toBe("320px");
  });

  it("is moved by the arrow keys within its limits, and a double click puts the default back", () => {
    const list = labList();
    list.nudgeWidth(1, 300);
    expect(variable()).toBe("316px");
    list.nudgeWidth(-1, 300);
    list.nudgeWidth(-1, 300);
    expect(localStorage.getItem(LAB_LIST_WIDTH.key)).toBe("284");
    list._setWidth(10);
    expect(variable()).toBe("200px");
    list.resetWidth();
    expect(variable()).toBe("");
    expect(localStorage.getItem(LAB_LIST_WIDTH.key)).toBeNull();
  });
});

describe("trashTimeLeft", () => {
  const day = 24 * 60 * 60 * 1000;

  it("counts the days a deleted lab has left, never fewer than one", () => {
    expect(trashTimeLeft(0, 0)).toBe("7 days left");
    expect(trashTimeLeft(0, 5.5 * day)).toBe("2 days left");
    expect(trashTimeLeft(0, 6.5 * day)).toBe("1 day left");
    expect(trashTimeLeft(0, 7 * day)).toBe("1 day left");
  });
});
