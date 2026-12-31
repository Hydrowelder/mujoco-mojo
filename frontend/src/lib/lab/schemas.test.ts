// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  copyName,
  tabLabel,
  evictLabData,
  evictedPlottedColumns,
  isReusableLabTab,
  labMatches,
  followRewrites,
  labSaveUrl,
  labTabFor,
  labUrl,
  reloadLabTab,
  tabsChangedElsewhere,
  legacyLabTabs,
  makeBlankLabTab,
  circularSignals,
  missingSignals,
  placeLabTab,
  resolveLabSchemas,
  staleLabs,
  type LabSchema,
  type LabTab,
  type RawLabSchema,
} from "./schemas";

const raw = (name: string, ins: string[], outs: string[], over: Partial<RawLabSchema> = {}): RawLabSchema => ({
  name,
  signal_in_columns: ins,
  outputs: outs,
  modified: 1,
  is_template: false,
  template_inputs: [],
  template_outputs: [],
  ...over,
});

const schema = (name: string, ins: string[]): LabSchema => ({
  ...raw(name, ins, ["o"]),
  valid: true,
  missing: [],
  circular: [],
});

const tab = (over: Partial<LabTab> = {}): LabTab => ({
  id: "t1",
  name: "",
  graph: null,
  savedState: null,
  dirty: false,
  viewport: null,
  ...over,
});

beforeEach(() => {
  localStorage.clear();
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("labUrl", () => {
  it("is the lab route plus the encoded name", () => {
    expect(labUrl("raw")).toBe("/mosaic/api/lab/raw");
    expect(labUrl("my lab/sub#1")).toBe("/mosaic/api/lab/my%20lab/sub%231");
  });
});

describe("labMatches", () => {
  it("finds a lab by its name or by anything its notes say, in any case", () => {
    const lab = { name: "box/speed", notes: ["Smoothed to hide the solver's jitter"] };

    expect(labMatches(lab, "SPEED")).toBe(true);
    expect(labMatches(lab, "jitter")).toBe(true);
    expect(labMatches(lab, "torque")).toBe(false);
    expect(labMatches({ name: "plain" }, "jitter")).toBe(false);
  });
});

describe("resolveLabSchemas", () => {
  const COLUMNS = ["time", "body:x", "body:y"];
  const byName = (r: ReturnType<typeof resolveLabSchemas>) => Object.fromEntries(r.schemas.map((s) => [s.name, s]));

  it("marks a lab valid when the trial has all of its inputs", () => {
    const r = resolveLabSchemas([raw("a", ["body:x", "time"], ["o"])], COLUMNS);
    expect(r.schemas[0]).toMatchObject({ name: "a", valid: true, missing: [] });
  });

  it("lists the inputs the trial lacks as missing, and marks the lab invalid", () => {
    const r = resolveLabSchemas([raw("a", ["body:x", "nope", "also"], ["o"])], COLUMNS);
    expect(r.schemas[0]).toMatchObject({ valid: false, missing: ["also", "nope"] });
  });

  it("treats a lab with no inputs as valid", () => {
    expect(resolveLabSchemas([raw("a", [], ["o"])], COLUMNS).schemas[0]).toMatchObject({ valid: true, missing: [] });
  });

  it("sorts and de-duplicates inputs and outputs", () => {
    const [a] = resolveLabSchemas([raw("a", ["time", "body:x", "time"], ["z", "y", "z"])], COLUMNS).schemas;
    expect(a!.signal_in_columns).toEqual(["body:x", "time"]);
    expect(a!.outputs).toEqual(["y", "z"]);
  });

  it("fills in the template fields a server may leave out", () => {
    const bare = { name: "a", signal_in_columns: [], outputs: [], modified: 1 } as unknown as RawLabSchema;
    expect(resolveLabSchemas([bare], COLUMNS).schemas[0]).toMatchObject({
      is_template: false,
      template_inputs: [],
      template_outputs: [],
    });
  });

  it("keeps a template's own fields and the lab's other fields", () => {
    const t = raw("a", [], [], { is_template: true, template_inputs: ["i"], template_outputs: ["o"], modified: 7 });
    expect(resolveLabSchemas([t], COLUMNS).schemas[0]).toMatchObject({
      is_template: true,
      template_inputs: ["i"],
      template_outputs: ["o"],
      modified: 7,
    });
  });

  it("makes a lab's outputs available to labs that read them", () => {
    const r = resolveLabSchemas(
      [raw("a", ["body:x"], ["out"]), raw("b", ["Lab/a/out"], ["y"])],
      COLUMNS,
    );
    expect(byName(r)["b"]).toMatchObject({ valid: true, missing: [] });
    expect(r.columns).toContain("Lab/a/out");
    expect(r.columns).toContain("Lab/b/y");
  });

  it("resolves a chain whatever order the labs come in", () => {
    const labs = [
      raw("c", ["Lab/b/y"], ["z"]),
      raw("b", ["Lab/a/out"], ["y"]),
      raw("a", ["body:x"], ["out"]),
    ];
    for (const order of [labs, [...labs].reverse()]) {
      const r = resolveLabSchemas(order, COLUMNS);
      expect(r.schemas.every((s) => s.valid)).toBe(true);
    }
  });

  it("keeps the order the server gave the labs in", () => {
    const r = resolveLabSchemas([raw("z", [], ["o"]), raw("a", [], ["o"])], COLUMNS);
    expect(r.schemas.map((s) => s.name)).toEqual(["z", "a"]);
  });

  it("leaves a lab invalid when it depends on one that is invalid, and says what is missing", () => {
    const r = resolveLabSchemas(
      [raw("bad", ["nope"], ["o"]), raw("child", ["Lab/bad/o", "body:x"], ["y"])],
      COLUMNS,
    );
    expect(byName(r)["bad"]!.valid).toBe(false);
    expect(byName(r)["child"]).toMatchObject({ valid: false, missing: ["Lab/bad/o"] });
  });

  it("never validates labs that depend on each other in a cycle, or on themselves", () => {
    const r = resolveLabSchemas(
      [raw("a", ["Lab/b/o"], ["o"]), raw("b", ["Lab/a/o"], ["o"]), raw("self", ["Lab/self/o"], ["o"])],
      COLUMNS,
    );
    expect(r.schemas.map((s) => s.valid)).toEqual([false, false, false]);
  });

  it("supports lab names with folders", () => {
    const r = resolveLabSchemas([raw("team/a", ["body:x"], ["out"]), raw("team/b", ["Lab/team/a/out"], ["y"])], COLUMNS);
    expect(r.schemas.every((s) => s.valid)).toBe(true);
    expect(r.columns).toContain("Lab/team/a/out");
  });

  it("rebuilds the lab columns from scratch, dropping those of labs that are gone", () => {
    const r = resolveLabSchemas([raw("a", [], ["out"])], [...COLUMNS, "Lab/deleted/old"]);
    expect(r.columns).not.toContain("Lab/deleted/old");
    expect(r.columns).toContain("Lab/a/out");
  });

  it("does not trust old lab columns to satisfy a lab's inputs", () => {
    const r = resolveLabSchemas([raw("b", ["Lab/a/out"], ["y"])], [...COLUMNS, "Lab/a/out"]);
    expect(r.schemas[0]!.valid).toBe(false);
  });

  it("returns the trial's columns sorted, with the lab outputs added", () => {
    const r = resolveLabSchemas([raw("a", [], ["out"])], ["time", "body:y", "body:x"]);
    expect(r.columns).toEqual(["Lab/a/out", "body:x", "body:y", "time"]);
  });

  it("returns just the trial's columns, sorted, when there are no labs", () => {
    expect(resolveLabSchemas([], ["time", "a"])).toEqual({ schemas: [], columns: ["a", "time"] });
  });
});

describe("circular labs", () => {
  const resolve = (...labs: RawLabSchema[]) => {
    const { schemas } = resolveLabSchemas(labs, ["x"]);
    return Object.fromEntries(schemas.map((s) => [s.name, s]));
  };

  it("marks a loop and what reads it, and not a lab broken for another reason", () => {
    const found = resolve(
      raw("a", ["Lab/b/o"], ["o"]),
      raw("b", ["Lab/a/o"], ["o"]),
      raw("reader", ["Lab/a/o", "gone"], ["o"]),
      raw("base", ["gone"], ["o"]),
      raw("top", ["Lab/base/o"], ["o"]),
      raw("self", ["Lab/self/o"], ["o"]),
      raw("orphan", ["Lab/deleted/o"], ["o"]),
    );
    expect(found.a?.circular).toEqual(["Lab/b/o"]);
    expect(found.b?.circular).toEqual(["Lab/a/o"]);
    expect(found.reader?.circular).toEqual(["Lab/a/o"]);
    expect(found.self?.circular).toEqual(["Lab/self/o"]);
    expect(found.top).toMatchObject({ valid: false, circular: [] });
    expect(found.orphan).toMatchObject({ valid: false, circular: [] });
  });

  it("runs a chain listed from its far end, however long", () => {
    const chain = Array.from({ length: 20000 }, (_, i) => raw(`l${i}`, [i ? `Lab/l${i - 1}/o` : "x"], ["o"]));
    const { schemas } = resolveLabSchemas(chain.reverse(), ["x"]);
    expect(schemas.every((s) => s.valid)).toBe(true);
  });

  it("finds what an unsaved graph reads from a loop or from itself", () => {
    const schemas = [
      { name: "a", circular: ["Lab/b/o"] },
      { name: "base", circular: [] },
    ];
    const missing = ["Lab/a/o", "Lab/base/o", "Lab/mine/o", "gone"];
    expect(circularSignals(missing, schemas, "mine")).toEqual(["Lab/a/o", "Lab/mine/o"]);
  });
});

describe("missingSignals", () => {
  const node = (type: string, column?: string) => ({ type, properties: { column } });
  const graph = {
    nodes: [
      node("Signal/signal_in", "gone"),
      node("Signal/signal_in", "a"),
      node("Signal/signal_in", "gone"),
      node("Signal/signal_in", ""),
      node("Smoothing/low_pass", "other"),
    ],
  };

  it("lists each column a Signal In reads that the trial lacks, once", () => {
    expect(missingSignals(graph, ["a"])).toEqual(["gone"]);
  });

  it("leaves out a signal that only an Inspector reads, however far off", () => {
    const wired = {
      nodes: [
        { id: 1, type: "Signal/signal_in", properties: { column: "shown" } },
        { id: 2, type: "Smoothing/low_pass" },
        { id: 3, type: "Display/inspector" },
        { id: 4, type: "Signal/signal_in", properties: { column: "used" } },
        { id: 5, type: "Signal/signal_out" },
      ],
      links: [
        [1, 1, 0, 2, 0, "signal"],
        [2, 2, 0, 3, 1, "signal"],
        [3, 4, 0, 3, 2, "signal"],
        [4, 4, 0, 5, 0, "signal"],
      ],
    };
    expect(missingSignals(wired, ["a"])).toEqual(["used"]);
  });

  it("finds nothing before the columns are known, or with no graph", () => {
    expect(missingSignals(graph, [])).toEqual([]);
    expect(missingSignals(null, ["a"])).toEqual([]);
  });
});

describe("makeBlankLabTab", () => {
  it("is untitled, empty and clean", () => {
    expect(makeBlankLabTab()).toMatchObject({
      name: "",
      graph: null,
      savedState: null,
      viewport: null,
      dirty: false,
    });
    expect(makeBlankLabTab().id).toMatch(/^t[0-9a-z]+$/);
  });
});

describe("legacyLabTabs", () => {
  it("is one blank tab when nothing was saved", () => {
    const { tabs, activeId } = legacyLabTabs();
    expect(tabs).toHaveLength(1);
    expect(tabs[0]).toMatchObject({ name: "", graph: null, savedState: null, dirty: false, viewport: null });
    expect(activeId).toBe(tabs[0]!.id);
  });

  it("restores the single lab a page from before tabs left behind", () => {
    localStorage.setItem("mojo:lab:name", "old lab");
    localStorage.setItem("mojo:lab:draft", '{"nodes":[1,2]}');
    const { tabs } = legacyLabTabs();
    expect(tabs[0]).toMatchObject({ name: "old lab", graph: { nodes: [1, 2] } });
  });

  it("takes the name or the draft alone", () => {
    localStorage.setItem("mojo:lab:name", "just a name");
    expect(legacyLabTabs().tabs[0]).toMatchObject({ name: "just a name", graph: null });
    localStorage.clear();
    localStorage.setItem("mojo:lab:draft", '{"x":1}');
    expect(legacyLabTabs().tabs[0]).toMatchObject({ name: "", graph: { x: 1 } });
  });

  it("ignores a draft that is not JSON, or empty", () => {
    localStorage.setItem("mojo:lab:draft", "{broken");
    expect(legacyLabTabs().tabs[0]!.graph).toBeNull();
    localStorage.setItem("mojo:lab:draft", "");
    expect(legacyLabTabs().tabs[0]!.graph).toBeNull();
  });
});

describe("tabLabel", () => {
  it("is the lab's own name", () => {
    expect(tabLabel("arm/speed", ["arm/speed", "leg/pos", ""])).toBe("speed");
    expect(tabLabel("arm/speed", ["arm/speed", "arm/speed"])).toBe("speed");
  });

  it("has the folders when two open labs share a name", () => {
    const open = ["arm/speed", "leg/speed", "speed"];
    expect(open.map((name) => tabLabel(name, open))).toEqual(open);
  });
});

describe("copyName", () => {
  it("is the first free name beside the lab", () => {
    expect(copyName("arm/speed", ["arm/speed"])).toBe("arm/speed_copy");
    expect(copyName("speed", ["speed", "speed_copy", "speed_copy_2"])).toBe("speed_copy_3");
  });

  it("cuts a long name so the suffix survives", () => {
    const long = `arm/${"a".repeat(64)}`;
    expect(copyName(long, [long])).toBe(`arm/${"a".repeat(59)}_copy`);
  });
});

describe("labTabFor", () => {
  it("is a clean tab holding the lab as loaded", () => {
    const graph = { nodes: [] };
    const t = labTabFor("alpha", graph);
    expect(t).toMatchObject({ name: "alpha", savedAs: "alpha", savedState: null, viewport: null, dirty: false });
    expect(t.graph).toBe(graph);
    expect(t.id).toMatch(/^t[0-9a-z]+$/);
  });
});

describe("labSaveUrl", () => {
  it("asks for a new lab anywhere the tab does not already hold", () => {
    expect(labSaveUrl("b", "a", "r1")).toBe("/mosaic/api/lab/b?create=true");
    expect(labSaveUrl("b")).toBe("/mosaic/api/lab/b?create=true");
  });

  it("saves over its own lab only as last seen", () => {
    expect(labSaveUrl("a", "a", "r1")).toBe("/mosaic/api/lab/a?expect=r1");
    expect(labSaveUrl("a", "a")).toBe("/mosaic/api/lab/a");
  });
});

describe("labs changed somewhere else", () => {
  const saved = (name: string, revision: string): LabSchema => ({ ...schema(name, []), revision });

  it("are the tabs whose lab is at another revision", () => {
    const tabs = [
      tab({ id: "same", savedAs: "a", revision: "1" }),
      tab({ id: "changed", savedAs: "b", revision: "1" }),
      tab({ id: "changedAndEdited", savedAs: "b", revision: "1", dirty: true }),
      tab({ id: "gone", savedAs: "c", revision: "1" }),
      tab({ id: "neverSaved" }),
      tab({ id: "unknown", savedAs: "b" }),
      tab({ id: "unknownAndEdited", savedAs: "b", dirty: true }),
    ];
    const found = tabsChangedElsewhere(tabs, [saved("a", "1"), saved("b", "2")]);
    expect(found.map((t) => t.id)).toEqual(["changed", "changedAndEdited", "unknown"]);
  });

  it("are read into a clean tab", () => {
    const t = tab({ savedState: "{}", dirty: true, revision: "1" });
    const graph = { nodes: [] };
    reloadLabTab(t, graph, "2");
    expect(t).toMatchObject({ graph, revision: "2", savedState: null, dirty: false });
  });

  it("leave a tab in step with a lab a move rewrote", () => {
    const tabs = [
      tab({ savedAs: "a", revision: "1" }),
      tab({ savedAs: "a", revision: "0" }),
      tab({ savedAs: "b", revision: "1" }),
    ];
    followRewrites(tabs, { a: ["1", "2"] });
    expect(tabs.map((t) => t.revision)).toEqual(["2", "0", "1"]);
  });
});

describe("isReusableLabTab", () => {
  it("is true for an untitled tab with no unsaved changes", () => {
    expect(isReusableLabTab(tab({ name: "", dirty: false }))).toBe(true);
  });

  it("is false once the tab has a name or unsaved changes", () => {
    expect(isReusableLabTab(tab({ name: "alpha", dirty: false }))).toBe(false);
    expect(isReusableLabTab(tab({ name: "", dirty: true }))).toBe(false);
    expect(isReusableLabTab(tab({ name: "alpha", dirty: true }))).toBe(false);
  });
});

describe("placeLabTab", () => {
  const kept = tab({ id: "a", name: "kept" });
  const peeked = tab({ id: "b", name: "peeked", preview: true });
  const blank = tab({ id: "c" });
  const opened = tab({ id: "d", name: "opened", preview: true });
  const ids = (tabs: LabTab[]) => tabs.map((t) => t.id);

  it("takes the place of the previewed tab, whichever tab is showing", () => {
    expect(ids(placeLabTab([peeked, kept], "a", opened))).toEqual(["d", "a"]);
  });

  it("fills a blank tab that is showing before that", () => {
    expect(ids(placeLabTab([peeked, blank], "c", opened))).toEqual(["b", "d"]);
  });

  it("is added at the end when there is neither", () => {
    expect(ids(placeLabTab([kept, blank], "a", opened))).toEqual(["a", "c", "d"]);
  });
});

describe("staleLabs", () => {
  it("is the saved lab itself when nothing reads it", () => {
    expect([...staleLabs([schema("a", ["body:x"]), schema("b", ["body:y"])], "a")]).toEqual(["a"]);
  });

  it("includes the labs that read the saved lab's outputs", () => {
    const labs = [schema("a", ["body:x"]), schema("b", ["Lab/a/o"]), schema("c", ["body:y"])];
    expect([...staleLabs(labs, "a")].sort()).toEqual(["a", "b"]);
  });

  it("includes labs that read it indirectly, in any listing order", () => {
    const labs = [schema("d", ["Lab/c/o"]), schema("c", ["Lab/b/o"]), schema("b", ["Lab/a/o"]), schema("a", [])];
    expect([...staleLabs(labs, "a")].sort()).toEqual(["a", "b", "c", "d"]);
    expect([...staleLabs([...labs].reverse(), "a")].sort()).toEqual(["a", "b", "c", "d"]);
  });

  it("does not go back up the chain", () => {
    const labs = [schema("a", []), schema("b", ["Lab/a/o"]), schema("c", ["Lab/b/o"])];
    expect([...staleLabs(labs, "b")].sort()).toEqual(["b", "c"]);
  });

  it("is finished when labs read each other in a cycle", () => {
    const labs = [schema("a", ["Lab/b/o"]), schema("b", ["Lab/a/o"])];
    expect([...staleLabs(labs, "a")].sort()).toEqual(["a", "b"]);
  });

  it("includes the saved lab even when it is not in the list yet", () => {
    expect([...staleLabs([schema("a", [])], "new")]).toEqual(["new"]);
  });

  it("lists a lab once however many ways it reads the saved lab", () => {
    const labs = [schema("a", []), schema("b", ["Lab/a/o", "Lab/a/p"])];
    expect([...staleLabs(labs, "a")].sort()).toEqual(["a", "b"]);
  });

  it("splits a folder lab's name from its output at the last slash", () => {
    const labs = [schema("team/a", []), schema("b", ["Lab/team/a/o"])];
    expect([...staleLabs(labs, "team/a")].sort()).toEqual(["b", "team/a"]);
  });

  it("ignores a lab column with no output part", () => {
    const labs = [schema("a", []), schema("b", ["Lab/a"])];
    expect([...staleLabs(labs, "a")]).toEqual(["a"]);
  });

  it("does not mistake a trial column with slashes for a lab output", () => {
    // 'robot/arm/hand:x' minus its first four characters would read as a lab named 't/arm'
    const labs = [schema("t/arm", []), schema("reader", ["robot/arm/hand:x"])];
    expect([...staleLabs(labs, "t/arm")]).toEqual(["t/arm"]);
  });
});

describe("evictLabData", () => {
  const data = () => ({
    time: [0],
    "Lab/a/o": [1],
    "Lab/a/p": [2],
    "Lab/b/o": [3],
    "Lab/ab/o": [4],
    "body:x": [5],
  });

  it("drops the outputs of the given labs and keeps everything else", () => {
    const r = evictLabData(data(), new Set(["a"]));
    expect(r.evicted).toBe(true);
    expect(Object.keys(r.data).sort()).toEqual(["Lab/ab/o", "Lab/b/o", "body:x", "time"]);
  });

  it("does not drop a lab whose name only starts the same", () => {
    expect(Object.keys(evictLabData(data(), new Set(["a"])).data)).toContain("Lab/ab/o");
  });

  it("drops several labs at once", () => {
    expect(Object.keys(evictLabData(data(), new Set(["a", "b"])).data).sort()).toEqual(["Lab/ab/o", "body:x", "time"]);
  });

  it("reports nothing evicted when the labs have no cached outputs", () => {
    const r = evictLabData(data(), new Set(["nothing"]));
    expect(r.evicted).toBe(false);
    expect(r.data).toEqual(data());
  });

  it("does not change the cache it was given", () => {
    const d = data();
    evictLabData(d, new Set(["a"]));
    expect(d).toEqual(data());
  });

  it("works on an empty cache", () => {
    expect(evictLabData(null, new Set(["a"]))).toEqual({ data: {}, evicted: false });
  });
});

describe("evictedPlottedColumns", () => {
  const labs = new Set(["a", "b"]);

  it("is the plotted columns of those labs that are no longer cached", () => {
    expect(evictedPlottedColumns(["Lab/a/o", "body:x"], "time", labs, { time: [0], "body:x": [1] })).toEqual(["Lab/a/o"]);
  });

  it("leaves out the ones still cached", () => {
    expect(evictedPlottedColumns(["Lab/a/o", "Lab/b/o"], "time", labs, { "Lab/b/o": [1] })).toEqual(["Lab/a/o"]);
  });

  it("leaves out columns of labs that did not change", () => {
    expect(evictedPlottedColumns(["Lab/c/o"], "time", labs, {})).toEqual([]);
  });

  it("does not match a lab whose name only starts the same", () => {
    expect(evictedPlottedColumns(["Lab/ab/o", "Lab/abc/o"], "time", new Set(["a"]), {})).toEqual([]);
  });

  it("lists the y-axes first, then the x-axis", () => {
    expect(evictedPlottedColumns(["Lab/a/y"], "Lab/b/x", labs, {})).toEqual(["Lab/a/y", "Lab/b/x"]);
  });

  it("skips an x-axis with no column, and ignores trial columns", () => {
    expect(evictedPlottedColumns(["body:x"], "", labs, {})).toEqual([]);
  });

  it("treats a missing cache as empty", () => {
    expect(evictedPlottedColumns(["Lab/a/o"], "time", labs, null)).toEqual(["Lab/a/o"]);
  });
});
