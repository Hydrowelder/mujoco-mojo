// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  fetchVariables,
  labVariable,
  labVariableMap,
  labVariablePicker,
  registerVariables,
  searchVariables,
} from "./variables";
import { MEANING_DEBOUNCE_MS } from "../../trial/signals/meaning";

const value = (name: string, extra: { value?: number; unit?: string; description?: string } = {}) => ({
  name,
  value: extra.value ?? 1,
  unit: extra.unit ?? null,
  description: extra.description ?? "",
});

const FOUND = [
  value("Metric/speed", { value: 2.547526505, unit: "m/s", description: "How fast they part" }),
  value("Named/mass", { unit: "kg" }),
  value("Trial/number", { value: 7 }),
];

afterEach(() => vi.unstubAllGlobals());

describe("labVariable", () => {
  it("splits the name and writes the value with its unit", () => {
    expect(labVariable(FOUND[0]!)).toMatchObject({ group: "Metric", label: "speed", text: "2.54753 m/s" });
    expect(labVariable(value("Named/ratio", { value: 0.5, unit: "dimensionless" })).text).toBe("0.5");
  });
});

describe("searchVariables", () => {
  const all = labVariableMap(FOUND).values();
  const names = [...all];
  const found = (query: string): string[] => searchVariables(names, query).map((v) => v.name);

  it("lists the trial number first, then named values and metrics", () => {
    expect(found("")).toEqual(["Trial/number", "Named/mass", "Metric/speed"]);
  });

  it("matches every word in the name or the description", () => {
    expect(found("metric part")).toEqual(["Metric/speed"]);
    expect(found("mass part")).toEqual([]);
  });
});

describe("fetchVariables", () => {
  it("gives the trial's values by name, or null when the server has none to give", async () => {
    const fetch = vi.fn().mockResolvedValueOnce(Response.json(FOUND)).mockResolvedValueOnce(new Response("", { status: 404 }));
    vi.stubGlobal("fetch", fetch);

    expect((await fetchVariables("trial_00"))?.get("Trial/number")?.value).toBe(7);
    expect(await fetchVariables("trial_00")).toBeNull();
    expect(fetch).toHaveBeenCalledWith("/mosaic/trial_00/variables");
  });
});

describe("RAG search", () => {
  it("registers the values, then lists what the server finds for the text", async () => {
    vi.useFakeTimers();
    const fetch = vi.fn((url: string) =>
      Promise.resolve(
        url === "/search-offer/signals"
          ? Response.json({ enabled: true, key: "k", ready: true })
          : Response.json({ ready: true, names: ["Named/mass", "Named/gone"] }),
      ),
    );
    vi.stubGlobal("fetch", fetch);
    window.mojoLabVariables = labVariableMap(FOUND);
    await registerVariables(window.mojoLabVariables);
    const picker = Object.assign(labVariablePicker(), { $refs: {}, $nextTick: () => Promise.resolve() });
    picker.show(3);

    picker.query = "weight";
    picker.search();
    await vi.advanceTimersByTimeAsync(MEANING_DEBOUNCE_MS);

    expect(picker.entries).toEqual([]);
    expect(picker.similar.map((v) => v.name)).toEqual(["Named/mass"]);
    vi.useRealTimers();
  });
});

describe("labVariablePicker", () => {
  it("sets the node that asked, once", () => {
    const select = vi.fn();
    window.mojoLabSelectNodeVariable = select;
    window.mojoLabVariables = labVariableMap(FOUND);
    const picker = Object.assign(labVariablePicker(), { $refs: {}, $nextTick: () => Promise.resolve() });
    picker.init();

    picker.show(3);
    picker.query = "mass";
    picker.choose(picker.entries[0]);
    picker.choose(picker.entries[0]);

    expect(select).toHaveBeenCalledExactlyOnceWith(3, "Named/mass");
    expect(window.mojoLabCloseVariables?.()).toBe(false);
  });
});
