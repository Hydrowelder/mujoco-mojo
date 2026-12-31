// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { afterEach, describe, expect, it, vi } from "vitest";
import {
  MAX_SIMILAR,
  meaningQuery,
  pickerItem,
  signalMeaning,
  signalsFingerprint,
  similarItems,
} from "./meaning";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("meaningQuery", () => {
  it("is the words of what was typed", () => {
    expect(meaningQuery("angular velocity")).toBe("angular velocity");
    expect(meaningQuery("  how   fast ")).toBe("how fast");
  });

  it("takes the regular expression characters out", () => {
    expect(meaningQuery("(xvelp|xvelr)")).toBe("xvelp xvelr");
    expect(meaningQuery("box1/.*vel")).toBe("box1 vel");
    expect(meaningQuery("^Bodies/box1/xpos:(x|y)$")).toBe("Bodies box1 xpos x y");
  });

  it("is empty for too little to mean anything", () => {
    expect(meaningQuery("")).toBe("");
    expect(meaningQuery("x")).toBe("");
    expect(meaningQuery(".*")).toBe("");
  });
});

describe("signalsFingerprint", () => {
  it("changes with the signals and with what is said of them", () => {
    const base = signalsFingerprint(["a", "b"], { a: { description: "one" } });

    expect(signalsFingerprint(["a", "b"], { a: { description: "one" } })).toBe(base);
    expect(signalsFingerprint(["a", "c"], { a: { description: "one" } })).not.toBe(base);
    expect(signalsFingerprint(["a", "b"], { a: { description: "two" } })).not.toBe(base);
    expect(signalsFingerprint(["a", "b", "c"], { a: { description: "one" } })).not.toBe(base);
  });
});

describe("pickerItem", () => {
  const listed = new Set(["Bodies/box1/xvelp:x", "Bodies/box1/quat"]);

  it("is the signal when the picker lists signals", () => {
    expect(pickerItem("Bodies/box1/xvelp:x", listed)).toBe("Bodies/box1/xvelp:x");
  });

  it("is the base when the picker lists bases", () => {
    expect(pickerItem("Bodies/box1/quat:w", listed)).toBe("Bodies/box1/quat");
  });

  it("is nothing for a signal the picker does not list", () => {
    expect(pickerItem("Bodies/box2/xvelp:x", listed)).toBeUndefined();
    expect(pickerItem("time", listed)).toBeUndefined();
  });
});

describe("similarItems", () => {
  const listed = new Set(["a", "b", "c", "d", "e", "f", "g", "h"]);

  it("leaves out what the picker does not list, and repeats", () => {
    expect(similarItems(["a", "zzz", "a", "b"], listed)).toEqual(["a", "b"]);
  });

  it("keeps the server's order and stops at the limit", () => {
    const names = ["h", "g", "f", "e", "d", "c", "b", "a"];

    expect(similarItems(names, listed)).toEqual(names.slice(0, MAX_SIMILAR));
    expect(similarItems(names, listed, 2)).toEqual(["h", "g"]);
  });
});

const reply = (body: unknown, status = 200) =>
  Promise.resolve({ ok: status < 400, status, json: () => Promise.resolve(body) });

// what the last request to the search route sent
function searchBody(fetch: { mock: { calls: unknown[][] } }): { key: string; q: string; only: string[] | null } {
  const call = fetch.mock.calls[fetch.mock.calls.length - 1] as [string, { method: string; body: string }];
  expect(call[0]).toBe("/search-offer/signals/search");
  expect(call[1].method).toBe("POST");
  return JSON.parse(call[1].body) as { key: string; q: string; only: string[] | null };
}

describe("signalMeaning", () => {
  it("gives the server the signals once, and again only when they change", async () => {
    const fetch = vi.fn(() => reply({ enabled: true, key: "k1", ready: false }));
    vi.stubGlobal("fetch", fetch);
    const meaning = signalMeaning();

    await meaning.register(["a"], {});
    await meaning.register(["a"], {});
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(meaning.enabled).toBe(true);

    await meaning.register(["a", "b"], {});
    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it("is off when the server says so, and asks for nothing", async () => {
    const fetch = vi.fn(() => reply({ enabled: false, key: "", ready: false }));
    vi.stubGlobal("fetch", fetch);
    const meaning = signalMeaning();

    await meaning.register(["a"], {});

    expect(meaning.enabled).toBe(false);
    expect(await meaning.search("velocity")).toBeNull();
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it("is off when the server cannot be reached", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(() => Promise.reject(new Error("down"))),
    );
    const meaning = signalMeaning();

    await meaning.register(["a"], {});

    expect(meaning.enabled).toBe(false);
  });

  it("searches by the key it was given", async () => {
    const fetch = vi
      .fn()
      .mockImplementationOnce(() => reply({ enabled: true, key: "k 1", ready: true }))
      .mockImplementationOnce(() => reply({ ready: true, names: ["a", "b"] }));
    vi.stubGlobal("fetch", fetch);
    const meaning = signalMeaning();
    await meaning.register(["a", "b"], {});

    expect(await meaning.search("how fast")).toEqual(["a", "b"]);
    expect(searchBody(fetch)).toEqual({ key: "k 1", q: "how fast", only: null });
  });

  it("tells the server what the picker lists", async () => {
    const fetch = vi
      .fn()
      .mockImplementationOnce(() => reply({ enabled: true, key: "k", ready: true }))
      .mockImplementationOnce(() => reply({ ready: true, names: [] }));
    vi.stubGlobal("fetch", fetch);
    const meaning = signalMeaning();
    await meaning.register(["a", "b", "c"], {});

    await meaning.search("velocity", { only: ["a", "b"] });

    expect(searchBody(fetch)).toEqual({ key: "k", q: "velocity", only: ["a", "b"] });
  });

  it("gives nothing while the signals are still being embedded", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockImplementationOnce(() => reply({ enabled: true, key: "k", ready: false }))
        .mockImplementationOnce(() => reply({ ready: false, names: [] })),
    );
    const meaning = signalMeaning();
    await meaning.register(["a"], {});

    expect(await meaning.search("velocity")).toBeNull();
  });

  it("gives the server the signals again when it has forgotten them", async () => {
    const fetch = vi
      .fn()
      .mockImplementationOnce(() => reply({ enabled: true, key: "old", ready: true }))
      .mockImplementationOnce(() => reply(null, 404))
      .mockImplementationOnce(() => reply({ enabled: true, key: "new", ready: true }))
      .mockImplementationOnce(() => reply({ ready: true, names: ["a"] }));
    vi.stubGlobal("fetch", fetch);
    const meaning = signalMeaning();
    await meaning.register(["a"], {});

    expect(await meaning.search("velocity")).toEqual(["a"]);
    expect(searchBody(fetch).key).toBe("new");
  });

  it("gives nothing when the search fails", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockImplementationOnce(() => reply({ enabled: true, key: "k", ready: true }))
        .mockImplementationOnce(() => Promise.reject(new Error("down"))),
    );
    const meaning = signalMeaning();
    await meaning.register(["a"], {});

    expect(await meaning.search("velocity")).toBeNull();
  });
});
