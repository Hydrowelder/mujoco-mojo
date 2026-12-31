// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { indexProgress, percentDone, POLL_MS, searchLabel, searchStatus, STATUS_POLL_MS } from "./index-progress";

const half = { stage: "Indexing the docs", done: 5, total: 10, left: "about 40s left" };

const replying = (body: unknown, ok = true) => vi.fn(() => Promise.resolve({ ok, json: () => Promise.resolve(body) }));

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("percentDone", () => {
  it("is unknown without a total", () => {
    expect(percentDone(null)).toBeNull();
    expect(percentDone({ stage: "Getting ready to index", done: 0, total: 0, left: "" })).toBeNull();
  });

  it("rounds down, so only a finished stage reads 100", () => {
    expect(percentDone({ ...half, done: 999, total: 1000 })).toBe(99);
  });
});

describe("indexProgress", () => {
  it("says as much of the percent and time left as it knows", () => {
    const bar = indexProgress();
    expect(bar.detail).toBe("");

    bar.latest = half;
    expect(bar.detail).toBe("50%, about 40s left");

    bar.latest = { ...half, left: "" };
    expect(bar.detail).toBe("50%");
  });

  it("asks nothing while the window is closed", async () => {
    const fetch = replying(half);
    vi.stubGlobal("fetch", fetch);

    indexProgress().follow(false);
    await vi.advanceTimersByTimeAsync(POLL_MS * 3);

    expect(fetch).not.toHaveBeenCalled();
  });

  it("keeps asking while it is open, and stops once it is closed", async () => {
    const fetch = replying(half);
    vi.stubGlobal("fetch", fetch);
    const bar = indexProgress();

    bar.follow(true);
    await vi.advanceTimersByTimeAsync(POLL_MS);
    expect(fetch).toHaveBeenCalledTimes(2);
    expect(bar.percent).toBe(50);

    bar.destroy();
    await vi.advanceTimersByTimeAsync(POLL_MS * 3);
    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it("starts one round of asking however often it is told the window is open", async () => {
    const fetch = replying(half);
    vi.stubGlobal("fetch", fetch);
    const bar = indexProgress();

    bar.follow(true);
    bar.follow(true);
    bar.follow(false);
    bar.follow(true);
    await vi.advanceTimersByTimeAsync(POLL_MS);

    // one for each time it was opened, then one more from the round that is still on
    expect(fetch).toHaveBeenCalledTimes(3);
  });

  it.each([
    ["nothing is indexing", replying(null)],
    ["the server refuses", replying({ detail: "no" }, false)],
    ["the server is gone", vi.fn(() => Promise.reject(new Error("offline")))],
  ])("shows no bar when %s", async (_, fetch) => {
    vi.stubGlobal("fetch", fetch);
    const bar = indexProgress();
    bar.latest = half;

    bar.follow(true);
    await vi.advanceTimersByTimeAsync(0);

    expect(bar.latest).toBeNull();
  });
});

describe("searchStatus", () => {
  it("asks how searches work, less often than the bar asks", async () => {
    const reply = { by_meaning: true, detail: "by meaning" };
    const fetch = replying(reply);
    vi.stubGlobal("fetch", fetch);
    const status = searchStatus();

    status.follow(true);
    await vi.advanceTimersByTimeAsync(STATUS_POLL_MS - 1);

    expect(fetch).toHaveBeenCalledTimes(1);
    expect(fetch).toHaveBeenCalledWith("/search-offer/status");
    expect(status.latest).toEqual(reply);
    status.destroy();
  });

  it("labels how searches are made, and says while the signals are being embedded", () => {
    expect(searchLabel(null)).toBe("Basic search");
    expect(searchLabel({ by_meaning: false, detail: "" })).toBe("Basic search");
    expect(searchLabel({ by_meaning: true, detail: "", signals: "" })).toBe("RAG search");
    expect(searchLabel({ by_meaning: true, detail: "", signals: "ready" })).toBe("RAG search + signals");
    expect(searchLabel({ by_meaning: false, detail: "", signals: "ready" })).toBe("Basic search + signals");
    expect(searchLabel({ by_meaning: true, detail: "", signals: "indexing" })).toBe("RAG search, indexing signals...");
    expect(searchLabel({ by_meaning: false, detail: "", signals: "indexing" })).toBe("Basic search, indexing signals...");
  });

  it("follows the label from the latest reply", async () => {
    vi.stubGlobal("fetch", replying({ by_meaning: true, detail: "", signals: "indexing" }));
    const status = searchStatus();

    status.follow(true);
    await vi.advanceTimersByTimeAsync(0);

    expect(status.label).toBe("RAG search, indexing signals...");
    status.destroy();
  });
});
