// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { nodeMeaning } from "./node-meaning";
import { MAX_RETRIES, RETRY_MS } from "../../trial/signals/meaning";

interface Answer {
  enabled: boolean;
  ready: boolean;
  keys: string[];
}

function answers(...replies: Answer[]): ReturnType<typeof vi.fn> {
  const fetcher = vi.fn();
  replies.forEach((reply, i) => {
    const last = i === replies.length - 1;
    // the last answer stays the answer for every later ask
    (last ? fetcher.mockResolvedValue : fetcher.mockResolvedValueOnce).call(fetcher, {
      ok: true,
      json: () => Promise.resolve(reply),
    });
  });
  vi.stubGlobal("fetch", fetcher);
  return fetcher;
}

const READY = { enabled: true, ready: true, keys: ["Logic/select", "Logic/match:eq"] };
const WAITING = { enabled: true, ready: false, keys: [] };
const OFF = { enabled: false, ready: false, keys: [] };

beforeEach(() => vi.useFakeTimers());

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("nodeMeaning", () => {
  it("asks the server for the keys near the query", async () => {
    const fetcher = answers(READY);

    expect(await nodeMeaning().search("choose one")).toEqual(["Logic/select", "Logic/match:eq"]);
    expect(fetcher).toHaveBeenCalledWith(
      "/search-offer/nodes/search",
      expect.objectContaining({ body: JSON.stringify({ q: "choose one" }) }),
    );
  });

  it("asks again while the nodes are being embedded", async () => {
    const fetcher = answers(WAITING, WAITING, READY);
    const found = nodeMeaning().search("choose");

    await vi.advanceTimersByTimeAsync(RETRY_MS * 2);

    expect(await found).toEqual(READY.keys);
    expect(fetcher).toHaveBeenCalledTimes(3);
  });

  it("gives up after as many asks as it is allowed", async () => {
    const fetcher = answers(WAITING);
    const found = nodeMeaning().search("choose");

    await vi.advanceTimersByTimeAsync(RETRY_MS * (MAX_RETRIES + 2));

    expect(await found).toBeNull();
    expect(fetcher).toHaveBeenCalledTimes(MAX_RETRIES + 1);
  });

  it("stops asking once the answer is no longer wanted", async () => {
    const fetcher = answers(WAITING);
    let wanted = true;
    const found = nodeMeaning().search("choose", () => !wanted);

    await vi.advanceTimersByTimeAsync(RETRY_MS);
    wanted = false;
    await vi.advanceTimersByTimeAsync(RETRY_MS * 3);

    expect(await found).toBeNull();
    expect(fetcher.mock.calls.length).toBeLessThan(4);
  });

  it("does not ask again once the server says there is no search", async () => {
    const fetcher = answers(OFF);
    const meaning = nodeMeaning();

    expect(await meaning.search("choose")).toBeNull();
    expect(await meaning.search("choose again")).toBeNull();
    await meaning.warm();

    expect(fetcher).toHaveBeenCalledTimes(1);
  });

  it("does not ask for a query too short to mean anything", async () => {
    const fetcher = answers(READY);

    expect(await nodeMeaning().search("ab")).toBeNull();
    expect(fetcher).not.toHaveBeenCalled();
  });

  it("finds nothing when the server cannot be reached or refuses", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("down")));
    expect(await nodeMeaning().search("choose")).toBeNull();

    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: false }));
    expect(await nodeMeaning().search("choose")).toBeNull();
  });

  it("warms the server with an empty query", async () => {
    const fetcher = answers(WAITING);

    await nodeMeaning().warm();

    expect(fetcher).toHaveBeenCalledWith(
      "/search-offer/nodes/search",
      expect.objectContaining({ body: JSON.stringify({ q: "" }) }),
    );
  });
});
