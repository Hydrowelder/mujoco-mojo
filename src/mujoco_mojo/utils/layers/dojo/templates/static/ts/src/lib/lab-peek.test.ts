import { afterEach, describe, expect, it, vi } from "vitest";

import {
  hoveredWire,
  PEEK_DELAY_MS,
  peekGraph,
  peekSummary,
  wirePeek,
} from "./lab-peek";

// a signal through a filter into an output, with an Inspector and an unrelated signal
const GRAPH = {
  nodes: [
    { id: 1, type: "Signal/signal_in" },
    { id: 2, type: "Smoothing/low_pass" },
    { id: 3, type: "Signal/signal_out" },
    { id: 4, type: "Display/inspector" },
    { id: 5, type: "Signal/signal_in" },
  ],
  links: [
    [1, 1, 0, 2, 0, "series"],
    [2, 2, 0, 3, 0, "series"],
    [3, 2, 0, 4, 1, "series"],
  ],
};

const trace = { label: "a", x: [0, 1, 2], y: [2, null, -1], unit: "m" };
const data = { node: 6, x_label: "time", x_unit: "s", traces: [trace], message: "" };

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

function answering(body: unknown) {
  const fetch = vi.fn(() =>
    Promise.resolve({ ok: true, json: () => Promise.resolve(body) }),
  );
  vi.stubGlobal("fetch", fetch);
  return fetch;
}

afterEach(() => vi.unstubAllGlobals());

describe("peekGraph", () => {
  it("keeps what feeds the wire and puts an Inspector on it", () => {
    const { graph, node } = peekGraph(GRAPH, { origin: 2, slot: 0 });
    const made = graph as typeof GRAPH;

    expect(node).toBe(6);
    expect(made.nodes.map((n) => n.id)).toEqual([1, 2, 6]);
    expect(made.links).toEqual([
      [1, 1, 0, 2, 0, "series"],
      [4, 2, 0, 6, 1, "series"],
    ]);
  });
});

describe("wirePeek", () => {
  const wire = { origin: 2, slot: 0 };

  it("waits, then asks once and keeps the answer", async () => {
    const fetch = answering([data]);
    const peek = wirePeek(() => GRAPH);

    expect(peek.at(wire, 0, "t0")).toBeNull();
    expect(fetch).not.toHaveBeenCalled();
    expect(peek.at(wire, PEEK_DELAY_MS, "t0")).toEqual({
      data: undefined,
      loading: true,
    });
    await settle();

    expect(peek.at(wire, PEEK_DELAY_MS + 16, "t0")).toEqual({ data, loading: false });
    expect(fetch).toHaveBeenCalledOnce();
  });

  it("starts waiting again after the pointer moves away", () => {
    answering([data]);
    const peek = wirePeek(() => GRAPH);

    peek.at(wire, 0, "t0");
    peek.at(null, 100, "t0");

    expect(peek.at(wire, PEEK_DELAY_MS, "t0")).toBeNull();
  });

  it("asks again after a clear and for another trial", async () => {
    const fetch = answering([data]);
    const peek = wirePeek(() => GRAPH);
    const ask = async (trial: string, now: number) => {
      peek.at(wire, now, trial);
      peek.at(wire, now + PEEK_DELAY_MS, trial);
      await settle();
    };

    await ask("t0", 0);
    peek.clear();
    await ask("t0", 1000);
    await ask("t1", 2000);

    expect(fetch).toHaveBeenCalledTimes(3);
  });

  it("drops an answer that a clear overtook", async () => {
    answering([data]);
    const peek = wirePeek(() => GRAPH);
    peek.at(wire, 0, "t0");
    peek.at(wire, PEEK_DELAY_MS, "t0");

    peek.clear();
    await settle();

    // asked afresh, not answered from before the clear
    expect(peek.at(wire, PEEK_DELAY_MS + 16, "t0")?.data).toBeUndefined();
  });
});

describe("hoveredWire", () => {
  const link = { origin_id: 2, origin_slot: 0, _pos: [100, 50] };

  it("is the wire whose dot the pointer is on", () => {
    expect(hoveredWire({ over_link_center: link, graph_mouse: [103, 48] })).toEqual({
      origin: 2,
      slot: 0,
    });
    expect(hoveredWire({ over_link_center: link, graph_mouse: [140, 50] })).toBeNull();
    expect(hoveredWire({ over_link_center: null, graph_mouse: [100, 50] })).toBeNull();
  });
});

describe("peekSummary", () => {
  it("gives the range and the unit", () => {
    expect(peekSummary(data)).toBe("min -1   max 2   [m]");
  });

  it("is empty with no values", () => {
    expect(peekSummary(undefined)).toBe("");
    expect(peekSummary({ ...data, traces: [] })).toBe("");
  });
});
