// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, describe, expect, it } from "vitest";

import type { CorrelationColumn, GroupRanking, RankedGroup, TradeOff } from "../../models";
import {
  contourText,
  followSearch,
  groupBar,
  groupRows,
  groupTitle,
  loadPairsChoice,
  loneGroupNote,
  openRow,
  rankingNote,
  savePairsChoice,
  searchText,
  shareLegend,
  shownTarget,
  tradeOffFigure,
  tradeOffQuery,
  typedTarget,
  withTarget,
  type TradeOffColors,
} from "./input-pairs";

const column = (kind: CorrelationColumn["kind"], name: string, over: Partial<CorrelationColumn> = {}): CorrelationColumn => ({
  key: `${kind}:${name}`,
  kind,
  name,
  label: name,
  unit: null,
  lower: null,
  upper: null,
  ...over,
});

const ranked = (shares: number[], names = "abcdef", beyond = true): RankedGroup => ({
  inputs: shares.map((_, i) => column("input", names[i] as string)),
  shares,
  trials: 60,
  beyond_chance: beyond,
});

const ranking = (over: Partial<GroupRanking> = {}): GroupRanking => ({
  reason: "",
  size: 2,
  largest: 6,
  groups: [],
  searching: false,
  done: 10,
  total: 10,
  searched: 630,
  possible: 630,
  every: true,
  ...over,
});

const colors: TradeOffColors = {
  font: "#111111",
  grid: "#222222",
  limit: "#333333",
  target: "#444444",
  guide: "#555555",
  nominal: "#888888",
  low: "#ff0000",
  high: "#00ffff",
  tooltipBg: "#666666",
  tooltipFont: "#777777",
};

const found: TradeOff = {
  first: column("input", "a"),
  second: column("input", "b"),
  output: column("metric", "speed", { unit: "m/s", label: "speed <m/s>", lower: 2 }),
  trials: ["trial_01", "trial_02", "trial_03"],
  x: [1, 2, 3],
  y: [4, 5, 6],
  value: [1.5, 2.5, 3.5],
  passed: [false, true, true],
  nominal: { trial: "trial_00", x: 2, y: 5, passed: true },
  nominal_value: 4,
  surface: {
    equation: "z = x",
    tex: ["z = x"],
    explained: 0.9,
    contours: [
      { level: "lower limit", value: 2, x: [[1, 2], [2, 3]], y: [[4, 5], [5, 6]] },
      { level: "target", value: 3, x: [], y: [] },
    ],
  },
};

type Trace = Record<string, unknown> & { marker?: Record<string, unknown>; line?: Record<string, unknown> };

const traces = (given: TradeOff): Trace[] => tradeOffFigure(given, colors).traces as Trace[];

afterEach(() => localStorage.clear());

describe("the choice of pairs", () => {
  const none = { metric: null, inputs: null, targets: {}, size: 2 };

  it("is empty before anything is chosen, and after something unreadable is stored", () => {
    expect(loadPairsChoice()).toEqual(none);
    localStorage.setItem("mojo:input-pairs", "{");
    expect(loadPairsChoice()).toEqual(none);
  });

  it("is remembered, with a line's value kept for each metric", () => {
    const chosen = savePairsChoice({ metric: "metric:speed", inputs: ["input:a", "input:b"], targets: {}, size: 4 });
    withTarget(chosen, "speed", 2.6);

    expect(loadPairsChoice()).toEqual({ ...chosen, targets: { speed: 2.6 } });
  });

  it("forgets a value that is cleared", () => {
    const chosen = withTarget({ ...none, targets: { speed: 1, spin: 2 } }, "speed", null);

    expect(chosen.targets).toEqual({ spin: 2 });
  });

  it("drops what is not two inputs, a number, or a size a group can have", () => {
    localStorage.setItem(
      "mojo:input-pairs",
      JSON.stringify({ inputs: ["input:a"], targets: { speed: "fast" }, size: 9 }),
    );

    expect(loadPairsChoice()).toEqual(none);
  });
});

describe("a group's bar", () => {
  it("splits what is explained into what each input adds", () => {
    expect(groupBar(ranked([0.6, 0.9, 0.95])).map((part) => part.width)).toEqual(["60.0%", "30.0%", "5.0%"]);
    expect(groupBar(ranked([0.6, 0.9])).map((part) => part.faded)).toEqual([false, false]);
  });

  it("fades a last input that could be chance, and says so when hovered over", () => {
    const chance = ranked([0.627, 0.973], "ab", false);

    expect(groupBar(chance).map((part) => part.faded)).toEqual([false, true]);
    expect(groupTitle(chance)).toBe(
      "a by itself: 62.7%\nadded by b: 34.6%\nunexplained: 2.7%\nwhat b adds could be chance",
    );
  });

  it("has a key for each input", () => {
    expect(shareLegend(3).map((entry) => entry.label)).toEqual([
      "First input by itself",
      "Added by the second",
      "Added by the third",
    ]);
  });

  it("says when the leading group adds little to a smaller one within it", () => {
    expect(loneGroupNote([ranked([0.98, 0.99])])).toContain("pairing adds little");
    expect(loneGroupNote([ranked([0.5, 0.97, 0.98])])).toContain("3 together add little over 2");
    expect(loneGroupNote([ranked([0.6, 0.97]), ranked([0.98, 0.99])])).toBe("");
    expect(loneGroupNote([])).toBe("");
  });
});

describe("the rows while groups are searched for", () => {
  const pairs = ranking({ groups: [ranked([0.6, 0.9])] });

  it("keeps the pairs' names, with room for the inputs to come", () => {
    const [row] = groupRows(ranking({ size: 4, searching: true }), pairs);

    expect(row?.inputs.map((c) => c.name)).toEqual(["a", "b"]);
    expect(row?.waiting).toBe(2);
  });

  it("holds places with no names before there are any", () => {
    const rows = groupRows(ranking({ size: 3, searching: true }), null);

    expect(rows).toHaveLength(8);
    expect(rows.every((row) => row.waiting === 3 && row.group === null)).toBe(true);
    expect(new Set(rows.map((row) => row.key)).size).toBe(8);
  });

  it("shows what was found, even while it is searched for again", () => {
    const found = ranking({ size: 3, searching: true, groups: [ranked([0.5, 0.8, 0.9])] });

    expect(groupRows(found, pairs).map((row) => row.waiting)).toEqual([0]);
  });

  it("has none when a finished search found nothing", () => {
    expect(groupRows(ranking(), pairs)).toEqual([]);
    expect(groupRows(null, pairs)).toEqual([]);
  });

  it("highlights the picked row of those whose first two are mapped", () => {
    const rows = groupRows(
      ranking({ size: 3, groups: [ranked([0.5, 0.8, 0.9], "abc"), ranked([0.5, 0.8, 0.85], "abd")] }),
      null,
    );

    expect(openRow(rows, ["input:b", "input:a"], null)).toBe(rows[0]?.key);
    expect(openRow(rows, ["input:a", "input:b"], rows[1]?.key ?? null)).toBe(rows[1]?.key);
    expect(openRow(rows, ["input:a", "input:c"], null)).toBeNull();
    expect(openRow(rows, null, null)).toBeNull();
  });
});

describe("a search's progress", () => {
  it("is said while it runs", () => {
    expect(searchText(ranking({ size: 3, searching: true, done: 25, total: 100 }))).toBe(
      "Searching groups of 3: 25% done.",
    );
    expect(searchText(ranking({ searching: true, groups: [ranked([0.1, 0.2])], done: 1, total: 3 }))).toBe(
      "Searching pairs again with newer trials: 33% done.",
    );
    expect(searchText(ranking())).toBe("");
  });

  it("gives way to a count, which says when not every group was tried", () => {
    const groups = [ranked([0.5, 0.8, 0.9, 0.95])];

    expect(rankingNote(ranking({ groups }))).toBe("Showing 1 of 630 pairs.");
    expect(rankingNote(ranking({ size: 4, groups, every: false, searched: 525, possible: 58905 }))).toContain(
      "Showing 1 of the 525 groups of 4 tried, out of 58,905.",
    );
    expect(rankingNote(ranking({ groups, searching: true }))).toBe("");
  });

  it("is asked after until it finishes", async () => {
    const answers = [ranking({ searching: true }), ranking({ searching: true }), ranking()];
    const shown: boolean[] = [];

    await followSearch(
      () => Promise.resolve(answers.shift() as GroupRanking),
      () => true,
      (answer) => shown.push(answer.searching),
    );

    expect(shown).toEqual([true, true, false]);
  });

  it("is left once no longer wanted", async () => {
    let asked = 0;
    const shown: GroupRanking[] = [];

    await followSearch(
      () => Promise.resolve(ranking({ searching: true, done: ++asked })),
      () => asked < 3,
      (answer) => shown.push(answer),
    );

    expect(asked).toBe(3);
    expect(shown).toHaveLength(2);
  });
});

describe("the line's value", () => {
  const inch = { unit: "inch", scale: 2, offset: 1 };

  it("is typed in the shown unit and kept in the recorded one", () => {
    expect(typedTarget("2 + 3", inch)).toBe(2);
    expect(shownTarget(2, inch)).toBe(5);
    expect(typedTarget("4", null)).toBe(4);
  });

  it("is let go of when emptied, and waits while it is not a number", () => {
    expect(typedTarget(" ", null)).toBeNull();
    expect(typedTarget("2 +", null)).toBeUndefined();
  });

  it("is asked for with the map, along with the unit", () => {
    const query = tradeOffQuery("metric:speed", ["input:a", "input:b"], 0, "inch");

    expect(query.toString()).toBe("first=input%3Aa&second=input%3Ab&output=metric%3Aspeed&target=0&unit=inch");
    expect(tradeOffQuery("metric:speed", ["input:a", "input:b"], undefined, null).has("target")).toBe(false);
  });
});

describe("a trade-off's map", () => {
  it("marks passes and failures on one color scale, with the scale drawn once", () => {
    const [passed, failed] = traces(found);

    expect(passed?.x).toEqual([2, 3]);
    expect(failed?.x).toEqual([1]);
    expect(failed?.marker?.symbol).toBe("x");
    expect([passed?.marker?.showscale, failed?.marker?.showscale]).toEqual([true, false]);
    const scale = [
      [0, colors.low],
      [1, colors.high],
    ];
    expect(passed?.marker).toMatchObject({ cmin: 1.5, cmax: 3.5, colorscale: scale });
    expect(failed?.marker).toMatchObject({ cmin: 1.5, cmax: 3.5, colorscale: scale });
  });

  it("draws each piece of a line under one legend entry, dashed for a limit", () => {
    const lines = traces(found).filter((t) => t.mode === "lines");

    expect(lines.map((t) => [t.name, t.showlegend])).toEqual([
      ["lower limit 2 m/s", true],
      ["lower limit 2 m/s", false],
    ]);
    expect(lines[0]?.line).toMatchObject({ color: colors.limit, dash: "dash" });
  });

  it("stars the nominal trial and gives each point its trial's name", () => {
    const star = traces(found).find((t) => t.name === "nominal");

    expect(star?.marker).toMatchObject({ symbol: "star", color: colors.nominal });
    // over the trials and the lines
    expect(star?.zorder).toBe(10);
    expect(star?.customdata).toEqual([["trial_00", 4]]);
  });

  it("has one set of points for a metric without limits", () => {
    const plain = traces({ ...found, passed: null, nominal: null, surface: null });

    expect(plain.map((t) => t.name)).toEqual(["trials"]);
  });

  it("writes the columns' names as text, not markup", () => {
    expect(JSON.stringify(tradeOffFigure(found, colors))).not.toContain("<m/s>");
  });

  it("says when a line is not there among the trials", () => {
    expect(found.surface?.contours.map((c) => contourText(c, "m/s"))).toEqual([
      "lower limit 2 m/s",
      "target 3 m/s: not reached among the trials",
    ]);
  });
});
