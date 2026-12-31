// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// how each generation of a generational sampler did: the middle half of its values, the median, and for the score the
// best. a generation is the trials one step of the search proposed together, which is what the sampler's own record of
// each trial says, never worked out from trial numbers

import type { ScoreColors, ScoreHistory, ScoreZoom } from "./score-history";
import { baseLayout } from "./score-history";

export interface GenerationStat {
  generation: number;
  trials: number;
  q25: number;
  median: number;
  q75: number;
  best: number;
}

// the value a fraction of the way through the sorted values, between the two nearest
function quantile(sorted: readonly number[], fraction: number): number {
  const at = (sorted.length - 1) * fraction;
  const low = Math.floor(at);
  const high = Math.ceil(at);
  return sorted[low]! + (sorted[high]! - sorted[low]!) * (at - low);
}

// whether the history has a generation for any trial, which only the generational samplers give
export function hasGenerations(history: ScoreHistory): boolean {
  return history.generations.some((generation) => generation !== null);
}

// each generation's values among the trials in the zoomed range of trial numbers, in generation order. a trial with no
// generation, such as the nominal first one, is left out
export function generationStats(history: ScoreHistory, zoom: ScoreZoom | null): GenerationStat[] {
  const groups = new Map<number, number[]>();
  history.scores.forEach((value, i) => {
    const generation = history.generations[i];
    const number = history.numbers[i]!;
    if (generation === null || generation === undefined) return;
    if (zoom?.x && (number < zoom.x[0] || number > zoom.x[1])) return;
    const values = groups.get(generation);
    if (values) values.push(value);
    else groups.set(generation, [value]);
  });
  return [...groups.entries()]
    .sort(([a], [b]) => a - b)
    .map(([generation, values]) => {
      const sorted = [...values].sort((a, b) => a - b);
      return {
        generation,
        trials: sorted.length,
        q25: quantile(sorted, 0.25),
        median: quantile(sorted, 0.5),
        q75: quantile(sorted, 0.75),
        best: history.minimize ? sorted[0]! : sorted[sorted.length - 1]!,
      };
    });
}

// how the generations read in the summary line: how many there are and how many trials each has
export function generationSummary(stats: readonly GenerationStat[], size: number | null): string {
  if (stats.length === 0) return "";
  const each = size === null ? "" : `, ${size} trials each`;
  return `${stats.length} generation${stats.length === 1 ? "" : "s"}${each}`;
}

export function generationFigure(
  history: ScoreHistory,
  stats: readonly GenerationStat[],
  colors: ScoreColors,
  label: string,
  resets = 0,
): { traces: object[]; layout: object } | null {
  if (stats.length === 0) return null;
  const x = stats.map((stat) => stat.generation);
  const traces: object[] = [
    // the middle half as a band: its upper edge, then its lower edge filled up to it
    {
      type: "scatter",
      mode: "lines",
      name: "upper quartile",
      x,
      y: stats.map((stat) => stat.q75),
      line: { width: 0 },
      showlegend: false,
      hoverinfo: "skip",
    },
    {
      type: "scatter",
      mode: "lines",
      name: "middle half",
      x,
      y: stats.map((stat) => stat.q25),
      line: { width: 0 },
      fill: "tonexty",
      fillcolor: colors.band,
      hoverinfo: "skip",
    },
    {
      type: "scatter",
      mode: "lines+markers",
      name: "median",
      x,
      y: stats.map((stat) => stat.median),
      customdata: stats.map((stat) => stat.trials),
      line: { color: colors.average, width: 2 },
      marker: { color: colors.average, size: 5 },
      hovertemplate: "generation %{x}: median %{y:.4g} of %{customdata} trials<extra></extra>",
    },
  ];
  // only the score has a best
  if (history.is_score) {
    traces.push({
      type: "scatter",
      mode: "lines",
      name: history.minimize ? "lowest" : "highest",
      x,
      y: stats.map((stat) => stat.best),
      line: { color: colors.best, width: 2 },
      hovertemplate: "generation %{x}: %{y:.4g}<extra></extra>",
    });
  }
  const layout = {
    ...baseLayout(colors),
    xaxis: { title: { text: "Generation" }, gridcolor: colors.grid, zeroline: false },
    yaxis: { title: { text: label }, gridcolor: colors.grid, zeroline: false },
    legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom" },
    hovermode: "closest",
    uirevision: `generations/${resets}`,
  };
  return { traces, layout };
}
