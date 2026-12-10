// the Mosaic's optimization section: every trial's score against its number, the best found so far, and a histogram
// of the scores of the trials in view

import { zoomAfter, type Zoom } from "./input-draws";
import { binCounts } from "./metric-bounds";

// what the history chart is zoomed to: a range of trial numbers, of scores, or both
export interface ScoreZoom {
  x: Zoom | null;
  y: Zoom | null;
}

// the zoom once plotly reports a drag or a double-click, or null when neither axis is zoomed
export function scoreZoomAfter(zoom: ScoreZoom | null, event: Record<string, unknown>): ScoreZoom | null {
  const x = zoomAfter(zoom?.x ?? null, event);
  const y = zoomAfter(zoom?.y ?? null, event, "yaxis");
  return x === null && y === null ? null : { x, y };
}

const within = (value: number, range: Zoom | null): boolean => range === null || (value >= range[0] && value <= range[1]);

export interface ScoreHistory {
  // each scored trial's folder name, number and score, in trial order
  trials: string[];
  numbers: number[];
  scores: number[];
  // the lowest score is the best one
  minimize: boolean;
}

export interface ScoreColors {
  text: string;
  grid: string;
  point: string;
  best: string;
  bar: string;
  tooltipBg: string;
  tooltipFont: string;
}

// the corners of the line of the best score so far: where it improves, and the last trial it holds to
export function bestSteps(history: ScoreHistory): { x: number[]; y: number[] } {
  const x: number[] = [];
  const y: number[] = [];
  let best: number | undefined;
  history.scores.forEach((score, i) => {
    const better = best === undefined || (history.minimize ? score < best : score > best);
    if (better) {
      best = score;
      x.push(history.numbers[i]!);
      y.push(score);
    }
  });
  const last = history.numbers.at(-1);
  if (best !== undefined && last !== undefined && x.at(-1) !== last) {
    x.push(last);
    y.push(best);
  }
  return { x, y };
}

// the scores of the trials the history chart shows: those within the zoom on both axes
export function scoresInView(history: ScoreHistory, zoom: ScoreZoom | null): number[] {
  if (!zoom) return history.scores;
  return history.scores.filter((score, i) => within(history.numbers[i]!, zoom.x) && within(score, zoom.y));
}

export function scoreSummary(history: ScoreHistory, shown: readonly number[]): string {
  const total = history.scores.length;
  const counted = `${shown.length} of ${total} trial${total === 1 ? "" : "s"} in view`;
  if (shown.length === 0) return counted;
  const best = shown.reduce((a, b) => (history.minimize ? Math.min(a, b) : Math.max(a, b)));
  const mean = shown.reduce((sum, score) => sum + score, 0) / shown.length;
  return `${counted}, best ${best.toPrecision(4)}, mean ${mean.toPrecision(4)}`;
}

const baseLayout = (colors: ScoreColors) => ({
  autosize: true,
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: { color: colors.text, family: "monospace", size: 14 },
  margin: { l: 70, r: 20, t: 30, b: 50 },
  hoverlabel: { bgcolor: colors.tooltipBg, font: { color: colors.tooltipFont, family: "monospace", size: 14 } },
});

// `resets` counts the dropped zooms, so a redraw keeps the zoom until then
export function scoreFigure(
  history: ScoreHistory,
  colors: ScoreColors,
  resets = 0,
): { traces: object[]; layout: object } | null {
  if (history.scores.length === 0) return null;
  const steps = bestSteps(history);
  const traces = [
    {
      type: "scatter",
      mode: "markers",
      name: "score",
      x: history.numbers,
      y: history.scores,
      customdata: history.trials,
      marker: { color: colors.point, size: 4, opacity: 0.6 },
      hovertemplate: "%{customdata}: %{y:.4g}<extra></extra>",
    },
    {
      type: "scatter",
      mode: "lines",
      name: "best so far",
      x: steps.x,
      y: steps.y,
      line: { color: colors.best, width: 2, shape: "hv" },
      hovertemplate: "best %{y:.4g} by trial %{x}<extra></extra>",
    },
  ];
  const layout = {
    ...baseLayout(colors),
    xaxis: { title: { text: "Trial" }, gridcolor: colors.grid, zeroline: false },
    yaxis: { title: { text: "Score" }, gridcolor: colors.grid, zeroline: false },
    legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom" },
    hovermode: "closest",
    uirevision: `scores/${resets}`,
  };
  return { traces, layout };
}

// the bins span the scores the zoom allows, whichever trials are in view, so the bars keep their places as the trials
// zoomed to change and grow finer as the scores do
export function scoreHistogramFigure(
  history: ScoreHistory,
  zoom: ScoreZoom | null,
  colors: ScoreColors,
): { traces: object[]; layout: object } | null {
  if (history.scores.length === 0) return null;
  const range = zoom?.y ?? null;
  const { centers, width } = binCounts(history.scores.filter((score) => within(score, range)));
  const low = (centers[0] ?? 0) - width / 2;
  const counts = centers.map(() => 0);
  for (const score of scoresInView(history, zoom)) {
    const at = Math.min(centers.length - 1, Math.max(0, Math.floor((score - low) / width)));
    counts[at]! += 1;
  }
  const traces = [
    {
      type: "bar",
      x: centers,
      y: counts,
      width: centers.map(() => width),
      marker: { color: colors.bar },
      hovertemplate: "%{y} trials around %{x:.4g}<extra></extra>",
    },
  ];
  const layout = {
    ...baseLayout(colors),
    bargap: 0.05,
    showlegend: false,
    xaxis: {
      title: { text: "Score" },
      gridcolor: colors.grid,
      zeroline: false,
      fixedrange: true,
      // a range with no score in it still shows the scores it spans
      range: centers.length > 0 ? [low, low + width * centers.length] : range,
    },
    yaxis: { title: { text: "Trials" }, gridcolor: colors.grid, zeroline: false, fixedrange: true },
  };
  return { traces, layout };
}
