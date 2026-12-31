// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the chart of what the trials drew of an input (lib/mosaic/input-draws.ts). it is a module of its own so that it, and the
// distribution chart it builds on, are fetched on first use

import type { InputDraws } from "../../models";
import { distPlot, type DistColors } from "../plot/dist-plot";
import { escapeHtml } from "../shared/html";
import { inputBars, isCategorical } from "./input-draws";
import { evalMathExpr } from "../shared/math-expr";
import type { GridView } from "./trial-grid";

export { paramsHtml, themeDistColors } from "../plot/dist-plot";

export interface InputColors extends DistColors {
  grid: string;
  // what shades the limits typed or clicked
  picked: string;
  tooltipBg: string;
  tooltipFont: string;
}

interface Trace {
  [key: string]: unknown;
}

interface Layout {
  xaxis: object;
  yaxis: object;
  shapes?: object[];
  [key: string]: unknown;
}

// the trial page's chart of the distribution, with a histogram of the draws under it and the table's limits shaded.
// a redraw keeps the zoom the chart has, until `zoomResets` changes
export function inputFigure(
  found: InputDraws,
  view: GridView,
  colors: InputColors,
  zoomResets = 0,
): { traces: object[]; layout: object } | null {
  const bars = inputBars(found);
  if (bars.length === 0) return null;
  const { distribution, column } = found;
  const categorical = isCategorical(found);
  const discrete = distribution.chart_type === "discrete";

  const plot = distPlot(distribution, colors);
  const [density, cdf] = (plot?.traces ?? []) as Trace[];
  const base = (plot?.layout ?? { xaxis: {}, yaxis: {} }) as Layout;

  const drawn: Trace = {
    type: "bar",
    name: "drawn",
    x: bars.map((bar) => bar.x),
    y: bars.map((bar) => bar.height),
    marker: {
      color: colors.sampled,
      // a choice picked out fades the others
      opacity: view.choice ? bars.map((bar) => (bar.x === view.choice ? 0.9 : 0.25)) : 0.55,
    },
    customdata: bars.map((bar) =>
      bar.range && !discrete
        ? `${bar.count} trials from ${bar.range.low.toPrecision(4)} to ${bar.range.high.toPrecision(4)}`
        : `${bar.count} trials at ${bar.x}`,
    ),
    hovertemplate: "%{customdata}<extra></extra>",
    // a categorical input's bars are grouped beside its probabilities, so they size themselves
    ...(categorical ? {} : { width: bars.map((bar) => bar.width) }),
  };

  const traces: Trace[] = [drawn];
  if (density && categorical) {
    traces.push({ ...density, name: "probability" });
  } else if (density && discrete) {
    // markers, so the PMF does not hide the bars drawn
    const marker = { color: colors.curve, size: 10 };
    traces.push({ ...density, type: "scatter", mode: "markers", name: "PMF", marker });
  } else if (density) {
    traces.push(density);
  }
  if (cdf) traces.push(cdf);

  const shapes = [...(base.shapes ?? [])];
  const min = categorical ? null : evalMathExpr(view.min);
  const max = categorical ? null : evalMathExpr(view.max);
  if (min !== null || max !== null) {
    const values = bars.flatMap((bar) => (bar.range ? [bar.range.low, bar.range.high] : []));
    shapes.push({
      type: "rect",
      layer: "below",
      yref: "paper",
      y0: 0,
      y1: 1,
      x0: min ?? Math.min(...values),
      x1: max ?? Math.max(...values),
      fillcolor: colors.picked,
      opacity: 0.18,
      line: { width: 0 },
    });
  }

  if (typeof distribution.nominal === "number") {
    // a shape has no legend entry, so an empty line stands for the nominal one
    const line = { color: colors.nominal, dash: "dot" };
    traces.push({ x: [null], y: [null], type: "scatter", mode: "lines", name: "nominal", line });
  }
  const nominalChoice = categorical ? distribution.nominal_label : null;
  const nominalMark = {
    x: nominalChoice,
    yref: "paper",
    y: 1,
    yanchor: "top",
    text: "nominal",
    showarrow: false,
    font: { color: colors.nominal },
  };

  const layout = {
    ...base,
    autosize: true,
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: colors.text, family: "monospace", size: 14 },
    margin: { l: 70, r: 60, t: 40, b: 60 },
    barmode: categorical ? "group" : "overlay",
    bargap: 0.05,
    xaxis: {
      ...base.xaxis,
      gridcolor: colors.grid,
      zeroline: false,
      title: { text: escapeHtml(column.label) },
      // choices are picked by clicking, so only a number's axis zooms
      ...(categorical ? { type: "category", fixedrange: true } : {}),
    },
    yaxis: {
      ...base.yaxis,
      gridcolor: colors.grid,
      zeroline: false,
      title: { text: categorical || discrete ? "Probability" : "Probability Density" },
      // the trial page's chart makes room for labels over its bars, which this one does not draw
      range: undefined,
    },
    annotations: nominalChoice ? [nominalMark] : [],
    shapes,
    showlegend: true,
    legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom" },
    hovermode: "closest",
    hoverlabel: { bgcolor: colors.tooltipBg, font: { color: colors.tooltipFont, family: "monospace", size: 14 } },
    uirevision: `${column.key}/${zoomResets}`,
  };
  return { traces, layout };
}
