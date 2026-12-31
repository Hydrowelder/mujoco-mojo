// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the distribution tooltip of the trial viewer, moved out of trial-viewer.ts
// so it can be tested without an alpine component: where the tooltip sits, how
// wide it is, the chart it draws for each kind of distribution, and the
// parameter list under it. the mosaic draws the same chart under its
// histograms of an input.

import type { DistEntry } from "../../models";
import { trimZeros } from "../shared/format";
import { escapeHtml } from "../shared/html";
import { prettyUnit } from "./text/labels";
import { themeColor, themeColorAlpha } from "../shell/theme-colors";

// the theme colors the tooltip chart uses, resolved by the caller
export interface DistColors {
  bg: string;
  text: string;
  // the PDF curve, and the axis it sits on
  curve: string;
  cdf: string;
  fill: string;
  // the value(s) this trial sampled
  sampled: string;
  nominal: string;
}

// the chart's colors as the theme has them now
export function themeDistColors(dark: boolean): DistColors {
  return {
    bg: themeColor("surface"),
    text: themeColor("ink-muted"),
    curve: themeColor(dark ? "accent-500" : "accent-600"),
    cdf: themeColor(dark ? "secondary-400" : "secondary-600"),
    fill: dark ? themeColorAlpha("accent-500", 0.12) : themeColorAlpha("accent-600", 0.1),
    // matches the "sampled value" legend swatch in _distributions.html
    sampled: themeColor("danger"),
    nominal: themeColor("ink-muted"),
  };
}

// a distribution with neither a chart nor parameters has nothing to show
export function hasTooltipContent(entry: DistEntry): boolean {
  const hasChart = entry.pdf_x.length > 0 || entry.cat_labels.length > 0;
  const hasParams = Object.keys(entry.params).length > 0;
  return hasChart || hasParams;
}

// widen the tooltip for a categorical distribution with many choices so its bars have room
export function tooltipMinWidth(chartType: string, labelCount: number): number {
  return chartType === "categorical"
    ? Math.min(560, Math.max(340, labelCount * 52))
    : 340;
}

// where the tooltip goes, never over the row it describes. right of the row,
// level with it, when there is room there. otherwise below the row, or above it
// when that side has more room, ending where the row does.
export function tooltipPosition(
  row: { right: number; top: number; bottom: number },
  size: { width: number; height: number },
  viewport: { width: number; height: number },
): { left: number; top: number } {
  const beside = row.right + 8;
  if (beside + size.width + 8 <= viewport.width) {
    const centered = (row.top + row.bottom - size.height) / 2;
    return {
      left: beside,
      top: Math.max(8, Math.min(centered, viewport.height - size.height - 8)),
    };
  }
  // a small gap, so the pointer reaches the tooltip before the next row's icon
  const gap = 4;
  const roomBelow = viewport.height - row.bottom - gap - 8;
  const roomAbove = row.top - gap - 8;
  const below = size.height <= roomBelow || roomBelow >= roomAbove;
  return {
    left: Math.max(8, Math.min(row.right, viewport.width - 8) - size.width),
    top: below ? row.bottom + gap : row.top - gap - size.height,
  };
}

// the chart for a distribution, or null when it has none (a permutation, or
// no chart type): bars of each choice's probability for a categorical one; for
// a continuous or discrete one the PDF (or PMF bars) with the CDF on a second
// axis, a dotted line at the nominal value and a line at each sampled value.
export function distPlot(
  entry: DistEntry,
  colors: DistColors,
): { traces: object[]; layout: object } | null {
  const chartType = entry.chart_type;
  const { bg, text: textColor, curve: curveColor, cdf: cdfColor, fill: fillColor, sampled: sampledColor } = colors;

  if (chartType === "permutation" || chartType === "none") return null;

  if (chartType === "categorical") {
    const barColors = entry.cat_labels.map((lbl) =>
      entry.sampled_labels?.includes(lbl) ? sampledColor : curveColor,
    );
    const traces = [
      {
        x: entry.cat_labels,
        y: entry.cat_probs,
        type: "bar",
        marker: { color: barColors, opacity: 0.85 },
        hoverinfo: "x+y",
      },
    ];
    const maxProb = Math.max(...entry.cat_probs.map((p) => p ?? 0), 0);
    const annotations = entry.cat_labels.map((lbl, i) => ({
      x: lbl,
      y: entry.cat_probs[i] ?? 0,
      text: `${((entry.cat_probs[i] ?? 0) * 100).toFixed(1)}%`,
      showarrow: false,
      yanchor: "bottom",
      yshift: 2,
      font: { size: 9, color: textColor },
    }));
    const layout = {
      paper_bgcolor: bg,
      plot_bgcolor: bg,
      margin: { t: 22, r: 10, b: 52, l: 52 },
      xaxis: {
        color: textColor,
        showgrid: false,
        tickfont: { size: 10 },
        tickangle: entry.cat_labels.length > 5 ? -30 : 0,
      },
      yaxis: {
        color: textColor,
        showgrid: false,
        tickfont: { size: 11 },
        title: {
          text: "Probability",
          font: { size: 13 },
          standoff: 4,
        },
        // extend range above max bar so annotations have room
        range: [0, maxProb * 1.2],
      },
      annotations,
      showlegend: false,
      font: { size: 11, color: textColor },
    };
    return { traces, layout };
  }

  // continuous or discrete: PDF/PMF + CDF on secondary y-axis
  const unitsLabel =
    entry.units !== "unset" && entry.units !== "" ? prettyUnit(entry.units) : "";

  const shapes: object[] = [];
  if (entry.nominal !== null && typeof entry.nominal === "number") {
    shapes.push({
      type: "line",
      x0: entry.nominal,
      x1: entry.nominal,
      y0: 0,
      y1: 1,
      yref: "paper",
      line: { color: colors.nominal, width: 1.5, dash: "dot" },
    });
  }
  for (const sampledValue of entry.sampled_values ?? []) {
    shapes.push({
      type: "line",
      x0: sampledValue,
      x1: sampledValue,
      y0: 0,
      y1: 1,
      yref: "paper",
      line: { color: sampledColor, width: 2, dash: "solid" },
    });
  }

  const pdfTrace: object =
    chartType === "discrete"
      ? {
          x: entry.pdf_x,
          y: entry.pdf_y,
          type: "bar",
          marker: { color: curveColor, opacity: 0.75 },
          name: "P(x)",
          hoverinfo: "x+y",
        }
      : {
          x: entry.pdf_x,
          y: entry.pdf_y,
          type: "scatter",
          mode: "lines",
          fill: "tozeroy",
          line: { color: curveColor, width: 1.5 },
          fillcolor: fillColor,
          name: "PDF",
          hoverinfo: "x+y",
        };

  const cdfTrace: object = {
    x: entry.cdf_x,
    y: entry.cdf_y,
    type: "scatter",
    mode: "lines",
    line: {
      color: cdfColor,
      width: 1.5,
      shape: chartType === "discrete" ? "hv" : "linear",
    },
    name: "CDF",
    yaxis: "y2",
    hoverinfo: "x+y",
  };

  const layout = {
    paper_bgcolor: bg,
    plot_bgcolor: bg,
    // only reserve bottom space for x-axis title when units are present
    margin: { t: 14, r: 48, b: unitsLabel ? 46 : 32, l: 64 },
    xaxis: {
      color: textColor,
      showgrid: false,
      tickfont: { size: 11 },
      ...(unitsLabel
        ? {
            title: {
              text: unitsLabel,
              font: { size: 13 },
              standoff: 4,
            },
          }
        : {}),
    },
    yaxis: {
      color: curveColor,
      showgrid: false,
      tickfont: { size: 11 },
      title: {
        text: chartType === "discrete" ? "Probability" : "Probability Density",
        font: { size: 13 },
        standoff: 4,
      },
    },
    // avoid setting `color` on yaxis2 - it bleeds into the x-axis ticks;
    // use per-property colors on tickfont and title.font instead
    yaxis2: {
      overlaying: "y",
      side: "right",
      range: [0, 1],
      showgrid: false,
      tickfont: { size: 10, color: cdfColor },
      title: {
        text: "CDF",
        font: { size: 12, color: cdfColor },
        standoff: 2,
      },
      tickformat: ".1f",
    },
    showlegend: false,
    shapes,
    font: { size: 11, color: textColor },
  };
  return { traces: [pdfTrace, cdfTrace], layout };
}

// a parameter value for the list under the chart: big and tiny numbers in
// scientific notation, others to four significant figures without trailing zeros
export function formatParam(v: string | number | boolean): string {
  if (typeof v === "number") {
    return Math.abs(v) >= 1000 || (Math.abs(v) < 0.01 && v !== 0)
      ? v.toExponential(3)
      : trimZeros(v.toPrecision(4));
  }
  return String(v);
}

// the parameter list under the chart, as html. A categorical distribution
// shows its probabilities as bar annotations, so it has no list.
export function paramsHtml(entry: DistEntry): string {
  if (entry.chart_type === "categorical") return "";
  return Object.entries(entry.params)
    .map(
      ([k, v]) =>
        `<span><span class="text-ink-muted">${escapeHtml(k)}:</span> ${escapeHtml(formatParam(v))}</span>`,
    )
    .join("");
}
