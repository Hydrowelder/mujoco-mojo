// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// what reaches the lab's Inspector nodes, as the server finds it (dojo/lab_inspect.py), and the expanded plot of one

import { axisRange, sharedUnit, traceName, xName, axisTitle } from "./inspector-plot";
import type { LabSchema } from "../schemas";
import { problemKey } from "../problems";
import { evalMathExpr } from "../../shared/math-expr";

export const INSPECTOR_TYPE = "Display/inspector";
// the points of a line asked for, for a node and for the expanded plot
export const NODE_POINTS = 2000;
export const EXPANDED_POINTS = 20000;

export interface InspectorTrace {
  label: string;
  x: number[];
  y: (number | null)[];
  unit: string;
}

export interface InspectorData {
  node: number;
  x_label: string;
  x_unit: string;
  traces: InspectorTrace[];
  message: string;
}

// an Inspector node's properties
export interface InspectorLook {
  title: string;
  show_legend: boolean;
  style: "lines" | "points" | "both";
  x_min: number | null;
  x_max: number | null;
  y_min: number | null;
  y_max: number | null;
  log_x: boolean;
  log_y: boolean;
}

export type InspectorBound = "x_min" | "x_max" | "y_min" | "y_max";

interface SerializedGraph {
  nodes?: { id: number; type: string; properties?: object }[];
}

// what the inspectors' data depends on: what the problems do, less how their plots look. null with none to ask for
export function inspectKey(graph: object, trialId: string, schemas: LabSchema[]): string | null {
  const { nodes = [] } = graph as SerializedGraph;
  if (!nodes.some((n) => n.type === INSPECTOR_TYPE)) return null;
  const bare = nodes.map((n) => (n.type === INSPECTOR_TYPE ? { ...n, properties: undefined } : n));
  return problemKey({ ...graph, nodes: bare }, trialId, schemas);
}

// every Inspector's lines on a trial, or null when they could not be had
export async function fetchInspections(
  graph: object,
  trialId: string,
  maxPoints: number,
): Promise<InspectorData[] | null> {
  const query = `trial_id=${encodeURIComponent(trialId)}&max_points=${maxPoints}`;
  try {
    const resp = await fetch(`/mosaic/api/lab-inspect?${query}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(graph),
    });
    return resp.ok ? ((await resp.json()) as InspectorData[]) : null;
  } catch {
    // the next change asks again
    return null;
  }
}

// what a bound's box holds after `text` is typed: a number, null when blank, or undefined to leave it as it was
export function typedBound(text: string): number | null | undefined {
  if (!text.trim()) return null;
  return evalMathExpr(text.trim()) ?? undefined;
}

export interface FigurePalette {
  lines: readonly string[];
  text: string;
  grid: string;
  well: string;
}

// an Inspector's data as Plotly draws it
export function inspectorFigure(data: InspectorData, look: InspectorLook, palette: FigurePalette) {
  const mode = look.style === "points" ? "markers" : look.style === "both" ? "lines+markers" : "lines";
  const traces = data.traces.map((trace, i) => {
    const color = palette.lines[i % palette.lines.length]!;
    return {
      type: "scatter",
      mode,
      name: traceName(data, i),
      x: trace.x,
      y: trace.y,
      line: { color, width: 1.25 },
      marker: { color, size: 4 },
    };
  });

  const axis = (
    title: string,
    values: () => (number | null)[],
    min: number | null,
    max: number | null,
    log: boolean,
  ) => {
    const base = {
      title: { text: title },
      type: log ? "log" : "linear",
      gridcolor: palette.grid,
      zerolinecolor: palette.grid,
      automargin: true,
    };
    if (min === null && max === null) return { ...base, autorange: true };
    const [lo, hi] = axisRange(values(), min, max, log);
    // plotly gives a log axis its range in powers of ten
    return { ...base, autorange: false, range: log ? [Math.log10(lo), Math.log10(hi)] : [lo, hi] };
  };

  return {
    traces,
    layout: {
      title: { text: look.title },
      showlegend: look.show_legend,
      legend: { orientation: "h", x: 0, y: 1, yanchor: "bottom" },
      paper_bgcolor: palette.well,
      plot_bgcolor: palette.well,
      font: { color: palette.text },
      margin: { l: 56, r: 16, t: look.title ? 64 : 32, b: 48 },
      xaxis: axis(
        xName(data),
        () => data.traces.flatMap((t) => t.x),
        look.x_min,
        look.x_max,
        look.log_x,
      ),
      yaxis: axis(
        axisTitle("", sharedUnit(data)),
        () => data.traces.flatMap((t) => t.y),
        look.y_min,
        look.y_max,
        look.log_y,
      ),
    },
  };
}
