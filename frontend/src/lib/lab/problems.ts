// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// what is wrong with the open lab, as the server finds it (dojo/lab_problems.py), for its nodes and the toolbar list

import type { LabSchema } from "./schemas";
import { byCodeUnit } from "../shared/sort";

// how long the canvas has to be left alone before it is looked at
export const PROBLEM_WAIT_MS = 600;

export interface LabProblem {
  node: number | null; // null for one about the lab as a whole
  message: string;
}

export interface LabProblemRow extends LabProblem {
  title: string;
}

interface SerializedGraph {
  nodes?: {
    id: number;
    type: string;
    properties?: object;
    flags?: { bypass?: boolean };
    inputs?: { link: number | null; label?: string }[];
  }[];
  links?: unknown[];
}

// everything the problems depend on: what the graph does, the trial it runs on and the saved labs it may read. where
// the nodes are and how far the canvas is zoomed are left out, so tidying up asks nothing
export function problemKey(graph: object, trialId: string, schemas: LabSchema[]): string {
  const { nodes = [], links = [] } = graph as SerializedGraph;
  return JSON.stringify([
    trialId,
    schemas.map((s) => `${s.name}:${s.revision}`).sort(byCodeUnit),
    // an expression reads an input by the name it was renamed to
    nodes.map((n) => [n.id, n.type, n.properties, n.inputs?.map((i) => [i.link, i.label]), !!n.flags?.bypass]),
    links,
  ]);
}
