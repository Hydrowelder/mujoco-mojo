// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// what the server says of each node type (`editor_catalog` in dojo/lab_graph.py), from which the editor draws it

import type { LabNodeInfo, LabSetting } from "../canvas/picker";

export type WidgetKind =
  | "number"
  | "toggle"
  | "choice"
  | "text"
  | "signal"
  | "variable"
  | "quaternion"
  | "origin"
  | "template"
  | "hidden";

export type NodeAction = "plot" | "expand" | "edit_note" | "open_lab";

export interface SettingSpec extends LabSetting {
  widget: WidgetKind;
  min: number | null;
  max: number | null;
  step: number | null;
  precision: number | null;
}

export interface NodeSpec extends LabNodeInfo {
  title: string;
  // the color category, the theme's --color-node-<tone>
  tone: string;
  width: number;
  outputs: string[];
  // what the inputs past `inputs` are called, by position, else `prefix` and the position
  names: string[];
  prefix: string;
  bypass: boolean;
  actions: NodeAction[];
  settings: SettingSpec[];
  // whether it can be added, which a node only older labs hold cannot
  offered: boolean;
}

export type Catalog = ReadonlyMap<string, NodeSpec>;

export const catalogOf = (specs: readonly NodeSpec[]): Catalog => new Map(specs.map((s) => [s.type, s]));

// a setting's value as words, "" for one that has none
export const textOf = (value: unknown): string =>
  typeof value === "string" ? value : typeof value === "number" || typeof value === "boolean" ? `${value}` : "";

// the node type without its menu category, such as `low_pass`
export const kindOf = (type: string): string => type.split("/").pop() ?? "";
