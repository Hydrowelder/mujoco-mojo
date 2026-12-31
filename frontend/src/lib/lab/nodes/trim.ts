// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// What the Signal Lab's Trim node shows in its boxes and takes from them.

import { enumMapOf, type EnumMap } from "../../plot/enum-axes";

// the entry of the dropdown that names no value
export const ANY_VALUE = "any";

// the enumeration map of each signal that has one, by column
export function signalEnums(
  metadata: Record<string, { enumeration_map?: unknown } | undefined>,
): Record<string, EnumMap> {
  const result: Record<string, EnumMap> = {};
  for (const [column, meta] of Object.entries(metadata)) {
    const map = enumMapOf(meta);
    if (map) result[column] = map;
  }
  return result;
}

// the number a box was given: null when left blank, what was there before when it is no number
export function parseBox(
  text: string,
  previous: number | null,
  map?: EnumMap,
): number | null {
  const written = String(text).trim();
  if (written === "" || written === ANY_VALUE) return null;
  const code = map?.[written];
  if (code !== undefined) return code;
  const value = Number(written);
  return Number.isFinite(value) ? value : previous;
}

export interface EqualsWidget {
  type: "text" | "combo";
  value: string;
  values?: string[];
}

// a dropdown of the labels when the condition has them, else a box for a number
export function equalsWidget(
  equals: number | null,
  map?: EnumMap,
): EqualsWidget {
  const written = equals === null ? "" : String(equals);
  if (!map) return { type: "text", value: written };
  const labels = Object.keys(map).sort((a, b) => map[a]! - map[b]!);
  const label = labels.find((l) => map[l] === equals);
  return {
    type: "combo",
    value: label ?? (written || ANY_VALUE),
    values: [ANY_VALUE, ...labels],
  };
}
