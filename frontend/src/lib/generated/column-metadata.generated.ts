// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// ============================================================
// AUTO-GENERATED - do not edit manually.
// Source: src/mujoco_mojo/utils/signal_metadata.py (ColumnMetadata)
// Regenerate: python scripts/gen_ts_models.py
// ============================================================

export type TransformType = "point" | "vector" | "quaternion" | "scalar";
export const TRANSFORM_TYPE_VALUES: TransformType[] = ["point", "vector", "quaternion", "scalar"];

export interface ColumnMetadata {
  unit?: string | null;
  dimension?: string | null;
  quantity?: string | null;
  transform_type?: TransformType | null;
  enumeration_map?: Record<string, number> | null;
  description?: string;
  [key: string]: unknown;
}
