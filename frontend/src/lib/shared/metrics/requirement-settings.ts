// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// how a requirement was checked, as the popover beside it says on the trial page and the Mosaic

import type { RequirementSettings } from "../../../models";

export interface SettingRow {
  label: string;
  value: string;
  tone: string;
}

const PLAIN = "text-ink-secondary";

// each yes or no setting, and the tone of a yes
const FLAGS = [
  ["terminate_on_fail", "Terminate on fail", "text-danger-500 dark:text-danger-400"],
  ["terminate_on_pass", "Terminate on pass", "text-success-500 dark:text-success-400"],
  ["latch_on_fail", "Latch on fail", "text-accent-500 dark:text-accent-400"],
  ["latch_on_pass", "Latch on pass", "text-accent-500 dark:text-accent-400"],
] as const;

// one trial's settings, or a job's, where `varies` names those that differ between its trials
export function settingRows(settings: (RequirementSettings & { varies?: string[] }) | null | undefined): SettingRow[] {
  if (!settings) return [];
  const row = (key: keyof RequirementSettings, label: string, value: string, tone: string): SettingRow =>
    settings.varies?.includes(key) ? { label, value: "varies", tone: PLAIN } : { label, value, tone };
  const every = settings.every === null ? "end of trial only" : `${settings.every} steps`;
  return [
    row("every", "Every", every, "text-ink-body"),
    ...FLAGS.map(([key, label, on]) => (settings[key] ? row(key, label, "yes", on) : row(key, label, "no", PLAIN))),
  ];
}
