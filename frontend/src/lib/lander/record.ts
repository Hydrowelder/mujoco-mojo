// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// today's bests and the trial count, kept in this browser. the date seeds the courses, so they start over with it

export interface Logbook {
  date: string;
  trials: number;
  best: { [world: string]: { score: number; time: number } };
  launch?: number; // the most sideways speed a climb has reached, m/s
}

const KEY = "mojo_lander";

export const today = (): string => new Date().toISOString().slice(0, 10);

export function loadRecord(date = today()): Logbook {
  let saved: Partial<Logbook> = {};
  try {
    saved = (JSON.parse(localStorage.getItem(KEY) ?? "null") as Partial<Logbook> | null) ?? {};
  } catch {
    // unreadable, so start over
  }
  const same = saved.date === date;
  return { date, trials: same ? (saved.trials ?? 0) : 0, best: same ? (saved.best ?? {}) : {}, launch: same ? saved.launch : undefined };
}

export const saveRecord = (record: Logbook): void => localStorage.setItem(KEY, JSON.stringify(record));

// keeps the higher score and the faster time, which may come from different flights
export function addResult(record: Logbook, world: string, score: number, time: number): void {
  const best = record.best[world];
  record.best[world] = { score: Math.max(score, best?.score ?? 0), time: Math.min(time, best?.time ?? Infinity) };
}
