// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// tells the user what would help when loading a plot's data takes a long time

export const SLOW_LOAD_MS = 5000;

export function slowLoadMessage(versus: boolean): string {
  const lower = "Loading is slow. Try a lower Max Points in the plot settings";
  return versus ? `${lower}, or compare fewer trials in versus mode.` : `${lower}.`;
}

// calls `slow` if `load` is still going after `ms`. the load's result or failure is passed on as it is
export async function whenSlow<T>(load: Promise<T>, slow: () => void, ms = SLOW_LOAD_MS): Promise<T> {
  const timer = setTimeout(slow, ms);
  try {
    return await load;
  } finally {
    clearTimeout(timer);
  }
}
