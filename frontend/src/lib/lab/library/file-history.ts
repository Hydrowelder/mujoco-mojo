// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the undo history of the saved labs: making, renaming, moving and deleting them and their folders. it shares ctrl+z
// and ctrl+y with each tab's canvas history, and whichever change was made last is the one taken back first

export interface FileStep {
  // when it was first made, which orders it among the canvas's changes
  at: number;
  // whether it was done. null when the user turned it down, which keeps the step
  undo(): Promise<boolean | null>;
  redo(): Promise<boolean | null>;
}

export interface FileHistory {
  done: FileStep[];
  undone: FileStep[];
}

export const MAX_FILE_STEPS = 50;

export function recordStep(history: FileHistory, step: FileStep): void {
  history.done = [...history.done, step].slice(-MAX_FILE_STEPS);
  history.undone = [];
}

// whether ctrl+z takes back a file step, given when the canvas's last change was made (null when it has none)
export function undoesFile(history: FileHistory, canvasAt: number | null): boolean {
  const step = history.done.at(-1);
  return !!step && (canvasAt === null || step.at > canvasAt);
}

// what ctrl+y brings back: the older of the two, since it was taken back last
export function nextRedo(history: FileHistory, canvasAt: number | null): "file" | "canvas" | null {
  const file = history.undone.at(-1);
  // a canvas change taken back before a newer file step was made is gone, as any redo is after something new
  const made = history.done.at(-1);
  const canvas = made && canvasAt !== null && made.at > canvasAt ? null : canvasAt;
  if (file && (canvas === null || file.at < canvas)) return "file";
  return canvas === null ? null : "canvas";
}

// takes back or brings back the next file step. one that fails is dropped, since what it was for has changed
export async function takeStep(history: FileHistory, way: "undo" | "redo"): Promise<void> {
  const step = (way === "undo" ? history.done : history.undone).pop();
  if (!step) return;
  const taken = await step[way]();
  if (taken === null) (way === "undo" ? history.done : history.undone).push(step);
  else if (taken) (way === "undo" ? history.undone : history.done).push(step);
}

// the outermost folder above `path` that was not there before, which a move to it made
export function madeFolder(path: string, had: readonly string[]): string | undefined {
  const parts = path.split("/").slice(0, -1);
  return parts.map((_, i) => parts.slice(0, i + 1).join("/")).find((folder) => !had.includes(folder));
}
