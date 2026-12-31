// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { MAX_FILE_STEPS, madeFolder, nextRedo, recordStep, takeStep, undoesFile, type FileHistory, type FileStep } from "./file-history";

const step = (at: number, taken: boolean | null = true): FileStep => ({
  at,
  undo: () => Promise.resolve(taken),
  redo: () => Promise.resolve(taken),
});

const history = (done: FileStep[] = [], undone: FileStep[] = []): FileHistory => ({ done, undone });

describe("recordStep", () => {
  it("drops what was taken back, and the oldest step past the limit", () => {
    const h = history([], [step(1)]);
    for (let at = 0; at <= MAX_FILE_STEPS; at++) recordStep(h, step(at));
    expect(h.undone).toEqual([]);
    expect(h.done).toHaveLength(MAX_FILE_STEPS);
    expect(h.done[0]!.at).toBe(1);
  });
});

describe("undoesFile", () => {
  it.each([
    [[] as number[], null, false],
    [[5], null, true],
    [[5], 3, true],
    [[5], 9, false],
  ])("with file steps %j and a canvas change at %j is %j", (done, canvasAt, file) => {
    expect(undoesFile(history(done.map((at) => step(at))), canvasAt)).toBe(file);
  });
});

describe("nextRedo", () => {
  it.each([
    [[] as number[], [] as number[], null, null],
    [[], [5], null, "file"],
    [[], [], 5, "canvas"],
    [[], [5], 3, "canvas"],
    [[], [3], 5, "file"],
    [[2], [], 5, "canvas"],
    // the file step was made after the canvas change was taken back
    [[7], [], 5, null],
  ])("with done %j, undone %j and a canvas change at %j is %j", (done, undone, canvasAt, next) => {
    expect(nextRedo(history(done.map((at) => step(at)), undone.map((at) => step(at))), canvasAt)).toBe(next);
  });
});

describe("takeStep", () => {
  it("moves a step across and back", async () => {
    const only = step(1);
    const h = history([only]);
    await takeStep(h, "undo");
    expect(h).toEqual(history([], [only]));
    await takeStep(h, "redo");
    expect(h).toEqual(history([only]));
  });

  it("keeps a step the user turned down, and drops one that failed", async () => {
    const turnedDown = step(1, null);
    const kept = history([turnedDown]);
    await takeStep(kept, "undo");
    expect(kept).toEqual(history([turnedDown]));

    const failed = history([step(1, false)]);
    await takeStep(failed, "undo");
    expect(failed).toEqual(history());
  });
});

describe("madeFolder", () => {
  it.each([
    ["speed", [] as string[], undefined],
    ["arm/speed", ["arm"], undefined],
    ["arm/speed", [], "arm"],
    ["arm/tip/speed", ["arm"], "arm/tip"],
  ])("of %s with %j is %j", (path, had, made) => {
    expect(madeFolder(path, had)).toBe(made);
  });
});
