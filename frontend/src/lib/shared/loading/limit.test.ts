// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { limiter } from "./limit";

// tasks the test finishes by hand, in any order
function manual() {
  const started: number[] = [];
  const finish: (() => void)[] = [];
  const task = (id: number) => () => {
    started.push(id);
    return new Promise<number>((resolve) => finish.push(() => resolve(id)));
  };
  return { started, finish, task };
}

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

describe("limiter", () => {
  it("starts no more than the limit, and the rest in order as slots free", async () => {
    const limit = limiter(2);
    const { started, finish, task } = manual();
    const results = [1, 2, 3, 4].map((id) => limit(task(id)));
    await settle();
    expect(started).toEqual([1, 2]);

    finish[1]!();
    await settle();
    expect(started).toEqual([1, 2, 3]);

    finish[0]!();
    await settle();
    expect(started).toEqual([1, 2, 3, 4]);

    finish[2]!();
    finish[3]!();
    expect(await Promise.all(results)).toEqual([1, 2, 3, 4]);
  });

  it("frees the slot of a task that fails", async () => {
    const limit = limiter(1);
    const failed = limit(() => Promise.reject(new Error("no")));
    const next = limit(() => Promise.resolve("yes"));

    await expect(failed).rejects.toThrow("no");
    expect(await next).toBe("yes");
  });

  it("does not let a newcomer past a task that was waiting", async () => {
    const limit = limiter(1);
    const { started, finish, task } = manual();
    void limit(task(1));
    void limit(task(2));
    await settle();

    finish[0]!();
    void limit(task(3));
    await settle();
    expect(started).toEqual([1, 2]);
  });
});
