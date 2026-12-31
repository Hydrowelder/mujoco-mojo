// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// runs at most `max` of the tasks handed to it at once, the rest in the order
// they came. A browser sends only about six requests to a server at a time, so
// an unbounded burst keeps everything else waiting, the connection check included.
export function limiter(max: number): <T>(task: () => Promise<T>) => Promise<T> {
  let running = 0;
  const waiting: (() => void)[] = [];
  return async <T>(task: () => Promise<T>): Promise<T> => {
    if (running < max) running += 1;
    else await new Promise<void>((resolve) => waiting.push(resolve));
    try {
      return await task();
    } finally {
      // the slot passes straight to the next task, so it is never up for grabs
      const next = waiting.shift();
      if (next) next();
      else running -= 1;
    }
  };
}
