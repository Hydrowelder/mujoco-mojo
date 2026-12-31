// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { describe, expect, it } from "vitest";

import { rankBar, rankOf, RANKS, showRank } from "./rank";
import { WORLDS } from "./worlds";

describe("rank", () => {
  it("goes by the share of par, and says what the next letter takes", () => {
    expect(rankOf(0, 1000)).toMatchObject({ letter: "F", next: { letter: "D", points: 350 } });
    expect(rankOf(649, 1000)).toMatchObject({ letter: "C", next: { letter: "B", points: 1 } });
    expect(rankOf(650, 1000)).toMatchObject({ letter: "B", next: { letter: "A", points: 150 } });
    expect(rankOf(1200, 1000)).toEqual({ letter: "S", share: 1.2, next: undefined });
  });

  it("can be reached to the top in every world", () => {
    // a landing, the least fuel and time a good one takes, and the rest in full
    for (const { par } of WORLDS) expect(par * RANKS.at(-1)![1]).toBeLessThan(1900);
  });

  it("fills its bar", () => {
    document.body.innerHTML = rankBar();
    showRank(document.body, 825, 1000);
    expect(document.querySelector("[data-letter]")!.textContent).toBe("A");
    expect(document.querySelector("[data-next]")!.textContent).toBe("83% of par · 95 pts to S");
    expect(document.querySelector<HTMLElement>("[data-fill]")!.style.width).toBe("82.5%");
  });
});
