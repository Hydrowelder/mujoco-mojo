// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the letter a landing's score earns, as a share of its world's par, and the bar showing what the next one takes

// each letter with the share of par it takes, lowest first
export const RANKS = [["F", 0], ["D", 0.35], ["C", 0.5], ["B", 0.65], ["A", 0.8], ["S", 0.92]] as const;

export interface Rank {
  letter: (typeof RANKS)[number][0];
  share: number; // of par
  next?: { letter: (typeof RANKS)[number][0]; points: number }; // more points wanted for the letter above
}

export function rankOf(score: number, par: number): Rank {
  const share = score / par;
  const at = Math.max(0, RANKS.filter(([, from]) => share >= from).length - 1);
  const above = RANKS[at + 1];
  return {
    letter: RANKS[at]![0],
    share,
    next: above && { letter: above[0], points: Math.ceil(above[1] * par - score) },
  };
}

const COLORS: Partial<Record<Rank["letter"], string>> = { F: "text-danger-500", A: "text-success-500", S: "text-warning-500" };

export function rankBar(): string {
  const gates = RANKS.slice(1)
    .map(([letter, from]) => `<span class="absolute -top-0.5 h-3.5 w-0.5 bg-white" style="left: ${100 * from}%"></span><span class="absolute top-3.5 -translate-x-1/2 font-mono text-[11px] text-slate-300" style="left: ${100 * from}%">${letter}</span>`)
    .join("");
  return `<div data-rank class="mt-2">
    <p class="flex items-baseline justify-between"><span class="text-xs text-slate-400">Rank <span data-letter class="text-3xl font-black"></span></span><span data-next class="text-xs text-slate-400"></span></p>
    <div class="relative mt-1 mb-5 h-2.5 rounded bg-slate-800"><div data-fill class="h-full rounded bg-accent-500"></div>${gates}</div>
  </div>`;
}

// fills the bar in `within` for a score so far
export function showRank(within: HTMLElement, score: number, par: number): void {
  const bar = within.querySelector("[data-rank]");
  if (!bar) return;
  const { letter, share, next } = rankOf(score, par);
  const shown = bar.querySelector<HTMLElement>("[data-letter]")!;
  shown.textContent = letter;
  shown.className = `text-3xl font-black ${COLORS[letter] ?? "text-slate-100"}`;
  bar.querySelector("[data-next]")!.textContent =
    `${Math.round(100 * share)}% of par · ${next ? `${next.points} pts to ${next.letter}` : "top rank"}`;
  bar.querySelector<HTMLElement>("[data-fill]")!.style.width = `${100 * Math.max(0, Math.min(1, share))}%`;
}
