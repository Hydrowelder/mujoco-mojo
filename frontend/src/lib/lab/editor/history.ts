// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// undo and redo, one stack for each tab. a state is the graph as a string

export const HISTORY_LIMIT = 50;

interface Stack {
  states: string[];
  // when each was made, so the page can tell it from a change to the saved labs
  times: number[];
  index: number;
  // a change made to the tab's graph from outside the canvas, to be recorded once it shows
  pending?: { at: number; fold: boolean };
  // the states were rewritten, which is not a change of its own
  renamed?: boolean;
}

const stack = (): Stack => ({ states: [], times: [], index: -1 });

// whether two states differ in what a person would see, which the caller knows how to tell
export type Same = (a: string, b: string) => boolean;

export function labHistories(same: Same = (a, b) => a === b) {
  const tabs = new Map<string, Stack>();
  let active = stack();

  const of = (tab: string): Stack => {
    let found = tabs.get(tab);
    if (!found) tabs.set(tab, (found = stack()));
    return found;
  };

  return {
    // makes a tab's stack the one that records, undo and redo work on
    show(tab: string | null): void {
      active = tab ? of(tab) : stack();
    },

    // keeps `state` as a step. gives whether it is a change, which the first state of a tab is not
    record(state: string): boolean {
      // a change made in steps takes the place of the one before it, so it undoes as one
      const fold = !!active.pending?.fold && active.index > 0;
      const at = active.pending?.at ?? Date.now();
      delete active.pending;
      const held = active.states[active.index];
      if (held !== undefined && same(held, state)) return false;
      const kept = active.index + (fold ? 0 : 1);
      active.states = [...active.states.slice(0, kept), state];
      active.times = [...active.times.slice(0, kept), at];
      if (active.states.length > HISTORY_LIMIT) {
        active.states.shift();
        active.times.shift();
      }
      active.index = active.states.length - 1;
      return kept > 0;
    },

    // what the canvas has to record or rewrite when it shows the active tab
    settle(state: string): boolean {
      const renamed = active.renamed;
      delete active.renamed;
      if (!active.states.length || active.pending) return this.record(state);
      if (renamed) active.states[active.index] = state;
      return false;
    },

    // puts `state` in place of the current step, for a change that is part of the one before it
    replace(state: string): void {
      if (active.index >= 0) active.states[active.index] = state;
    },

    undo(): string | null {
      return active.index > 0 ? active.states[--active.index]! : null;
    },

    redo(): string | null {
      return active.index < active.states.length - 1 ? active.states[++active.index]! : null;
    },

    undoAt: (): number | null => (active.index > 0 ? active.times[active.index]! : null),

    redoAt: (): number | null => active.times[active.index + 1] ?? null,

    // notes a change made to a tab's graph from outside the canvas, so that undo can take it back
    outside(tab: string, before: string | null, fold: boolean): void {
      const history = of(tab);
      if (before !== null && !history.states.length) {
        history.states = [before];
        history.times = [0];
        history.index = 0;
      }
      history.pending = { at: Date.now(), fold };
    },

    // the saved labs that the states read were renamed, so every state has to read them by their new names
    map(rename: (state: string) => string): void {
      for (const history of tabs.values()) {
        history.states = history.states.map(rename);
        history.renamed = true;
      }
    },

    discard(tab: string): void {
      tabs.delete(tab);
    },
  };
}

export type LabHistories = ReturnType<typeof labHistories>;
