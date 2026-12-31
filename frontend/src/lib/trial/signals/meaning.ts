// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the signal pickers' "RAG search" section: the signals whose names and
// descriptions the search model finds for what is typed
// (utils/sensai/tools/signal_search.py), after the ones the box's own search
// finds. the page hands the server the open trial's signals once, which also
// starts embedding them, then asks for a search at a time, after typing pauses

import type { SignalSummary } from "../../shared/signal-description";

// how long typing has to pause before the server is asked
export const MEANING_DEBOUNCE_MS = 300;
// a query shorter than this is not worth a model
export const MIN_QUERY_LENGTH = 3;
// at most this many signals are shown in the section
export const MAX_SIMILAR = 5;
// how long to wait before asking again while the signals are still being embedded, and how many times
export const RETRY_MS = 1500;
export const MAX_RETRIES = 20;

interface Registered {
  enabled: boolean;
  key: string;
  ready: boolean;
}

interface Matches {
  ready: boolean;
  names: string[];
}

// what a picker's box searches for, read as words: the regular expression
// characters of the default mode are taken out, so `(xvelp|xvelr)` asks for
// `xvelp xvelr`, and a query too short to mean anything is empty
export function meaningQuery(search: string): string {
  const words = search
    .replace(/[()|.*+?[\]{}^$\\]/g, " ")
    .replace(/[/:_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  return words.length >= MIN_QUERY_LENGTH ? words : "";
}

// a short fingerprint of a trial's signals, so the page sends them again only
// when they changed
export function signalsFingerprint(columns: readonly string[], summaries: Record<string, SignalSummary>): string {
  let hash = 0x811c9dc5;
  const mix = (text: string) => {
    for (let i = 0; i < text.length; i++) {
      hash ^= text.charCodeAt(i);
      hash = Math.imul(hash, 0x01000193);
    }
  };
  for (const column of columns) mix(column + "\n");
  mix(JSON.stringify(summaries));
  return `${columns.length}:${(hash >>> 0).toString(16)}`;
}

// the picker's own item for a signal the server found: the signal itself when
// the picker lists whole signals, or its base (`Bodies/b/quat` for
// `Bodies/b/quat:w`) when it lists bases. undefined when the picker has neither
export function pickerItem(name: string, listed: ReadonlySet<string>): string | undefined {
  if (listed.has(name)) return name;
  const colon = name.lastIndexOf(":");
  if (colon > 0 && listed.has(name.slice(0, colon))) return name.slice(0, colon);
  return undefined;
}

// the signals to show in a picker's section: the server's, narrowed to what the
// picker lists and without repeats. a signal the picker's own search shows is
// shown here too
export function similarItems(names: readonly string[], listed: ReadonlySet<string>, limit = MAX_SIMILAR): string[] {
  const items: string[] = [];
  for (const name of names) {
    const item = pickerItem(name, listed);
    if (item === undefined || items.includes(item)) continue;
    items.push(item);
    if (items.length === limit) break;
  }
  return items;
}

export interface SignalMeaning {
  // whether the server searches signals by meaning, known after `register`
  enabled: boolean;
  register(columns: readonly string[], summaries: Record<string, SignalSummary>): Promise<void>;
  // the signals near `query` in meaning, or null when there is no search, it is
  // not ready or it failed
  // `only` is what the picker lists when that is not every signal, which is
  // all that is searched
  search(query: string, scope?: SearchScope): Promise<string[] | null>;
}

export interface SearchScope {
  only?: readonly string[];
}

export function signalMeaning(): SignalMeaning {
  let fingerprint = "";
  let key = "";
  let columns: readonly string[] = [];
  let summaries: Record<string, SignalSummary> = {};
  const state = { enabled: false };

  async function post(): Promise<void> {
    try {
      const resp = await fetch("/search-offer/signals", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ columns, column_metadata: summaries }),
      });
      const registered = resp.ok ? ((await resp.json()) as Registered) : null;
      state.enabled = registered?.enabled ?? false;
      key = state.enabled && registered ? registered.key : "";
    } catch {
      state.enabled = false;
      key = "";
    }
  }

  async function get(query: string, scope: SearchScope): Promise<Response | null> {
    try {
      return await fetch("/search-offer/signals/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ key, q: query, only: scope.only ?? null }),
      });
    } catch {
      return null;
    }
  }

  return {
    get enabled() {
      return state.enabled;
    },

    async register(newColumns, newSummaries) {
      const next = signalsFingerprint(newColumns, newSummaries);
      if (next === fingerprint) return;
      fingerprint = next;
      columns = newColumns;
      summaries = newSummaries;
      await post();
    },

    async search(query, scope = {}) {
      if (!state.enabled || !key || !query) return null;
      let resp = await get(query, scope);
      // the server forgot the trial (it was restarted), so give it the signals again
      if (resp?.status === 404) {
        await post();
        if (!key) return null;
        resp = await get(query, scope);
      }
      if (!resp?.ok) return null;
      const matches = (await resp.json()) as Matches;
      return matches.ready ? matches.names : null;
    },
  };
}
