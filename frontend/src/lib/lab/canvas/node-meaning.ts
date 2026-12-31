// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the Add Node picker's "RAG search" section: the nodes whose descriptions the search model finds for what is typed
// (utils/sensai/tools/node_search.py), after the ones the box's own search finds. the server only embeds Mojo's
// own node texts, so there is nothing to register: the first ask starts it, and it is asked again while that is going on

import { MAX_RETRIES, MIN_QUERY_LENGTH, RETRY_MS } from "../../trial/signals/meaning";

interface Matches {
  enabled: boolean;
  ready: boolean;
  keys: string[];
}

export interface NodeMeaning {
  // the keys of the nodes near `query` in meaning, or null when there is no search, it is not ready, it failed, or `stale` says the answer is no longer wanted
  search(query: string, stale?: () => boolean): Promise<string[] | null>;
  // starts the server embedding the nodes, so the first real search does not have to wait
  warm(): Promise<void>;
}

const sleep = (ms: number): Promise<void> => new Promise((done) => setTimeout(done, ms));

export function nodeMeaning(): NodeMeaning {
  // false once the server says there is no search, so it is not asked again until the page is
  let off = false;

  async function ask(query: string): Promise<Matches | null> {
    try {
      const resp = await fetch("/search-offer/nodes/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ q: query }),
      });
      return resp.ok ? ((await resp.json()) as Matches) : null;
    } catch {
      return null;
    }
  }

  return {
    async warm() {
      if (off) return;
      const answer = await ask("");
      if (answer && !answer.enabled) off = true;
    },

    async search(query, stale = () => false) {
      if (off || query.length < MIN_QUERY_LENGTH) return null;
      for (let tries = 0; tries <= MAX_RETRIES; tries++) {
        const answer = await ask(query);
        if (stale()) return null;
        if (!answer) return null;
        if (!answer.enabled) {
          off = true;
          return null;
        }
        if (answer.ready) return answer.keys;
        await sleep(RETRY_MS);
        if (stale()) return null;
      }
      return null;
    },
  };
}
