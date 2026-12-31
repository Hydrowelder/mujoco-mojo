// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// what SensAI's chat window (partials/_sensai.html) says about search by meaning: in its header whether searches use
// it, and above the message box how far the docs have got in being indexed for it, whichever process is doing that.
// the server is only asked while the window is open

export const POLL_MS = 1500;
// the status changes far less often than a bar moves
export const STATUS_POLL_MS = 5000;

export interface IndexProgress {
  stage: string;
  done: number;
  // 0 when there is no telling how much there is to do
  total: number;
  // such as "about 40s left", or empty while there is no telling
  left: string;
}

export interface SearchStatus {
  by_meaning: boolean;
  detail: string;
  // where the open trial's signals have got in being embedded, empty when they are not searched by meaning
  signals?: "" | "indexing" | "ready";
}

// the header's label for how searches are made: the docs' search, and whether the signals are being embedded or are done. embedding a trial's signals takes seconds, less than the time between two asks, so the label has to keep saying that they are done
export function searchLabel(status: SearchStatus | null): string {
  const base = status?.by_meaning ? "RAG search" : "Basic search";
  if (status?.signals === "indexing") return `${base}, indexing signals...`;
  return status?.signals === "ready" ? `${base} + signals` : base;
}

export function percentDone(progress: IndexProgress | null): number | null {
  if (!progress?.total) return null;
  return Math.floor((100 * progress.done) / progress.total);
}

// holds the latest reply from `url`, asked for again and again while followed
function polled<T>(url: string, every: number) {
  return {
    latest: null as T | null,
    watching: false,
    // tells a reply that arrives after the window was closed that nobody is waiting for it
    round: 0,
    timer: undefined as ReturnType<typeof setTimeout> | undefined,

    follow(open: boolean) {
      if (open === this.watching) return;
      this.watching = open;
      this.round += 1;
      clearTimeout(this.timer);
      if (open) void this.poll(this.round);
    },

    async poll(round: number) {
      let latest: T | null = null;
      try {
        const resp = await fetch(url);
        if (resp.ok) latest = (await resp.json()) as T | null;
      } catch {
        latest = null;
      }
      if (round !== this.round) return;
      this.latest = latest;
      this.timer = setTimeout(() => void this.poll(round), every);
    },

    destroy() {
      this.follow(false);
    },
  };
}

export function searchStatus() {
  return {
    ...polled<SearchStatus>("/search-offer/status", STATUS_POLL_MS),

    get label(): string {
      return searchLabel(this.latest);
    },
  };
}

export function indexProgress() {
  return {
    ...polled<IndexProgress>("/search-offer/progress", POLL_MS),

    get percent(): number | null {
      return percentDone(this.latest);
    },

    // what is said beside the stage
    get detail(): string {
      const percent = this.percent === null ? "" : `${this.percent}%`;
      return [percent, this.latest?.left].filter(Boolean).join(", ");
    },
  };
}
