// the bar above SensAI's message box (partials/_sensai.html) while the docs are indexed for search by meaning,
// whichever process is doing it. the server is only asked while the chat window is open

export const POLL_MS = 1500;

export interface IndexProgress {
  stage: string;
  done: number;
  // 0 when there is no telling how much there is to do
  total: number;
  // such as "about 40s left", or empty while there is no telling
  left: string;
}

export function percentDone(progress: IndexProgress | null): number | null {
  if (!progress?.total) return null;
  return Math.floor((100 * progress.done) / progress.total);
}

export function indexProgress() {
  return {
    progress: null as IndexProgress | null,
    watching: false,
    // tells a reply that arrives after the window was closed that nobody is waiting for it
    round: 0,
    timer: undefined as ReturnType<typeof setTimeout> | undefined,

    get percent(): number | null {
      return percentDone(this.progress);
    },

    // what is said beside the stage
    get detail(): string {
      const percent = this.percent === null ? "" : `${this.percent}%`;
      return [percent, this.progress?.left].filter(Boolean).join(", ");
    },

    follow(open: boolean) {
      if (open === this.watching) return;
      this.watching = open;
      this.round += 1;
      clearTimeout(this.timer);
      if (open) void this.poll(this.round);
    },

    async poll(round: number) {
      let progress: IndexProgress | null = null;
      try {
        const resp = await fetch("/search-offer/progress");
        if (resp.ok) progress = (await resp.json()) as IndexProgress | null;
      } catch {
        progress = null;
      }
      if (round !== this.round) return;
      this.progress = progress;
      this.timer = setTimeout(() => void this.poll(round), POLL_MS);
    },

    destroy() {
      this.follow(false);
    },
  };
}
