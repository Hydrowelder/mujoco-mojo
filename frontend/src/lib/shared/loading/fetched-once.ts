// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// a function that fetches something the first time it is asked and gives the same thing after, but forgets a
// failure, so a fetch that failed (the page was offline) is tried again the next time. it is the way the Dojo loads
// a large library on first use (KaTeX, CodeMirror, the Lab's editor), and is a module of its own so a loader shares
// nothing else between the pages that use it
export function fetchedOnce<T>(fetchIt: () => Promise<T>): () => Promise<T> {
  let loading: Promise<T> | null = null;
  return () =>
    (loading ??= fetchIt().catch((error: unknown) => {
      loading = null;
      throw error;
    }));
}
