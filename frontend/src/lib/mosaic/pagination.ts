// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// shows a long list a page at a time, so a job of thousands of trials does not draw them all at once

export const PAGE_SIZE = 200;

// the page asked for, and the key of what the list held then
export interface PageState {
  page: number;
  key: string;
}

export const firstPage = (): PageState => ({ page: 0, key: "" });

// the page to show: the one asked for, until the list is filtered, ordered or zoomed anew (its key changes), which starts it over
export const pageOf = (state: PageState, key: string): number => (state.key === key ? state.page : 0);

export interface Page<T> {
  items: T[];
  // the page shown, counted from 0, and how many there are
  page: number;
  pages: number;
  total: number;
  // the first and last place of the items among all of them, counted from 1
  from: number;
  to: number;
}

// a page past the end, such as after the list shrank, shows the last one
export function paginate<T>(list: readonly T[], page: number, size = PAGE_SIZE): Page<T> {
  const pages = Math.max(1, Math.ceil(list.length / size));
  const at = Math.min(Math.max(0, Math.trunc(page) || 0), pages - 1);
  const start = at * size;
  const items = list.slice(start, start + size);
  return { items, page: at, pages, total: list.length, from: items.length > 0 ? start + 1 : 0, to: start + items.length };
}

export const pageRange =(page: Page<unknown>): string => `${page.from}-${page.to} of ${page.total}`;
