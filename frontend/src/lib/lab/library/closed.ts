// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the Signal Lab's recently closed tabs, which can be reopened as a browser's can

import { isReusableLabTab, type LabTab } from "./tabs";

// how many closed tabs are kept
export const CLOSED_LIMIT = 10;

export interface ClosedLabTab {
  tab: LabTab;
  // where it was in the strip
  index: number;
}

// a tab with a name or unsaved nodes has something to bring back, a blank one has not
export const worthReopening = (tab: LabTab): boolean => !isReusableLabTab(tab);

// the closed tabs with those of `closing` that were in `tabs` added, the latest last. a copy is kept, since the tab
// object may be a reactive proxy that the page goes on changing
export function rememberClosed(closed: ClosedLabTab[], tabs: LabTab[], closing: ReadonlySet<string>): ClosedLabTab[] {
  const added = tabs.flatMap((tab, index) =>
    closing.has(tab.id) && worthReopening(tab) ? [{ tab: JSON.parse(JSON.stringify(tab)) as LabTab, index }] : [],
  );
  return [...closed, ...added].slice(-CLOSED_LIMIT);
}

export interface Reopened {
  tabs: LabTab[];
  closed: ClosedLabTab[];
  tab: LabTab;
}

// the latest closed tab put back where it was, or in place of the blank tab that is showing, or null when none is kept
export function reopenClosed(tabs: LabTab[], activeId: string, closed: ClosedLabTab[]): Reopened | null {
  const last = closed.at(-1);
  if (!last) return null;
  const rest = closed.slice(0, -1);
  const active = tabs.find((t) => t.id === activeId);
  if (active && isReusableLabTab(active)) {
    return { tabs: tabs.map((t) => (t === active ? last.tab : t)), closed: rest, tab: last.tab };
  }
  const at = Math.min(last.index, tabs.length);
  return { tabs: [...tabs.slice(0, at), last.tab, ...tabs.slice(at)], closed: rest, tab: last.tab };
}
