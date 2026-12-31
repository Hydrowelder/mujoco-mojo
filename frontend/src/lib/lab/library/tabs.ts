// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the part of the Signal Lab's tabs that every page needs, since a SensAI reply
// can add a lab from any of them. the rest of the lab logic is in lib/lab/schemas.ts.

import { newTabId } from "../../shared/widgets/tab-session";

export interface LabTab {
  id: string;
  name: string;
  graph: object | null;
  savedState: string | null; // JSON of the graph at last save/load; null = never saved
  dirty: boolean;
  viewport: { scale: number; offset: [number, number] } | null; // remembered pan/zoom
  arrange?: boolean; // lay the nodes out the next time it shows
  preview?: boolean; // opened only to look at, so the next lab opened takes its place. editing or saving keeps it
  savedAs?: string; // the saved lab it holds, which it saves over without asking
  revision?: string; // of that lab when the tab last read or saved it
}

// the tab a page load starts with when there is no saved tab list: the old
// single-lab format, a name and a draft graph under their own keys
export function legacyLabTabs(): { tabs: LabTab[]; activeId: string } {
  const name = localStorage.getItem("mojo:lab:name") ?? "";
  const graph = (() => {
    try {
      const s = localStorage.getItem("mojo:lab:draft");
      return s ? (JSON.parse(s) as object) : null;
    } catch {
      return null;
    }
  })();
  const id = newTabId();
  return {
    tabs: [
      {
        id,
        name,
        graph,
        savedState: null,
        dirty: false,
        viewport: null,
      },
    ],
    activeId: id,
  };
}

// an untitled tab with no unsaved changes can be reused for the lab being
// opened instead of adding a new tab
export function isReusableLabTab(tab: LabTab): boolean {
  return !tab.name && !tab.dirty;
}

// the tabs with `tab`, a lab just opened, in them: in place of a blank tab that is showing, else of the previewed one,
// else at the end. it has an id of its own, so it starts with no undo history of what was there
export function placeLabTab(tabs: LabTab[], activeId: string, tab: LabTab): LabTab[] {
  const active = tabs.find((t) => t.id === activeId);
  const replaced = active && isReusableLabTab(active) ? active : tabs.find((t) => t.preview);
  return replaced ? tabs.map((t) => (t === replaced ? tab : t)) : [...tabs, tab];
}
