// the part of the Signal Lab's tabs that every page needs, since a SensAI reply
// can add a lab from any of them. the rest of the lab logic is in lab.ts.

import { newTabId } from "./tab-session";

export interface LabTab {
  id: string;
  name: string;
  graph: object | null;
  savedState: string | null; // JSON of the graph at last save/load; null = never saved
  dirty: boolean;
  viewport: { scale: number; offset: [number, number] } | null; // remembered pan/zoom
  arrange?: boolean; // lay the nodes out the next time it shows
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
