// how a lab SensAI changed or built reaches the Signal Lab's tabs. the trial
// viewer takes it through window events while its page is open; on any other
// page it goes straight to the tabs in storage.

import { isReusableLabTab, legacyLabTabs, type LabTab } from "./lab-tabs";
import { loadTabsFromStorage, newTabId, persistTabsToStorage } from "./tab-session";

export const LAB_TABS_KEY = "mojo:lab:tabs";
export const LAB_ACTIVE_KEY = "mojo:lab:activeTab";

export const LAB_READ_EVENT = "mojo-sensai-lab-read";
export const LAB_UPDATE_EVENT = "mojo-sensai-lab-update";
export const LAB_OPEN_EVENT = "mojo-sensai-lab-open";

// the tab a chat message is sent with
export interface OpenLab {
  tab_id: string;
  name: string;
  graph: object | null;
}

// a lab as a reply carries it; tab_id is null for one that is not in a tab yet
export interface LabUpdate {
  tab_id: string | null;
  name: string;
  graph: object;
}

export interface LabReadDetail {
  lab?: OpenLab | null;
}

export interface LabUpdateDetail {
  update: LabUpdate;
  sent: OpenLab | null;
  // the lab as it went into a tab, filled in by the page that took it
  applied?: LabUpdate;
}

export function loadLabTabs(): { tabs: LabTab[]; activeId: string } {
  return loadTabsFromStorage<LabTab>(LAB_TABS_KEY, LAB_ACTIVE_KEY, legacyLabTabs);
}

export function persistLabTabs(tabs: LabTab[], activeId: string): void {
  persistTabsToStorage(LAB_TABS_KEY, LAB_ACTIVE_KEY, tabs, activeId);
}

export function openLabOf(tab: LabTab | undefined): OpenLab | null {
  return tab ? { tab_id: tab.id, name: tab.name, graph: tab.graph } : null;
}

interface GraphNode {
  id?: number;
  type?: string;
  title?: string;
  pos?: object;
  properties?: Record<string, unknown>;
}

interface GraphShape {
  nodes?: GraphNode[];
  links?: unknown[];
  groups?: unknown[];
}

function nodeCount(graph: object | null): number {
  return (graph as GraphShape | null)?.nodes?.length ?? 0;
}

// what a person can change about a lab. pan, zoom and the colors and sizes
// LiteGraph works out again on loading are left out.
export function labSignature(graph: object | null): string {
  const { nodes = [], links = [], groups = [] } = (graph ?? {}) as GraphShape;
  return JSON.stringify({
    nodes: [...nodes]
      .sort((a, b) => (a.id ?? 0) - (b.id ?? 0))
      .map((n) => [
        n.id,
        n.type,
        n.title ?? "",
        // LiteGraph writes a position as a list or as a typed array's keys
        Object.values(n.pos ?? {}).map((v) => Math.round(Number(v))),
        Object.entries(n.properties ?? {}).sort(([a], [b]) => a.localeCompare(b)),
      ]),
    links,
    groups,
  });
}

export interface AppliedLab {
  tab: LabTab;
  // what the tab held before, when it was changed in place
  previous: object | null;
  // the tab is new or was blank, so it should be the one showing
  activate: boolean;
}

// puts a lab from a reply into the tabs, changing the given list. the tab the
// message was sent with is changed in place only when it is still as it was
// sent, so an edit made while SensAI worked is never overwritten.
export function applyLabUpdate(
  tabs: LabTab[],
  activeId: string,
  update: LabUpdate,
  sent: OpenLab | null,
): AppliedLab {
  const target = tabs.find((t) => t.id === update.tab_id);

  if (target && sent?.tab_id === target.id && labSignature(target.graph) === labSignature(sent.graph)) {
    const previous = target.graph;
    // a tab with no baseline would take the change as its clean state
    target.savedState ??= nodeCount(previous) ? JSON.stringify(previous) : "";
    target.graph = update.graph;
    target.dirty = true;
    if (!nodeCount(previous)) target.arrange = true;
    return { tab: target, previous, activate: false };
  }

  const fields = {
    name: target?.name ? `${target.name} copy` : update.name,
    graph: update.graph,
    // no saved lab matches it, so it is unsaved until the user saves it
    savedState: "",
    dirty: true,
    // a brand new lab is laid out once, when it first shows
    ...(update.tab_id === null ? { arrange: true } : {}),
  };

  const active = tabs.find((t) => t.id === activeId);
  if (!target && active && isReusableLabTab(active) && !nodeCount(active.graph)) {
    Object.assign(active, fields);
    return { tab: active, previous: null, activate: true };
  }

  const tab: LabTab = { id: newTabId(), viewport: null, ...fields };
  tabs.push(tab);
  return { tab, previous: null, activate: true };
}

// the reply's copy of an applied lab, which names the tab it went into
export function appliedUpdate(applied: AppliedLab, update: LabUpdate): LabUpdate {
  return { tab_id: applied.tab.id, name: applied.tab.name, graph: update.graph };
}

// the lab tab a message is about: what the trial viewer is showing, else what
// was stored
export function readOpenLab(): OpenLab | null {
  const detail: LabReadDetail = {};
  window.dispatchEvent(new CustomEvent(LAB_READ_EVENT, { detail }));
  if (detail.lab !== undefined) return detail.lab;
  const { tabs, activeId } = loadLabTabs();
  return openLabOf(tabs.find((t) => t.id === activeId));
}

export function sendLabUpdate(update: LabUpdate, sent: OpenLab | null): LabUpdate {
  const detail: LabUpdateDetail = { update, sent };
  window.dispatchEvent(new CustomEvent(LAB_UPDATE_EVENT, { detail }));
  if (detail.applied) return detail.applied;
  const { tabs, activeId } = loadLabTabs();
  const applied = applyLabUpdate(tabs, activeId, update, sent);
  persistLabTabs(tabs, applied.activate ? applied.tab.id : activeId);
  return appliedUpdate(applied, update);
}

// false when no page here has a Signal Lab to open
export function openLabInViewer(lab: LabUpdate): boolean {
  const event = new CustomEvent(LAB_OPEN_EVENT, { detail: lab, cancelable: true });
  window.dispatchEvent(event);
  return event.defaultPrevented;
}
