// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// how a lab SensAI changed or built reaches the Signal Lab's tabs. the trial
// viewer takes it through window events while its page is open; on any other
// page it goes straight to the tabs in storage.

import { isReusableLabTab, legacyLabTabs, type LabTab } from "../lab/library/tabs";
import { loadTabsFromStorage, newTabId, persistTabsToStorage } from "../shared/widgets/tab-session";

export const LAB_TABS_KEY = "mojo:lab:tabs";
export const LAB_ACTIVE_KEY = "mojo:lab:activeTab";

export const LAB_READ_EVENT = "mojo-sensai-lab-read";
export const LAB_UPDATE_EVENT = "mojo-sensai-lab-update";
export const LAB_OPEN_EVENT = "mojo-sensai-lab-open";
export const LAB_MOVE_EVENT = "mojo-sensai-lab-move";

// a move of a saved lab, or folder of them, that a reply offers on a button
export interface LabMove {
  source: string;
  // the folder it goes into, empty for the top
  into: string;
  is_folder: boolean;
  // set once it has been made, so it is not offered again
  done?: boolean;
}

export interface LabMoveDetail {
  move: LabMove;
  // whether it was made, filled in by the page that took it
  moved?: Promise<boolean>;
}

// the tab a chat message is sent with
export interface OpenLab {
  tab_id: string;
  name: string;
  graph: object | null;
  // the note node whose editor is open
  note?: number;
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

// what an earlier update of the same message did to the tab, for the ones after it
export interface LabFollow {
  // the name that update gave the tab, which the tab takes the new one over from
  name: string;
  // the tab was built by the message, so it is laid out again as it grows
  arrange: boolean;
}

export interface LabUpdateDetail {
  update: LabUpdate;
  sent: OpenLab | null;
  follow?: LabFollow | undefined;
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
  flags?: { bypass?: boolean };
  inputs?: { label?: string }[];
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
// the editor works out again on loading are left out, and so are the positions
// when `positions` is false, which a lab being laid out again moves on its own.
export function labSignature(graph: object | null, positions = true): string {
  const { nodes = [], links = [], groups = [] } = (graph ?? {}) as GraphShape;
  return JSON.stringify({
    nodes: [...nodes]
      .sort((a, b) => (a.id ?? 0) - (b.id ?? 0))
      .map((n) => [
        n.id,
        n.type,
        n.title ?? "",
        // a saved position is a list, or a typed array's keys in an older lab
        positions ? Object.values(n.pos ?? {}).map((v) => Math.round(Number(v))) : null,
        Object.entries(n.properties ?? {}).sort(([a], [b]) => a.localeCompare(b)),
        !!n.flags?.bypass,
        (n.inputs ?? []).flatMap((slot, at) => (slot.label ? [[at, slot.label]] : [])),
      ]),
    links,
    groups,
  });
}

// the graph with the nodes it shares with `held` where `held` has them
function keepPositions(graph: object, held: object | null): object {
  const places = new Map(((held as GraphShape | null)?.nodes ?? []).map((n) => [n.id, n.pos]));
  const shape = graph as GraphShape;
  return {
    ...graph,
    nodes: (shape.nodes ?? []).map((n) => (places.has(n.id) ? { ...n, pos: places.get(n.id) } : n)),
  };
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
// sent, so an edit made while SensAI worked is never overwritten. an update
// that follows another of the same message is given that one's tab as `sent`,
// and keeps the places the tab's nodes were moved to unless the tab is being
// laid out again as it grows.
export function applyLabUpdate(
  tabs: LabTab[],
  activeId: string,
  update: LabUpdate,
  sent: OpenLab | null,
  follow?: LabFollow,
): AppliedLab {
  const target = tabs.find((t) => t.id === update.tab_id);
  const places = !follow;

  if (
    target &&
    sent?.tab_id === target.id &&
    labSignature(target.graph, places) === labSignature(sent.graph, places)
  ) {
    const previous = target.graph;
    // a tab with no baseline would take the change as its clean state
    target.savedState ??= nodeCount(previous) ? JSON.stringify(previous) : "";
    target.graph = follow && !follow.arrange ? keepPositions(update.graph, previous) : update.graph;
    target.dirty = true;
    target.preview = false;
    if (!nodeCount(previous) || follow?.arrange) target.arrange = true;
    // SensAI may have named it, unless the tab was renamed since
    const from = follow ? follow.name : sent.name;
    if (target.name === from) target.name = update.name;
    return { tab: target, previous, activate: false };
  }

  // a name SensAI gave is the copy's own
  const named = update.name !== (follow ? follow.name : sent?.name);
  const fields = {
    name: target?.name && !named ? `${target.name} copy` : update.name,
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

export function sendLabUpdate(update: LabUpdate, sent: OpenLab | null, follow?: LabFollow): LabUpdate {
  const detail: LabUpdateDetail = { update, sent, follow };
  window.dispatchEvent(new CustomEvent(LAB_UPDATE_EVENT, { detail }));
  if (detail.applied) return detail.applied;
  const { tabs, activeId } = loadLabTabs();
  const applied = applyLabUpdate(tabs, activeId, update, sent, follow);
  persistLabTabs(tabs, applied.activate ? applied.tab.id : activeId);
  return appliedUpdate(applied, update);
}

// where a move leaves what it moves. here and not with the sidebar's code, which
// every page would then download for it
export function movedTo(move: LabMove): string {
  const leaf = move.source.slice(move.source.lastIndexOf("/") + 1);
  return move.into ? `${move.into}/${leaf}` : leaf;
}

// a move goes through the page with the Signal Lab, whose open tabs and plots
// have to follow the new names. null when no page here has one
export function moveLabInViewer(move: LabMove): Promise<boolean> | null {
  const detail: LabMoveDetail = { move };
  window.dispatchEvent(new CustomEvent(LAB_MOVE_EVENT, { detail }));
  return detail.moved ?? null;
}

// false when no page here has a Signal Lab to open
export function openLabInViewer(lab: LabUpdate): boolean {
  const event = new CustomEvent(LAB_OPEN_EVENT, { detail: lab, cancelable: true });
  window.dispatchEvent(event);
  return event.defaultPrevented;
}
