// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the Signal Lab's sidebar of saved labs (partials/trial_viewer/_signal_lab.html): whether it is shown, which is saved,
// its width, set by dragging its edge as the other sidebars are (lib/shell/sidebar-width.ts), and what dragging its rows
// does. the list itself is the trial viewer's state

import type { LabSchema } from "../schemas";
import { KEY_STEP, LAB_LIST_WIDTH, applyWidth, clampWidth, dragEdge, loadWidth, saveWidth } from "../../shell/sidebar-width";

export const LAB_LIST_HIDDEN_KEY = "mojo-lab-list-hidden";

// what a dragged row carries, so that no other drag is taken for one
export const LAB_DRAG_TYPE = "application/x-mojo-lab";

export interface LabDrag {
  // a lab's name, or a folder's path
  path: string;
  folder: boolean;
}

// the row whose name is being typed: a lab or folder to rename, with `new` the folder that gets a new lab or folder in
// it, or with `save` a new row for the open lab, which has no name to be saved under yet
export interface LabEdit {
  kind: "new" | "rename" | "save";
  path: string;
  folder: boolean;
}

// the folder a lab or a folder is in, empty at the top
export function folderOf(path: string): string {
  return path.slice(0, Math.max(0, path.lastIndexOf("/")));
}

// its name without the folders it is in
export function leafOf(path: string): string {
  return path.slice(path.lastIndexOf("/") + 1);
}

// which folders are collapsed, once the folder `from` is at `to`
export function movedFolderState(collapsed: Record<string, boolean>, from: string, to: string): Record<string, boolean> {
  return Object.fromEntries(
    Object.entries(collapsed).map(([path, shut]) => [
      path === from || path.startsWith(`${from}/`) ? to + path.slice(from.length) : path,
      shut,
    ]),
  );
}

// whether dropping it on the folder `into` would move it anywhere it can go
export function canMoveLab(drag: LabDrag, into: string): boolean {
  if (into === folderOf(drag.path)) return false;
  return !drag.folder || (into !== drag.path && !into.startsWith(`${drag.path}/`));
}

// the new name of each moved lab by its old one
export type MovedLabs = Record<string, string>;

const movedName = (name: string, moved: MovedLabs): string | undefined => (Object.hasOwn(moved, name) ? moved[name] : undefined);

// a `Lab/<name>/<output>` signal under its lab's new name, and any other string as it is
// a deleted lab that can still be restored (dojo/lab_trash.py)
export interface TrashedLab {
  id: string;
  name: string;
  deleted: number; // milliseconds
}

const TRASH_DAYS = 7;
const DAY_MS = 24 * 60 * 60 * 1000;

export function trashTimeLeft(deleted: number, now: number = Date.now()): string {
  const days = Math.max(1, Math.ceil((deleted + TRASH_DAYS * DAY_MS - now) / DAY_MS));
  return days === 1 ? "1 day left" : `${days} days left`;
}

export function renameLabColumn(column: string, moved: MovedLabs): string {
  if (!column.startsWith("Lab/")) return column;
  const end = column.lastIndexOf("/");
  const name = movedName(column.slice("Lab/".length, end), moved);
  return name === undefined ? column : `Lab/${name}${column.slice(end)}`;
}

// `value`, a graph or a plot config, with every reference to a moved lab following its new name, as the server does for
// the saved files (lab_move.py). what holds no reference is returned as the very same object
export function renameLabRefs<T>(value: T, moved: MovedLabs): T {
  if (typeof value === "string") return renameLabColumn(value, moved) as T;
  if (Array.isArray(value)) {
    const items = value.map((v: unknown) => renameLabRefs(v, moved));
    return items.some((v, i) => v !== value[i]) ? (items as T) : value;
  }
  if (value === null || typeof value !== "object") return value;

  let changed = false;
  const entries = Object.entries(value).map(([key, v]) => {
    const entry = [renameLabColumn(key, moved), renameLabRefs(v as unknown, moved)] as const;
    changed ||= entry[0] !== key || entry[1] !== v;
    return entry;
  });
  const renamed = Object.fromEntries(entries) as Record<string, unknown>;

  // a template node also holds the plain name of the template it was picked from
  const type = renamed["type"];
  if (typeof type === "string" && type.endsWith("/template_ref")) {
    const properties = (renamed["properties"] ?? {}) as { name?: string };
    const old = properties.name ?? "";
    const name = movedName(old, moved);
    if (name !== undefined) {
      changed = true;
      renamed["properties"] = { ...properties, name };
      const widgets = renamed["widgets_values"];
      if (Array.isArray(widgets)) renamed["widgets_values"] = widgets.map((w: unknown) => (w === old ? name : w));
    }
  }
  return changed ? (renamed as T) : value;
}

// the same for what is kept as JSON text
export function renameLabRefsInJson(text: string, moved: MovedLabs): string {
  try {
    const value = JSON.parse(text) as unknown;
    const renamed = renameLabRefs(value, moved);
    return renamed === value ? text : JSON.stringify(renamed);
  } catch {
    return text;
  }
}

// follows the move in an open lab tab: its name, its graph and what it is compared with for unsaved changes
export function renameLabTab(
  tab: { name: string; savedAs?: string; graph: object | null; savedState: string | null },
  moved: MovedLabs,
): void {
  tab.name = movedName(tab.name, moved) ?? tab.name;
  if (tab.savedAs) tab.savedAs = movedName(tab.savedAs, moved) ?? tab.savedAs;
  tab.graph = renameLabRefs(tab.graph, moved);
  if (tab.savedState) tab.savedState = renameLabRefsInJson(tab.savedState, moved);
}

// follows the move in a plot tab, its undo history included
export function renamePlotTab<C>(
  tab: { config: C; filterFingerprints: Record<string, string>; historyStack: string[]; savedSnapshot: string | null },
  moved: MovedLabs,
): void {
  tab.config = renameLabRefs(tab.config, moved);
  tab.filterFingerprints = renameLabRefs(tab.filterFingerprints, moved);
  tab.historyStack = tab.historyStack.map((s) => renameLabRefsInJson(s, moved));
  if (tab.savedSnapshot) tab.savedSnapshot = renameLabRefsInJson(tab.savedSnapshot, moved);
}

// what a finished move says
export function movedMessage(moved: MovedLabs, into: string, labs: string[], profiles: string[]): string {
  const [first, ...rest] = Object.entries(moved);
  const to = into ? `"${into}"` : "the top";
  // only a folder with no labs in it renames none
  if (!first) return `Moved the folder to ${to}`;
  const what = rest.length ? `${rest.length + 1} labs` : `"${first[0]}"`;
  return `Moved ${what} to ${to}${updatedNote(rest.length + 1, labs, profiles)}`;
}

// what a finished rename says
export function renamedMessage(from: string, to: string, moved: MovedLabs, labs: string[], profiles: string[]): string {
  return `Renamed "${from}" to "${to}"${updatedNote(Object.keys(moved).length, labs, profiles)}`;
}

function updatedNote(renamed: number, labs: string[], profiles: string[]): string {
  const counted = (n: number, noun: string) => (n ? [`${n} ${noun}${n === 1 ? "" : "s"}`] : []);
  const updated = [...counted(labs.length, "lab"), ...counted(profiles.length, "profile")].join(" and ");
  return updated ? `. Updated ${updated} that referred to ${renamed > 1 ? "them" : "it"}` : "";
}

// shown unless the user hid it
export function loadLabListOpen(): boolean {
  try {
    return localStorage.getItem(LAB_LIST_HIDDEN_KEY) !== "1";
  } catch {
    return true;
  }
}

export function saveLabListOpen(open: boolean): void {
  try {
    if (open) localStorage.removeItem(LAB_LIST_HIDDEN_KEY);
    else localStorage.setItem(LAB_LIST_HIDDEN_KEY, "1");
  } catch {
    /* ignore */
  }
}

// where a row's tooltip goes: beside it, hanging from its top in the upper half of the window and standing on its
// bottom in the lower, so it opens toward the room there is
export function tipPlace(row: { top: number; right: number; bottom: number }, viewportHeight: number): string {
  const left = `left: ${row.right + 8}px;`;
  return row.top < viewportHeight / 2 ? `${left} top: ${row.top}px` : `${left} bottom: ${viewportHeight - row.bottom}px`;
}

export function labList() {
  return {
    // null is the default of main.css
    width: null as number | null,
    // the lab the tooltip is about, kept while it closes
    tip: null as { lab: LabSchema; style: string } | null,
    tipOpen: false,

    showTip(lab: LabSchema, row: Element) {
      this.tip = { lab, style: tipPlace(row.getBoundingClientRect(), window.innerHeight) };
      this.tipOpen = true;
    },

    hideTip() {
      this.tipOpen = false;
    },

    init() {
      const saved = loadWidth(LAB_LIST_WIDTH);
      if (saved !== null) this._setWidth(saved);
    },

    _setWidth(px: number | null) {
      this.width = px === null ? null : clampWidth(LAB_LIST_WIDTH, px, window.innerWidth);
      applyWidth(LAB_LIST_WIDTH, this.width);
    },

    startResize(e: PointerEvent) {
      dragEdge(
        LAB_LIST_WIDTH,
        e,
        (px) => this._setWidth(px),
        () => saveWidth(LAB_LIST_WIDTH, this.width),
      );
    },

    // the arrow keys move the edge when it has the focus
    nudgeWidth(direction: -1 | 1, from: number) {
      this._setWidth((this.width ?? from) + direction * KEY_STEP);
      saveWidth(LAB_LIST_WIDTH, this.width);
    },

    // a double click puts the default back
    resetWidth() {
      this._setWidth(null);
      saveWidth(LAB_LIST_WIDTH, null);
    },
  };
}
