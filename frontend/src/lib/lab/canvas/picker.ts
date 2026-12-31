// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the Signal Lab's Add Node picker: what a search of the nodes lists, and the component that shows it

import type { AlpineMagics } from "../../../types/global";
import { nodeMeaning, type NodeMeaning } from "./node-meaning";
import { MEANING_DEBOUNCE_MS } from "../../trial/signals/meaning";

// at most this many nodes are shown in the RAG search section
export const MAX_SIMILAR = 5;

export interface LabSetting {
  name: string;
  description: string;
  default: unknown;
  choices: string[];
  // what each choice does, by choice
  choice_docs: Record<string, string>;
}

// a node as `node_catalog` in dojo/lab_graph.py describes it
export interface LabNodeInfo {
  type: string;
  description: string;
  // other words someone looking for the node may type, such as "if" for Select
  keywords: string[];
  inputs: string[];
  required: number;
  repeats: boolean;
  settings: LabSetting[];
}

// a node the Lab offers. template nodes are built in the Lab, so they have no `info`
export interface LabPickerNode {
  type: string;
  title: string;
  desc?: string | undefined;
  info?: LabNodeInfo | undefined;
}

export interface LabPickerEntry {
  key: string;
  label: string;
  category: string;
  node: LabPickerNode;
  // what the new node is set to, when the search named one of its choices
  settings: Record<string, string>;
  // found by RAG search and not by the words, so listed under a heading of its own
  similar?: boolean;
}

export interface LabSlot {
  node: number;
  slot: number;
}

// where a new node goes, and the slot a dragged link wants it wired to
export interface LabPickerPlace {
  pos: [number, number];
  from?: LabSlot;
  to?: LabSlot;
}

const categoryOf = (type: string): string => type.split("/")[0] ?? "";

const words = (text: string): string => text.toLowerCase().replaceAll("_", " ");

// a shorter term would start a word of nearly every choice's doc
const MIN_DOC_TERM = 3;

// whether every term starts a word of the text
function startsWords(text: string, terms: string[]): boolean {
  const have = words(text).split(/[^a-z0-9]+/);
  return terms.every((term) => have.some((word) => word.startsWith(term)));
}

function entry(node: LabPickerNode, choice?: [string, string]): LabPickerEntry {
  return {
    key: choice ? `${node.type}:${choice[1]}` : node.type,
    label: choice ? `${node.title} · ${words(choice[1])}` : node.title,
    category: categoryOf(node.type),
    node,
    settings: choice ? { [choice[0]]: choice[1] } : {},
  };
}

// the entries of one node that match, each with how good the match is (lower is better)
function matches(node: LabPickerNode, query: string): [number, LabPickerEntry][] {
  const terms = query.split(/\s+/);
  const all = (text: string): boolean => terms.every((term) => text.includes(term));
  const title = words(node.title);
  const found: [number, LabPickerEntry][] = [];
  if (all(title)) found.push([title.startsWith(query) ? 1 : 2, entry(node)]);

  // only the first setting is what a node is, as `statistic` or `func` are
  const first = node.info?.settings[0];
  // "arcsin" is the choice `asin`
  const wanted = query.replace(/^arc/, "a");
  for (const choice of first?.choices ?? []) {
    if (!first) break;
    if (words(choice).startsWith(wanted)) {
      found.push([words(choice) === wanted ? 0 : 3, entry(node, [first.name, choice])]);
    } else if (terms.every((t) => t.length >= MIN_DOC_TERM) && startsWords(first.choice_docs[choice] ?? "", terms)) {
      // what the choice does, so "greater" finds Compare's gt
      found.push([5, entry(node, [first.name, choice])]);
    }
  }

  // a node's own other names, so "if" finds Select
  const keywords = node.info?.keywords ?? [];
  if (!found.some(([, e]) => e.key === node.type) && startsWords(keywords.join(" "), terms)) {
    found.push([3, entry(node)]);
  }

  if (found.length) return found;
  const about = [
    node.type,
    node.desc,
    node.info?.description,
    ...(node.info?.settings.flatMap((s) => [s.name, s.description]) ?? []),
  ];
  return all(words(about.join(" "))) ? [[4, entry(node)]] : [];
}

const byName = (a: string, b: string): number => a.localeCompare(b);

// each category's entries together, the categories in the order they first appear
function grouped(entries: LabPickerEntry[]): LabPickerEntry[] {
  const order = [...new Set(entries.map((e) => e.category))];
  return order.flatMap((category) => entries.filter((e) => e.category === category));
}

// every node when nothing is typed, else the matches. both by category, the categories alphabetical when browsing and the best match leading a search
export function searchNodes(nodes: LabPickerNode[], search: string): LabPickerEntry[] {
  const query = words(search).trim();
  if (!query) return grouped(nodes.map((node) => entry(node)).sort((a, b) => byName(a.category, b.category)));
  const best = nodes
    .flatMap((node) => matches(node, query))
    .sort(([a, x], [b, y]) => a - b || x.label.localeCompare(y.label))
    .map(([, found]) => found);
  return grouped(best);
}

// the entries for the keys RAG search found (`Logic/select`, or `Logic/match:eq` for a choice of the first setting), without those already listed
export function similarEntries(
  nodes: LabPickerNode[],
  keys: readonly string[],
  listed: ReadonlySet<string>,
  limit = MAX_SIMILAR,
): LabPickerEntry[] {
  const found: LabPickerEntry[] = [];
  for (const key of keys) {
    if (listed.has(key) || found.some((e) => e.key === key)) continue;
    const [type = "", choice] = key.split(":");
    const node = nodes.find((n) => n.type === type);
    const first = node?.info?.settings[0];
    if (!node || (choice !== undefined && !first?.choices.includes(choice))) continue;
    found.push({ ...entry(node, choice !== undefined && first ? [first.name, choice] : undefined), similar: true });
    if (found.length === limit) break;
  }
  return found;
}

// how many signals a node takes: "1", "1-2" or "2+"
export function inputCount(info: LabNodeInfo): string {
  if (info.repeats) return `${info.inputs.length}+`;
  const most = info.inputs.length;
  return info.required === most ? `${most}` : `${info.required}-${most}`;
}

export function inputNames(info: LabNodeInfo): string {
  if (!info.inputs.length) return "none";
  const names = info.inputs.map((name, i) => (i < info.required ? name : `${name} (optional)`));
  if (info.repeats) names.push("and more as you wire them");
  return names.join(", ");
}

const magics = (component: object): AlpineMagics => component as unknown as AlpineMagics;

export function labPicker(meaning: NodeMeaning = nodeMeaning()) {
  return {
    open: false,
    query: "",
    selected: 0,
    entries: [] as LabPickerEntry[],
    _nodes: [] as LabPickerNode[],
    _place: null as LabPickerPlace | null,
    // what the words found, which RAG search adds to
    _found: [] as LabPickerEntry[],
    _timer: undefined as ReturnType<typeof setTimeout> | undefined,

    init() {
      // the page's Escape handler runs first, so it asks the picker to close itself
      window.mojoLabClosePicker = () => {
        if (!this.open) return false;
        this.close();
        return true;
      };
    },

    get current(): LabPickerEntry | undefined {
      return this.entries[this.selected];
    },

    show(place: LabPickerPlace) {
      this._nodes = window.mojoLabNodeList?.() ?? [];
      this._place = place;
      this.query = "";
      this.search();
      this.open = true;
      // so the nodes are embedded by the time something is typed, when a search model is chosen
      void meaning.warm();
      void magics(this).$nextTick(() => magics(this).$refs.search?.focus());
    },

    search() {
      this._found = searchNodes(this._nodes, this.query);
      this.entries = this._found;
      this.selected = 0;
      clearTimeout(this._timer);
      const asked = this.query;
      this._timer = setTimeout(() => void this._askMeaning(asked), MEANING_DEBOUNCE_MS);
    },

    // adds the nodes RAG search finds for `asked` after the ones the words found, unless the box has changed since
    async _askMeaning(asked: string) {
      const keys = await meaning.search(words(asked).trim(), () => asked !== this.query || !this.open);
      if (!keys || asked !== this.query) return;
      const listed = new Set(this._found.map((e) => e.key));
      const similar = similarEntries(this._nodes, keys, listed);
      if (similar.length) this.entries = [...this._found, ...similar];
    },

    move(step: number) {
      const count = this.entries.length;
      if (!count) return;
      this.selected = (this.selected + step + count) % count;
      void magics(this).$nextTick(() =>
        magics(this).$refs.list?.querySelector(`[data-index="${this.selected}"]`)?.scrollIntoView({ block: "nearest" }),
      );
    },

    add(chosen?: LabPickerEntry) {
      const picked = chosen ?? this.current;
      const place = this._place;
      if (!picked || !place) return;
      this.close();
      window.mojoLabAddNode?.(picked.node.type, picked.settings, place);
    },

    close() {
      clearTimeout(this._timer);
      this.open = false;
      this._place = null;
    },

    // the sections of the whole list, for the sidebar
    get categories(): string[] {
      return [...new Set(this._nodes.map((node) => categoryOf(node.type)))].sort(byName);
    },

    // selects a section's first node and scrolls its name to the top of the list
    jump(category: string) {
      // a search is kept when it has something in the section
      if (this.query && !this._found.some((e) => e.category === category)) {
        this.query = "";
        this.search();
      }
      const first = this.entries.findIndex((e) => !e.similar && e.category === category);
      if (first < 0) return;
      this.selected = first;
      void magics(this).$nextTick(() => {
        const list = magics(this).$refs.list;
        const heading = list?.querySelector(`[data-section="${category}"]`);
        if (list && heading) list.scrollTop += heading.getBoundingClientRect().top - list.getBoundingClientRect().top;
      });
    },

    // a category is named above its first node
    startsCategory(i: number): boolean {
      return !this.entries[i]?.similar && this.entries[i]?.category !== this.entries[i - 1]?.category;
    },

    // the nodes RAG search found are named as a section of their own
    startsSimilar(i: number): boolean {
      return !!this.entries[i]?.similar && !this.entries[i - 1]?.similar;
    },

    inputBadge(shown: LabPickerEntry): string {
      return shown.node.info ? `${inputCount(shown.node.info)} in` : "";
    },

    inputText(shown: LabPickerEntry): string {
      return shown.node.info ? inputNames(shown.node.info) : "";
    },

    settingTitle(setting: LabSetting): string {
      const value = setting.default;
      if (value === null || value === "" || value === undefined) return setting.name;
      return `${setting.name} = ${typeof value === "string" ? value : JSON.stringify(value)}`;
    },
  };
}
