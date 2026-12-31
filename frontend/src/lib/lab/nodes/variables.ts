// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the trial values a Signal Lab Variable node can give: how they read, and the dialog that picks one

import type { AlpineMagics } from "../../../types/global";
import type { SignalSummary } from "../../shared/signal-description";
import {
  MAX_RETRIES,
  MEANING_DEBOUNCE_MS,
  meaningQuery,
  RETRY_MS,
  signalMeaning,
  similarItems,
} from "../../trial/signals/meaning";

// the values' own registration, beside the signals', for the dialog's "RAG search" section
const meaning = signalMeaning();

// a value as `/mosaic/{trial}/variables` sends it
export interface TrialVariable {
  name: string;
  value: number;
  unit: string | null;
  description: string;
}

export interface LabVariable extends TrialVariable {
  group: string;
  label: string;
  // the value and its unit, as the node and the list show them
  text: string;
}

const GROUPS = ["Trial", "Named", "Metric"];

export function labVariable(found: TrialVariable): LabVariable {
  const [group = "", ...rest] = found.name.split("/");
  const unit = found.unit && found.unit !== "dimensionless" ? ` ${found.unit}` : "";
  return {
    ...found,
    group,
    label: rest.join("/"),
    text: `${Number(found.value.toPrecision(6))}${unit}`,
  };
}

export function labVariableMap(found: TrialVariable[]): Map<string, LabVariable> {
  return new Map(found.map((v) => [v.name, labVariable(v)]));
}

// the values matching every word typed, by group and then name
export function searchVariables(values: Iterable<LabVariable>, search: string): LabVariable[] {
  const terms = search.toLowerCase().split(/\s+/).filter(Boolean);
  return [...values]
    .filter((v) => terms.every((term) => `${v.name} ${v.description}`.toLowerCase().includes(term)))
    .sort((a, b) => GROUPS.indexOf(a.group) - GROUPS.indexOf(b.group) || a.label.localeCompare(b.label));
}

export async function fetchVariables(trialId: string): Promise<Map<string, LabVariable> | null> {
  const resp = await fetch(`/mosaic/${trialId}/variables`);
  return resp.ok ? labVariableMap((await resp.json()) as TrialVariable[]) : null;
}

// hands the server the values to search by meaning, which also starts embedding them
export async function registerVariables(values: ReadonlyMap<string, LabVariable>): Promise<void> {
  if (!values.size) return;
  const summaries: Record<string, SignalSummary> = {};
  for (const { name, description, unit } of values.values()) {
    summaries[name] = { ...(description && { description }), ...(unit && { unit }) };
  }
  await meaning.register([...values.keys()], summaries);
}

const magics = (component: object): AlpineMagics => component as unknown as AlpineMagics;

export function labVariablePicker() {
  return {
    open: false,
    query: "",
    _node: null as number | null,
    _values: [] as LabVariable[],
    // what RAG search finds for what is typed
    similar: [] as LabVariable[],
    _timer: undefined as ReturnType<typeof setTimeout> | undefined,

    init() {
      window.mojoLabCloseVariables = () => {
        if (!this.open) return false;
        this.close();
        return true;
      };
    },

    get entries(): LabVariable[] {
      return searchVariables(this._values, this.query);
    },

    show(nodeId: number) {
      this._node = nodeId;
      this._values = [...(window.mojoLabVariables?.values() ?? [])];
      this.query = "";
      this.search();
      this.open = true;
      void magics(this).$nextTick(() => magics(this).$refs.search?.focus());
    },

    // asks by meaning once typing pauses. the section empties at once, since it was for other text
    search() {
      clearTimeout(this._timer);
      this.similar = [];
      const query = meaningQuery(this.query);
      if (!query || !meaning.enabled) return;
      this._timer = setTimeout(() => void this._fetchSimilar(query, 0), MEANING_DEBOUNCE_MS);
    },

    async _fetchSimilar(query: string, attempt: number) {
      const names = await meaning.search(query);
      if (meaningQuery(this.query) !== query) return;
      if (names === null) {
        // the values are still being embedded
        if (meaning.enabled && attempt < MAX_RETRIES) {
          this._timer = setTimeout(() => void this._fetchSimilar(query, attempt + 1), RETRY_MS);
        }
        return;
      }
      const listed = new Map(this._values.map((v) => [v.name, v]));
      this.similar = similarItems(names, new Set(listed.keys())).flatMap((name) => listed.get(name) ?? []);
    },

    choose(picked?: LabVariable) {
      const node = this._node;
      if (!picked || node === null) return;
      this.close();
      window.mojoLabSelectNodeVariable?.(node, picked.name);
    },

    close() {
      clearTimeout(this._timer);
      this.open = false;
      this._node = null;
    },
  };
}
