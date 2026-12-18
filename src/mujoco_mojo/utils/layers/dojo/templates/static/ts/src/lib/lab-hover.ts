// what the Signal Lab says about a node the pointer rests on: what it does, what it takes and what each of its settings is

import { inputNames, type LabNodeInfo } from "./lab-picker";

// the node the pointer is on, as the page sends it. `held` is how many nodes a group holds
export interface HoveredNode {
  type: string;
  title: string;
  desc?: string;
  properties: Record<string, unknown>;
  held?: number;
  x: number;
  y: number;
}

export interface HoverSetting {
  name: string;
  value: string;
  description: string;
  // what the chosen value does, for a setting that takes one of several
  choice: string;
}

export interface HoverInfo {
  title: string;
  description: string;
  inputs: string;
  settings: HoverSetting[];
}

export function showValue(value: unknown): string {
  if (value === null || value === undefined) return "not set";
  if (value === "") return "empty";
  return typeof value === "string" ? value : JSON.stringify(value);
}

// the information for a node, or null when there is nothing to say
export function hoverInfo(node: HoveredNode, catalog: LabNodeInfo[]): HoverInfo | null {
  const info = catalog.find((n) => n.type === node.type);
  if (node.held !== undefined) {
    const count = node.held === 1 ? "1 node" : `${node.held} nodes`;
    return {
      title: node.title,
      description: `A group of ${count}, saved in this lab. Press Ungroup, or Ctrl+Shift+G, to edit them.`,
      inputs: info ? inputNames(info) : "",
      settings: [],
    };
  }
  const description = info?.description ?? node.desc ?? "";
  if (!description) return null;
  return {
    title: node.title,
    description,
    inputs: info ? inputNames(info) : "",
    settings: (info?.settings ?? []).map((setting) => {
      const value = node.properties[setting.name] ?? setting.default;
      return {
        name: setting.name,
        value: showValue(value),
        description: setting.description,
        choice: setting.choice_docs[String(value)] ?? "",
      };
    }),
  };
}

// the tooltip over the canvas
export function labHover() {
  return {
    info: null as HoverInfo | null,
    x: 0,
    y: 0,
    open: false,

    show(node: HoveredNode | null) {
      const info = node ? hoverInfo(node, window.mojoLabNodeList?.().flatMap((n) => (n.info ? [n.info] : [])) ?? []) : null;
      if (!node || !info) {
        this.hide();
        return;
      }
      this.info = info;
      this.x = node.x;
      this.y = node.y;
      this.open = true;
    },

    hide() {
      this.open = false;
    },

    // beside the pointer, kept inside the window
    get style(): string {
      const left = Math.max(8, Math.min(this.x + 16, window.innerWidth - 400));
      const top = Math.max(8, Math.min(this.y + 16, window.innerHeight - 360));
      return `left:${left}px;top:${top}px`;
    },
  };
}
