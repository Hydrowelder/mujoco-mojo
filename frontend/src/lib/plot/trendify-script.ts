// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the Python function that draws the plot as Trendify records. the server writes it from the plot config
// (PlotConfig.to_trendify_script), and the page fetches it for the Export menu's copy and for the Python tab of the
// configuration panel

export const TRENDIFY_SCRIPT_URL = "/mosaic/api/plot-config/trendify-script";

// which tab of the configuration panel shows, saved so a reload comes back to it
export type ConfigTab = "json" | "python";

export const CONFIG_TAB_KEY = "mojo:json-editor:tab";

// how long the Python tab waits after the last change to the plot before it asks for a new script
export const SCRIPT_REFRESH_MS = 300;

// a saved tab, or the JSON one when nothing usable was saved
export function parseConfigTab(saved: string | null): ConfigTab {
  return saved === "python" ? "python" : "json";
}

// the tab saved by an earlier visit; storage can be missing or throw (a private window), and the JSON tab is the answer then
export function loadConfigTab(): ConfigTab {
  try {
    return parseConfigTab(localStorage.getItem(CONFIG_TAB_KEY));
  } catch {
    return "json";
  }
}

export function saveConfigTab(tab: ConfigTab): void {
  try {
    localStorage.setItem(CONFIG_TAB_KEY, tab);
  } catch {
    // the tab just is not remembered
  }
}

// what to tell the user when the server would not write a script. a 422 is a config the server's model refuses, which is
// the JSON editor's "Config Error" state. any other failure comes with the server's own account of it, when it gave one
export function scriptErrorMessage(status: number, detail?: string): string {
  if (status === 422) return "The plot config is not valid, so there is no script for it.";
  const base = `The server could not write the script (${status})`;
  return detail ? `${base}: ${detail}` : `${base}.`;
}

// asks the server for the script of `config`, and throws an Error whose message can be shown as it is
export async function fetchTrendifyScript(config: unknown, fetcher: typeof fetch = fetch): Promise<string> {
  const response = await fetcher(TRENDIFY_SCRIPT_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config),
  });
  if (!response.ok) {
    const failure = (await response.json().catch(() => ({}))) as { detail?: unknown };
    throw new Error(scriptErrorMessage(response.status, typeof failure.detail === "string" ? failure.detail : undefined));
  }
  const body = (await response.json()) as { script?: unknown };
  if (typeof body.script !== "string") throw new Error("The server's reply had no script.");
  return body.script;
}
