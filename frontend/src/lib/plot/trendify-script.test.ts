// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  CONFIG_TAB_KEY,
  TRENDIFY_SCRIPT_URL,
  fetchTrendifyScript,
  loadConfigTab,
  parseConfigTab,
  saveConfigTab,
  scriptErrorMessage,
} from "./trendify-script";

function reply(status: number, body: unknown): typeof fetch {
  return vi.fn(() => Promise.resolve(new Response(JSON.stringify(body), { status })));
}

describe("parseConfigTab", () => {
  it("is the Python tab only for a saved python", () => {
    expect(parseConfigTab("python")).toBe("python");
  });

  it("is the JSON tab for anything else", () => {
    for (const saved of [null, "", "json", "Python", "yaml"]) expect(parseConfigTab(saved)).toBe("json");
  });
});

describe("the saved tab", () => {
  afterEach(() => {
    localStorage.clear();
    vi.restoreAllMocks();
  });

  it("is remembered", () => {
    saveConfigTab("python");

    expect(localStorage.getItem(CONFIG_TAB_KEY)).toBe("python");
    expect(loadConfigTab()).toBe("python");
  });

  it("is the JSON tab when nothing was saved", () => {
    expect(loadConfigTab()).toBe("json");
  });

  it("is the JSON tab, and not an error, when storage throws", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("blocked");
    });

    expect(loadConfigTab()).toBe("json");
    expect(() => saveConfigTab("python")).not.toThrow();
  });
});

describe("scriptErrorMessage", () => {
  it("says a config the server refuses is not valid", () => {
    expect(scriptErrorMessage(422)).toMatch(/not valid/);
  });

  it("names the status of any other failure, and the server's account of it", () => {
    expect(scriptErrorMessage(500)).toContain("500");
    expect(scriptErrorMessage(500, "RuntimeError: no template")).toBe(
      "The server could not write the script (500): RuntimeError: no template",
    );
  });
});

describe("fetchTrendifyScript", () => {
  it("posts the config as JSON and returns the script", async () => {
    const fetcher = reply(200, { script: "def plot_records(df): ..." });

    const script = await fetchTrendifyScript({ title: "T" }, fetcher);

    expect(script).toBe("def plot_records(df): ...");
    expect(fetcher).toHaveBeenCalledWith(TRENDIFY_SCRIPT_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: "T" }),
    });
  });

  it("throws the message of a refusal", async () => {
    await expect(fetchTrendifyScript({}, reply(422, {}))).rejects.toThrow(/not valid/);
  });

  it("throws the server's account of a failure", async () => {
    await expect(fetchTrendifyScript({}, reply(500, { detail: "KeyError: 'x'" }))).rejects.toThrow(/\(500\): KeyError/);
  });

  it("still throws, with the status, when the failure has no JSON body", async () => {
    const fetcher = vi.fn(() => Promise.resolve(new Response("oops", { status: 502 })));

    await expect(fetchTrendifyScript({}, fetcher)).rejects.toThrow(/\(502\)/);
  });

  it("throws when the reply has no script", async () => {
    await expect(fetchTrendifyScript({}, reply(200, { script: 3 }))).rejects.toThrow(/no script/);
  });
});
