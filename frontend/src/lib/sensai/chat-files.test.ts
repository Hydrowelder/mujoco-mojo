// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { SensAIMessage } from "./chat";
import { CHATS_URL, chatFiles, jobName, sameChat } from "./chat-files";

// what the server answers next, and what it was asked
let response: { status: number; body?: unknown };
let requests: Array<{ url: string; method: string; body: unknown }>;

beforeEach(() => {
  response = { status: 200, body: {} };
  requests = [];
  vi.stubGlobal("fetch", (url: string, init?: RequestInit) => {
    const body = typeof init?.body === "string" ? (JSON.parse(init.body) as unknown) : undefined;
    requests.push({ url, method: init?.method ?? "GET", body });
    const { status, body: answer } = response;
    return Promise.resolve({ ok: status < 300, status, json: () => Promise.resolve(answer) });
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
});

const message = (content: string, extra: Partial<SensAIMessage> = {}): SensAIMessage => ({
  role: "assistant",
  content,
  ts: 1,
  ...extra,
});

describe("reading chats", () => {
  it("gives a chat as the server has it", async () => {
    response.body = { title: "Earlier", autoTitled: false, messages: [message("hi")], contextUsage: { fraction: 0.5, estimated: true } };

    expect(await chatFiles().read("a")).toEqual({
      title: "Earlier",
      autoTitled: false,
      messages: [message("hi")],
      older: false,
      contextUsage: { fraction: 0.5, estimated: true },
    });
    expect(requests[0]!.url).toBe(`${CHATS_URL}/a`);
  });

  it("asks for the messages before one, or from one on", async () => {
    response.body = { older: true };
    const chats = chatFiles();

    expect(await chats.read("a", { before: 21 })).toMatchObject({ older: true });
    await chats.read("a", { since: 1 });
    await chats.read("a", { since: undefined });

    expect(requests.map((r) => r.url)).toEqual([`${CHATS_URL}/a?before=21`, `${CHATS_URL}/a?since=1`, `${CHATS_URL}/a`]);
  });

  it("tells a chat that is not there from one that could not be had", async () => {
    response = { status: 404 };
    expect(await chatFiles().read("a")).toBe("gone");
    response = { status: 500 };
    expect(await chatFiles().read("a")).toBeNull();
    vi.stubGlobal("fetch", () => Promise.reject(new TypeError("network down")));
    expect(await chatFiles().read("a")).toBeNull();
  });

  it("lists them a page at a time, and gives null when they cannot be listed", async () => {
    response.body = { chats: [{ id: "a" }], older: "5:a" };
    expect(await chatFiles().list()).toEqual({ chats: [{ id: "a" }], older: "5:a" });
    await chatFiles().list("5:a");
    expect(requests.map((r) => r.url)).toEqual([CHATS_URL, `${CHATS_URL}?before=5%3Aa`]);
    response = { status: 500 };
    expect(await chatFiles().list()).toBeNull();
  });
});

describe("changing chats", () => {
  it("renames, marks, and deletes them, one write at a time and in order", async () => {
    const chats = chatFiles();

    const done = await Promise.all([chats.rename("a", "New"), chats.mark("a", 2, { moves_done: [0] }), chats.remove("a")]);

    expect(done).toEqual([true, true, true]);
    expect(requests).toEqual([
      { url: `${CHATS_URL}/a`, method: "PATCH", body: { title: "New" } },
      { url: `${CHATS_URL}/a/marks`, method: "POST", body: { number: 2, moves_done: [0] } },
      { url: `${CHATS_URL}/a`, method: "DELETE", body: undefined },
    ]);
  });
});

describe("sameChat", () => {
  const chat = (...messages: SensAIMessage[]) => ({ messages });

  it("looks past what differs between the page's copy and the server's", () => {
    expect(sameChat(chat(message("hi", { ts: 5, model: "m" })), chat(message("hi", { number: 1 })))).toBe(true);
  });

  it("tells a new message, other words, and a move since made", () => {
    const move = { source: "a", into: "b", is_folder: false };
    expect(sameChat(chat(message("hi")), chat(message("hi"), message("more")))).toBe(false);
    expect(sameChat(chat(message("hi")), chat(message("bye")))).toBe(false);
    expect(sameChat(chat(message("m", { lab_moves: [move] })), chat(message("m", { lab_moves: [{ ...move, done: true }] })))).toBe(false);
  });
});

describe("jobName", () => {
  it("is the last folder of the workdir, on either kind of path", () => {
    expect(jobName("/home/me/jobs/monte_carlo")).toBe("monte_carlo");
    expect(jobName("C:\\jobs\\monte_carlo\\")).toBe("monte_carlo");
    expect(jobName("")).toBe("");
  });
});
