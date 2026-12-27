// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { MAX_TABS, type SensAITab } from "./sensai";
import { CHATS_URL, chatFiles, chatRecord, jobName, restoreTabs } from "./sensai-chats";

const tab = (id: string, said: string[] = ["hi"], extra: Partial<SensAITab> = {}): SensAITab => ({
  id,
  title: id,
  autoTitled: true,
  messages: said.map((content, i) => ({ role: "user", content, ts: i + 1 })),
  ...extra,
});

// a stand-in for the server's folder of chats
let files: Map<string, Record<string, unknown>>;
let requests: string[];
let failing: boolean;

beforeEach(() => {
  files = new Map();
  requests = [];
  failing = false;
  localStorage.clear();
  vi.stubGlobal("fetch", (url: string, init?: RequestInit) => {
    const method = init?.method ?? "GET";
    requests.push(`${method} ${url}`);
    if (failing) return Promise.resolve({ ok: false, status: 500 });
    const id = url.slice(CHATS_URL.length + 1);
    if (method === "PUT") files.set(id, JSON.parse(init!.body as string) as Record<string, unknown>);
    if (method === "DELETE") files.delete(id);
    const listed = [...files].map(([key, f]) => ({
      id: key,
      title: f["title"],
      open: f["open"],
      updated: 1,
      messages: (f["messages"] as unknown[]).length,
    }));
    const found = id ? files.get(id) : { chats: listed };
    return Promise.resolve({ ok: !!found, status: found ? 200 : 404, json: () => Promise.resolve(found) });
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("chatRecord", () => {
  it("holds the chat and not what belongs to one browser", () => {
    const record = chatRecord(tab("a", ["hi"], { draft: "half", scrollTop: 4, unread: true }), true);
    expect(Object.keys(record).sort()).toEqual([
      "autoTitled",
      "context",
      "contextUsage",
      "job",
      "messages",
      "open",
      "title",
    ]);
  });
});

describe("chatFiles", () => {
  it("writes nothing until the job's chats are read", async () => {
    const chats = chatFiles();
    await chats.save(tab("a"));
    expect(requests).toEqual([]);
  });

  it("writes a chat once until it changes", async () => {
    const chats = chatFiles();
    await chats.start();
    const a = tab("a");
    await chats.save(a);
    await chats.save(a);
    a.title = "Renamed";
    await chats.save(a);
    expect(requests.filter((r) => r.startsWith("PUT"))).toHaveLength(2);
    expect(files.get("a")?.["title"]).toBe("Renamed");
  });

  it("writes no file for a chat nothing was said in", async () => {
    const chats = chatFiles();
    await chats.start();
    await chats.save(tab("a", []));
    expect(files.size).toBe(0);
  });

  it("tries a failed write again with the next save", async () => {
    const chats = chatFiles();
    await chats.start();
    failing = true;
    await chats.save(tab("a"));
    failing = false;
    await chats.save(tab("a"));
    expect(files.has("a")).toBe(true);
  });

  it("gives the open chats and the ids of them all, without writing back what it read", async () => {
    files.set("a", chatRecord(tab("a", ["hi"], { job: "/jobs/one" }), true));
    files.set("b", chatRecord(tab("b"), false));
    const chats = chatFiles();
    const stored = await chats.start();
    expect(stored!.open.map((t) => t.id)).toEqual(["a"]);
    expect([...stored!.ids].sort()).toEqual(["a", "b"]);
    await chats.save(stored!.open[0]!);
    expect(requests.filter((r) => r.startsWith("PUT"))).toEqual([]);
  });

  it("marks a chat closed, and open again once it is read and saved", async () => {
    files.set("a", chatRecord(tab("a"), true));
    const chats = chatFiles();
    await chats.start();
    await chats.save(tab("a"), false);
    expect(files.get("a")?.["open"]).toBe(false);
    const again = await chats.read("a");
    await chats.save(again!);
    expect(files.get("a")?.["open"]).toBe(true);
  });

  it("is null when the chats cannot be listed, and then writes nothing", async () => {
    failing = true;
    const chats = chatFiles();
    expect(await chats.start()).toBeNull();
    failing = false;
    await chats.save(tab("a"));
    expect(files.size).toBe(0);
  });

  it("deletes a chat", async () => {
    files.set("a", chatRecord(tab("a"), false));
    await chatFiles().remove("a");
    expect(files.size).toBe(0);
  });
});

describe("restoreTabs", () => {
  const idle = () => false;
  const ids = (tabs: SensAITab[]) => tabs.map((t) => t.id);

  it("replaces a new browser's empty chat with the job's", () => {
    const tabs = restoreTabs([tab("blank", [])], [tab("a")], new Set(["a"]), idle);
    expect(ids(tabs)).toEqual(["a"]);
  });

  it("keeps the browser's order, draft and place, with the file's messages", () => {
    const local = [tab("b", ["old"], { draft: "half", scrollTop: 7 }), tab("a")];
    const tabs = restoreTabs(local, [tab("a"), tab("b", ["old", "new"])], new Set(["a", "b"]), idle);
    expect(ids(tabs)).toEqual(["b", "a"]);
    expect(tabs[0]).toMatchObject({ draft: "half", scrollTop: 7 });
    expect(tabs[0]!.messages).toHaveLength(2);
  });

  it("keeps the very same chat when its file changes nothing, so the page does not draw it again", () => {
    const local = tab("a", ["hi"], { draft: "half", scrollTop: 7, autoTitled: undefined });
    const tabs = restoreTabs([local], [tab("a", ["hi"], { job: "" })], new Set(["a"]), idle);
    expect(tabs[0]).toBe(local);
  });

  it("adds the chats only the job has, the oldest first", () => {
    const newer = tab("new", [], { messages: [{ role: "user", content: "x", ts: 20 }] });
    const older = tab("old", [], { messages: [{ role: "user", content: "x", ts: 10 }] });
    const tabs = restoreTabs([tab("a")], [newer, older], new Set(["new", "old"]), idle);
    expect(ids(tabs)).toEqual(["a", "old", "new"]);
  });

  it("drops a chat the job has closed and keeps one it has no file of", () => {
    const tabs = restoreTabs([tab("closed"), tab("unsaved")], [], new Set(["closed"]), idle);
    expect(ids(tabs)).toEqual(["unsaved"]);
  });

  it("leaves a chat with a request running as it is", () => {
    const running = tab("a");
    const tabs = restoreTabs([running], [tab("a", ["other"])], new Set(["a"]), () => true);
    expect(tabs[0]).toBe(running);
  });

  it("always has a chat to type in", () => {
    expect(restoreTabs([], [], new Set(), idle)).toHaveLength(1);
  });

  it("holds no more chats than can be open, keeping the latest", () => {
    const open = Array.from({ length: MAX_TABS + 2 }, (_, i) =>
      tab(`t${i}`, [], { messages: [{ role: "user", content: "x", ts: i }] }),
    );
    const tabs = restoreTabs([], open, new Set(ids(open)), idle);
    expect(ids(tabs)).toEqual(ids(open).slice(2));
  });
});

describe("jobName", () => {
  it("is the last folder of the workdir, on either kind of path", () => {
    expect(jobName("/home/me/jobs/monte_carlo")).toBe("monte_carlo");
    expect(jobName("C:\\jobs\\monte_carlo\\")).toBe("monte_carlo");
    expect(jobName("")).toBe("");
  });
});
