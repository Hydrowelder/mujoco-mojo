// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { CDN } from "../../generated/cdn.generated";
import { added } from "./add-element";
import { cdnScript, RETRY_MS } from "./cdn";

// happy-dom refuses to load a script, so each test says which ones load
vi.mock("./add-element", () => ({ added: vi.fn() }));

const SRC = CDN.mermaid.url;
const OWN = "/mojo-libraries/mermaid/mermaid.min.js";
const MIRROR = "https://mirror.example/mermaid-copy.js";

// a fetch that finds only the files at these addresses
function serving(...there: string[]) {
  const fetchIt = vi.fn((address: string, _init: RequestInit) => Promise.resolve({ ok: there.includes(address), status: there.includes(address) ? 200 : 404 }));
  vi.stubGlobal("fetch", fetchIt);
  return fetchIt;
}

// the Dojo's store, to see what the user is told
function listening() {
  const toast = vi.fn((_message: string, _type: string) => {});
  vi.stubGlobal("Alpine", { store: () => ({ toast }) });
  return toast;
}

const loaded = () => vi.mocked(added).mock.calls.map(([, address]) => address);

beforeEach(() => {
  vi.mocked(added).mockReset().mockResolvedValue();
});

afterEach(() => {
  delete window.__mojoCdn;
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("cdnScript", () => {
  it("takes the user's copy, without asking the CDN", async () => {
    const fetchIt = serving(OWN, SRC);

    await cdnScript("mermaid").add();

    expect(loaded()).toEqual([OWN]);
    expect(fetchIt.mock.calls.map(([address]) => address)).toEqual([OWN]);
  });

  it("takes the CDN's file when the user has none", async () => {
    serving(SRC);

    await cdnScript("mermaid").add();

    expect(loaded()).toEqual([SRC]);
  });

  it("takes the file from the address the settings give, under the user's copy's own name", async () => {
    window.__mojoCdn = { mermaid_url: MIRROR };
    const fetchIt = serving(MIRROR);

    await cdnScript("mermaid").add();

    expect(loaded()).toEqual([MIRROR]);
    expect(fetchIt.mock.calls.map(([address]) => address)).toEqual([OWN, MIRROR]);
  });

  it("takes the CDN's file when the user's copy will not run", async () => {
    serving(OWN, SRC);
    vi.mocked(added).mockRejectedValueOnce(new Error("wrong hash"));

    await cdnScript("mermaid").add();

    expect(loaded()).toEqual([OWN, SRC]);
  });

  it("says which version is needed, once, when the file found will not run", async () => {
    const toast = listening();
    serving(SRC);
    vi.mocked(added).mockRejectedValue(new Error("wrong hash"));
    const script = cdnScript("mermaid");

    await expect(script.add()).rejects.toThrow("wrong hash");
    await expect(script.add()).rejects.toThrow("wrong hash");

    expect(toast).toHaveBeenCalledTimes(1);
    expect(toast.mock.calls[0]![0]).toContain(`Mermaid ${CDN.mermaid.version} is needed`);
    expect(toast.mock.calls[0]![0]).toContain("dojo.cdn.mermaid_url");
  });

  it("says nothing when offline, but speaks up for an address someone set", async () => {
    const toast = listening();
    serving();

    await expect(cdnScript("mermaid").reach()).rejects.toThrow("answered 404");
    expect(toast).not.toHaveBeenCalled();

    window.__mojoCdn = { mermaid_url: MIRROR };
    await expect(cdnScript("mermaid").reach()).rejects.toThrow("answered 404");
    expect(toast.mock.calls[0]![0]).toContain(MIRROR);
  });

  it("adds nothing when neither has it, and asks again only a while after", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    const fetchIt = serving();
    const script = cdnScript("mermaid");

    await expect(script.add()).rejects.toThrow("answered 404");
    await expect(script.reach()).rejects.toThrow("could not reach");
    expect(fetchIt).toHaveBeenCalledTimes(2);

    serving(SRC);
    vi.setSystemTime(Date.now() + RETRY_MS);
    await script.reach();
    expect(loaded()).toEqual([]);
  });

  it("asks for headers only, and remembers a yes", async () => {
    const fetchIt = serving(SRC);
    const script = cdnScript("mermaid");

    await script.reach();
    await script.reach();

    expect(fetchIt).toHaveBeenCalledTimes(2);
    expect(fetchIt.mock.calls.map(([, init]) => init.method)).toEqual(["HEAD", "HEAD"]);
  });
});
