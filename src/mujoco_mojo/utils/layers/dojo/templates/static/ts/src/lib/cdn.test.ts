// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { added } from "./add-element";
import { cdnScript, RETRY_MS } from "./cdn";

// happy-dom refuses to load a script, so each test says which ones load
vi.mock("./add-element", () => ({ added: vi.fn() }));

const SRC = "https://cdn.example/npm/thing@1.0.0/dist/thing.min.js";
const OWN = "/mojo-libraries/thing.min.js";

// a fetch that finds only the files at these addresses
function serving(...there: string[]) {
  const fetchIt = vi.fn((address: string, _init: RequestInit) => Promise.resolve({ ok: there.includes(address), status: there.includes(address) ? 200 : 404 }));
  vi.stubGlobal("fetch", fetchIt);
  return fetchIt;
}

const loaded = () => vi.mocked(added).mock.calls.map(([, address]) => address);

beforeEach(() => {
  vi.mocked(added).mockReset().mockResolvedValue();
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("cdnScript", () => {
  it("takes the user's copy, without asking the CDN", async () => {
    const fetchIt = serving(OWN, SRC);

    await cdnScript(SRC, "sha384-x").add();

    expect(loaded()).toEqual([OWN]);
    expect(fetchIt.mock.calls.map(([address]) => address)).toEqual([OWN]);
  });

  it("takes the CDN's file when the user has none", async () => {
    serving(SRC);

    await cdnScript(SRC, "sha384-x").add();

    expect(loaded()).toEqual([SRC]);
  });

  it("takes the CDN's file when the user's copy will not run", async () => {
    serving(OWN, SRC);
    vi.mocked(added).mockRejectedValueOnce(new Error("wrong hash"));

    await cdnScript(SRC, "sha384-x").add();

    expect(loaded()).toEqual([OWN, SRC]);
  });

  it("adds nothing when neither has it, and asks again only a while after", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    const fetchIt = serving();
    const script = cdnScript(SRC, "sha384-x");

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
    const script = cdnScript(SRC, "sha384-x");

    await script.reach();
    await script.reach();

    expect(fetchIt).toHaveBeenCalledTimes(2);
    expect(fetchIt.mock.calls.map(([, init]) => init.method)).toEqual(["HEAD", "HEAD"]);
  });
});
