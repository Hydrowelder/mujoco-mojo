// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";

import { CDN } from "../generated/cdn.generated";
import { loadMujoco } from "./mujoco";

const FILES = Object.keys(CDN.mujoco.files);

// a fetch that records what was asked for and finds nothing under `missing`, and no CDN
function serving(missing = "/mojo-libraries/none") {
  const asked: string[] = [];
  vi.stubGlobal("fetch", (address: string, init: RequestInit) => {
    asked.push(`${init.method ?? "GET"} ${address}`);
    const there = address.startsWith("/") && !address.startsWith(missing);
    return Promise.resolve({ ok: there, status: there ? 200 : 404, arrayBuffer: () => Promise.reject(new Error("read")) });
  });
  return asked;
}

afterEach(() => {
  delete window.__mojoCdn;
  vi.unstubAllGlobals();
});

describe("loadMujoco", () => {
  it("takes the user's copies from the Dojo's library folder", async () => {
    window.__mojoCdn = {};
    const asked = serving();

    await expect(loadMujoco()).rejects.toThrow();

    for (const name of FILES) expect(asked).toContain(`GET /mojo-libraries/mujoco/${name}`);
  });

  it("takes the files from the address the settings give when there are no copies", async () => {
    window.__mojoCdn = { mujoco_url: "https://mirror.example/mujoco" };
    const asked = serving("/mojo-libraries/");

    await expect(loadMujoco()).rejects.toThrow("answered 404");

    await vi.waitFor(() => {
      for (const name of FILES) expect(asked).toContain(`GET https://mirror.example/mujoco/${name}`);
    });
  });

  it("asks for no copies outside the Dojo", async () => {
    const asked = serving();

    await expect(loadMujoco()).rejects.toThrow("answered 404");

    expect(asked).toEqual(FILES.map((name) => `GET ${CDN.mujoco.url}${name}`));
  });
});
