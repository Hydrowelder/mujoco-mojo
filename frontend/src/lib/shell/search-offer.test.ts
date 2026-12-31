// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LATER_KEY, searchOffer } from "./search-offer";

const OFFER = { title: "Search the docs by meaning?", message: "Use a model?" };

const toast = vi.fn();
const fetchMock = vi.fn();

function reply(body: unknown, ok = true) {
  return { ok, status: ok ? 200 : 409, json: () => Promise.resolve(body) };
}

beforeEach(() => {
  sessionStorage.clear();
  toast.mockReset();
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
  vi.stubGlobal("Alpine", { store: () => ({ toast }) });
});

afterEach(() => vi.unstubAllGlobals());

async function offered() {
  fetchMock.mockResolvedValueOnce(reply(OFFER));
  const card = searchOffer();
  await card.init();
  return card;
}

describe("the search offer", () => {
  it("shows what the server offers", async () => {
    expect((await offered()).offer).toEqual(OFFER);
  });

  it("shows nothing when there is nothing to offer or the request fails", async () => {
    for (const response of [reply(null), reply({ detail: "no" }, false)]) {
      fetchMock.mockResolvedValueOnce(response);
      const card = searchOffer();
      await card.init();
      expect(card.offer).toBeNull();
    }
    fetchMock.mockRejectedValueOnce(new Error("offline"));
    const card = searchOffer();
    await card.init();
    expect(card.offer).toBeNull();
    expect(toast).not.toHaveBeenCalled();
  });

  it("does not ask again in this tab once put off", async () => {
    const card = await offered();
    card.later();
    expect(card.offer).toBeNull();
    expect(sessionStorage.getItem(LATER_KEY)).toBe("1");

    fetchMock.mockClear();
    await searchOffer().init();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it.each(["yes", "never"] as const)("sends %s and closes", async (answer) => {
    const card = await offered();
    fetchMock.mockResolvedValueOnce(reply(null));
    await card.answer(answer);

    expect(fetchMock).toHaveBeenLastCalledWith(
      "/search-offer",
      expect.objectContaining({ method: "POST", body: JSON.stringify({ answer }) }),
    );
    expect(card.offer).toBeNull();
    expect(toast).toHaveBeenCalledWith(expect.any(String), "success");
  });

  it("says why a yes did not take", async () => {
    const card = await offered();
    fetchMock.mockResolvedValueOnce(reply({ detail: "a project file sets it" }, false));
    await card.answer("yes");

    expect(toast).toHaveBeenCalledWith("a project file sets it", "error");
    expect(card.offer).toBeNull();
  });
});
