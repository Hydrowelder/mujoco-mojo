// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { DEMO_WAIT_MS, LATER_KEY, introOf, offerShows, quickTour, stepsOf } from "./quick-tour";
import { PENDING_KEY, pendingTour } from "./tour-demo";

const { startTour } = vi.hoisted(() => ({ startTour: vi.fn() }));
vi.mock("../sensai/tour", () => ({ startTour, settled: () => Promise.resolve() }));

const toast = vi.fn();
const fetchMock = vi.fn();
let store: { toast: typeof toast; tourOffers: string[]; tourPlaying: boolean; labOpen: boolean };

const card = (offer = true, page = "trial_viewer") => {
  const made = quickTour({ page, offer });
  made.init();
  return made;
};
// the answers saved, apart from the asking for the demo
const saves = () => fetchMock.mock.calls.filter(([url]) => url === "/quick-tour");
const sent = (): unknown => JSON.parse((saves()[0]![1] as { body: string }).body);
// ends the tour that was started, as its last press or an earlier stop does
const ended = (finished: boolean): void =>
  (startTour.mock.calls[0]![1] as { onEnd(finished: boolean): void }).onEnd(finished);

beforeEach(() => {
  sessionStorage.clear();
  startTour.mockReset();
  toast.mockReset();
  fetchMock.mockReset();
  // as a browser that may not see the demo, so a tour plays where it is
  fetchMock.mockImplementation((url: string) =>
    Promise.resolve(
      url === "/quick-tour/demo"
        ? { ok: false, status: 403, json: () => Promise.resolve({}) }
        : { ok: true, status: 204 },
    ),
  );
  store = { toast, tourOffers: [], tourPlaying: false, labOpen: false };
  vi.stubGlobal("fetch", fetchMock);
  vi.stubGlobal("Alpine", { store: () => store });
});

afterEach(() => vi.unstubAllGlobals());

describe("the quick tour", () => {
  it("is offered when the server says so, and holds other offers back", () => {
    expect(card().showing).toBe(true);
    expect(store.tourOffers).toEqual(["trial_viewer"]);
    expect(card(false, "monitor").showing).toBe(false);
    expect(store.tourOffers).toEqual(["trial_viewer"]);
  });

  it("offers the Signal Lab's over the Lab, and the page's under it", () => {
    const page = card();
    const lab = card(true, "signal_lab");
    expect([page.showing, lab.showing]).toEqual([true, false]);

    store.labOpen = true;
    expect([page.showing, lab.showing]).toEqual([false, true]);
    expect([offerShows("signal_lab", true), offerShows("monitor", true)]).toEqual([true, false]);
  });

  it("holds its card back while a tour is playing", () => {
    store.tourPlaying = true;
    expect(card().showing).toBe(false);
  });

  it("is not offered again in this tab once put off, and saves nothing", () => {
    const offered = card();
    offered.later();
    expect(offered.offering).toBe(false);
    expect(store.tourOffers).toEqual([]);
    expect(sessionStorage.getItem(`${LATER_KEY}-trial_viewer`)).toBe("1");
    expect(card().offering).toBe(false);
    // the other tours are still offered
    expect(card(true, "signal_lab").offering).toBe(true);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("turns every page's offer off at Don't ask again", () => {
    card().never();
    expect(sent()).toEqual({ page: null });
    expect(store.tourOffers).toEqual([]);
  });

  it("walks the steps and turns this page's offer off when taken", async () => {
    const offered = card();
    await offered.play();
    const intro = introOf("trial_viewer");
    expect(intro).toMatchObject({ title: "Trial Viewer" });
    expect(intro!.covers.length).toBeGreaterThan(0);
    expect(startTour).toHaveBeenCalledWith(stepsOf("trial_viewer"), expect.objectContaining({ walk: true, intro }));
    // one written without an area gets an empty one
    expect(stepsOf("trial_viewer")[0]).toMatchObject({ name: "Y-Axes (add signals)", area: "" });
    expect(offered.offering).toBe(false);
    expect(store.tourPlaying).toBe(true);
    expect(saves()).toEqual([]);

    ended(true);
    expect(sent()).toEqual({ page: "trial_viewer" });
    expect(store.tourPlaying).toBe(false);
  });

  it("saves nothing for a tour stopped part way", async () => {
    await card().play();
    ended(false);
    expect(store.tourPlaying).toBe(false);
    expect(saves()).toEqual([]);
  });

  it("is replayed without saving anything", async () => {
    await card(false).play();
    ended(true);
    expect(startTour).toHaveBeenCalledTimes(1);
    expect(saves()).toEqual([]);
  });

  it("says when the answer could not be saved", async () => {
    fetchMock.mockResolvedValue({ ok: false, status: 403 });
    card().never();
    await vi.waitFor(() => expect(toast).toHaveBeenCalled());
  });
});

const answer = (body: object, status = 200) => ({ ok: status < 400, status, json: () => Promise.resolve(body) });
const ready = answer({ ready: true, trial: "trial_00" });

describe("showing a tour on the demo", () => {
  const assign = vi.fn();
  const replace = vi.fn();

  beforeEach(() => {
    delete window.__mojoOnDemo;
    window.__mojoDemoCookie = "mojo_demo_80";
    assign.mockReset();
    replace.mockReset();
    vi.stubGlobal("location", { href: "http://localhost/mosaic/trial_07", assign, replace });
  });

  afterEach(() => {
    delete window.__mojoOnDemo;
    vi.useRealTimers();
  });

  it("goes to the demo, keeping the way back", async () => {
    fetchMock.mockResolvedValue(ready);

    await card().play();

    expect(assign).toHaveBeenCalledWith("/mosaic/trial_00");
    expect(pendingTour()).toEqual({
      page: "trial_viewer",
      back: "http://localhost/mosaic/trial_07",
      path: "/mosaic/trial_00",
    });
    expect(startTour).not.toHaveBeenCalled();
    expect(card().offering).toBe(false);
  });

  it("waits for a demo still being run", async () => {
    vi.useFakeTimers();
    fetchMock.mockResolvedValueOnce(answer({ ready: false })).mockResolvedValue(ready);

    const played = card().play();
    await vi.advanceTimersByTimeAsync(DEMO_WAIT_MS);
    await played;

    expect(toast).toHaveBeenCalledWith(expect.stringContaining("demo"), "info");
    expect(assign).toHaveBeenCalledWith("/mosaic/trial_00");
  });

  it("says why when the demo cannot be made", async () => {
    fetchMock.mockResolvedValue(answer({ detail: "The demo failed to run." }, 500));

    await card().play();

    expect(toast).toHaveBeenCalledWith(expect.stringContaining("failed to run"), "error");
    expect(assign).not.toHaveBeenCalled();
  });

  it("plays on the demo it brought the page to, and goes back at the end", async () => {
    window.__mojoOnDemo = true;
    const tour = { page: "signal_lab", back: "http://localhost/mosaic/trial_07", path: "/mosaic/trial_00" };
    sessionStorage.setItem(PENDING_KEY, JSON.stringify(tour));
    const made = vi.fn();
    window.mojoLabMakeGoal = made;
    fetchMock.mockResolvedValue({ ok: true, status: 204 });

    const offered = card(true, "signal_lab");
    expect(offered.offering).toBe(false);
    await vi.waitFor(() => expect(startTour).toHaveBeenCalled());
    // the other page's component leaves it alone
    card();

    (startTour.mock.calls[0]![1] as { goals: { make(goal: string): void } }).goals.make("signal_picked");
    expect(made).toHaveBeenCalledWith("signal_picked");
    ended(true);

    expect(startTour).toHaveBeenCalledTimes(1);
    expect(sent()).toEqual({ page: "signal_lab" });
    expect(replace).toHaveBeenCalledWith(tour.back);
    delete window.mojoLabMakeGoal;
  });

  it("builds nothing for a browser that may not see the demo", async () => {
    fetchMock.mockResolvedValue(answer({ detail: "no" }, 403));

    await card(true, "signal_lab").play();

    expect(startTour).toHaveBeenCalledWith(stepsOf("signal_lab"), expect.objectContaining({ goals: undefined }));
  });
});
