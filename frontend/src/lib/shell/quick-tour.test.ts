// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { LATER_KEY, quickTour, stepsOf } from "./quick-tour";

const { startTour } = vi.hoisted(() => ({ startTour: vi.fn() }));
vi.mock("../sensai/tour", () => ({ startTour, settled: () => Promise.resolve() }));

const toast = vi.fn();
const fetchMock = vi.fn();
let store: { toast: typeof toast; quickTour: boolean };

const card = (offer = true) => {
  const made = quickTour({ page: "trial_viewer", offer });
  made.init();
  return made;
};
const sent = (): unknown => JSON.parse((fetchMock.mock.calls[0]![1] as { body: string }).body);
// ends the tour that was started, as its last press or an earlier stop does
const ended = (finished: boolean): void =>
  (startTour.mock.calls[0]![1] as { onEnd(finished: boolean): void }).onEnd(finished);

beforeEach(() => {
  sessionStorage.clear();
  startTour.mockReset();
  toast.mockReset();
  fetchMock.mockReset();
  fetchMock.mockResolvedValue({ ok: true, status: 204 });
  store = { toast, quickTour: false };
  vi.stubGlobal("fetch", fetchMock);
  vi.stubGlobal("Alpine", { store: () => store });
});

afterEach(() => vi.unstubAllGlobals());

describe("the quick tour", () => {
  it("is offered when the server says so, and holds other offers back", () => {
    expect(card().offering).toBe(true);
    expect(store.quickTour).toBe(true);
    expect(card(false).offering).toBe(false);
    expect(store.quickTour).toBe(false);
  });

  it("is not offered again in this tab once put off, and saves nothing", () => {
    const offered = card();
    offered.later();
    expect(offered.offering).toBe(false);
    expect(store.quickTour).toBe(false);
    expect(sessionStorage.getItem(LATER_KEY)).toBe("1");
    expect(card().offering).toBe(false);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("turns every page's offer off at Don't ask again", () => {
    card().never();
    expect(sent()).toEqual({ page: null });
    expect(store.quickTour).toBe(false);
  });

  it("walks the steps and turns this page's offer off when taken", async () => {
    const offered = card();
    await offered.play();
    expect(startTour).toHaveBeenCalledWith(stepsOf("trial_viewer"), expect.objectContaining({ walk: true }));
    // one written without an area gets an empty one
    expect(stepsOf("trial_viewer")[0]).toMatchObject({ name: "Y-Axes (add signals)", area: "" });
    expect(offered.offering).toBe(false);
    expect(store.quickTour).toBe(true);
    expect(fetchMock).not.toHaveBeenCalled();

    ended(true);
    expect(sent()).toEqual({ page: "trial_viewer" });
    expect(store.quickTour).toBe(false);
  });

  it("saves nothing for a tour stopped part way", async () => {
    await card().play();
    ended(false);
    expect(store.quickTour).toBe(false);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("is replayed without saving anything", async () => {
    await card(false).play();
    ended(true);
    expect(startTour).toHaveBeenCalledTimes(1);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("says when the answer could not be saved", async () => {
    fetchMock.mockResolvedValue({ ok: false, status: 403 });
    card().never();
    await vi.waitFor(() => expect(toast).toHaveBeenCalled());
  });
});
