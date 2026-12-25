import { afterEach, describe, expect, it, vi } from "vitest";

import { nextPicker, nextSlice, noPickerRows, PICKER_SLICE, PICKERS, whenIdle } from "./picker-build";

afterEach(() => vi.unstubAllGlobals());

describe("nextPicker", () => {
  const closed = () => false;

  it("starts with the first picker and moves on once it is whole", () => {
    const built = noPickerRows();
    expect(nextPicker(built, closed)).toBe("y");
    built.y = Infinity;
    expect(nextPicker(built, closed)).toBe("x");
  });

  it("builds an open picker before the others", () => {
    expect(nextPicker(noPickerRows(), (p) => p === "nodeCol")).toBe("nodeCol");
  });

  it("passes over an open picker that is whole", () => {
    const built = noPickerRows();
    built.x = Infinity;
    expect(nextPicker(built, (p) => p === "x")).toBe("y");
  });

  it("is done once every picker is whole", () => {
    const built = noPickerRows();
    for (const picker of PICKERS) built[picker] = Infinity;
    expect(nextPicker(built, () => true)).toBeNull();
  });
});

describe("nextSlice", () => {
  it("adds a slice while rows are left", () => {
    expect(nextSlice(0, PICKER_SLICE * 3)).toBe(PICKER_SLICE);
  });

  it("is unbounded once the slice reaches the end, so later rows show", () => {
    expect(nextSlice(PICKER_SLICE, PICKER_SLICE * 2)).toBe(Infinity);
    expect(nextSlice(0, 0)).toBe(Infinity);
  });
});

describe("whenIdle", () => {
  it("waits for the browser to be idle", async () => {
    const idle = vi.fn((done: () => void) => done());
    vi.stubGlobal("requestIdleCallback", idle);
    await whenIdle();
    expect(idle).toHaveBeenCalledOnce();
  });

  it("still resolves where the browser cannot say when it is idle", async () => {
    vi.stubGlobal("requestIdleCallback", undefined);
    await expect(whenIdle()).resolves.toBeUndefined();
  });
});
