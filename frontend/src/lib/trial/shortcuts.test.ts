// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import {
  anyPanelOpen,
  closeLabPopup,
  isTextInputTarget,
  shortcutsFor,
  stepPlaybackRate,
  type KeyInfo,
  type LabPopups,
  type PanelState,
  type ShortcutAction,
  type ShortcutContext,
} from "./shortcuts";

const key = (k: string, mods: Partial<KeyInfo> = {}): KeyInfo => ({
  key: k,
  metaKey: false,
  ctrlKey: false,
  shiftKey: false,
  altKey: false,
  code: "",
  repeat: false,
  ...mods,
});

const ctx = (over: Partial<ShortcutContext> = {}): ShortcutContext => ({
  dialogOpen: false,
  isTextInput: false,
  labOpen: false,
  ...over,
});

const actions = (k: KeyInfo, c: ShortcutContext = ctx()): ShortcutAction[] => shortcutsFor(k, c).map((s) => s.action);

const CTRL = { ctrlKey: true };
const META = { metaKey: true };

describe("a held key", () => {
  it("does nothing after the first press", () => {
    expect(actions(key("z", { ...CTRL, repeat: true }))).toEqual([]);
    expect(actions(key("Escape", { repeat: true }))).toEqual([]);
    expect(actions(key("Escape", { repeat: true }), ctx({ dialogOpen: true }))).toEqual([]);
  });
});

describe("with a dialog open", () => {
  const open = ctx({ dialogOpen: true });

  it("cancels on escape and confirms on enter, keeping the key from everything else", () => {
    expect(shortcutsFor(key("Escape"), open)).toEqual([{ action: "dialog-cancel", preventDefault: true, stopPropagation: true }]);
    expect(shortcutsFor(key("Enter"), open)).toEqual([{ action: "dialog-confirm", preventDefault: true, stopPropagation: true }]);
  });

  it("blocks every other shortcut", () => {
    for (const k of [key("/"), key("z", CTRL), key("s", CTRL), key("<"), key("ArrowLeft", CTRL), key("y", META)]) {
      expect(shortcutsFor(k, open)).toEqual([]);
      expect(shortcutsFor(k, { ...open, labOpen: true })).toEqual([]);
    }
  });
});

describe("the / key", () => {
  it("jumps to the trial box", () => {
    expect(shortcutsFor(key("/"), ctx())).toEqual([{ action: "focus-warp", preventDefault: true, stopPropagation: false }]);
  });

  it("types a slash when you are in a field", () => {
    expect(actions(key("/"), ctx({ isTextInput: true }))).toEqual([]);
  });

  it("with ctrl or cmd bypasses the open lab's nodes instead", () => {
    expect(actions(key("/", CTRL), ctx({ labOpen: true }))).toEqual(["lab-bypass"]);
    expect(actions(key("/", META), ctx({ labOpen: true }))).toEqual(["lab-bypass"]);
    expect(actions(key("/", CTRL), ctx())).toEqual([]);
  });
});

describe("escape", () => {
  it("is passed on to close whatever is open, without blocking the browser", () => {
    expect(shortcutsFor(key("Escape"), ctx())).toEqual([{ action: "escape", preventDefault: false, stopPropagation: false }]);
  });

  it("works in a field and with the lab open", () => {
    expect(actions(key("Escape"), ctx({ isTextInput: true }))).toEqual(["escape"]);
    expect(actions(key("Escape"), ctx({ labOpen: true }))).toEqual(["escape"]);
  });
});

describe("ctrl or cmd + c", () => {
  it("is left to copy, in the lab too", () => {
    expect(shortcutsFor(key("c", CTRL), ctx({ labOpen: true }))).toEqual([]);
    expect(shortcutsFor(key("c", META), ctx({ labOpen: true }))).toEqual([]);
  });
});

describe("ctrl or cmd + s", () => {
  it("saves the lab when it is open, even from a field", () => {
    expect(actions(key("s", CTRL), ctx({ labOpen: true }))).toEqual(["lab-save"]);
    expect(actions(key("s", META), ctx({ labOpen: true }))).toEqual(["lab-save"]);
    expect(actions(key("S", CTRL), ctx({ labOpen: true, isTextInput: true }))).toEqual(["lab-save"]);
  });

  it("opens the profiles panel otherwise", () => {
    expect(actions(key("s", CTRL), ctx())).toEqual(["open-profiles"]);
    expect(actions(key("s", META), ctx())).toEqual(["open-profiles"]);
  });

  it("only blocks the browser's save while you are typing in a field", () => {
    expect(shortcutsFor(key("s", CTRL), ctx({ isTextInput: true }))).toEqual([
      { action: "none", preventDefault: true, stopPropagation: false },
    ]);
  });

  it("is ignored without ctrl or cmd", () => {
    expect(actions(key("s"), ctx())).toEqual([]);
    expect(actions(key("s", { shiftKey: true }), ctx())).toEqual([]);
  });
});

describe("ctrl or cmd + arrows", () => {
  it("steps to the previous trial on left and down, the next on right and up", () => {
    for (const mods of [CTRL, META]) {
      expect(actions(key("ArrowLeft", mods))).toEqual(["nav-prev"]);
      expect(actions(key("ArrowDown", mods))).toEqual(["nav-prev"]);
      expect(actions(key("ArrowRight", mods))).toEqual(["nav-next"]);
      expect(actions(key("ArrowUp", mods))).toEqual(["nav-next"]);
    }
  });

  it("is ignored in a field, and without ctrl or cmd", () => {
    expect(actions(key("ArrowLeft", CTRL), ctx({ isTextInput: true }))).toEqual([]);
    expect(actions(key("ArrowRight"))).toEqual([]);
    expect(actions(key("ArrowUp", { shiftKey: true }))).toEqual([]);
  });

  it("works with the lab open too", () => {
    expect(actions(key("ArrowLeft", CTRL), ctx({ labOpen: true }))).toEqual(["nav-prev"]);
  });
});

describe("< and >", () => {
  it("slow down and speed up the video", () => {
    expect(actions(key("<"))).toEqual(["rate-down"]);
    expect(actions(key(">"))).toEqual(["rate-up"]);
    expect(actions(key("<", { shiftKey: true }))).toEqual(["rate-down"]);
  });

  it("are ignored in a field", () => {
    expect(actions(key("<"), ctx({ isTextInput: true }))).toEqual([]);
    expect(actions(key(">"), ctx({ isTextInput: true }))).toEqual([]);
  });
});

describe("undo and redo", () => {
  it.each([
    ["z", false, false, "undo"],
    ["z", true, false, "redo"],
    ["Z", true, false, "redo"],
    ["y", false, false, "redo"],
    ["Y", false, false, "redo"],
    ["z", false, true, "lab-undo"],
    ["z", true, true, "lab-redo"],
    ["y", false, true, "lab-redo"],
  ] as const)("ctrl+%s (shift %s, lab open %s) is %s", (k, shift, labOpen, expected) => {
    expect(actions(key(k, { ...CTRL, shiftKey: shift }), ctx({ labOpen }))).toEqual([expected]);
    expect(actions(key(k, { ...META, shiftKey: shift }), ctx({ labOpen }))).toEqual([expected]);
  });

  it("is ignored in a field, so the field keeps its own undo", () => {
    expect(actions(key("z", CTRL), ctx({ isTextInput: true }))).toEqual([]);
    expect(actions(key("y", CTRL), ctx({ isTextInput: true }))).toEqual([]);
  });

  it("is ignored without ctrl or cmd", () => {
    expect(actions(key("z"))).toEqual([]);
    expect(actions(key("y"), ctx({ labOpen: true }))).toEqual([]);
  });
});

describe("lab layout shortcuts", () => {
  const ALT_SHIFT_F = { altKey: true, shiftKey: true, code: "KeyF" };

  it("format on shift+alt+f and fit the view on ctrl+shift+f, with the lab open", () => {
    const open = ctx({ labOpen: true });
    expect(actions(key("F", ALT_SHIFT_F), open)).toEqual(["lab-arrange"]);
    // a mac types another letter with alt held
    expect(actions(key("Ï", ALT_SHIFT_F), open)).toEqual(["lab-arrange"]);
    expect(actions(key("f", { ...CTRL, shiftKey: true }), open)).toEqual(["lab-fit"]);
    expect(actions(key("F", { ...META, shiftKey: true }), open)).toEqual(["lab-fit"]);
  });

  it("do nothing with the lab closed, without shift, or in a field", () => {
    expect(actions(key("F", ALT_SHIFT_F), ctx())).toEqual([]);
    expect(actions(key("f", { altKey: true, code: "KeyF" }), ctx({ labOpen: true }))).toEqual([]);
    expect(actions(key("F", ALT_SHIFT_F), ctx({ labOpen: true, isTextInput: true }))).toEqual([]);
    expect(actions(key("f", { ...CTRL, shiftKey: true }), ctx({ labOpen: true, isTextInput: true }))).toEqual([]);
  });
});

describe("lab find and reopen shortcuts", () => {
  const ALT_SHIFT_T = { altKey: true, shiftKey: true, code: "KeyT" };
  const open = ctx({ labOpen: true });

  it("find a node on ctrl+f or cmd+f, with the lab open", () => {
    expect(actions(key("f", CTRL), open)).toEqual(["lab-find"]);
    expect(actions(key("f", META), open)).toEqual(["lab-find"]);
    // ctrl+shift+f is fit
    expect(actions(key("f", { ...CTRL, shiftKey: true }), open)).toEqual(["lab-fit"]);
  });

  it("group on ctrl+g and ungroup on ctrl+shift+g, with the lab open", () => {
    expect(actions(key("g", CTRL), open)).toEqual(["lab-group"]);
    expect(actions(key("g", META), open)).toEqual(["lab-group"]);
    expect(actions(key("G", { ...CTRL, shiftKey: true }), open)).toEqual(["lab-ungroup"]);
    expect(actions(key("g", CTRL), ctx({ labOpen: false }))).toEqual([]);
    expect(actions(key("g", CTRL), ctx({ labOpen: true, isTextInput: true }))).toEqual([]);
  });

  it("reopen a closed tab on shift+alt+t, which is not the browser's own", () => {
    expect(actions(key("T", ALT_SHIFT_T), open)).toEqual(["lab-reopen-tab"]);
    // a mac types another letter with alt held
    expect(actions(key("ˇ", ALT_SHIFT_T), open)).toEqual(["lab-reopen-tab"]);
    expect(actions(key("T", { ...CTRL, shiftKey: true, code: "KeyT" }), open)).toEqual([]);
  });

  it("do nothing with the lab closed or in a field, which keeps the browser's find", () => {
    expect(actions(key("f", CTRL), ctx())).toEqual([]);
    expect(actions(key("T", ALT_SHIFT_T), ctx())).toEqual([]);
    expect(actions(key("f", CTRL), ctx({ labOpen: true, isTextInput: true }))).toEqual([]);
    expect(actions(key("T", ALT_SHIFT_T), ctx({ labOpen: true, isTextInput: true }))).toEqual([]);
  });
});

describe("other keys", () => {
  it("do nothing", () => {
    for (const k of ["x", "Tab", "Enter", "a", "ArrowLeft", " "]) {
      expect(actions(key(k))).toEqual([]);
      expect(actions(key(k), ctx({ labOpen: true }))).toEqual([]);
    }
  });
});

describe("what each action asks the browser to do", () => {
  it("blocks the browser's own handling for every action but escape", () => {
    const cases: Array<[KeyInfo, ShortcutContext]> = [
      [key("/"), ctx()],
      [key("s", CTRL), ctx()],
      [key("ArrowLeft", CTRL), ctx()],
      [key("<"), ctx()],
      [key("z", CTRL), ctx()],
      [key("y", CTRL), ctx()],
      [key("F", { altKey: true, shiftKey: true, code: "KeyF" }), ctx({ labOpen: true })],
    ];
    for (const [k, c] of cases) {
      const out = shortcutsFor(k, c);
      expect(out.length).toBeGreaterThan(0);
      expect(out.every((s) => s.preventDefault)).toBe(true);
      expect(out.some((s) => s.stopPropagation)).toBe(false);
    }
  });
});

describe("isTextInputTarget", () => {
  it("is true for inputs, text areas, selects and editable elements", () => {
    for (const tagName of ["INPUT", "TEXTAREA", "SELECT"]) {
      expect(isTextInputTarget({ tagName, isContentEditable: false })).toBe(true);
    }
    expect(isTextInputTarget({ tagName: "DIV", isContentEditable: true })).toBe(true);
  });

  it("is false for anything else", () => {
    for (const tagName of ["DIV", "BUTTON", "BODY", "A", "input"]) {
      expect(isTextInputTarget({ tagName, isContentEditable: false })).toBe(false);
    }
  });
});

describe("closeLabPopup", () => {
  const shut = (): LabPopups => ({
    nodePickingColumn: null,
    nodePickingQuat: null,
    nodePickingOrigin: null,
    nodePickingTemplate: null,
    labFindOpen: false,
    labProblemsOpen: false,
  });

  it("is false with nothing open, so escape goes on to close the lab", () => {
    expect(closeLabPopup(shut())).toBe(false);
  });

  it.each([
    { nodePickingColumn: 3 },
    { nodePickingQuat: 3 },
    { nodePickingOrigin: 3 },
    { nodePickingTemplate: 3 },
    { labFindOpen: true },
    { labProblemsOpen: true },
  ])("closes %o", (open) => {
    const state = { ...shut(), ...open };

    expect(closeLabPopup(state)).toBe(true);
    expect(state).toEqual(shut());
  });
});

describe("anyPanelOpen", () => {
  const none = (): PanelState => ({
    placementMode: null,
    annotationsOpen: false,
    shapesOpen: false,
    xMenuOpen: false,
    yMenuOpen: false,
    refFrameMenuOpen: false,
    refFrameOriginMenuOpen: false,
    plotConfigOpen: false,
    downloadOpen: false,
    editorOpen: false,
    profilesOpen: false,
    vsMenuOpen: false,
    shareOpen: false,
    notifOpen: false,
    labOpen: false,
    overlayCount: 0,
    isTextInput: false,
  });

  it("is false when nothing is open", () => {
    expect(anyPanelOpen(none())).toBe(false);
  });

  it.each([
    ["placementMode", "vline"],
    ["annotationsOpen", true],
    ["shapesOpen", true],
    ["xMenuOpen", true],
    ["yMenuOpen", true],
    ["refFrameMenuOpen", true],
    ["refFrameOriginMenuOpen", true],
    ["plotConfigOpen", true],
    ["downloadOpen", true],
    ["editorOpen", true],
    ["profilesOpen", true],
    ["vsMenuOpen", true],
    ["shareOpen", true],
    ["notifOpen", true],
    ["labOpen", true],
    ["overlayCount", 1],
    ["overlayCount", 3],
    ["isTextInput", true],
  ] as const)("is true for %s alone (%s)", (field, value) => {
    expect(anyPanelOpen({ ...none(), [field]: value })).toBe(true);
  });

  it("is true with several open at once", () => {
    expect(anyPanelOpen({ ...none(), shapesOpen: true, labOpen: true })).toBe(true);
  });

  it("is false for an empty placement mode", () => {
    expect(anyPanelOpen({ ...none(), placementMode: "" })).toBe(false);
  });
});

describe("stepPlaybackRate", () => {
  const presets = [0.2, 0.5, 1.0, 2.0, 4.0];

  it("steps down to the next slower preset", () => {
    expect(stepPlaybackRate(presets, 1, "down")).toBe(0.5);
    expect(stepPlaybackRate(presets, 4, "down")).toBe(2);
    expect(stepPlaybackRate(presets, 0.5, "down")).toBe(0.2);
  });

  it("steps up to the next faster preset", () => {
    expect(stepPlaybackRate(presets, 1, "up")).toBe(2);
    expect(stepPlaybackRate(presets, 0.2, "up")).toBe(0.5);
    expect(stepPlaybackRate(presets, 2, "up")).toBe(4);
  });

  it("goes from a speed between presets to the nearest preset in that direction", () => {
    expect(stepPlaybackRate(presets, 0.7, "down")).toBe(0.5);
    expect(stepPlaybackRate(presets, 0.7, "up")).toBe(1);
    expect(stepPlaybackRate(presets, 9, "down")).toBe(4);
    expect(stepPlaybackRate(presets, 0.1, "up")).toBe(0.2);
  });

  it("stays put at either end", () => {
    expect(stepPlaybackRate(presets, 0.2, "down")).toBeUndefined();
    expect(stepPlaybackRate(presets, 4, "up")).toBeUndefined();
    expect(stepPlaybackRate(presets, 0.1, "down")).toBeUndefined();
    expect(stepPlaybackRate(presets, 9, "up")).toBeUndefined();
  });

  it("has nowhere to go without presets", () => {
    expect(stepPlaybackRate([], 1, "down")).toBeUndefined();
    expect(stepPlaybackRate([], 1, "up")).toBeUndefined();
  });

  it("does not reorder the presets it is given", () => {
    const copy = [...presets];
    stepPlaybackRate(copy, 1, "down");
    expect(copy).toEqual(presets);
  });
});
