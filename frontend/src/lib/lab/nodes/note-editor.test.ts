// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { noteEditor, PREVIEW_WAIT_MS } from "./note-editor";

let notes: Map<number, string>;
const written = vi.fn((id: number, text: string) => notes.set(id, text));

function open(text = "") {
  notes = new Map([[3, text]]);
  const box = document.createElement("textarea");
  const preview = document.createElement("div");
  document.body.append(box, preview);
  const editor = Object.assign(noteEditor(), { $refs: { box, preview } });
  editor.init();
  editor.show({ id: 3 });
  return { editor, box, preview };
}

beforeEach(() => {
  vi.useFakeTimers();
  written.mockClear();
  window.mojoLabNoteText = (id) => notes.get(id);
  window.mojoLabSetNoteText = written;
  document.body.innerHTML = "";
});
afterEach(() => vi.useRealTimers());

describe("a note's editor", () => {
  it("opens on the note's words, focused, with them previewed", () => {
    const { editor, box, preview } = open("one\ntwo");
    vi.advanceTimersByTime(10);

    expect(editor.text).toBe("one\ntwo");
    expect(document.activeElement).toBe(box);
    expect(preview.querySelector("br")).not.toBeNull();
    expect(window.mojoLabOpenNote!()).toBe(3);
  });

  it("draws the preview again once typing rests", () => {
    const { editor, preview } = open("old");
    vi.advanceTimersByTime(10);

    editor.text = "new";
    editor.preview();
    vi.advanceTimersByTime(PREVIEW_WAIT_MS - 1);
    expect(preview.textContent.trim()).toBe("old");

    vi.advanceTimersByTime(1);
    expect(preview.textContent.trim()).toBe("new");
  });

  it("keeps every line of what is saved", () => {
    const { editor } = open();

    editor.text = "# Title\n\n- a\n- b";
    editor.save();

    expect(notes.get(3)).toBe("# Title\n\n- a\n- b");
    expect(editor.open).toBe(false);
    expect(window.mojoLabOpenNote!()).toBeUndefined();
  });

  it("writes nothing when cancelled, or saved as it was", () => {
    const first = open("kept");
    first.editor.text = "dropped";
    first.editor.cancel();
    open("same").editor.save();

    expect(written).not.toHaveBeenCalled();
  });

  it("saves and closes on Escape, and commits without closing for the lab's save", () => {
    const { editor } = open("a");

    editor.text = "b";
    window.mojoLabCommitNote!();
    expect(notes.get(3)).toBe("b");
    expect(editor.open).toBe(true);

    editor.text = "c";
    expect(window.mojoLabCloseNote!()).toBe(true);
    expect(notes.get(3)).toBe("c");
    expect(window.mojoLabCloseNote!()).toBe(false);
  });

  it("takes on a change SensAI makes to the note, and does not write its own old words back", () => {
    const { editor, preview } = open("mine");

    notes.set(3, "theirs");
    editor.reload();
    vi.advanceTimersByTime(0);
    expect(editor.text).toBe("theirs");
    expect(preview.textContent.trim()).toBe("theirs");

    editor.save();
    expect(written).not.toHaveBeenCalled();
  });

  it("keeps what is being typed over a change, and closes when the note is gone", () => {
    const { editor } = open("mine");

    editor.text = "mine, longer";
    notes.set(3, "theirs");
    editor.reload();
    expect(editor.text).toBe("mine, longer");

    notes.delete(3);
    editor.reload();
    expect(editor.open).toBe(false);
  });
});
