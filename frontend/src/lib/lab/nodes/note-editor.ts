// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the editor of a Signal Lab note: its markdown in a large box beside how the note will look. SensAI can be
// used beside it, so the node is looked up by its id each time, since a change to the lab replaces the nodes

import { renderNote } from "./note-text";

// how long typing rests before the preview is drawn again, so a diagram is not redrawn on every key
export const PREVIEW_WAIT_MS = 300;

export interface NoteEditor {
  open: boolean;
  text: string;
  $refs: { box: HTMLTextAreaElement; preview: HTMLElement };
  init(): void;
  show(note: { id: number }): void;
  preview(wait?: number): void;
  reload(): void;
  commit(): void;
  save(): void;
  cancel(): void;
}

export function noteEditor() {
  let id = 0;
  // the node's words as last read or written, so only what was typed since is written back
  let held = "";
  let timer: ReturnType<typeof setTimeout> | undefined;

  // `$refs` is Alpine's to add
  const editor: Omit<NoteEditor, "$refs"> & ThisType<NoteEditor> = {
    open: false,
    text: "",

    init() {
      // the page's Escape handler, its save shortcut and SensAI come through these
      window.mojoLabCloseNote = () => {
        if (!this.open) return false;
        this.save();
        return true;
      };
      window.mojoLabCommitNote = () => this.commit();
      window.mojoLabOpenNote = () => (this.open ? id : undefined);
    },

    show(note) {
      const text = window.mojoLabNoteText?.(note.id);
      if (text === undefined) return;
      id = note.id;
      held = this.text = text;
      this.open = true;
      this.preview(0);
      // after the canvas has had the press that opened this, which would take the focus back
      setTimeout(() => this.$refs.box.focus(), 10);
    },

    preview(wait = PREVIEW_WAIT_MS) {
      clearTimeout(timer);
      timer = setTimeout(() => renderNote(this.$refs.preview, this.text), wait);
    },

    // the lab changed, perhaps by SensAI or an undo
    reload() {
      if (!this.open) return;
      const now = window.mojoLabNoteText?.(id);
      if (now === undefined) return this.cancel();
      if (now === held) return;
      // what is waiting in the box is kept over it
      if (this.text === held) {
        this.text = now;
        this.preview(0);
      }
      held = now;
    },

    // gives the node the words, leaving the editor open
    commit() {
      if (!this.open || this.text === held) return;
      held = this.text;
      window.mojoLabSetNoteText?.(id, this.text);
    },

    save() {
      this.commit();
      this.cancel();
    },

    cancel() {
      clearTimeout(timer);
      this.open = false;
    },
  };
  return editor;
}
