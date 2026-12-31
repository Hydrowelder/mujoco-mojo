// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// escape in a box you type in belongs to the box: it leaves the box, and nothing the page would close on escape (the
// lab, fullscreen, a window over the page) takes that press. a listener that runs ahead of the box, in the capture
// phase of the window, has to ask `isTextBox` itself

// input types that are pressed or picked and not typed in
const NOT_TYPED = new Set(["button", "checkbox", "color", "file", "image", "radio", "range", "reset", "submit"]);

// whether `el` is a box you type in. read off its properties and not with instanceof, which fails across frames
export function isTextBox(el: EventTarget | null): boolean {
  const { tagName, type, isContentEditable } = (el ?? {}) as Partial<HTMLInputElement>;
  return !!isContentEditable || tagName === "TEXTAREA" || (tagName === "INPUT" && !NOT_TYPED.has(type ?? ""));
}

// a dialog over the page takes escape whatever has the focus
export function installEscapeGuard(dialogOpen: () => boolean, doc: Document = document): void {
  // capture, so that a box which stops its own keys is still left, and after the press is over, so that the box has
  // had it first
  doc.defaultView?.addEventListener(
    "keydown",
    (e) => {
      const box = e.target;
      if (e.key !== "Escape" || dialogOpen() || !isTextBox(box)) return;
      setTimeout(() => {
        // a box that used the key itself, as an editor does to close its search panel, keeps the focus
        if (!e.defaultPrevented && doc.activeElement === box) (box as HTMLElement).blur();
      });
    },
    true,
  );
  // what closes on escape listens on the window, which is past here. a held key is stopped too, since its repeats
  // arrive once the box has been left
  doc.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !dialogOpen() && (e.repeat || isTextBox(e.target))) e.stopPropagation();
  });
}
