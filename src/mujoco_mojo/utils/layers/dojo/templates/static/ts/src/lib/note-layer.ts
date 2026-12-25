// a Signal Lab note's words, rendered as SensAI's replies are. a canvas cannot draw page elements, so they lie
// in a layer under the Lab's canvas, and each note leaves its box on the canvas clear for them to show through.
// that keeps the wires and nodes on top of a note

import { renderMarkdown } from "./markdown";
import { hydrateMarkdown } from "./markdown-view";

export interface NoteBox {
  // where its top left corner is on the screen, from the layer's own
  x: number;
  y: number;
  // its size before the canvas's zoom
  width: number;
  height: number;
  scale: number;
}

// a note's words into `body`, as the canvas and the editor's preview both show them
export function renderNote(body: HTMLElement, text: string): void {
  body.innerHTML = renderMarkdown(text, { breaks: true });
  // what grows later is seen by the layer's observer
  hydrateMarkdown(body, () => {});
}

interface Shown {
  box: HTMLDivElement;
  body: HTMLDivElement;
  text: string;
  style: string;
}

// `resized` is told when a note's words first take up room and whenever that changes (a diagram arriving, a column
// dragged), so the canvas can be drawn to fit them
export function noteLayer(layer: HTMLElement, resized: () => void) {
  const shown = new Map<object, Shown>();
  const sizes = new ResizeObserver(() => resized());

  const make = (key: object): Shown => {
    const box = document.createElement("div");
    box.className = "lab-note";
    const body = document.createElement("div");
    body.className = "sensai-md";
    box.append(body);
    layer.append(box);
    sizes.observe(body);
    const made = { box, body, text: "", style: "" };
    shown.set(key, made);
    return made;
  };

  return {
    // puts a note's words in their place, and says how tall they are
    show(key: object, text: string, at: NoteBox): number {
      const note = shown.get(key) ?? make(key);
      if (note.text !== text) {
        note.text = text;
        renderNote(note.body, text);
      }
      // this is called on every repaint, so the element is only touched when something moved
      const style = `width:${at.width}px;height:${at.height}px;transform:translate(${at.x}px,${at.y}px) scale(${at.scale})`;
      if (note.style !== style) {
        note.style = style;
        note.box.style.cssText = style;
      }
      return note.body.offsetHeight;
    },

    // drops the notes that are no longer drawn
    keep(keys: Set<object>): void {
      for (const [key, note] of shown) {
        if (keys.has(key)) continue;
        sizes.unobserve(note.body);
        note.box.remove();
        shown.delete(key);
      }
    },

    // the column handle of a note's table under a point of the window, if the note `key` names has one there
    handleAt(key: object, x: number, y: number): HTMLElement | null {
      for (const handle of shown.get(key)?.box.querySelectorAll<HTMLElement>(".col-handle") ?? []) {
        const rect = handle.getBoundingClientRect();
        if (x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom) return handle;
      }
      return null;
    },
  };
}

export type NoteLayer = ReturnType<typeof noteLayer>;

// the canvas lies over the notes and takes every pointer event, so those on a note's column handle are passed
// down to it. `keyAt` says which note, if any, is what the pointer is on
export function forwardColumnHandles(canvas: HTMLElement, notes: NoteLayer, keyAt: (event: MouseEvent) => object | null): void {
  const handleAt = (event: MouseEvent) => {
    const key = keyAt(event);
    return key && notes.handleAt(key, event.clientX, event.clientY);
  };
  for (const type of ["pointerdown", "dblclick"] as const) {
    canvas.addEventListener(
      type,
      (event) => {
        const handle = handleAt(event);
        if (!handle) return;
        // preventing a pointerdown also keeps the canvas from getting the mousedown that would drag the note
        event.preventDefault();
        event.stopImmediatePropagation();
        const Copy = event.constructor as new (type: string, init: MouseEvent) => MouseEvent;
        handle.dispatchEvent(new Copy(type, event));
      },
      true,
    );
  }
  // mousemove and added after the canvas's own, which sets the cursor too
  let over = false;
  canvas.addEventListener("mousemove", (event) => {
    const handle = !!handleAt(event);
    if (handle) canvas.style.cursor = "col-resize";
    else if (over) canvas.style.cursor = "";
    over = handle;
  });
}
