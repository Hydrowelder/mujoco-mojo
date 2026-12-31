// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the Lab's menus and drop-downs, in the look of the Dojo's own (.dropdown-panel). an item with items of its own opens
// them beside the list while it is hovered, or when pressed, which is how touch gets to them

export interface MenuItem {
  label: string;
  run?: () => void;
  items?: MenuEntry[];
  // drawn before the label
  icon?: () => Element;
  // marks the choice in use
  active?: boolean;
  hint?: string;
  // the keys that do the same, written after the label
  keys?: string;
}

// null draws a divider, and false is an item that does not apply
export type MenuEntry = MenuItem | null | false;

// what a drop-down hangs from, or the point a context menu opens at
export type MenuPlace = { x: number; y: number } | HTMLElement;

const GAP = 4;
// how long the pointer may be off both an item and its list, as when crossing from one to the other
const LEAVE_MS = 150;

// drops what does not apply, and any divider left with nothing on one side of it
export function tidy(entries: MenuEntry[]): (MenuItem | null)[] {
  const kept = entries.filter((entry): entry is MenuItem | null => entry !== false);
  return kept.filter((entry, i) => entry || (kept.slice(0, i).some(Boolean) && !!kept[i + 1]));
}

export function labMenu() {
  let box: HTMLDivElement | null = null;
  let anchor: HTMLElement | null = null;
  let closed: ((cancelled: boolean) => void) | null = null;
  // the list open beside the menu, and the item it belongs to
  let aside: HTMLDivElement | null = null;
  let owner: HTMLElement | null = null;
  let leaving: ReturnType<typeof setTimeout> | null = null;

  const outside = (event: Event) => {
    const target = event.target as Node;
    // a press on what it hangs from is left to that, which closes it
    if (box && ![box, aside, anchor].some((el) => el?.contains(target))) close();
  };
  const escape = (event: KeyboardEvent) => {
    if (event.key !== "Escape") return;
    // the key closes the menu and nothing under it
    event.stopPropagation();
    close(true);
  };

  function stay(): void {
    if (leaving) clearTimeout(leaving);
    leaving = null;
  }

  function closeAside(): void {
    stay();
    aside?.remove();
    aside = null;
    owner?.classList.remove("lab-menu-open");
    owner?.setAttribute("aria-expanded", "false");
    owner = null;
  }

  // a finger leaves as it lifts, which is not moving away
  function leave(event: PointerEvent): void {
    if (event.pointerType === "touch") return;
    stay();
    leaving = setTimeout(closeAside, LEAVE_MS);
  }

  // whether there was anything to close. `cancelled` is set when Escape closed it
  function close(cancelled = false): boolean {
    if (!box) return false;
    closeAside();
    box.remove();
    box = null;
    anchor = null;
    window.removeEventListener("pointerdown", outside, true);
    window.removeEventListener("keydown", escape, true);
    window.removeEventListener("wheel", outside, true);
    const done = closed;
    closed = null;
    done?.(cancelled);
    return true;
  }

  // keeps the list on screen, above and left of the pointer or the box where it would pass an edge
  function place(at: MenuPlace): void {
    if (!box) return;
    const from = at instanceof HTMLElement ? at.getBoundingClientRect() : null;
    const x = from ? from.left : (at as { x: number }).x;
    const y = from ? from.bottom + GAP : (at as { y: number }).y;
    if (from) box.style.minWidth = `${from.width}px`;
    const { offsetWidth: width, offsetHeight: height } = box;
    box.style.left = `${Math.max(0, x + width > window.innerWidth ? (from ? from.right : x) - width : x)}px`;
    const fits = y + height <= window.innerHeight;
    const above = from ? from.top - GAP - height : window.innerHeight - height;
    box.style.top = `${Math.max(0, fits ? y : above)}px`;
  }

  // right of its item, or left where there is no room, level with it
  function placeAside(item: HTMLElement): void {
    if (!aside) return;
    const from = item.getBoundingClientRect();
    const { offsetWidth: width, offsetHeight: height } = aside;
    const right = from.right + width <= window.innerWidth;
    aside.style.left = `${Math.max(0, right ? from.right : from.left - width)}px`;
    aside.style.top = `${Math.max(0, Math.min(from.top, window.innerHeight - height))}px`;
  }

  function list(className: string): HTMLDivElement {
    const made = document.createElement("div");
    made.className = className;
    made.dataset["tourOpener"] = "Lab canvas";
    made.dataset["tourArea"] = "Lab menu";
    made.setAttribute("role", "menu");
    document.body.append(made);
    return made;
  }

  function openAside(item: HTMLElement, entries: MenuEntry[]): void {
    stay();
    if (owner === item) return;
    closeAside();
    aside = list("dropdown-panel lab-menu lab-menu-aside");
    aside.append(...rows(entries));
    aside.addEventListener("pointerenter", stay);
    aside.addEventListener("pointerleave", leave);
    owner = item;
    item.classList.add("lab-menu-open");
    item.setAttribute("aria-expanded", "true");
    placeAside(item);
  }

  function rows(entries: MenuEntry[]): HTMLElement[] {
    return tidy(entries).map((entry) => {
      if (!entry) {
        const rule = document.createElement("div");
        rule.className = "lab-menu-rule";
        return rule;
      }
      const button = document.createElement("button");
      button.type = "button";
      button.className = "dropdown-option lab-menu-item";
      button.classList.toggle("dropdown-option-active", !!entry.active);
      button.setAttribute("role", "menuitem");
      if (entry.hint) button.title = entry.hint;
      if (entry.icon) button.append(entry.icon());
      button.append(entry.label);
      if (entry.keys) {
        const side = document.createElement("span");
        side.className = "lab-menu-keys";
        const keys = document.createElement("kbd");
        keys.textContent = entry.keys;
        side.append(keys);
        button.append(side);
      }
      const inner = entry.items;
      if (inner) {
        const more = document.createElement("span");
        more.className = "lab-menu-more";
        more.textContent = "›";
        button.append(more);
        button.setAttribute("aria-haspopup", "menu");
        button.addEventListener("pointerenter", () => openAside(button, inner));
        button.addEventListener("pointerleave", leave);
      }
      button.addEventListener("click", (event) => {
        event.stopPropagation();
        if (inner) return openAside(button, inner);
        close();
        entry.run?.();
      });
      return button;
    });
  }

  function show(at: MenuPlace, className: string): HTMLDivElement {
    close();
    anchor = at instanceof HTMLElement ? at : null;
    box = list(className);
    window.addEventListener("pointerdown", outside, true);
    window.addEventListener("keydown", escape, true);
    window.addEventListener("wheel", outside, true);
    return box;
  }

  return {
    // opens a list. asking again from the box it already hangs from closes it
    open(at: MenuPlace, entries: MenuEntry[]): void {
      if (box && at === anchor) return void close();
      show(at, "dropdown-panel lab-menu").append(...rows(entries));
      place(at);
    },
    // shows something other than a list in the same place. `done` is called as it closes
    panel(at: MenuPlace, content: HTMLElement, done?: (cancelled: boolean) => void): void {
      const made = show(at, "dropdown-panel lab-menu lab-panel");
      made.removeAttribute("role");
      made.append(content);
      closed = done ?? null;
      place(at);
    },
    close,
  };
}

export type LabMenu = ReturnType<typeof labMenu>;
