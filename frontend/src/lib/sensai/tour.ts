// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// plays a tour: dims the page, rings one control at a time and waits for the user to
// click it. no step is ever done for them, though a quick tour puts away what an earlier one opened

import { renderInline } from "../shared/markdown/render";
import { isTextBox } from "../shell/escape-guard";
import { LEAVING_EVENT } from "../shell/leave";
import { pickNext } from "./placeholder";
import {
  controlArea,
  controlName,
  findControl,
  findControls,
  findOpeners,
  findPanel,
  findUnbuiltOpeners,
  isShown,
  linkPages,
  pageLink,
  saveTour,
  shownWhen,
  withStandIns,
  type IsShown,
  type TourStep,
} from "./tour-controls";

export const TOUR_ID = "sensai-tour";
// how often the ringed control is looked for and followed, as menus open and pages move
export const FOLLOW_MS = 150;
// how long a control may stay out of sight before the card says so
export const LOST_MS = 4000;
// how often the next step's control is looked for after a click, and the longest the last step waits for it
export const LOOK_MS = 30;
export const SETTLE_MS = 600;
// the longest a page reached by a tour is waited for
export const LOAD_MS = 5000;
// how long a quick tour keeps placing its card anew while the page scrolls to the next control
export const GLIDE_MS = 900;
// how long the last card stays, and how long it takes to fade
export const DONE_MS = 5000;
export const FADE_MS = 500;
// what is not a single thing to press, such as a list or a table
const PICKED_FROM = ':not(button, a, input, select, textarea, summary, [role="button"], [role="switch"])';

const MARGIN = 8;
const RING = 4;
// marks the control pointed at, which styles/main.css outlines
const RINGED = "data-tour-ringed";
// the Dojo's tooltips (styles/tooltips.css). a floating panel that no tour step can name is one too, such as a
// signal's description, while menus and popups are not
const TOOLTIPS = ".tooltip-panel, .tooltip-hidden, .tooltip-shown, .panel:not([data-tour-area])";
// what may be opened over the control pointed at, and is then tinted where it covers what is left bright
const COVERS = "[data-tour-area], [data-tour-opener], .dropdown-panel, .sensai-panel, .toc-nav";
const TINT = "rgb(0 0 0 / 0.45)";

function floats(el: Element, view: Window): boolean {
  const { position } = view.getComputedStyle(el);
  return position === "absolute" || position === "fixed";
}

// what is left of `box` outside `cut`
function outside(box: Edges, cut: Edges): Edges[] {
  if (box.right <= cut.left || cut.right <= box.left || box.bottom <= cut.top || cut.bottom <= box.top) return [box];
  const { left, right } = box;
  const top = Math.max(box.top, cut.top);
  const bottom = Math.min(box.bottom, cut.bottom);
  return [
    { left, right, top: box.top, bottom: cut.top },
    { left, right, top: cut.bottom, bottom: box.bottom },
    { left, right: cut.left, top, bottom },
    { left: cut.right, right, top, bottom },
  ].filter((part) => part.right > part.left && part.bottom > part.top);
}

// clips an element whose corner is at `left`, `top` in the window, box shadow and all, to everywhere but `holes`
function clipAround(holes: Edges[], left: number, top: number): string {
  // an even-odd path fills where two holes overlap, so each is cut to what the ones before it leave
  const apart = holes.reduce<Edges[]>(
    (done, hole) => [...done, ...done.reduce((parts, cut) => parts.flatMap((part) => outside(part, cut)), [hole])],
    [],
  );
  if (apart.length === 0) return "";
  const cuts = apart.map((hole) => pathOf(hole, left, top));
  return `path(evenodd, "M-99999 -99999H99999V99999H-99999Z${cuts.join("")}")`;
}

// a box as a path, from a corner at `left`, `top` in the window
const pathOf = (box: Edges, left = 0, top = 0): string =>
  `M${box.left - left} ${box.top - top}H${box.right - left}V${box.bottom - top}H${box.left - left}Z`;

// what two boxes share, or null
function shared(a: Edges, b: Edges): Edges | null {
  const part = {
    top: Math.max(a.top, b.top),
    bottom: Math.min(a.bottom, b.bottom),
    left: Math.max(a.left, b.left),
    right: Math.min(a.right, b.right),
  };
  return part.right > part.left && part.bottom > part.top ? part : null;
}

// a box with the ring's room around it
const padded = (box: Edges): Edges => ({
  top: box.top - RING,
  bottom: box.bottom + RING,
  left: box.left - RING,
  right: box.right + RING,
});

// a part of the page left bright, with rounded corners
interface Region extends Edges {
  radius: number;
}

const holds = (a: Edges, b: Edges): boolean =>
  a.top <= b.top && a.left <= b.left && a.right >= b.right && a.bottom >= b.bottom;

// the boxes that are not within another of them, keeping the first of two the same
const apart = (boxes: Region[]): Region[] =>
  boxes.filter((box, i) => !boxes.some((other, j) => j !== i && holds(other, box) && (j < i || !holds(box, other))));

// the sliver between each corner of a box and its rounding, as a box to test against and a path to tint
function cornersOf({ top, bottom, left, right, radius: r }: Region): (Edges & { path: string })[] {
  const arc = `A${r} ${r} 0 0 0`;
  return [
    { top, left, bottom: top + r, right: left + r, path: `M${left} ${top}H${left + r}${arc} ${left} ${top + r}Z` },
    { top, left: right - r, bottom: top + r, right, path: `M${right} ${top}V${top + r}${arc} ${right - r} ${top}Z` },
    { top: bottom - r, left: right - r, bottom, right, path: `M${right} ${bottom}H${right - r}${arc} ${right} ${bottom - r}Z` },
    { top: bottom - r, left, bottom, right: left + r, path: `M${left} ${bottom}V${bottom - r}${arc} ${left + r} ${bottom}Z` },
  ];
}

// what the last card says, one picked at random
export const DONE_TEXTS = [
  "All done!",
  "You're all set!",
  "Mission accomplished!",
  "Everything is good to go.",
  "You've completed all the steps.",
  "Steps completed.",
];
// a joke wears thin quickly, so it is a rare one
export const RARE_DONE_TEXT = "Now you know kung fu.";
export const RARE_DONE_CHANCE = 0.02;
let lastDoneText = "";

const doneText = (): string =>
  lastDoneText !== RARE_DONE_TEXT && Math.random() < RARE_DONE_CHANCE
    ? RARE_DONE_TEXT
    : pickNext(lastDoneText, DONE_TEXTS);

const LOST_TEXT =
  "This control is not showing. Open the menu or panel it is in, or stop the tour if it has been removed.";

// what a quick tour is about, shown in a window of its own before the first step
export interface TourIntro {
  title: string;
  about: string;
  covers: string[];
}

// checks and does the goals of a walk's steps
export interface TourGoals {
  met(goal: string): boolean;
  make(goal: string): void;
  // why what was done instead is not it, or "" with nothing to say
  wrong?(goal: string): string;
  // tidies up once the user has reached one
  reached?(goal: string): void;
}

export interface TourOptions {
  goals?: TourGoals | undefined;
  intro?: TourIntro | undefined;
  doc?: Document;
  shown?: IsShown;
  // the Dojo page this is, so that steps on another one are reached through its header link
  page?: string | null;
  // how many steps of this tour were gone through on the pages before
  done?: number;
  // a quick tour: it has Back and Next, only a step's `press` moves it on, and a step the page has nothing for is
  // passed over
  walk?: boolean;
  // called once the tour has gone, saying whether every step was gone through
  onEnd?: (finished: boolean) => void;
}

// stops the tour that is up, its timers and listeners included
let stopRunning = (): void => undefined;

// a step that leaves the page, ending its part of the tour
interface Step extends TourStep {
  // the page its press lands on
  leaves?: string;
}

interface Edges {
  top: number;
  bottom: number;
  left: number;
  right: number;
}

const within = (at: number, size: number, end: number, start = 0): number =>
  Math.max(start + MARGIN, Math.min(at, end - size - MARGIN));

// the stretch of the window between the table of contents and the SensAI window, which the card stays in
function betweenSidebars(doc: Document): { left: number; right: number } {
  const edges = (selector: string): DOMRect[] =>
    Array.from(doc.querySelectorAll(selector), (el) => el.getBoundingClientRect()).filter((box) => box.width > 0);
  return {
    left: Math.max(0, ...edges(".toc-nav").map((box) => box.right)),
    right: Math.min(doc.defaultView?.innerWidth ?? Infinity, ...edges(".sensai-panel").map((box) => box.left)),
  };
}

// where the card goes. clear of a panel the control is in, so the rest of it stays in sight: left of it, else right,
// under or over, trying each of `panels` in turn. with no panel, or no room by any, under the control or over it
export function cardPosition(
  target: { top: number; bottom: number; left: number },
  card: { width: number; height: number },
  // `width` is where the room for the card ends, and `left` where it starts
  view: { width: number; height: number; left?: number },
  panels: Edges[] = [],
): { top: number; left: number } {
  const start = view.left ?? 0;
  const level = within(target.top, card.height, view.height);
  const across = within(target.left, card.width, view.width, start);
  for (const panel of panels) {
    const before = panel.left - MARGIN - card.width;
    if (before >= start + MARGIN) return { top: level, left: before };
    const after = panel.right + MARGIN;
    if (after + card.width <= view.width - MARGIN)
      return { top: level, left: after };
    const under = panel.bottom + MARGIN;
    if (under + card.height <= view.height - MARGIN)
      return { top: under, left: across };
    const over = panel.top - MARGIN - card.height;
    if (over >= MARGIN) return { top: over, left: across };
  }
  const below = target.bottom + MARGIN + RING;
  const above = target.top - MARGIN - RING - card.height;
  // with no room either side, as by a tall section, it goes over the foot of the window, clear of the heading
  const top =
    below + card.height <= view.height - MARGIN
      ? below
      : above >= MARGIN
        ? above
        : Math.max(MARGIN, view.height - card.height - MARGIN);
  return { top, left: across };
}

// the box around them all
function around(elements: Element[]): Edges {
  const boxes = elements.map((el) => el.getBoundingClientRect());
  return {
    top: Math.min(...boxes.map((b) => b.top)),
    bottom: Math.max(...boxes.map((b) => b.bottom)),
    left: Math.min(...boxes.map((b) => b.left)),
    right: Math.max(...boxes.map((b) => b.right)),
  };
}

// the popups and menus that are up, each naming what opens it
const openPopups = (doc: Document, shown: IsShown): Element[] =>
  Array.from(doc.querySelectorAll("[data-tour-area][data-tour-opener], .dropdown-panel[data-tour-list]")).filter(shown);

// what a quick tour leaves out of the tint along with a control: the popup it is in or has opened, and that
// popup's dropdowns, so that what there is to pick from can be read. one that covers the window is a place of
// its own, which stays tinted
function litAround(control: Element, doc: Document, shown: IsShown): Element[] {
  const name = controlName(control).toLowerCase();
  const popups = openPopups(doc, shown).filter(
    (popup) =>
      !popup.matches("[data-covers-window]") &&
      (popup.contains(control) ||
        (popup.getAttribute("data-tour-opener") ?? popup.getAttribute("data-tour-list"))?.toLowerCase() === name),
  );
  const menus = popups.flatMap((popup) => Array.from(popup.querySelectorAll(".dropdown-panel")).filter(shown));
  return [control, ...popups, ...menus];
}

// how a quick tour scrolls to a control: smoothly, so that it is plain where the page has gone
function glide(el: Element, view: Window): ScrollIntoViewOptions {
  const { top, bottom, height } = el.getBoundingClientRect();
  const away = top < 0 || bottom > view.innerHeight;
  const still = view.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
  return {
    // one taller than most of the window is shown from its top
    block: !away ? "nearest" : height > view.innerHeight * 0.6 ? "start" : "center",
    inline: "nearest",
    behavior: still ? "auto" : "smooth",
  };
}

// the panels and floating boxes an element is in, outermost first
function panelsAround(el: Element, view: Window): Element[] {
  const panels: Element[] = [];
  for (
    // a control may be a box of its own, whole inside a panel that covers the window
    let box = el.matches("[data-tour-box]") ? el : el.parentElement;
    box && box !== el.ownerDocument.body;
    box = box.parentElement
  ) {
    const { position } = view.getComputedStyle(box);
    if (
      position === "absolute" ||
      position === "fixed" ||
      box.matches("[data-tour-area], [data-tour-box]")
    ) {
      panels.unshift(box);
    }
  }
  return panels;
}

function make<K extends keyof HTMLElementTagNameMap>(
  doc: Document,
  tag: K,
  className: string,
  text = "",
): HTMLElementTagNameMap[K] {
  const el = doc.createElement(tag);
  el.className = className;
  el.textContent = text;
  return el;
}

// a press on the tour's own must not read as a click away, which would close what is being shown
function keepPresses(own: Element): void {
  for (const type of ["click", "mousedown", "mouseup", "pointerdown", "pointerup", "touchstart"]) {
    own.addEventListener(type, (event) => event.stopPropagation());
  }
}

// the window a tour opens with, laid out as the Dojo's other modals are. a press beside it closes the tour
function makeIntro(doc: Document, intro: TourIntro, start: () => void, close: () => void): HTMLElement {
  const modal = make(doc, "div", "fixed inset-0 z-1000 flex items-center justify-center p-4");
  const backdrop = make(doc, "div", "modal-backdrop");
  const box = make(
    doc,
    "div",
    "relative max-h-full w-full max-w-md space-y-3 overflow-y-auto rounded-2xl bg-surface px-6 py-5 shadow-2xl ring-2 ring-accent-500",
  );
  box.setAttribute("role", "dialog");
  box.setAttribute("aria-modal", "true");
  box.setAttribute("aria-label", intro.title);
  const heading = make(doc, "div", "flex items-center gap-2");
  heading.append(makeCap(doc), make(doc, "p", "text-base font-black tracking-widest text-ink-strong uppercase", intro.title));
  const list = make(doc, "ul", "list-disc space-y-1 pl-5 text-sm text-ink-secondary");
  list.append(...intro.covers.map((part) => make(doc, "li", "", part)));
  const no = make(doc, "button", "btn btn-secondary text-sm", "Close");
  const yes = make(doc, "button", "btn btn-primary text-sm", "Start");
  no.type = yes.type = "button";
  no.addEventListener("click", close);
  backdrop.addEventListener("click", close);
  yes.addEventListener("click", start);
  const buttons = make(doc, "div", "flex justify-end gap-2 pt-1");
  buttons.append(no, yes);
  box.append(
    heading,
    make(doc, "p", "text-sm leading-relaxed text-ink-secondary", intro.about),
    make(doc, "p", "text-sm font-bold text-ink-strong", "This tour covers"),
    list,
    buttons,
  );
  modal.append(backdrop, box);
  modal.dataset["tourIntro"] = "";
  keepPresses(modal);
  return modal;
}

// the address a press takes this tab to, or null for one that stays on the page, such as a jump within it or a link
// opened elsewhere
function leavingFor(clicked: Element, event: MouseEvent, view: Window): string | null {
  const link = clicked.closest<HTMLAnchorElement>("a[href]");
  if (!link || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return null;
  if (link.hasAttribute("download") || (link.target && link.target !== "_self")) return null;
  const to = new URL(link.href, view.location.href);
  const here = new URL(view.location.href);
  to.hash = here.hash = "";
  return to.href === here.href ? null : link.href;
}

// what to click to bring a step's control into view, outermost first. one the page has
// not built yet, as in a panel that loads when opened, is reached by what opens its panel
function openersOf(
  step: TourStep,
  wanted: Element | null,
  doc: Document,
  shown: IsShown,
): Element[] {
  if (wanted) {
    if (shown(wanted)) return [];
    const way = findOpeners(wanted, doc, shown);
    if (way.length || !step.id) return way;
    // an entry in a closed menu inside its control's box, which is what opens it
    const box = findControl({ name: step.name, area: step.area }, doc, shown);
    return box && box.contains(wanted) && shown(box) ? [box] : [];
  }
  const declared = findUnbuiltOpeners(step, doc, shown);
  if (declared.length) return declared;
  const panel = findPanel(step.area, doc);
  // a section's first child is its heading, which stays in sight when its body is collapsed
  const body = panel?.hasAttribute("data-toc")
    ? panel.querySelector(".expander-body")
    : null;
  const inside = body ?? panel?.firstElementChild;
  return inside ? findOpeners(inside, doc, shown) : [];
}

// what has to happen for `wanted` to show, when `opener` is what its panel says brings it out
function broughtBy(
  opener: Element,
  wanted: Element | null,
  shown: IsShown,
): string {
  const panel = wanted?.closest("[data-tour-opener]");
  const named =
    panel?.getAttribute("data-tour-opener")?.toLowerCase() ===
    controlName(opener).toLowerCase();
  return named ? shownWhen(panel, shown) : "";
}

// the steps, with one of its own for each closed panel or section on the way to a control
export function withOpeners(
  steps: TourStep[],
  doc: Document = document,
  shown: IsShown = isShown,
): TourStep[] {
  const all: TourStep[] = [];
  // a step for one entry of a control is not a press of the control
  const planned = (opener: Element) =>
    all.some((s) => !s.id && s.name.toLowerCase() === controlName(opener).toLowerCase());
  for (const step of steps) {
    // several panels may have the control, such as one for each signal: an earlier step
    // that opens one of them has seen to it
    const opened = findControls(step, doc).some((el) => {
      const way = findOpeners(el, doc, shown);
      return way.length > 0 && way.every(planned);
    });
    const wanted = findControl(step, doc, shown);
    for (const opener of opened ? [] : openersOf(step, wanted, doc, shown)) {
      if (planned(opener)) continue;
      const name = controlName(opener);
      const when = broughtBy(opener, wanted, shown);
      const say = when
        ? `${step.name} shows ${when}.`
        : name === step.name
          ? `Open ${name} to pick ${step.id}.`
          : // a list or table that declares it is pressed by picking from it
            opener.matches(PICKED_FROM)
            ? `Pick one in ${name}, which brings out ${step.name}.`
            : `Open ${name}, which is where ${step.name} is.`;
      all.push({ name, area: controlArea(opener), say });
    }
    all.push(step);
  }
  return all;
}

// the steps, with a press of its button after the last one in a panel whose changes
// wait for it (data-tour-confirm names the button)
export function withConfirms(
  steps: TourStep[],
  doc: Document = document,
  shown: IsShown = isShown,
): TourStep[] {
  const panels = steps.map(
    (step) =>
      (findControl(step, doc, shown) ?? findPanel(step.area, doc))?.closest(
        "[data-tour-confirm]",
      ) ?? null,
  );
  return steps.flatMap((step, i) => {
    const panel = panels[i];
    if (!panel || panels.includes(panel, i + 1)) return [step];
    const name = panel.getAttribute("data-tour-confirm") ?? "";
    if (step.name.toLowerCase() === name.toLowerCase()) return [step];
    // by name, since the button may not be there until a change is made
    return [
      step,
      {
        name,
        area: controlArea(panel),
        say: `Once you have made your change, press ${name}.`,
      },
    ];
  });
}

// whether an element stays put in the window while the page scrolls
function isPinned(el: Element, view: Window): boolean {
  for (
    let box: Element | null = el;
    box && box !== el.ownerDocument.body;
    box = box.parentElement
  ) {
    const { position } = view.getComputedStyle(box);
    if (position === "fixed" || position === "sticky") return true;
  }
  return false;
}

// a graduation cap: the board, the cap under it and the tassel
const CAP =
  "M12 4 2 9l10 5 10-5-10-5zM6 11v5c0 1.7 2.7 3 6 3s6-1.3 6-3v-5M22 9v6";

function makeCap(doc: Document): SVGSVGElement {
  const svgNs = "http://www.w3.org/2000/svg";
  const svg = doc.createElementNS(svgNs, "svg");
  const attributes = {
    class: "w-5 h-5 shrink-0 text-accent-500",
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    "stroke-width": "1.75",
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
    "aria-hidden": "true",
  };
  for (const [name, value] of Object.entries(attributes))
    svg.setAttribute(name, value);
  const path = doc.createElementNS(svgNs, "path");
  path.setAttribute("d", CAP);
  svg.append(path);
  return svg;
}

// the steps to play on this page, ending with a press of what leads on when the rest,
// given back as `later`, are on another one. `more` counts the presses still to come on a
// page passed through on the way
function forThisPage(
  planned: TourStep[],
  doc: Document,
  shown: IsShown,
  page: string | null | undefined,
): { steps: Step[]; later: TourStep[]; more: number } {
  const at =
    page === undefined
      ? -1
      : planned.findIndex((s) => s.page && s.page !== page);
  const target = planned[at]?.page;
  const link = target ? pageLink(target, doc, page, shown) : undefined;
  const here = link ? planned.slice(0, at) : planned;
  const steps: Step[] = withOpeners(
    withConfirms(withStandIns(here, doc, shown), doc, shown),
    doc,
    shown,
  );
  if (!link) return { steps, later: [], more: 0 };
  const name = controlName(link);
  // the planner may have ended this page's steps with the link already
  if (steps[steps.length - 1]?.name === name) steps.pop();
  const leaves = linkPages(link)[0]!;
  const say = link.matches("a")
    ? `Open the ${name} page.`
    : "Open a trial to go on.";
  steps.push({ name, area: controlArea(link), say, leaves });
  return { steps, later: planned.slice(at), more: leaves === target ? 0 : 1 };
}

// settles once the control of a tour's first step is on the page and has stopped moving,
// as a page fills in after it loads
export async function settled(
  step: TourStep,
  options: TourOptions = {},
): Promise<void> {
  const doc = options.doc ?? document;
  const shown = options.shown ?? isShown;
  const view = doc.defaultView ?? window;
  let before = "";
  // on a page passed through, what leads on is waited for instead
  const away =
    step.page && options.page !== undefined && step.page !== options.page
      ? step.page
      : null;
  for (let waited = 0; waited < LOAD_MS; waited += FOLLOW_MS) {
    const link = away ? pageLink(away, doc, options.page, shown) : undefined;
    const found = away
      ? link && shown(link)
        ? link
        : null
      : findControl(step, doc, shown);
    if (found) {
      const box = found.getBoundingClientRect();
      const now = `${box.top} ${box.left} ${box.width} ${box.height}`;
      if (now === before) return;
      before = now;
    }
    await new Promise((resolve) => view.setTimeout(resolve, FOLLOW_MS));
  }
}

// starts the tour and returns what stops it
export function startTour(
  planned: TourStep[],
  options: TourOptions = {},
): () => void {
  const doc = options.doc ?? document;
  const shown = options.shown ?? isShown;
  const view = doc.defaultView ?? window;
  stopRunning();
  const walk = options.walk ?? false;
  // whether a step's control can be seen, or brought out by pressing something that can
  const reachable = (step: TourStep): boolean => {
    const wanted = findControl(step, doc, shown);
    if (wanted !== null && shown(wanted)) return true;
    return !step.if_shown && openersOf(step, wanted, doc, shown).some(shown);
  };
  // whether a walk has, or may yet have, something to show for a step: one with a press, or `if_shown`, may only
  // once the ones before it are done
  // one with a goal may be on what an earlier step is yet to build
  const counted = (step: TourStep): boolean =>
    Boolean(step.press || step.if_shown || step.goal || step.late) || reachable(step);
  // every step is kept, as a page may still be filling in, and each is passed over if it has nothing as it comes up
  const plan: Step[] = walk && planned.some(counted) ? [...planned] : [];
  const { steps, later, more } = walk
    ? { steps: [...plan], later: [], more: 0 }
    : forThisPage(planned, doc, shown, options.page);
  if (steps.length === 0) {
    options.onEnd?.(false);
    return () => undefined;
  }
  const done = options.done ?? 0;

  // at the page's own origin, which is what the ring and card are placed from
  const root = make(doc, "div", "absolute top-0 left-0");
  root.id = TOUR_ID;
  const ring = make(
    doc,
    "div",
    "fixed z-1000 pointer-events-none rounded-lg",
  );
  ring.dataset["tourRing"] = "";
  // the box around the control tints the page around itself. a quick tour may leave more untinted than that, so has
  // one apart. the outline is on the control, where whatever opens over it covers it
  const veil = walk ? make(doc, "div", ring.className) : null;
  if (veil) veil.dataset["tourVeil"] = "";
  const tint = veil ?? ring;
  tint.style.boxShadow = `0 0 0 9999px ${TINT}`;
  // tints what has been opened over the part left bright
  const patch = make(doc, "div", "fixed inset-0 z-1000 pointer-events-none");
  patch.dataset["tourPatch"] = "";
  patch.style.background = TINT;
  patch.hidden = true;
  const card = make(
    doc,
    "div",
    "card fixed z-1000 w-72 max-w-[90vw] p-3 text-sm space-y-2 transition-opacity duration-500",
  );
  card.setAttribute("role", "dialog");
  card.setAttribute("aria-label", "Tutorial");
  const title = make(doc, "div", "min-w-0 font-black text-ink-strong");
  title.dataset["tourTitle"] = "";
  title.hidden = true;
  const count = make(doc, "div", "shrink-0 text-xs font-mono text-ink-muted");
  const say = make(doc, "p", "text-ink-strong");
  say.dataset["tourSay"] = "";
  // the words last put in it, as they were written
  let said = "";
  const name = make(
    doc,
    "p",
    "text-xs font-mono text-accent-500 wrap-break-word",
  );
  const lost = make(doc, "p", "text-xs text-warning-500", LOST_TEXT);
  // what was done in place of what the step asks
  const note = make(doc, "p", "text-xs text-warning-500");
  note.dataset["tourNote"] = "";
  note.setAttribute("role", "status");
  note.hidden = true;
  const buttons = make(doc, "div", "flex justify-end gap-2");
  // what moves on: past a step whose press is waited for, or to the next one of a walk
  const skip = make(doc, "button", `btn ${walk ? "btn-primary" : "btn-secondary"} text-xs`, walk ? "Next" : "Skip");
  const back = make(doc, "button", "btn btn-secondary text-xs disabled:opacity-40", "Back");
  const stopButton = make(doc, "button", `btn btn-secondary text-xs${walk ? " mr-auto" : ""}`, "Stop");
  skip.type = back.type = stopButton.type = "button";
  buttons.append(...(walk ? [stopButton, back, skip] : [skip, stopButton]));
  const heading = make(doc, "div", "flex items-center gap-2");
  heading.append(makeCap(doc), title, count);
  card.append(heading, say, note, name, lost, buttons);
  // where it waits until there is a control to sit beside, after which it stays by the last one
  card.style.top = `${view.innerHeight / 3}px`;
  card.style.left = `${Math.max(MARGIN, view.innerWidth / 3)}px`;
  root.append(...(veil ? [veil] : []), ring, patch, card);
  doc.body.append(root);
  // until it is started, a tour with an intro shows nothing but that
  const unstarted = [...(veil ? [veil] : []), ring, card];
  let opening: HTMLElement | null = null;

  let index = 0;
  let target: Element | null = null;
  let reopening = false;
  // the step's goal is yet to be reached
  let awaiting = false;
  let scrolledTo: Element | null = null;
  let anchor: Element | null = null;
  let offset: {
    anchor: Element;
    shape: string;
    top: number;
    left: number;
  } | null = null;
  let pinned = false;
  // what is left out of the tint: the ringed control, first, and any popup with it
  let lit: Element[] = [];
  // the corner radius of each of those, and of the tint around them
  let radii = new Map<Element, number>();
  let round = RING;
  // the tooltips of what is left bright, which the tint is not drawn over either
  let tips: Element[] = [];
  // what the pointer is on, which is what tells whose a tooltip is: many are drawn away from their control
  let pointed: Element | null = null;
  // the floating boxes on top of some of what is left bright, which are no part of it
  let covering: Element[] = [];
  let ringed: Element[] = [];
  // how many more looks the card is placed anew, while the page scrolls to the control
  let gliding = 0;
  // the step's control once found, so that the whole page is not searched again each time
  let known: Element | null = null;
  // the wait for the next step's control, while which the last step stays up
  let settling = 0;
  let fading = 0;
  let lostFor = 0;
  let stopped = false;
  // a walk that had nothing to show was not gone through
  let seen = false;

  const current = (): Step | undefined => steps[index];

  const outline = (...elements: (Element | null)[]): void => {
    const next = elements.filter((el) => el !== null);
    for (const old of ringed) if (!next.includes(old)) old.removeAttribute(RINGED);
    for (const el of next) el.setAttribute(RINGED, "");
    ringed = next;
  };

  // a step that only opens what the next one is in, which is open already: clicking would close it
  const opensTheOpen = (): boolean => {
    const step = current();
    const after = steps[index + 1];
    const wanted = after && findControl(after, doc, shown);
    if (!step || !wanted || !shown(wanted)) return false;
    const panel = wanted.closest("[data-tour-opener]");
    return (
      panel?.getAttribute("data-tour-opener")?.toLowerCase() ===
      step.name.toLowerCase()
    );
  };

  // a walk names one piece of data's control, such as a signal's, which another's stands in for
  const standIn = (): void => {
    const step = plan[index];
    if (step) steps[index] = withStandIns([step], doc, shown)[0]!;
  };

  // moves a walk in the direction `by` to a step there is something to show for
  const seek = (by: number): void => {
    for (; ; index += by) {
      standIn();
      const step = current();
      if (!step || (reachable(step) && !opensTheOpen())) return;
    }
  };

  // the ring around the control the card is beside, and the card. once it is over,
  // only the card, which stays with the last control. both are placed in the page,
  // so the browser scrolls them with the control instead of this chasing it. this
  // runs on every scroll, so it works out nothing that `place` already has
  const move = (): void => {
    if (!anchor || !offset || !anchor.isConnected) return;
    const box = anchor.getBoundingClientRect();
    const origin = pinned ? { top: 0, left: 0 } : root.getBoundingClientRect();
    ring.style.top = `${box.top - RING - origin.top}px`;
    ring.style.left = `${box.left - RING - origin.left}px`;
    ring.style.width = `${box.width + 2 * RING}px`;
    ring.style.height = `${box.height + 2 * RING}px`;
    const holes = tips.map((tip) => tip.getBoundingClientRect());
    if (!veil) ring.style.clipPath = clipAround(holes, box.left - RING, box.top - RING);
    const bright = padded(veil ? around(lit) : box);
    // each thing left bright is a region of its own. the veil is one box around them all, so what is between them
    // is tinted by the patch, which rounds their corners too
    const regions = veil
      ? apart(lit.map((el) => ({ ...padded(el.getBoundingClientRect()), radius: radii.get(el) ?? RING })))
      : [];
    const split = regions.length > 1;
    tint.style.borderRadius = split ? "0px" : `${round}px`;
    // the tint stays in the window's own coordinates: placed in the page, a body that scrolls beside a docked
    // sidebar would clip it at the sidebar's edge
    if (veil) {
      veil.style.top = `${bright.top}px`;
      veil.style.left = `${bright.left}px`;
      veil.style.width = `${bright.right - bright.left}px`;
      veil.style.height = `${bright.bottom - bright.top}px`;
      veil.style.clipPath = clipAround(holes, bright.left, bright.top);
    }
    const gaps = split
      ? regions.reduce((parts, region) => parts.flatMap((part) => outside(part, region)), [bright])
      : [];
    const dark = [...gaps, ...covering.flatMap((el) => shared(el.getBoundingClientRect(), bright) ?? [])].flatMap(
      (part) => holes.reduce((parts, tip) => parts.flatMap((p) => outside(p, tip)), [part]),
    );
    const corners = split
      ? regions.flatMap((region) =>
          cornersOf(region).filter(
            (corner) => ![...regions.filter((r) => r !== region), ...holes].some((other) => shared(corner, other)),
          ),
        )
      : [];
    const shade = [...dark.map((part) => pathOf(part)), ...corners.map((corner) => corner.path)].join("");
    patch.hidden = shade === "";
    patch.style.clipPath = patch.hidden ? "" : `path("${shade}")`;
    card.style.top = `${box.top + offset.top - origin.top}px`;
    card.style.left = `${box.left + offset.left - origin.left}px`;
  };

  // picks where the card goes, again only when the control or a panel around it changes size
  const place = (): void => {
    if (!anchor || !shown(anchor)) return;
    const box = anchor.getBoundingClientRect();
    pinned = isPinned(anchor, view);
    ring.style.position = card.style.position = pinned ? "fixed" : "absolute";
    // the tint's corners follow those of the outermost box it is around
    const size = (el: Element): number => {
      const { width, height } = el.getBoundingClientRect();
      return width * height;
    };
    const outermost = lit.reduce((widest, el) => (size(el) > size(widest) ? el : widest), anchor);
    const rounding = (el: Element): number =>
      (Number.parseFloat(view.getComputedStyle(el).borderTopLeftRadius) || 0) + RING;
    // read here and not in `move`, which runs on every scroll
    radii = new Map(lit.map((el) => [el, rounding(el)]));
    round = rounding(outermost);
    // the side is picked once, so scrolling does not flip it
    const panels: Edges[] = panelsAround(anchor, view)
      .map((panel) => panel.getBoundingClientRect())
      .filter((b) => b.width > 0 && b.height > 0);
    // a popup lit along with the control is not to be covered either
    if (lit.length > 1) panels.unshift(around(lit));
    const room = betweenSidebars(doc);
    const shape =
      [box, ...panels].map((b) => `${b.right - b.left} ${b.bottom - b.top}`).join() +
      ` ${card.offsetHeight} ${room.left} ${room.right}`;
    if (!offset || offset.anchor !== anchor || offset.shape !== shape) {
      const spot = cardPosition(
        box,
        { width: card.offsetWidth, height: card.offsetHeight },
        { width: room.right, height: view.innerHeight, left: room.left },
        panels,
      );
      offset = {
        anchor,
        shape,
        top: spot.top - box.top,
        left: spot.left - box.left,
      };
    }
    move();
  };

  const resized = (): void => {
    offset = null;
    place();
  };

  // the step's control, looked for again only when the one found before is gone or hidden
  const controlOf = (step: TourStep): Element | null => {
    if (!known?.isConnected || !shown(known))
      known = findControl(step, doc, shown);
    return known;
  };

  // whether a floating box is over some of what is left bright, going by what the browser has on top there
  const covers = (el: Element, up: Element[]): boolean => {
    if (tips.includes(el) || !shown(el) || !floats(el, view)) return false;
    if (lit.some((part) => part.contains(el) || el.contains(part))) return false;
    const part = shared(el.getBoundingClientRect(), padded(around(lit)));
    if (!part) return false;
    const under = doc.elementsFromPoint((part.left + part.right) / 2, (part.top + part.bottom) / 2);
    // past any tooltip over it
    const top = under.find((found) => !root.contains(found) && (el.contains(found) || !up.some((tip) => tip.contains(found))));
    return top !== undefined && el.contains(top);
  };

  // keeps up with menus opening and closing
  const follow = (): void => {
    if (settling || opening) return;
    const step = current();
    if (!step) {
      place();
      return;
    }
    // a step on a close button is done however what it closes was closed
    if (walk && known?.matches("[data-tour-close]") && !shown(known)) {
      nextWhenReady();
      return;
    }
    // not while a name or formula is still being typed in the step's control
    // one in a list that closed may keep the focus
    const active = doc.activeElement;
    const typing = !!active && isTextBox(active) && shown(active) && !!controlOf(step)?.contains(active);
    if (awaiting && step.goal && !typing) {
      if (options.goals?.met(step.goal)) {
        awaiting = false;
        options.goals.reached?.(step.goal);
        nextWhenReady();
        return;
      }
      // kept up until the step changes, as what it was about may have been put right already
      const wrong = options.goals?.wrong?.(step.goal);
      if (wrong) {
        note.textContent = wrong;
        note.hidden = false;
      }
    }
    const wanted = controlOf(step);
    // in a panel or section that is closed: the ring goes to what opens it
    const found = wanted && shown(wanted) ? undefined : openersOf(step, wanted, doc, shown).find(shown);
    // of controls with one name only the first is found, so the one the step means is looked up
    const meant =
      found && step.via ? doc.querySelector(step.via)?.querySelector(`[data-tour="${controlName(found)}"]`) : null;
    const opener = meant && shown(meant) ? meant : found;
    // a step may point at a part of its control, such as a row of a picker
    const part = !opener && step.spot && wanted && shown(wanted) ? wanted.querySelector(step.spot) : null;
    target = opener ?? (part && shown(part) ? part : wanted && shown(wanted) ? wanted : null);
    reopening = opener !== undefined;
    // the one asked for by its id is not listed: the ring shows the list, and no press on it counts
    const absent = step.id !== undefined && step.id !== "" && !wanted && !opener;
    const list = absent
      ? (findControl({ name: step.name, area: step.area }, doc, shown) ?? findPanel(step.area, doc))
      : undefined;
    // a step with a part of its own says how to get there itself
    const way = step.spot ? undefined : opener;
    const when = way ? broughtBy(way, wanted, shown) : "";
    const first = when
      ? `${step.name} shows ${when}.`
      : way
        ? // a quick tour's way there may be a switch, which is not opened
          `${walk ? "Press" : "Open"} ${controlName(way)} first.`
        : "";
    const text = first || step.say;
    if (text !== said) {
      said = text;
      // a quick tour's words are Mojo's own, written in markdown. any other is shown as it is
      if (walk) say.innerHTML = renderInline(text);
      else say.textContent = text;
    }
    // a switch is often an input too small to see inside the label that is drawn
    let drawn = target?.matches('input[type="checkbox"], input[type="radio"]')
      ? (target.closest("label") ?? target)
      : (target ?? (list && shown(list) ? list : null));
    // a section that is only read about is ringed whole: a ring on its heading would ask for a press
    if (walk && !step.press && !opener && drawn?.matches(".expander-header")) drawn = drawn.closest("[data-toc]") ?? drawn;
    lit = drawn ? (walk ? litAround(drawn, doc, shown) : [drawn]) : [];
    // what else a step needs in sight, such as where a wire is to be dragged
    const also = walk && drawn ? (step.also ?? []).flatMap((selector) => doc.querySelector(selector) ?? []) : [];
    lit.push(...also.filter(shown));
    ring.hidden = drawn === null;
    if (veil) veil.hidden = ring.hidden;
    // where it is to be dragged, which is not there to show while the way to the control still is
    const end = walk && step.to && drawn && !opener ? doc.querySelector(step.to) : null;
    outline(drawn, end);
    // what the pointer brings up is drawn under the tint, and maybe where the card is
    const aside = walk && !!step.hover && !!drawn?.contains(pointed);
    for (const layer of [card, veil, patch]) if (layer) layer.style.visibility = aside ? "hidden" : "";
    lostFor = drawn && !absent ? 0 : lostFor + FOLLOW_MS;
    lost.hidden = lostFor < LOST_MS;
    if (!lost.hidden) {
      const needs = shownWhen(wanted ?? findPanel(step.area, doc), shown);
      const gone = absent ? `${step.id} is not listed here.` : LOST_TEXT;
      const why = needs ? `This only shows ${needs}.` : gone;
      if (lost.textContent !== why) lost.textContent = why;
    }
    if (!drawn) {
      patch.hidden = true;
      return;
    }
    anchor = drawn;
    if (drawn !== scrolledTo) {
      scrolledTo = drawn;
      // a canvas that pans, such as the Signal Lab's, takes this and brings the control into view itself
      const reveal = new view.CustomEvent("mojo:tour-reveal", { bubbles: true, cancelable: true });
      if (drawn.dispatchEvent(reveal)) {
        drawn.scrollIntoView?.(walk ? glide(drawn, view) : { block: "nearest", inline: "nearest" });
        if (walk) gliding = Math.ceil(GLIDE_MS / FOLLOW_MS);
      }
    } else if (gliding > 0) {
      gliding -= 1;
    }
    if (gliding > 0) offset = null;
    const up = Array.from(doc.querySelectorAll(TOOLTIPS)).filter((el) => shown(el) && floats(el, view));
    // one that comes up with the pointer on something left bright is its own, and stays so until it goes
    const own = lit.some((part) => part.contains(pointed));
    tips = up.filter((tip) => own || tips.includes(tip));
    // a window left bright behind its close button is there to be looked around, so what it opens is not tinted
    const browsing = walk && lit.length > 1 && drawn.matches("[data-tour-close]");
    covering = browsing ? [] : Array.from(doc.querySelectorAll(`${COVERS}, ${TOOLTIPS}`)).filter((el) => covers(el, up));
    place();
  };

  // puts away what the last step left open, so that it neither hides this one nor muddles it
  const tidy = (wanted: Element | null): void => {
    const away = (box: Element): boolean => !wanted || !box.contains(wanted);
    // one that stays through a click elsewhere marks its close button, which the box that says what opens it holds
    // what floats over the whole page is reached with a window that covers it left up
    const afloat = !!wanted?.closest("[data-tour-afloat]");
    for (const button of doc.querySelectorAll<HTMLElement>("[data-tour-close]")) {
      const box = button.closest("[data-tour-opener]");
      if (box && shown(button) && away(box) && !(afloat && box.matches("[data-covers-window]"))) button.click();
    }
    // one that covers the window stays through a click too, so what it holds does not keep the rest open
    const open = openPopups(doc, shown).filter((popup) => !popup.matches("[data-covers-window]"));
    if (open.every(away)) doc.body.click();
  };

  const show = (): void => {
    view.clearTimeout(settling);
    settling = 0;
    if (walk) seek(1);
    else while (opensTheOpen()) index += 1;
    const step = current();
    known = null;
    scrolledTo = null;
    lostFor = 0;
    note.textContent = "";
    note.hidden = true;
    // one reached already leaves the card to be read
    awaiting = walk && !!step?.goal && options.goals?.met(step.goal) === false;
    if (step) {
      seen = true;
      // a walk numbers only what there is something to show for
      const before = walk ? steps.slice(0, index).filter(counted).length : index;
      const after = walk ? steps.slice(index + 1).filter(counted).length : steps.length - index - 1 + later.length + more;
      count.textContent = `Step ${done + before + 1} of ${done + before + 1 + after}`;
      title.textContent = step.title ?? "";
      title.hidden = !step.title;
      // across from the title, or beside the cap without one
      count.classList.toggle("ml-auto", !!step.title);
      const which = step.id ? ` [${step.id}]` : "";
      // a section is its own area, which would name it twice
      name.textContent = (step.area && step.area !== step.name ? `${step.area} > ${step.name}` : step.name) + which;
      // skipping the way to the next page would leave the rest of the tour behind
      skip.hidden = step.leaves !== undefined;
      if (walk) {
        back.disabled = index === 0;
        skip.textContent = after === 0 ? "Done" : "Next";
        tidy(findControl(step, doc, shown));
      }
      follow();
      return;
    }
    // the last press of a walk is Done, which needs no card after it
    if (walk) {
      stop();
      return;
    }
    ring.remove();
    patch.remove();
    outline(null);
    count.textContent = "Done";
    lastDoneText = doneText();
    say.textContent = lastDoneText;
    name.remove();
    lost.remove();
    skip.remove();
    stopButton.textContent = "Close";
    fading = view.setTimeout(() => {
      card.classList.add("opacity-0");
      fading = view.setTimeout(stop, FADE_MS);
    }, DONE_MS);
  };

  const next = (): void => {
    // the next step is already on its way
    if (settling) return;
    // Next does what the step asks, so those after it have something to go on
    const goal = walk ? current()?.goal : undefined;
    if (goal && !options.goals?.met(goal)) options.goals?.make(goal);
    if (walk && plan[index + 1]?.late) {
      nextWhenReady();
      return;
    }
    index += 1;
    show();
  };

  const previous = (): void => {
    const at = index;
    index -= 1;
    seek(-1);
    if (index < 0) index = at;
    show();
  };

  // after a click, the next step is put up once its control is there and has stopped
  // moving, as a panel grows while it opens. until then the last one stays, not a gap
  const nextWhenReady = (waited = 0, before = ""): void => {
    if (waited === 0) index += 1;
    standIn();
    while (opensTheOpen()) {
      index += 1;
      standIn();
    }
    const step = current();
    // the control found for the last step is not this one, which may not be there yet
    if (step?.late) known = null;
    const wanted = step && controlOf(step);
    const box = wanted && shown(wanted) ? wanted.getBoundingClientRect() : null;
    const now = box ? `${box.top} ${box.left} ${box.width} ${box.height}` : "";
    const patience = step?.late && !reachable(step) ? LOAD_MS : SETTLE_MS;
    if (!step || waited >= patience || (now !== "" && now === before)) {
      show();
      return;
    }
    settling = view.setTimeout(
      () => nextWhenReady(waited + LOOK_MS, now),
      LOOK_MS,
    );
  };

  // whether a click does what the step asks. a walk asks for its `press`, and any other tour for the control
  const isPress = (clicked: Element, control: Element): boolean => {
    if (walk) {
      const press = current()?.press;
      const hit = press ? clicked.closest(press) : null;
      // or in a menu the control has opened
      return hit !== null && litAround(control, doc, shown).some((part) => part.contains(hit));
    }
    const label = control.matches("input") ? control.closest("label") : null;
    return control.contains(clicked) || (label?.contains(clicked) ?? false);
  };

  const onClick = (event: Event): void => {
    const clicked = event.target as Element;
    if (opening || asking || card.contains(clicked)) return;
    const away = walk ? leavingFor(clicked, event as MouseEvent, view) : null;
    if (away !== null) {
      event.preventDefault();
      event.stopPropagation();
      void ask(away);
      return;
    }
    // once it is over, carrying on with the page puts the card away
    if (!current()) {
      stop();
      return;
    }
    if (!target || reopening || current()?.leaves) return;
    if (!isPress(clicked, target)) return;
    const at = index;
    target = null;
    // after the page has handled the click, so the menu it opens is there for the next step
    view.setTimeout(() => {
      if (stopped || index !== at) return;
      known = null;
      nextWhenReady();
    }, 0);
  };

  const onPoint = (event: Event): void => {
    pointed = event.target as Element;
  };

  let asking = false;
  // asks in the Dojo's danger dialog whether to end a quick tour, and takes it as a yes where there is none
  const confirmEnd = async (title: string, message: string, confirmLabel: string): Promise<boolean> => {
    asking = true;
    // the tour's layers are over the dialog. hidden this way they can still be measured
    root.style.visibility = "hidden";
    const answer = await view.mojoConfirm?.({ title, message, confirmLabel, variant: "danger" });
    asking = false;
    root.style.visibility = "";
    return answer !== false;
  };

  // whether there is nothing left of a walk after this step
  const atEnd = (): boolean => !steps.slice(index + 1).some(counted);

  // Stop and Escape, which a quick tour with steps still to come asks about first
  const quit = async (): Promise<void> => {
    if (asking) return;
    if (!walk || opening || !view.mojoConfirm || atEnd()) {
      stop();
      return;
    }
    const message = "The rest of it is skipped. The graduation cap button takes it again from the start.";
    if (await confirmEnd("Stop the tour?", message, "Stop")) stop();
  };

  // whether to leave the page a quick tour is on, asked before a link or a script does
  const ask = async (url: string): Promise<void> => {
    if (asking) return;
    if (!(await confirmEnd("Leave this page?", "The tour is on this page, so it ends if you leave.", "Leave"))) return;
    // from the last step, leaving is as good as Done
    if (atEnd()) index = steps.length;
    stop();
    view.location.assign(url);
  };
  const onLeaving = (event: Event): void => {
    event.preventDefault();
    void ask((event as CustomEvent<string>).detail);
  };

  const onKey = (event: KeyboardEvent): void => {
    // the dialog takes its own escape
    if (event.key !== "Escape" || asking || isTextBox(event.target)) return;
    // ends the tour alone, not the menu or fullscreen under it
    event.stopImmediatePropagation();
    void quit();
  };

  // however the page is left from the last step here, the next one takes the tour up
  const onLeave = (): void => {
    const to = current()?.leaves;
    if (to) saveTour({ steps: later, done: done + steps.length, to });
  };

  const stop = (): void => {
    if (stopped) return;
    stopped = true;
    view.clearInterval(timer);
    view.clearTimeout(fading);
    view.clearTimeout(settling);
    view.removeEventListener("scroll", move, true);
    view.removeEventListener("resize", resized);
    doc.removeEventListener("click", onClick, true);
    doc.removeEventListener("mouseover", onPoint, true);
    view.removeEventListener("keydown", onKey, true);
    view.removeEventListener("pagehide", onLeave);
    view.removeEventListener(LEAVING_EVENT, onLeaving);
    root.remove();
    outline(null);
    // the index is past the last step only once it was moved on from
    options.onEnd?.(seen && index >= steps.length);
  };

  if (walk && options.intro) {
    const start = (): void => {
      opening?.remove();
      opening = null;
      for (const el of unstarted) el.hidden = false;
      show();
    };
    opening = makeIntro(doc, options.intro, start, () => stop());
    for (const el of unstarted) el.hidden = true;
    root.append(opening);
  }

  keepPresses(card);
  if (walk) view.addEventListener(LEAVING_EVENT, onLeaving);
  skip.addEventListener("click", next);
  back.addEventListener("click", previous);
  stopButton.addEventListener("click", () => void quit());
  doc.addEventListener("click", onClick, true);
  doc.addEventListener("mouseover", onPoint, true);
  view.addEventListener("keydown", onKey, true);
  // in the capture phase, so the scrolling of a panel is heard as well as the page's
  view.addEventListener("scroll", move, { capture: true, passive: true });
  view.addEventListener("resize", resized);
  view.addEventListener("pagehide", onLeave);
  const timer = view.setInterval(follow, FOLLOW_MS);
  stopRunning = stop;
  if (!opening) show();
  return stop;
}
