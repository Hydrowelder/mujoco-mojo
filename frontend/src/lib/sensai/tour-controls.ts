// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the controls of a page: what SensAI's Tutorial Mode is told about it, and how the
// tour finds them again (utils/sensai/tools/tour.py is the server's half)

export interface PageControl {
  name: string;
  area: string;
  shown: boolean;
  // what opens the panel or section a hidden one is in
  opener?: string;
  // what there is one of it for each of, such as a lab node (data-tour-kind)
  kind?: string;
}

export interface TourStep {
  name: string;
  area: string;
  say: string;
  // the Dojo page its control is on, when the server knows it
  page?: string;
  // which of several controls alike is meant (data-tour-key), such as a trial's number
  id?: string;
  // a quick tour's: a selector of what is pressed in the control to go on. without one the step is only read
  press?: string;
  // a quick tour's: passed over unless its control is showing
  if_shown?: boolean;
  // a quick tour's: heads the card
  title?: string;
  // a quick tour's: what is to be built before it goes on, which the page knows how to check and do
  goal?: string;
  // a quick tour's: a selector of the part of the control to point at, with `say` telling how to get to it
  spot?: string;
  // a quick tour's: a selector of where the control is to be dragged to, outlined as it is
  to?: string;
  // a quick tour's: selectors of what else stays untinted, each cut out of the tint on its own
  also?: string[];
  // a quick tour's: the card and tint go while the pointer is on what is ringed, for what that brings up
  hover?: boolean;
  // a quick tour's: the control comes a moment after what brings it, so it is waited for
  late?: boolean;
  // a quick tour's: of several ways into the control, a selector around the one to ring
  via?: string;
}

// what is left of a tour while the browser goes to another page
export interface PendingTour {
  steps: TourStep[];
  // how many steps were gone through before leaving
  done: number;
  // the page the last press lands on, when it is only on the way to the steps' page
  to?: string;
}

export type IsShown = (el: Element) => boolean;

export const MAX_NAME = 60;
// the trial viewer has hundreds, and its floating panels come last in the page
export const MAX_CONTROLS = 600;

const CONTROLS =
  'button, a[href], input:not([type="hidden"]), select, textarea, summary, [role="button"], [role="switch"], [data-tour]';

// what a page lists from its data (trials, signals, options) and SensAI are marked data-tour-skip
const SKIPPED = "[data-tour-skip], #sensai-tour";
// what a control can be, for the walk of the Dojo (scripts/dojo_walk.py), which bundles this file
export const CLICKABLE = CONTROLS;

// a collapsed section clips its body without hiding it (styles/expander.css)
const CLOSED_SECTION = ".expander-body-wrap:not(.expander-open)";

export function isShown(el: Element): boolean {
  return !el.closest(CLOSED_SECTION) && el.getClientRects().length > 0 && getComputedStyle(el).visibility !== "hidden";
}

function collapse(text: string | null | undefined): string {
  return (text ?? "").replace(/\s+/g, " ").trim();
}

// what an element says on its face, without the tooltips, icons and help buttons inside it
function faceText(el: Element): string {
  const copy = el.cloneNode(true) as Element;
  copy.querySelectorAll('.tooltip-panel, [role="tooltip"], template, svg, select, option, button').forEach((c) => c.remove());
  const text = collapse(copy.textContent);
  // a count or a lone symbol such as × names nothing
  return /\p{L}/u.test(text) ? text : "";
}

// the caption written above a field or dropdown: the element before it, or before the box it opens
function caption(el: Element): string {
  // a caption over a row of buttons says what they are for, not what each one does
  const beside = Array.from(el.parentElement?.children ?? []).filter((c) => c.tagName === "BUTTON");
  if (el.tagName === "BUTTON" && beside.length > 1) return "";
  const before = el.previousElementSibling ?? el.parentElement?.previousElementSibling;
  return before?.matches("label, .field-label, [data-caption]") ? faceText(before) : "";
}

function ownLabel(el: Element): string {
  const labels = (el as HTMLInputElement).labels;
  return labels?.[0] ? faceText(labels[0]) : "";
}

export function controlName(el: Element): string {
  const isField = el.matches("input, select, textarea");
  // a dropdown shows the value picked, so its caption says more than its face
  const name =
    collapse(el.getAttribute("data-tour")) ||
    collapse(el.getAttribute("aria-label")) ||
    (isField
      ? ownLabel(el) || caption(el) || collapse(el.getAttribute("placeholder"))
      : caption(el) || faceText(el)) ||
    collapse(el.getAttribute("title"));
  return name.length > MAX_NAME ? name.slice(0, MAX_NAME).trimEnd() : name;
}

export function controlArea(el: Element): string {
  const marked = el.closest("[data-tour-area]");
  if (marked) return collapse(marked.getAttribute("data-tour-area"));
  const section = el.closest("[data-toc]");
  if (section) return collapse(section.getAttribute("data-toc"));
  if (el.closest("header")) return "Header";
  if (el.closest("footer")) return "Footer";
  return "";
}

// the elements of the page a tour can point at, with what each is called
function controlsIn(doc: Document): { el: Element; name: string; area: string }[] {
  return Array.from(doc.querySelectorAll(CONTROLS))
    .filter((el) => !el.closest(SKIPPED))
    .map((el) => ({ el, name: controlName(el), area: controlArea(el) }))
    .filter((c) => c.name !== "");
}

const keyOf = (name: string, area: string): string => `${area}\n${name}`.toLowerCase();

type Found = ReturnType<typeof controlsIn>[number];

// the control a box says brings it out: what opens a panel or switches to the mode or tab
// it needs (data-tour-opener), or what a list or menu belongs to (data-tour-list)
function declaredOpener(box: Element, controls: Found[], shown: IsShown): Element | undefined {
  const declared = box.getAttribute("data-tour-opener") ?? box.getAttribute("data-tour-list");
  const wanted = collapse(declared).toLowerCase();
  if (!wanted) return undefined;
  const named = controls.filter((c) => c.name.toLowerCase() === wanted && !box.contains(c.el));
  // one of the same panel first, as a name such as Unit is in several
  const near = named.filter((c) => c.area === controlArea(box));
  const among = near.length ? near : named;
  return (among.find((c) => shown(c.el)) ?? among[0])?.el;
}

// whether a box is out of sight on its own account, not only inside a collapsed section,
// where pressing a mode or menu that is on already would turn it off
const hiddenItself = (box: Element, shown: IsShown): boolean =>
  !shown(box) && ((box as HTMLElement).style.display === "none" || !box.closest(CLOSED_SECTION));

// what has to be clicked to bring `el` into view, outermost first: the header of each
// collapsed section around it, and what each hidden box on the way, `el` too, declares
function openersAmong(el: Element, controls: Found[], shown: IsShown): Element[] {
  const openers: Element[] = [];
  for (let box: Element | null = el; box; box = box.parentElement) {
    let opener: Element | null | undefined = null;
    if (box !== el && box.matches(CLOSED_SECTION)) {
      const heading = box.previousElementSibling;
      opener = heading?.matches(".expander-header") ? heading : heading?.querySelector(".expander-header");
    } else if (hiddenItself(box, shown)) {
      opener = declaredOpener(box, controls, shown);
    }
    if (opener && !openers.includes(opener)) openers.unshift(opener);
  }
  return openers;
}

// whether a template, or one inside it, builds a control of this name
function builds(template: HTMLTemplateElement, name: string): boolean {
  return (
    Array.from(template.content.querySelectorAll(CONTROLS)).some((el) => controlName(el).toLowerCase() === name) ||
    Array.from(template.content.querySelectorAll("template")).some((inner) => builds(inner, name))
  );
}

// the presses that get the page to build a control it has not built yet, going by what
// the template holding it declares (data-tour-opener), such as the mode it needs
export function findUnbuiltOpeners(
  step: { name: string; area: string },
  doc: Document = document,
  shown: IsShown = isShown,
): Element[] {
  // read once, and only when a template builds the control
  let controls: Found[] | undefined;
  for (const template of doc.querySelectorAll<HTMLTemplateElement>("template[data-tour-opener]")) {
    if (controlArea(template) !== step.area || !builds(template, step.name.toLowerCase())) continue;
    controls ??= controlsIn(doc);
    const opener = declaredOpener(template, controls, shown);
    if (opener) return [...openersAmong(opener, controls, shown), opener];
  }
  return [];
}

export function findOpeners(el: Element, doc: Document = document, shown: IsShown = isShown): Element[] {
  return openersAmong(el, controlsIn(doc), shown);
}

// every control of the page once, in page order. a page with too many keeps the ones
// that can be seen ahead of those in closed menus
export function listControls(doc: Document = document, shown: IsShown = isShown): PageControl[] {
  const all = controlsIn(doc);
  const found = new Map<string, PageControl>();
  for (const { el, name, area } of all) {
    const key = keyOf(name, area);
    const control: PageControl = found.get(key) ?? { name, area, shown: false };
    found.set(key, control);
    const kind = el.closest("[data-tour-kind]")?.getAttribute("data-tour-kind");
    // one named after its item (data-tour-item) is already told apart by its name
    if (kind && !el.hasAttribute("data-tour-item")) control.kind = kind;
    if (control.shown) continue;
    if (shown(el)) {
      control.shown = true;
      delete control.opener;
      continue;
    }
    const first = openersAmong(el, all, shown)[0];
    if (first) control.opener ??= controlName(first);
  }
  const controls = Array.from(found.values());
  if (controls.length <= MAX_CONTROLS) return controls;
  const kept = new Set(
    [...controls].sort((a, b) => Number(b.shown) - Number(a.shown)).slice(0, MAX_CONTROLS),
  );
  return controls.filter((c) => kept.has(c));
}

// the panel or section a step is in, which is there before what it builds on opening
export function findPanel(area: string, doc: Document = document): Element | undefined {
  for (const attribute of ["data-tour-area", "data-toc"]) {
    const panels = Array.from(doc.querySelectorAll(`[${attribute}]`));
    const panel = panels.find((p) => p.getAttribute(attribute) === area);
    if (panel) return panel;
  }
  return undefined;
}

// the pages a press on a link heads for, the one it lands on first
export const linkPages = (link: Element): string[] => (link.getAttribute("data-tour-page") ?? "").split(" ");

// what leads to a page from the page `from`: a header link, or a control that opens it, such
// as the trial tiles. one that can be seen comes first, then one that lands on the page
export function pageLink(
  page: string,
  doc: Document = document,
  from: string | null = null,
  shown: IsShown = isShown,
): Element | undefined {
  const links = Array.from(doc.querySelectorAll("[data-tour-page]")).filter(
    (link) => linkPages(link)[0] !== from && linkPages(link).includes(page),
  );
  const rank = (link: Element): number => (shown(link) ? 0 : 2) + (linkPages(link)[0] === page ? 0 : 1);
  return links.sort((a, b) => rank(a) - rank(b))[0];
}

// what the page says has to happen before a hidden `el` shows (data-tour-when), or ""
export function shownWhen(el: Element | null | undefined, shown: IsShown = isShown): string {
  for (let box = el ?? null; box; box = box.parentElement) {
    const when = box.getAttribute("data-tour-when");
    if (when && !shown(box)) return when;
  }
  return "";
}

const PENDING_KEY = "mojo-tour-pending";

export function saveTour(tour: PendingTour): void {
  try {
    sessionStorage.setItem(PENDING_KEY, JSON.stringify(tour));
  } catch {
    // without storage the tour ends where it leaves the page
  }
}

// the tour carried to this page, handed over once. one meant for another page is dropped
export function takeTour(page: string | null): PendingTour | null {
  try {
    const saved = sessionStorage.getItem(PENDING_KEY);
    if (saved === null) return null;
    sessionStorage.removeItem(PENDING_KEY);
    const tour = JSON.parse(saved) as PendingTour;
    return (tour.to ?? tour.steps[0]?.page) === page ? tour : null;
  } catch {
    return null;
  }
}

// whether the page has what a tour starts from, the panel that will, or a way to the page it is on
export function canStart(steps: TourStep[], doc: Document = document, page: string | null = null): boolean {
  const first = withStandIns(steps, doc)[0];
  if (first === undefined) return false;
  if (first.page && first.page !== page && pageLink(first.page, doc, page)) return true;
  return findControl(first, doc) !== null || findPanel(first.area, doc) !== undefined;
}

type Wanted = { name: string; area: string; id?: string };

// the entries of a control that a step names: what can be clicked in the control's own box,
// or in a list that belongs to it, going by the words on it or its data-tour-key
function entryControls(step: Wanted, doc: Document): Element[] {
  const id = (step.id ?? "").toLowerCase();
  const name = step.name.toLowerCase();
  const boxes = Array.from(doc.querySelectorAll("[data-tour], [data-tour-list]")).filter(
    (box) =>
      !box.closest("#sensai-tour") &&
      controlArea(box) === step.area &&
      collapse(box.getAttribute("data-tour-list") ?? box.getAttribute("data-tour")).toLowerCase() === name,
  );
  return boxes
    .flatMap((box) => Array.from(box.querySelectorAll(`${CONTROLS}, [data-tour-key]`)))
    .filter((el) => (el.getAttribute("data-tour-key") ?? "").toLowerCase() === id || controlName(el).toLowerCase() === id);
}

// the controls of the one thing a step names by its id. such a thing may be in a list
// tours do not otherwise read (data-tour-skip), as each trial's link is. with none
// carrying the id itself, it is an entry of the control
function itemControls(step: Wanted, doc: Document): Element[] {
  const key = keyOf(step.name, step.area);
  const items = Array.from(doc.querySelectorAll("[data-tour-key]"))
    .filter((box) => box.getAttribute("data-tour-key") === step.id && !box.closest("#sensai-tour"))
    .flatMap((box) => [box, ...Array.from(box.querySelectorAll(CONTROLS))])
    .filter((el) => el.matches(CONTROLS) && keyOf(controlName(el), controlArea(el)) === key);
  return items.length ? items : entryControls(step, doc);
}

// every element a step could point at, as when each of several panels has one
export function findControls(step: Wanted, doc: Document = document): Element[] {
  if (step.id) return itemControls(step, doc);
  const key = keyOf(step.name, step.area);
  return controlsIn(doc)
    .filter((c) => keyOf(c.name, c.area) === key)
    .map((c) => c.el);
}

// the element a step points at, one that can be seen ahead of one that cannot, or null
export function findControl(
  step: Wanted,
  doc: Document = document,
  shown: IsShown = isShown,
): Element | null {
  const matches = findControls(step, doc);
  return matches.find(shown) ?? matches[0] ?? null;
}

// the steps, with another item's control in place of one named after data that is gone,
// such as the settings button of a deleted signal. data-tour-item is what such a name
// starts with
export function withStandIns(steps: TourStep[], doc: Document = document, shown: IsShown = isShown): TourStep[] {
  const renamed: [string, string][] = [];
  const found = steps.map((step) => {
    // one asked for by its id is that one or none
    if (step.id || findControl(step, doc, shown)) return step;
    const items = controlsIn(doc).filter((c) => {
      const kind = c.el.getAttribute("data-tour-item");
      return kind !== null && c.area === step.area && step.name.startsWith(`${kind} `);
    });
    const other = items.find((c) => shown(c.el)) ?? items[0];
    if (!other) return step;
    const start = (other.el.getAttribute("data-tour-item") ?? "").length + 1;
    renamed.push([step.name.slice(start), other.name.slice(start)]);
    return { ...step, name: other.name };
  });
  // the explanations name the item too
  return found.map((step) => ({
    ...step,
    say: renamed.reduce((say, [gone, now]) => say.split(gone).join(now), step.say),
  }));
}
