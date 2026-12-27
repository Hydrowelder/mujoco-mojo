// the controls of a page: what SensAI's Tutorial Mode is told about it, and how the
// tour finds them again (utils/sensai/tools/tour.py is the server's half)

export interface PageControl {
  name: string;
  area: string;
  shown: boolean;
  // what opens the panel or section a hidden one is in
  opener?: string;
}

export interface TourStep {
  name: string;
  area: string;
  say: string;
  // the Dojo page its control is on, when the server knows it
  page?: string;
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

// what has to be clicked to bring `el` into view, outermost first: the header of each
// collapsed section around it, and what data-tour-opener names on each closed panel
function openersAmong(el: Element, controls: Found[], shown: IsShown): Element[] {
  const openers: Element[] = [];
  for (let box = el.parentElement; box; box = box.parentElement) {
    let opener: Element | null | undefined = null;
    if (box.matches(CLOSED_SECTION)) {
      const heading = box.previousElementSibling;
      opener = heading?.matches(".expander-header") ? heading : heading?.querySelector(".expander-header");
    } else if (box.hasAttribute("data-tour-opener") && !shown(box)) {
      const wanted = collapse(box.getAttribute("data-tour-opener")).toLowerCase();
      const panel = box;
      const named = controls.filter((c) => c.name.toLowerCase() === wanted && !panel.contains(c.el));
      opener = (named.find((c) => shown(c.el)) ?? named[0])?.el;
    }
    if (opener) openers.unshift(opener);
  }
  return openers;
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
    const control = found.get(key) ?? { name, area, shown: false };
    found.set(key, control);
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

// every element a step could point at, as when each of several panels has one
export function findControls(step: { name: string; area: string }, doc: Document = document): Element[] {
  const key = keyOf(step.name, step.area);
  return controlsIn(doc)
    .filter((c) => keyOf(c.name, c.area) === key)
    .map((c) => c.el);
}

// the element a step points at, one that can be seen ahead of one that cannot, or null
export function findControl(
  step: { name: string; area: string },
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
    if (findControl(step, doc, shown)) return step;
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
