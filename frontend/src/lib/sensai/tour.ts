// plays a tour: dims the page, rings one control at a time and waits for the user to
// click it. nothing is ever clicked for them

import { isTextBox } from "../shell/escape-guard";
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
// how long the last card stays, and how long it takes to fade
export const DONE_MS = 5000;
export const FADE_MS = 500;
// what is not a single thing to press, such as a list or a table
const PICKED_FROM = ':not(button, a, input, select, textarea, summary, [role="button"], [role="switch"])';

const MARGIN = 8;
const RING = 4;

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

export interface TourOptions {
  doc?: Document;
  shown?: IsShown;
  // the Dojo page this is, so that steps on another one are reached through its header link
  page?: string | null;
  // how many steps of this tour were gone through on the pages before
  done?: number;
}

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

const within = (at: number, size: number, room: number): number =>
  Math.max(MARGIN, Math.min(at, room - size - MARGIN));

// where the card goes. clear of a panel the control is in, so the rest of it stays in sight: left of it, else right,
// under or over, trying each of `panels` in turn. with no panel, or no room by any, under the control or over it
export function cardPosition(
  target: { top: number; bottom: number; left: number },
  card: { width: number; height: number },
  view: { width: number; height: number },
  panels: Edges[] = [],
): { top: number; left: number } {
  const level = within(target.top, card.height, view.height);
  const across = within(target.left, card.width, view.width);
  for (const panel of panels) {
    const before = panel.left - MARGIN - card.width;
    if (before >= MARGIN) return { top: level, left: before };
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
  const top =
    below + card.height <= view.height - MARGIN
      ? below
      : Math.max(MARGIN, above);
  return { top, left: across };
}

// the panels and floating boxes an element is in, outermost first
function panelsAround(el: Element, view: Window): Element[] {
  const panels: Element[] = [];
  for (
    let box = el.parentElement;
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
  doc.getElementById(TOUR_ID)?.remove();
  if (planned.length === 0) return () => undefined;
  const { steps, later, more } = forThisPage(planned, doc, shown, options.page);
  const done = options.done ?? 0;

  // at the page's own origin, which is what the ring and card are placed from
  const root = make(doc, "div", "absolute top-0 left-0");
  root.id = TOUR_ID;
  const ring = make(
    doc,
    "div",
    "fixed z-1000 pointer-events-none rounded-lg border-2 border-accent-500",
  );
  ring.style.boxShadow = "0 0 0 9999px rgb(0 0 0 / 0.45)";
  ring.dataset["tourRing"] = "";
  const card = make(
    doc,
    "div",
    "card fixed z-1000 w-72 max-w-[90vw] p-3 text-sm space-y-2 transition-opacity duration-500",
  );
  card.setAttribute("role", "dialog");
  card.setAttribute("aria-label", "Tutorial");
  const count = make(doc, "div", "text-xs font-mono text-ink-muted");
  const say = make(doc, "p", "text-ink-strong");
  const name = make(
    doc,
    "p",
    "text-xs font-mono text-accent-500 wrap-break-word",
  );
  const lost = make(doc, "p", "text-xs text-warning-500", LOST_TEXT);
  const buttons = make(doc, "div", "flex justify-end gap-2");
  const skip = make(doc, "button", "btn btn-secondary text-xs", "Skip");
  const stopButton = make(doc, "button", "btn btn-secondary text-xs", "Stop");
  skip.type = stopButton.type = "button";
  buttons.append(skip, stopButton);
  const heading = make(doc, "div", "flex items-center gap-2");
  heading.append(makeCap(doc), count);
  card.append(heading, say, name, lost, buttons);
  // where it waits until there is a control to sit beside, after which it stays by the last one
  card.style.top = `${view.innerHeight / 3}px`;
  card.style.left = `${Math.max(MARGIN, view.innerWidth / 3)}px`;
  root.append(ring, card);
  doc.body.append(root);

  let index = 0;
  let target: Element | null = null;
  let reopening = false;
  let scrolledTo: Element | null = null;
  let anchor: Element | null = null;
  let offset: {
    anchor: Element;
    shape: string;
    top: number;
    left: number;
  } | null = null;
  let pinned = false;
  // the step's control once found, so that the whole page is not searched again each time
  let known: Element | null = null;
  // the wait for the next step's control, while which the last step stays up
  let settling = 0;
  let fading = 0;
  let lostFor = 0;
  let stopped = false;

  const current = (): Step | undefined => steps[index];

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
    card.style.top = `${box.top + offset.top - origin.top}px`;
    card.style.left = `${box.left + offset.left - origin.left}px`;
  };

  // picks where the card goes, again only when the control or a panel around it changes size
  const place = (): void => {
    if (!anchor || !shown(anchor)) return;
    const box = anchor.getBoundingClientRect();
    pinned = isPinned(anchor, view);
    ring.style.position = card.style.position = pinned ? "fixed" : "absolute";
    // the side is picked once, so scrolling does not flip it
    const panels = panelsAround(anchor, view)
      .map((panel) => panel.getBoundingClientRect())
      .filter((b) => b.width > 0 && b.height > 0);
    const shape =
      [box, ...panels].map((b) => `${b.width} ${b.height}`).join() +
      ` ${card.offsetHeight}`;
    if (!offset || offset.anchor !== anchor || offset.shape !== shape) {
      const spot = cardPosition(
        box,
        { width: card.offsetWidth, height: card.offsetHeight },
        { width: view.innerWidth, height: view.innerHeight },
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

  // keeps up with menus opening and closing
  const follow = (): void => {
    if (settling) return;
    const step = current();
    if (!step) {
      place();
      return;
    }
    const wanted = controlOf(step);
    // in a panel or section that is closed: the ring goes to what opens it
    const opener =
      wanted && shown(wanted)
        ? undefined
        : openersOf(step, wanted, doc, shown).find(shown);
    target = opener ?? (wanted && shown(wanted) ? wanted : null);
    reopening = opener !== undefined;
    // the one asked for by its id is not listed: the ring shows the list, and no press on it counts
    const absent = step.id !== undefined && step.id !== "" && !wanted && !opener;
    const list = absent
      ? (findControl({ name: step.name, area: step.area }, doc, shown) ?? findPanel(step.area, doc))
      : undefined;
    const when = opener ? broughtBy(opener, wanted, shown) : "";
    const first = when
      ? `${step.name} shows ${when}.`
      : opener
        ? `Open ${controlName(opener)} first.`
        : "";
    const text = first || step.say;
    if (say.textContent !== text) say.textContent = text;
    // a switch is often an input too small to see inside the label that is drawn
    const drawn = target?.matches('input[type="checkbox"], input[type="radio"]')
      ? (target.closest("label") ?? target)
      : (target ?? (list && shown(list) ? list : null));
    ring.hidden = drawn === null;
    lostFor = drawn && !absent ? 0 : lostFor + FOLLOW_MS;
    lost.hidden = lostFor < LOST_MS;
    if (!lost.hidden) {
      const needs = shownWhen(wanted ?? findPanel(step.area, doc), shown);
      const gone = absent ? `${step.id} is not listed here.` : LOST_TEXT;
      const why = needs ? `This only shows ${needs}.` : gone;
      if (lost.textContent !== why) lost.textContent = why;
    }
    if (!drawn) return;
    anchor = drawn;
    if (drawn !== scrolledTo) {
      scrolledTo = drawn;
      // a canvas that pans, such as the Signal Lab's, takes this and brings the control into view itself
      const reveal = new view.CustomEvent("mojo:tour-reveal", { bubbles: true, cancelable: true });
      if (drawn.dispatchEvent(reveal)) drawn.scrollIntoView?.({ block: "nearest", inline: "nearest" });
    }
    place();
  };

  const show = (): void => {
    view.clearTimeout(settling);
    settling = 0;
    while (opensTheOpen()) index += 1;
    const step = current();
    known = null;
    scrolledTo = null;
    lostFor = 0;
    if (step) {
      count.textContent = `Step ${done + index + 1} of ${done + steps.length + later.length + more}`;
      const which = step.id ? ` [${step.id}]` : "";
      name.textContent = (step.area ? `${step.area} > ${step.name}` : step.name) + which;
      // skipping the way to the next page would leave the rest of the tour behind
      skip.hidden = step.leaves !== undefined;
      follow();
      return;
    }
    ring.remove();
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
    index += 1;
    show();
  };

  // after a click, the next step is put up once its control is there and has stopped
  // moving, as a panel grows while it opens. until then the last one stays, not a gap
  const nextWhenReady = (waited = 0, before = ""): void => {
    if (waited === 0) index += 1;
    while (opensTheOpen()) index += 1;
    const step = current();
    const wanted = step && controlOf(step);
    const box = wanted && shown(wanted) ? wanted.getBoundingClientRect() : null;
    const now = box ? `${box.top} ${box.left} ${box.width} ${box.height}` : "";
    if (!step || waited >= SETTLE_MS || (now !== "" && now === before)) {
      show();
      return;
    }
    settling = view.setTimeout(
      () => nextWhenReady(waited + LOOK_MS, now),
      LOOK_MS,
    );
  };

  const onClick = (event: Event): void => {
    const clicked = event.target as Node;
    if (card.contains(clicked)) return;
    // once it is over, carrying on with the page puts the card away
    if (!current()) {
      stop();
      return;
    }
    if (!target || reopening || current()?.leaves) return;
    const label = target.matches("input") ? target.closest("label") : null;
    if (!target.contains(clicked) && !label?.contains(clicked)) return;
    const at = index;
    target = null;
    // after the page has handled the click, so the menu it opens is there for the next step
    view.setTimeout(() => {
      if (stopped || index !== at) return;
      known = null;
      nextWhenReady();
    }, 0);
  };

  const onKey = (event: KeyboardEvent): void => {
    if (event.key !== "Escape" || isTextBox(event.target)) return;
    // ends the tour alone, not the menu or fullscreen under it
    event.stopImmediatePropagation();
    stop();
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
    view.removeEventListener("keydown", onKey, true);
    view.removeEventListener("pagehide", onLeave);
    root.remove();
  };

  // a press on the card must not read as a click away, which would close the menu being shown
  for (const type of [
    "click",
    "mousedown",
    "mouseup",
    "pointerdown",
    "pointerup",
    "touchstart",
  ]) {
    card.addEventListener(type, (event) => event.stopPropagation());
  }
  skip.addEventListener("click", next);
  stopButton.addEventListener("click", stop);
  doc.addEventListener("click", onClick, true);
  view.addEventListener("keydown", onKey, true);
  // in the capture phase, so the scrolling of a panel is heard as well as the page's
  view.addEventListener("scroll", move, { capture: true, passive: true });
  view.addEventListener("resize", resized);
  view.addEventListener("pagehide", onLeave);
  const timer = view.setInterval(follow, FOLLOW_MS);
  show();
  return stop;
}
