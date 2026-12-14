// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  DONE_MS,
  FADE_MS,
  FOLLOW_MS,
  LOOK_MS,
  LOST_MS,
  SETTLE_MS,
  TOUR_ID,
  cardPosition,
  startTour,
  withConfirms,
} from "./tour";

const shown = (el: Element): boolean => !el.closest("[data-hidden]");

const STEPS = [
  { name: "Manage Notes", area: "", say: "Open the notes." },
  { name: "Add", area: "Notes", say: "Start a new note." },
];

const card = (): string => document.getElementById(TOUR_ID)?.textContent ?? "";
const button = (label: string): HTMLButtonElement =>
  Array.from(document.querySelectorAll<HTMLButtonElement>(`#${TOUR_ID} button`)).find((b) => b.textContent === label)!;
const click = (selector: string): void => {
  document.querySelector<HTMLElement>(selector)!.click();
  // long enough for the next control to be seen to have stopped moving
  vi.advanceTimersByTime(2 * LOOK_MS);
};
// the ring sits 4px out from the control, so a control put at 100 is ringed at 96
const ringedAt = (selector: string): void => {
  document.querySelector<HTMLElement>(selector)!.getBoundingClientRect = () => new DOMRect(10, 100, 40, 20);
  vi.advanceTimersByTime(FOLLOW_MS);
  expect(document.querySelector<HTMLElement>(`#${TOUR_ID} [data-tour-ring]`)!.style.top).toBe("96px");
};

let stop: () => void;

beforeEach(() => {
  vi.useFakeTimers();
  document.body.innerHTML = `
    <button id="open" title="Manage Notes"></button>
    <button id="other" title="Undo"></button>
    <div data-tour-area="Notes"><button id="add">Add</button></div>
  `;
  stop = startTour(STEPS, { shown });
});

afterEach(() => {
  stop();
  vi.useRealTimers();
});

describe("a tour", () => {
  it("goes to the next step only when its control is clicked", () => {
    expect(card()).toContain("Step 1 of 2");
    expect(card()).toContain("Open the notes.");
    click("#other");
    expect(card()).toContain("Step 1 of 2");
    click("#open");
    expect(card()).toContain("Step 2 of 2");
    expect(card()).toContain("Notes > Add");
    click("#add");
    expect(card()).toContain("Done");
  });

  it("stays by the last control when it is done, and goes at the next click", () => {
    const place = (): string => {
      const box = document.querySelector<HTMLElement>(`#${TOUR_ID} [role="dialog"]`)!.style;
      return `${box.top} ${box.left}`;
    };
    click("#open");
    const before = place();
    click("#add");
    expect(card()).toContain("Done");
    expect(place()).toBe(before);
    click("#other");
    expect(document.getElementById(TOUR_ID)).toBeNull();
  });

  it("fades the last card away by itself", () => {
    click("#open");
    click("#add");
    vi.advanceTimersByTime(DONE_MS);
    expect(document.querySelector(`#${TOUR_ID} [role="dialog"]`)!.classList.contains("opacity-0")).toBe(true);
    vi.advanceTimersByTime(FADE_MS);
    expect(document.getElementById(TOUR_ID)).toBeNull();
  });

  it("moves with the page as it scrolls, when it is done too", () => {
    const add = document.getElementById("add")!;
    let top = 100;
    add.getBoundingClientRect = () => new DOMRect(10, top, 40, 20);
    const card = (): string => document.querySelector<HTMLElement>(`#${TOUR_ID} [role="dialog"]`)!.style.top;
    click("#open");
    click("#add");
    for (const scrolled of [40, -200]) {
      top = scrolled;
      window.dispatchEvent(new Event("scroll"));
      expect(card()).toBe(`${scrolled + 20 + 12}px`);
    }
  });

  it("keeps the last step up until the next one's control is there", () => {
    const add = document.getElementById("add")!;
    add.setAttribute("data-hidden", "");
    const ring = document.querySelector<HTMLElement>(`#${TOUR_ID} [data-tour-ring]`)!;
    click("#open");
    vi.advanceTimersByTime(SETTLE_MS / 2);
    expect(card()).toContain("Step 1 of 2");
    expect(ring.hidden).toBe(false);
    add.removeAttribute("data-hidden");
    vi.advanceTimersByTime(3 * LOOK_MS);
    expect(card()).toContain("Step 2 of 2");
  });

  it("goes on anyway when that control does not turn up", () => {
    document.getElementById("add")!.setAttribute("data-hidden", "");
    click("#open");
    vi.advanceTimersByTime(SETTLE_MS + LOOK_MS);
    expect(card()).toContain("Step 2 of 2");
  });

  it("can skip a step and be stopped", () => {
    button("Skip").click();
    expect(card()).toContain("Step 2 of 2");
    button("Stop").click();
    expect(document.getElementById(TOUR_ID)).toBeNull();
  });

  it("ends on Escape without the page seeing the key", () => {
    const seen = vi.fn();
    document.addEventListener("keydown", seen);
    window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    expect(document.getElementById(TOUR_ID)).toBeNull();
    expect(seen).not.toHaveBeenCalled();
    document.removeEventListener("keydown", seen);
  });

  it("keeps a press on its card from reaching the page, which would close the menu shown", () => {
    const seen = vi.fn();
    document.addEventListener("click", seen);
    button("Skip").click();
    expect(seen).not.toHaveBeenCalled();
    document.removeEventListener("click", seen);
  });

  it("says when a control does not show, and finds it once it does", () => {
    const open = document.getElementById("open")!;
    open.setAttribute("data-hidden", "");
    vi.advanceTimersByTime(LOST_MS + FOLLOW_MS);
    const note = (): boolean =>
      Array.from(document.querySelectorAll<HTMLElement>(`#${TOUR_ID} p`)).some(
        (p) => !p.hidden && p.textContent?.startsWith("This control is not showing"),
      );
    expect(note()).toBe(true);
    open.removeAttribute("data-hidden");
    vi.advanceTimersByTime(FOLLOW_MS);
    expect(note()).toBe(false);
  });

  it("shows model text as text", () => {
    stop = startTour([{ name: "Undo", area: "", say: "<img src=x>" }], { shown });
    expect(document.querySelector(`#${TOUR_ID} img`)).toBeNull();
    expect(card()).toContain("<img src=x>");
  });

  it("replaces the one before it", () => {
    stop = startTour(STEPS, { shown });
    expect(document.querySelectorAll(`#${TOUR_ID}`)).toHaveLength(1);
  });
});

describe("a control in a closed panel", () => {
  const PLANNED = [
    { name: "untitled", area: "", say: "Pick the plot." },
    { name: "Polar plot", area: "Plot configuration", say: "Draw it as a polar plot." },
  ];
  const panel = (): HTMLElement => document.querySelector<HTMLElement>("[data-tour-area]")!;

  beforeEach(() => {
    document.body.innerHTML = `
      <button id="tab">untitled</button>
      <button id="editor" data-tour="Edit Plot Configuration"></button>
      <div data-tour-area="Plot configuration" data-tour-opener="Edit Plot Configuration" data-hidden>
        <button id="polar" data-tour="Polar plot"></button>
      </div>
    `;
    document.getElementById("editor")!.addEventListener("click", () => panel().toggleAttribute("data-hidden"));
  });

  it("gets a step of its own for opening the panel", () => {
    stop = startTour(PLANNED, { shown });
    expect(card()).toContain("Step 1 of 3");
    click("#tab");
    expect(card()).toContain("Step 2 of 3");
    expect(card()).toContain("Open Edit Plot Configuration, which is where Polar plot is.");
    ringedAt("#editor");
    click("#editor");
    expect(card()).toContain("Step 3 of 3");
    ringedAt("#polar");
    click("#polar");
    expect(card()).toContain("Done");
  });

  it("passes over that step when the panel has been opened already", () => {
    stop = startTour(PLANNED, { shown });
    panel().removeAttribute("data-hidden");
    click("#tab");
    expect(card()).toContain("Step 3 of 3");
  });

  it("rings the opener again when the panel is closed under it", () => {
    stop = startTour(PLANNED, { shown });
    click("#tab");
    click("#editor");
    panel().setAttribute("data-hidden", "");
    ringedAt("#editor");
    expect(card()).toContain("Open Edit Plot Configuration first.");
    click("#editor");
    ringedAt("#polar");
    expect(card()).toContain("Step 3 of 3");
    expect(card()).toContain("Draw it as a polar plot.");
  });
});

describe("a control that is not built until its panel is open", () => {
  it("is reached by opening the panel, then picking its section", () => {
    document.body.innerHTML = `
      <button id="gear" title="Settings"></button>
      <div data-tour-area="Settings" data-tour-opener="Settings" data-tour-confirm="Save" data-hidden><nav></nav></div>
    `;
    const panel = document.querySelector<HTMLElement>("[data-tour-area]")!;
    document.getElementById("gear")!.addEventListener("click", () => {
      panel.removeAttribute("data-hidden");
      panel.innerHTML = '<nav><button id="section">Visualization</button></nav><button data-tour="Save"></button><div></div>';
      document.getElementById("section")!.addEventListener("click", () => {
        panel.lastElementChild!.innerHTML = '<div id="row" data-tour="visualization.trace_line"></div>';
      });
    });
    stop = startTour(
      [
        { name: "Visualization", area: "Settings", say: "Open the section." },
        { name: "visualization.trace_line", area: "Settings", say: "Pick the color." },
      ],
      { shown },
    );

    expect(card()).toContain("Step 1 of 4");
    click("#gear");
    expect(card()).toContain("Step 2 of 4");
    click("#section");
    expect(card()).toContain("Step 3 of 4");
    expect(card()).toContain("Pick the color.");
    click("#row");
    // saving comes after the row, though neither was built when the tour began
    expect(card()).toContain("press Save");
  });
});

describe("a tour planned on a signal", () => {
  const chip = (signal: string) =>
    `<button id="${signal}" data-tour-item="Settings of" aria-label="Settings of ${signal}"></button>`;
  const popup = (signal: string) =>
    `<div data-tour-area="Signal settings" data-tour-opener="Settings of ${signal}" data-hidden><button>Line style</button></div>`;
  const steps = (signal: string) => [
    { name: `Settings of ${signal}`, area: "Plot", say: `Open the settings of ${signal}.` },
    { name: "Line style", area: "Signal settings", say: "Pick one." },
  ];

  beforeEach(() => {
    document.body.innerHTML = `<div data-toc="Plot">${chip("b")}${chip("c")}</div>${popup("b")}${popup("c")}`;
  });

  it("uses another signal's button when that one has been deleted", () => {
    stop = startTour(steps("a"), { shown });

    expect(card()).toContain("Step 1 of 2");
    expect(card()).toContain("Open the settings of b.");
    ringedAt("#b");
  });

  it("adds no step for another signal's panel when its own has the control", () => {
    stop = startTour(steps("c"), { shown });

    expect(card()).toContain("Step 1 of 2");
    ringedAt("#c");
  });
});

describe("a panel whose changes wait for a button", () => {
  beforeEach(() => {
    document.body.innerHTML = `
      <div data-tour-confirm="Apply Changes">
        <button>Apply Changes</button>
        <button data-tour="Style"></button>
        <button data-tour="Width"></button>
      </div>
    `;
  });

  it("gets a press of it after the last step in the panel", () => {
    const steps = withConfirms(
      [
        { name: "Width", area: "", say: "Set the width." },
        { name: "Style", area: "", say: "Pick the style." },
      ],
      document,
      shown,
    );
    expect(steps.map((s) => s.name)).toEqual(["Width", "Style", "Apply Changes"]);
    expect(steps.at(-1)!.say).toBe("Once you have made your change, press Apply Changes.");
  });

  it("is not told to press it twice", () => {
    const planned = [
      { name: "Style", area: "", say: "Pick the style." },
      { name: "Apply Changes", area: "", say: "Draw it." },
    ];
    expect(withConfirms(planned, document, shown)).toEqual(planned);
  });
});

describe("where the card goes", () => {
  const view = { width: 1000, height: 800 };
  const size = { width: 300, height: 100 };

  it("is beside the whole panel a control is in, on the side with room", () => {
    const target = { top: 300, bottom: 330, left: 620 };
    const panel = { top: 100, bottom: 600, left: 600, right: 920 };
    expect(cardPosition(target, size, view, [panel])).toEqual({ top: 300, left: 292 });
    expect(cardPosition(target, size, view, [{ ...panel, left: 40, right: 360 }])).toEqual({ top: 300, left: 368 });
    expect(cardPosition(target, size, view, [{ ...panel, left: 40, right: 960 }])).toEqual({ top: 608, left: 620 });
  });

  it("goes by the next panel in when one fills the window, and by the control when all do", () => {
    const target = { top: 300, bottom: 330, left: 500 };
    const all = { top: 0, bottom: 800, left: 0, right: 1000 };
    const dialog = { top: 100, bottom: 700, left: 350, right: 800 };
    expect(cardPosition(target, size, view, [all, dialog])).toEqual({ top: 300, left: 42 });
    expect(cardPosition(target, size, view, [all])).toEqual({ top: 342, left: 500 });
  });

  it("is under the control", () => {
    expect(cardPosition({ top: 100, bottom: 130, left: 200 }, size, view)).toEqual({ top: 142, left: 200 });
  });

  it("is above it at the bottom of the window and stays inside the right edge", () => {
    expect(cardPosition({ top: 750, bottom: 780, left: 900 }, size, view)).toEqual({ top: 638, left: 692 });
  });
});
