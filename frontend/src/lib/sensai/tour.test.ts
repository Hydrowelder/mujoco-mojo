// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  DONE_MS,
  DONE_TEXTS,
  RARE_DONE_CHANCE,
  RARE_DONE_TEXT,
  FADE_MS,
  FOLLOW_MS,
  LOOK_MS,
  LOST_MS,
  SETTLE_MS,
  TOUR_ID,
  cardPosition,
  settled,
  startTour,
  withConfirms,
} from "./tour";
import { canStart, saveTour, takeTour } from "./tour-controls";
import { goTo } from "../shell/leave";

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
  vi.unstubAllGlobals();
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

describe("a tour to one of several controls alike", () => {
  beforeEach(() => {
    stop();
    document.body.innerHTML = `
      <section data-toc="Failed Trials">
        <div data-tour-skip>
          <a href="#" id="t3" data-tour="Trial" data-tour-key="3">003</a>
          <a href="#" id="t7" data-tour="Trial" data-tour-key="7">007</a>
        </div>
      </section>
    `;
  });

  const to = (id: string): void => {
    stop = startTour([{ name: "Trial", area: "Failed Trials", say: "Open it.", id }], { shown });
  };

  it("counts a click on that one only", () => {
    to("7");
    expect(card()).toContain("Failed Trials > Trial [7]");
    click("#t3");
    expect(card()).not.toContain("Done");
    click("#t7");
    expect(card()).toContain("Done");
  });

  it("says one that is not listed is not there, and rings no other", () => {
    to("9");
    vi.advanceTimersByTime(LOST_MS + FOLLOW_MS);
    expect(card()).toContain("9 is not listed here.");
    click("#t3");
    expect(card()).not.toContain("Done");
  });
});

describe("a tour to an entry in a closed menu", () => {
  it("opens the menu by its control first", () => {
    stop();
    document.body.innerHTML = `
      <div id="scale" data-tour="Y-Scale">
        <button id="trigger">Linear</button>
        <div data-hidden><button id="log">Log</button></div>
      </div>
    `;
    stop = startTour([{ name: "Y-Scale", area: "", say: "Pick log.", id: "log" }], { shown });
    expect(card()).toContain("Step 1 of 2");
    expect(card()).toContain("Open Y-Scale to pick log.");
    document.querySelector("[data-hidden]")!.removeAttribute("data-hidden");
    click("#trigger");
    expect(card()).toContain("Pick log.");
    click("#log");
    expect(card()).toContain("Done");
  });
});

describe("a tour to something a mode brings out", () => {
  const to = (name: string) => {
    stop = startTour([{ name, area: "", say: "Use it." }], { shown });
  };

  it("presses what the control declares, even on itself", () => {
    stop();
    document.body.innerHTML = `
      <button id="play" data-tour="Play mode"></button>
      <div data-hidden data-tour="Speed" data-tour-opener="Play mode" data-tour-when="in Play mode" style="display: none"></div>
    `;
    to("Speed");
    expect(card()).toContain("Step 1 of 2");
    expect(card()).toContain("Speed shows in Play mode.");
  });

  it("does the same for one the page has not built", () => {
    stop();
    document.body.innerHTML = `
      <button id="versus" data-tour="Versus mode"></button>
      <template data-tour-opener="Versus mode"><button data-tour="Apply"></button></template>
    `;
    // the press builds it, as an x-if does
    document.getElementById("versus")!.addEventListener("click", () => {
      document.body.insertAdjacentHTML("beforeend", '<button data-tour="Apply"></button>');
    });
    to("Apply");
    expect(card()).toContain("Step 1 of 2");
    click("#versus");
    expect(card()).toContain("Use it.");
  });

  it("asks for a pick when what brings it out is a list", () => {
    stop();
    document.body.innerHTML = `
      <div data-tour="Filter types"><button></button></div>
      <template data-tour-opener="Filter types"><button data-tour="Remove filter"></button></template>
    `;
    to("Remove filter");
    expect(card()).toContain("Pick one in Filter types, which brings out Remove filter.");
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

describe("a tour that goes on at another page", () => {
  const PLANNED = [{ name: "Input", area: "Input Distributions", say: "Pick the input.", page: "mosaic" }];
  const BUILT = '<div data-toc="Input Distributions"><button data-tour="Input"></button></div>';

  beforeEach(() => {
    sessionStorage.clear();
    document.body.innerHTML = '<header><a href="/mosaic" data-tour-page="mosaic">Mosaic</a></header>';
    // the browser would leave the page
    document.querySelector("a")!.addEventListener("click", (event) => event.preventDefault());
  });

  it("rings the header's link, and leaves the rest for that page", () => {
    stop = startTour(PLANNED, { shown, page: "monitor" });
    expect(card()).toContain("Step 1 of 2");
    expect(card()).toContain("Open the Mosaic page.");
    expect(button("Skip").hidden).toBe(true);
    ringedAt("a");
    click("a");
    expect(card()).toContain("Step 1 of 2");

    window.dispatchEvent(new Event("pagehide"));
    expect(takeTour("mosaic")).toEqual({ steps: PLANNED, done: 1, to: "mosaic" });
    expect(takeTour("mosaic")).toBeNull();
  });

  it("counts on from the steps before, on the page it was carried to", () => {
    document.body.innerHTML = BUILT;
    stop = startTour(PLANNED, { shown, page: "mosaic", done: 1 });
    expect(card()).toContain("Step 2 of 2");
    expect(card()).toContain("Pick the input.");
  });

  it("is dropped by any other page", () => {
    saveTour({ steps: PLANNED, done: 1 });
    expect(takeTour("morph")).toBeNull();
    expect(takeTour("mosaic")).toBeNull();
  });

  it("can start where there is only the link to its page", () => {
    expect(canStart(PLANNED, document, "monitor")).toBe(true);
    expect(canStart(PLANNED, document, "mosaic")).toBe(false);
  });

  it("waits for the page to build its first control", async () => {
    let ready = false;
    void settled(PLANNED[0]!, { shown }).then(() => (ready = true));
    await vi.advanceTimersByTimeAsync(2 * FOLLOW_MS);
    expect(ready).toBe(false);

    document.body.innerHTML = BUILT;
    await vi.advanceTimersByTimeAsync(3 * FOLLOW_MS);
    expect(ready).toBe(true);
  });
});

describe("a tour to the trial viewer, which the header has no link to", () => {
  const PLANNED = [{ name: "Plot", area: "Plot", say: "Read the plot.", page: "trial_viewer" }];
  const HEADER = '<header><a href="/mosaic" data-tour-page="mosaic trial_viewer">Mosaic</a></header>';
  const TILES = '<div data-toc="Trials" data-tour="Trial tiles" data-tour-page="trial_viewer"><a>0001</a></div>';
  const stay = (): void => {
    for (const link of document.querySelectorAll("a")) link.addEventListener("click", (e) => e.preventDefault());
  };

  beforeEach(() => sessionStorage.clear());

  it("goes by way of the Mosaic, and is taken up there", () => {
    document.body.innerHTML = HEADER;
    stay();
    stop = startTour(PLANNED, { shown, page: "monitor" });
    expect(card()).toContain("Step 1 of 3");
    expect(card()).toContain("Open the Mosaic page.");

    window.dispatchEvent(new Event("pagehide"));
    expect(takeTour("mosaic")).toEqual({ steps: PLANNED, done: 1, to: "mosaic" });
  });

  it("has a trial opened from the Mosaic's tiles", () => {
    document.body.innerHTML = HEADER + TILES;
    stay();
    stop = startTour(PLANNED, { shown, page: "mosaic", done: 1 });
    expect(card()).toContain("Step 2 of 3");
    expect(card()).toContain("Open a trial to go on.");
    ringedAt("[data-toc]");

    window.dispatchEvent(new Event("pagehide"));
    expect(takeTour("trial_viewer")).toEqual({ steps: PLANNED, done: 2, to: "trial_viewer" });
  });

  it("takes a list of trials over the way round, when one can be seen", () => {
    document.body.innerHTML = HEADER + TILES;
    stop = startTour(PLANNED, { shown, page: "monitor" });

    expect(card()).toContain("Step 1 of 2");
    expect(card()).toContain("Open a trial to go on.");
  });

  it("can start from a page that has only the header", () => {
    document.body.innerHTML = HEADER;

    expect(canStart(PLANNED, document, "monitor")).toBe(true);
  });

  it("waits for what leads on, on a page it passes through", async () => {
    document.body.innerHTML = HEADER;
    let ready = false;
    void settled(PLANNED[0]!, { shown, page: "mosaic" }).then(() => (ready = true));
    await vi.advanceTimersByTimeAsync(2 * FOLLOW_MS);
    expect(ready).toBe(false);

    document.body.innerHTML = HEADER + TILES;
    await vi.advanceTimersByTimeAsync(3 * FOLLOW_MS);
    expect(ready).toBe(true);
  });
});

describe("the last card", () => {
  const finish = (): string | null => {
    document.body.innerHTML = '<button data-tour="Undo"></button>';
    stop = startTour([{ name: "Undo", area: "", say: "Take it back." }], { shown });
    click("button[data-tour]");
    return document.querySelector(`#${TOUR_ID} p`)!.textContent;
  };

  it("says one of several things, never the same one twice running", () => {
    const said = Array.from({ length: 20 }, finish);

    for (const text of said) expect([...DONE_TEXTS, RARE_DONE_TEXT]).toContain(text);
    expect(said.every((text, i) => text !== said[i - 1])).toBe(true);
  });

  it("saves the joke for a rare roll", () => {
    const random = vi.spyOn(Math, "random").mockReturnValue(RARE_DONE_CHANCE);
    expect(finish()).not.toBe(RARE_DONE_TEXT);
    random.mockReturnValue(0);
    expect(finish()).toBe(RARE_DONE_TEXT);
    random.mockRestore();
  });
});

describe("a control that waits for something else", () => {
  beforeEach(() => {
    document.body.innerHTML = `
      <div data-toc="Correlations">
        <table data-tour="Correlation matrix"><tbody><tr><td>0.9</td></tr></tbody></table>
        <div data-tour-opener="Correlation matrix" data-tour-when="after clicking a cell of the matrix" data-hidden>
          <button data-tour="Close selected pair"></button>
        </div>
        <div data-tour-when="once a formula is found" data-hidden><button data-tour="Copy formula"></button></div>
      </div>
      <div data-toc="Requirements">
        <h2><button class="expander-header">Requirements</button></h2>
        <div class="expander-body-wrap"><div class="expander-body"></div></div>
      </div>
    `;
  });

  it("says what brings its panel out, on a step of its own", () => {
    stop = startTour([{ name: "Close selected pair", area: "Correlations", say: "Close it." }], { shown });

    expect(card()).toContain("Step 1 of 2");
    expect(card()).toContain("Close selected pair shows after clicking a cell of the matrix.");
  });

  it("says when it shows, when there is nothing to click to get there", () => {
    stop = startTour([{ name: "Copy formula", area: "Correlations", say: "Copy it." }], { shown });
    vi.advanceTimersByTime(LOST_MS);

    expect(card()).toContain("This only shows once a formula is found.");
  });

  it("opens a collapsed section that has yet to build it", () => {
    stop = startTour([{ name: "Copy rate", area: "Requirements", say: "Copy it." }], { shown });

    expect(card()).toContain("Step 1 of 2");
    expect(card()).toContain("Open Requirements, which is where Copy rate is.");
  });
});

describe("a walk", () => {
  const ended = vi.fn();

  beforeEach(() => {
    ended.mockReset();
    const gone = { name: "Gone", area: "", say: "Nothing has this name." };
    stop = startTour([STEPS[0]!, gone, STEPS[1]!], { shown, walk: true, onEnd: ended });
  });

  it("moves with Next and Back, not with a click on the page", () => {
    expect(card()).toContain("Step 1 of 2");
    expect(button("Back").disabled).toBe(true);
    click("#open");
    expect(card()).toContain("Step 1 of 2");

    button("Next").click();
    expect(card()).toContain("Step 2 of 2");
    button("Back").click();
    expect(card()).toContain("Step 1 of 2");
  });

  it("leaves out a step whose control is not on the page", () => {
    button("Next").click();
    expect(card()).toContain("Notes > Add");
  });

  it("goes at Done, and says so", () => {
    button("Next").click();
    button("Done").click();
    expect(document.getElementById(TOUR_ID)).toBeNull();
    expect(ended).toHaveBeenCalledExactlyOnceWith(true);
  });

  it("is not finished when stopped, on the last step too", () => {
    button("Next").click();
    button("Stop").click();
    expect(ended).toHaveBeenCalledExactlyOnceWith(false);
  });

  it("ends once when another tour takes its place", () => {
    stop = startTour(STEPS, { shown });
    expect(ended).toHaveBeenCalledTimes(1);
    expect(card()).toContain("Step 1 of 2");
  });

  it("ends at once with nothing to show", () => {
    ended.mockReset();
    startTour([{ name: "Gone", area: "", say: "" }], { shown, walk: true, onEnd: ended });
    // one for the walk it replaced, one for itself
    expect(ended).toHaveBeenCalledTimes(2);
    expect(document.getElementById(TOUR_ID)).toBeNull();
  });
});

describe("a walk with presses", () => {
  const ended = vi.fn();
  const signals = { name: "Signals", area: "", say: "List them.", press: "button" };
  const tick = { name: "Signal list", area: "Menu", say: "Tick one.", press: "label" };
  const settings = { name: "Settings of (any)", area: "", say: "Open its settings.", press: "button" };
  const notes = { name: "Notes", area: "", say: "Read them." };

  const find = (selector: string): HTMLElement => document.querySelector<HTMLElement>(selector)!;
  const walk = (steps = [signals, tick, settings, notes]): void => {
    ended.mockReset();
    stop = startTour(steps, { shown, walk: true, onEnd: ended });
  };

  beforeEach(() => {
    stop();
    document.body.innerHTML = `
      <button id="signals">Signals</button>
      <div id="menu" data-hidden data-tour="Signal list" data-tour-area="Menu" data-tour-opener="Signals">
        <span id="folder">Bodies</span><label id="row">speed</label>
      </div>
      <div id="chips"></div>
      <button>Notes</button>
    `;
    find("#signals").addEventListener("click", () => find("#menu").removeAttribute("data-hidden"));
    find("#row").addEventListener("click", () => {
      find("#chips").innerHTML = `<button id="chip" data-tour-item="Settings of" aria-label="Settings of speed"></button>`;
    });
  });

  it("goes on once the user has done what the step asks", () => {
    walk();
    click("#signals");
    expect(card()).toContain("Tick one.");
    // a press elsewhere in the control is not it
    click("#folder");
    expect(card()).toContain("Tick one.");
    click("#row");
    expect(card()).toContain("Settings of speed");
    click("#chip");
    expect(card()).toContain("Read them.");
    button("Done").click();
    expect(ended).toHaveBeenCalledExactlyOnceWith(true);
  });

  it("points at what brings out a step whose opener was passed", () => {
    walk();
    button("Next").click();
    expect(card()).toContain("Press Signals first.");
    click("#signals");
    vi.advanceTimersByTime(FOLLOW_MS);
    expect(card()).toContain("Step 2 of 4");
    expect(card()).toContain("Tick one.");
  });

  it("passes over a step the page has nothing for, both ways", () => {
    walk();
    button("Next").click();
    button("Next").click();
    expect(card()).toContain("Step 4 of 4");
    button("Back").click();
    expect(card()).toContain("Step 2 of 4");
  });

  it("passes over a press that would close what is open", () => {
    find("#menu").removeAttribute("data-hidden");
    walk();
    expect(card()).toContain("Tick one.");
  });

  it("is finished by the last press", () => {
    walk([signals]);
    click("#signals");
    expect(document.getElementById(TOUR_ID)).toBeNull();
    expect(ended).toHaveBeenCalledExactlyOnceWith(true);
  });

  it("is not finished with nothing to show", () => {
    walk([settings]);
    expect(document.getElementById(TOUR_ID)).toBeNull();
    expect(ended).toHaveBeenCalledExactlyOnceWith(false);
  });
});

describe("what a walk leaves in sight", () => {
  const profiles = { name: "Saved Profiles", area: "", say: "Look.", press: "" };
  const close = { name: "Close lab", area: "Profiles", say: "Close it.", press: "button", if_shown: true };
  const logs = { name: "Logs", area: "Logs", say: "What was logged." };

  const find = (selector: string): HTMLElement => document.querySelector<HTMLElement>(selector)!;
  const at = (selector: string, box: DOMRect): void => {
    find(selector).getBoundingClientRect = () => box;
  };
  const boxOf = (part: string): number[] => {
    const { top, left, width, height } = find(`#${TOUR_ID} [data-tour-${part}]`).style;
    return [top, left, width, height].map((value) => Number.parseFloat(value));
  };
  const open = (): void => {
    find("#popup").removeAttribute("data-hidden");
    vi.advanceTimersByTime(FOLLOW_MS);
  };

  beforeEach(() => {
    stop();
    document.body.innerHTML = `
      <button id="opener">Saved Profiles</button>
      <div id="popup" data-hidden data-tour-area="Profiles" data-tour-opener="Saved Profiles">
        <button id="close" data-tour-close>Close lab</button>
      </div>
      <div id="section" data-toc="Logs"><button id="heading" class="expander-header" data-tour="Logs">Logs</button></div>
    `;
    at("#opener", new DOMRect(500, 100, 40, 40));
    at("#popup", new DOMRect(200, 100, 250, 300));
    at("#close", new DOMRect(210, 110, 20, 20));
    at("#section", new DOMRect(10, 200, 600, 400));
    at("#heading", new DOMRect(10, 200, 600, 30));
  });

  it("leaves a popup the control opened untinted, and rings the control alone", () => {
    stop = startTour([profiles, logs], { shown, walk: true });
    open();

    expect(boxOf("ring")).toEqual([96, 496, 48, 48]);
    expect(boxOf("veil")).toEqual([96, 196, 348, 308]);
  });

  it("tints a popup that covers the window, but for the control", () => {
    find("#popup").setAttribute("data-covers-window", "");
    open();
    stop = startTour([close], { shown, walk: true });

    expect(boxOf("veil")).toEqual([106, 206, 28, 28]);
  });

  it("puts a popup away when the next step is elsewhere", () => {
    stop = startTour([profiles, logs], { shown, walk: true });
    open();
    const pressed: EventTarget[] = [];
    const note = (event: Event): void => void pressed.push(event.target!);
    document.addEventListener("click", note);

    button("Next").click();

    // its own close button, then a click elsewhere for the popups that close at one
    expect(pressed).toEqual([find("#close"), document.body]);
    document.removeEventListener("click", note);
  });

  it("shows a close step only when there is something to close", () => {
    const steps = [{ ...profiles, press: "button" }, close, logs];
    stop = startTour(steps, { shown, walk: true });
    button("Next").click();
    expect(card()).toContain("Step 3 of 3");

    button("Back").click();
    find("#opener").addEventListener("click", () => find("#popup").removeAttribute("data-hidden"));
    click("#opener");
    expect(card()).toContain("Close it.");
  });

  it("shows a step that only reads, once what it is about has been opened", () => {
    const inside = { ...close, say: "Look inside.", press: "" };
    stop = startTour([{ ...profiles, press: "button" }, inside, logs], { shown, walk: true });
    find("#opener").addEventListener("click", () => find("#popup").removeAttribute("data-hidden"));
    click("#opener");

    expect(card()).toContain("Look inside.");
  });

  it("leaves a menu that says whose it is untinted, and takes a press in it", () => {
    document.body.insertAdjacentHTML("beforeend", '<div id="list" class="dropdown-panel" data-tour-list="Saved Profiles"><button id="pick">A</button></div>');
    at("#list", new DOMRect(500, 150, 200, 100));
    const picks = { ...profiles, press: ".dropdown-panel button" };
    stop = startTour([picks, logs], { shown, walk: true });

    expect(boxOf("veil")).toEqual([96, 496, 208, 158]);
    click("#pick");
    expect(card()).toContain("What was logged.");
  });

  it("keeps a step whose control the page has not filled in yet, and numbers it once it has", () => {
    const late = { name: "Late", area: "", say: "Here now." };
    stop = startTour([profiles, late], { shown, walk: true });
    expect(card()).toContain("Step 1 of 1");

    document.body.insertAdjacentHTML("beforeend", '<button data-tour="Late">Late</button>');
    button("Done").click();
    expect(card()).toContain("Here now.");
    expect(card()).toContain("Step 2 of 2");
  });

  const windowed = () => {
    document.body.innerHTML = `
      <button id="gear" data-tour="Gear">Gear</button>
      <div data-tour-area="Gear box" data-tour-opener="Gear" data-hidden>
        <button data-tour="Shut" data-tour-close>Shut</button>
      </div>
      <button data-tour="Last">Last</button>
    `;
    const box = find("[data-tour-area]");
    find("#gear").addEventListener("click", () => box.removeAttribute("data-hidden"));
    stop = startTour(
      [
        { name: "Gear", area: "", say: "Open it.", press: "*" },
        { name: "Shut", area: "Gear box", say: "Close it.", if_shown: true },
        { name: "Last", area: "", say: "The end." },
      ],
      { shown, walk: true },
    );
    return box;
  };

  it("moves on from a close button once its window is closed, however that was", () => {
    const box = windowed();
    click("#gear");
    vi.advanceTimersByTime(SETTLE_MS);
    expect(card()).toContain("Close it.");

    box.setAttribute("data-hidden", "");
    vi.advanceTimersByTime(FOLLOW_MS + SETTLE_MS);

    expect(card()).toContain("The end.");
  });

  it("closes a picker over a popup that covers the window, and leaves that open", () => {
    document.body.innerHTML = `
      <div data-tour-area="Lab" data-tour-opener="Open Lab" data-covers-window>
        <button id="close-lab" data-tour-close>Close Lab</button>
        <button id="add" data-tour="Add">Add</button>
        <div data-tour-opener="Add"><button id="close-picker" data-tour-close>Close picker</button></div>
      </div>
    `;
    const add = { name: "Add", area: "Lab", say: "Add one." };
    stop = startTour([add, { ...add, say: "And again." }], { shown, walk: true });
    const pressed: (string | undefined)[] = [];
    const note = (event: Event): void => void pressed.push((event.target as Element).id);
    document.addEventListener("click", note);

    button("Next").click();

    expect(pressed).toContain("close-picker");
    expect(pressed).not.toContain("close-lab");
    document.removeEventListener("click", note);
  });

  describe("a step with a goal", () => {
    const built = new Set<string>();
    const goals = { met: (goal: string) => built.has(goal), make: vi.fn((goal: string) => void built.add(goal)) };
    const add = { name: "Add", area: "", say: "Add one.", goal: "node" };
    const last = { name: "Last", area: "", say: "The end." };

    const walked = () => {
      built.clear();
      goals.make.mockClear();
      document.body.innerHTML = `<div data-tour="Add"><input></div><button data-tour="Last">Last</button><textarea></textarea>`;
      stop = startTour([add, last], { shown, walk: true, goals });
      vi.advanceTimersByTime(FOLLOW_MS);
    };

    it("goes on once the goal is met", () => {
      walked();
      vi.advanceTimersByTime(SETTLE_MS);
      expect(card()).toContain("Add one.");

      built.add("node");
      vi.advanceTimersByTime(FOLLOW_MS + SETTLE_MS);

      expect(card()).toContain("The end.");
    });

    it("waits while something is still being typed", () => {
      walked();
      find("input").focus();
      built.add("node");
      vi.advanceTimersByTime(FOLLOW_MS + SETTLE_MS);
      expect(card()).toContain("Add one.");

      find("input").blur();
      vi.advanceTimersByTime(FOLLOW_MS + SETTLE_MS);

      expect(card()).toContain("The end.");
    });

    it("does not wait for typing outside the control", () => {
      walked();
      find("textarea").focus();

      built.add("node");
      vi.advanceTimersByTime(FOLLOW_MS + SETTLE_MS);

      expect(card()).toContain("The end.");
    });

    it("is done by Next", () => {
      walked();

      button("Next").click();

      expect(goals.make).toHaveBeenCalledWith("node");
      expect(card()).toContain("The end.");
    });

    it("stays to be read when met already, and Next does nothing more", () => {
      walked();
      button("Next").click();
      goals.make.mockClear();

      button("Back").click();
      vi.advanceTimersByTime(FOLLOW_MS + SETTLE_MS);
      expect(card()).toContain("Add one.");
      button("Next").click();

      expect(goals.make).not.toHaveBeenCalled();
    });

    it("says what was done instead, until the step changes", () => {
      const reached = vi.fn();
      let complaint = "That added the wrong one.";
      document.body.innerHTML = `<div data-tour="Add"></div><button data-tour="Last">Last</button>`;
      built.clear();
      stop = startTour([add, last], { shown, walk: true, goals: { ...goals, wrong: () => complaint, reached } });
      vi.advanceTimersByTime(FOLLOW_MS);
      const note = find(`#${TOUR_ID} [data-tour-note]`);
      expect([note.hidden, note.textContent]).toEqual([false, "That added the wrong one."]);

      // as when the mistake has been taken back
      complaint = "";
      vi.advanceTimersByTime(FOLLOW_MS);
      expect(note.hidden).toBe(false);
      expect(reached).not.toHaveBeenCalled();

      built.add("node");
      vi.advanceTimersByTime(FOLLOW_MS + SETTLE_MS);

      expect(reached).toHaveBeenCalledExactlyOnceWith("node");
      expect([note.hidden, note.textContent]).toEqual([true, ""]);
    });
  });

  describe("a step pointing at part of its control", () => {
    const pick = { name: "Picker", area: "", say: "Press Add and pick B.", spot: "#b" };

    const picker = (hidden: string) => {
      document.body.innerHTML = `
        <button data-tour="Add">Add</button>
        <div data-tour="Picker" data-tour-opener="Add" data-tour-when="after pressing Add"${hidden}><button id="a">A</button><button id="b">B</button></div>
        <button id="beside">Beside</button>
      `;
      stop = startTour([pick], { shown, walk: true });
      vi.advanceTimersByTime(FOLLOW_MS);
    };

    it("rings the part", () => {
      picker("");

      ringedAt("#b");
    });

    it("rings what opens a closed one, and still says what to pick", () => {
      picker(" data-hidden");

      ringedAt("[data-tour=Add]");
      expect(card()).toContain("Press Add and pick B.");
      expect(card()).not.toContain("first");
    });

    it("outlines where the control is to be dragged, until it moves on", () => {
      document.body.innerHTML = `<button data-tour="Add">Add</button><button id="beside">Beside</button><button data-tour="Last">Last</button>`;
      stop = startTour(
        [
          { name: "Add", area: "", say: "", to: "#beside" },
          { name: "Last", area: "", say: "" },
        ],
        { shown, walk: true },
      );
      vi.advanceTimersByTime(FOLLOW_MS);
      expect(find("#beside").hasAttribute("data-tour-ringed")).toBe(true);
      expect(find("[data-tour=Add]").hasAttribute("data-tour-ringed")).toBe(true);

      button("Next").click();

      expect(find("#beside").hasAttribute("data-tour-ringed")).toBe(false);
    });

    it("gets out of the way while the pointer is on what it rings", () => {
      document.body.innerHTML = `<button data-tour="Add">Add</button><button id="beside">Beside</button>`;
      stop = startTour([{ name: "Add", area: "", say: "Rest on it.", hover: true }], { shown, walk: true });
      const layers = () =>
        ["[role=dialog]", "[data-tour-veil]"].map((layer) => find(`#${TOUR_ID} ${layer}`).style.visibility);
      const point = (selector: string): void => {
        find(selector).dispatchEvent(new MouseEvent("mouseover", { bubbles: true }));
        vi.advanceTimersByTime(FOLLOW_MS);
      };

      point("[data-tour=Add]");
      expect(layers()).toEqual(["hidden", "hidden"]);

      point("#beside");
      expect(layers()).toEqual(["", ""]);
    });

    it("waits for a late step's control, which comes a moment after what brings it", () => {
      document.body.innerHTML = `<button data-tour="Add">Add</button>`;
      stop = startTour(
        [
          { name: "Add", area: "", say: "Press it." },
          { name: "Warnings", area: "", say: "Read them.", late: true },
        ],
        { shown, walk: true },
      );
      button("Next").click();
      vi.advanceTimersByTime(SETTLE_MS * 2);
      expect(card()).toContain("Press it.");

      document.body.insertAdjacentHTML("beforeend", `<button data-tour="Warnings">1</button>`);
      vi.advanceTimersByTime(SETTLE_MS);
      expect(card()).toContain("Read them.");
    });

    it("rings the way in that the step names, of several into its control", () => {
      document.body.innerHTML = `
        <div data-tour-area="Signal In"><button data-tour="Browse">Browse</button></div>
        <div data-tour-area="Signal In 2"><button data-tour="Browse">Browse</button></div>
        <div data-tour-area="Picker" data-tour-opener="Browse" data-hidden><div data-tour="List">Signals</div></div>`;
      stop = startTour(
        [{ name: "List", area: "Picker", say: "Pick one.", spot: "b", via: "[data-tour-area='Signal In 2']" }],
        { shown, walk: true },
      );
      vi.advanceTimersByTime(FOLLOW_MS);

      const ringed = [...document.querySelectorAll("[data-tour-ringed]")];
      expect(ringed.map((el) => el.parentElement!.getAttribute("data-tour-area"))).toEqual(["Signal In 2"]);
    });

    it("leaves what else it names untinted", () => {
      document.body.innerHTML = `<button data-tour="Add">Add</button><div id="beside">Beside</div>`;
      const box = (el: Element, left: number): void => {
        el.getBoundingClientRect = () => new DOMRect(left, 0, 40, 20);
      };
      box(find("[data-tour=Add]"), 10);
      box(find("#beside"), 200);
      stop = startTour([{ name: "Add", area: "", say: "", also: ["#beside", "#gone"] }], { shown, walk: true });
      vi.advanceTimersByTime(FOLLOW_MS);

      // one box around the ringed control and what is named with it, with what is between them tinted again
      const veil = find(`#${TOUR_ID} [data-tour-veil]`);
      expect([veil.style.left, veil.style.width]).toEqual(["6px", "238px"]);
      const patch = find(`#${TOUR_ID} [data-tour-patch]`);
      expect(patch.hidden).toBe(false);
      expect(patch.style.clipPath).toContain("M54 -4H196V24H54Z");
      // and the corners of each rounded
      expect(patch.style.clipPath.match(/A4 4 0 0 0/g)).toHaveLength(8);
    });
  });

  describe("stopping early", () => {
    const stopped = async (leave: boolean, press: () => void) => {
      const confirm = dialog();
      const ended = vi.fn();
      stop = startTour([profiles, logs], { shown, walk: true, onEnd: ended });
      vi.advanceTimersByTime(FOLLOW_MS);
      press();
      expect(confirm.asked).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ variant: "danger" }));
      // not asked twice, and out of the dialog's way
      press();
      expect(confirm.asked).toHaveBeenCalledOnce();
      expect(find(`#${TOUR_ID}`).style.visibility).toBe("hidden");
      await confirm.answer(leave);
      return ended;
    };

    const escape = (): void => void window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));

    it.each([
      ["Stop", () => button("Stop").click()],
      ["Escape", escape],
    ])("is asked about by %s", async (_, press) => {
      const ended = await stopped(true, press);

      expect(document.getElementById(TOUR_ID)).toBeNull();
      expect(ended).toHaveBeenCalledExactlyOnceWith(false);
    });

    it("goes on when not confirmed", async () => {
      const ended = await stopped(false, () => button("Stop").click());

      expect(find(`#${TOUR_ID}`).style.visibility).toBe("");
      expect(ended).not.toHaveBeenCalled();
    });

    it("is not asked about on the last step", () => {
      const confirm = dialog();
      stop = startTour([profiles], { shown, walk: true });

      button("Stop").click();

      expect(confirm.asked).not.toHaveBeenCalled();
      expect(document.getElementById(TOUR_ID)).toBeNull();
    });

    it("is not asked about outside a quick tour", () => {
      const confirm = dialog();
      stop = startTour([profiles, logs], { shown });

      button("Stop").click();

      expect(confirm.asked).not.toHaveBeenCalled();
      expect(document.getElementById(TOUR_ID)).toBeNull();
    });
  });

  it("leaves a window that covers the page up for what floats over it", () => {
    document.body.innerHTML = `
      <div data-tour-area="Lab" data-tour-opener="Open Lab" data-covers-window>
        <button id="close-lab" data-tour-close>Close Lab</button>
        <button data-tour="Add">Add</button>
      </div>
      <div data-tour-afloat><button data-tour="Ask">Ask</button></div>
    `;
    const closed = vi.fn();
    find("#close-lab").addEventListener("click", closed);
    stop = startTour(
      [
        { name: "Add", area: "Lab", say: "Add one." },
        { name: "Ask", area: "", say: "Or ask." },
      ],
      { shown, walk: true },
    );

    button("Next").click();

    expect(card()).toContain("Or ask.");
    expect(closed).not.toHaveBeenCalled();
  });

  const intro = { title: "Profiles", about: "Where tabs are kept.", covers: ["Saving", "Loading"] };

  it("says what it is about first, and starts from there", () => {
    stop = startTour([profiles, logs], { shown, walk: true, intro });
    vi.advanceTimersByTime(FOLLOW_MS);

    const opening = find(`#${TOUR_ID} [data-tour-intro]`);
    expect(opening.textContent).toContain("Where tabs are kept.");
    expect(Array.from(opening.querySelectorAll("li"), (item) => item.textContent)).toEqual(["Saving", "Loading"]);
    expect(find(`#${TOUR_ID} [data-tour-ring]`).hidden).toBe(true);
    expect(find("#opener").hasAttribute("data-tour-ringed")).toBe(false);

    button("Start").click();
    expect(document.querySelector("[data-tour-intro]")).toBeNull();
    expect(find(`#${TOUR_ID} [data-tour-ring]`).hidden).toBe(false);
    expect(card()).toContain("Step 1 of 2");
  });

  it("heads each card with its step's title, where it has one", () => {
    stop = startTour([{ ...profiles, title: "Your profiles" }, logs], { shown, walk: true });
    const heading = find(`#${TOUR_ID} [data-tour-title]`);
    expect(heading.hidden).toBe(false);
    expect(heading.textContent).toBe("Your profiles");

    button("Next").click();
    expect(heading.hidden).toBe(true);
  });

  it("is not finished when closed at its intro", () => {
    const ended = vi.fn();
    stop = startTour([profiles], { shown, walk: true, intro, onEnd: ended });

    button("Close").click();

    expect(document.getElementById(TOUR_ID)).toBeNull();
    expect(ended).toHaveBeenCalledExactlyOnceWith(false);
  });

  const link = (): void => document.body.insertAdjacentHTML("beforeend", '<a id="away" href="/mosaic">Mosaic</a><a id="within" href="#top">Top</a>');

  // stands in for the Dojo's confirm dialog, answered by the test
  const dialog = () => {
    let answer: (leave: boolean) => void = () => {};
    const asked = vi.fn((_opts: object) => new Promise<boolean>((resolve) => (answer = resolve)));
    vi.stubGlobal("mojoConfirm", asked);
    return { asked, answer: async (leave: boolean) => { answer(leave); await vi.advanceTimersByTimeAsync(0); } };
  };

  it("asks before a link leaves the page, and stays if told to", async () => {
    link();
    const followed = vi.fn();
    find("#away").addEventListener("click", followed);
    const confirm = dialog();
    stop = startTour([profiles, logs], { shown, walk: true });

    click("#within");
    expect(confirm.asked).not.toHaveBeenCalled();
    click("#away");
    expect(followed).not.toHaveBeenCalled();
    expect(confirm.asked).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ title: "Leave this page?", variant: "danger" }));
    expect(find(`#${TOUR_ID}`).style.visibility).toBe("hidden");

    // escape is the dialog's while it is up
    window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    expect(document.getElementById(TOUR_ID)).not.toBeNull();

    await confirm.answer(false);
    expect(find(`#${TOUR_ID}`).style.visibility).toBe("");
    expect(card()).toContain("Look.");
  });

  it("ends the tour and goes when told to leave, for a script's way too", async () => {
    const assign = vi.spyOn(window.location, "assign").mockImplementation(() => {});
    const ended = vi.fn();
    const confirm = dialog();
    stop = startTour([profiles, logs], { shown, walk: true, onEnd: ended });

    goTo("/mosaic/trial_1");
    await confirm.answer(true);

    expect(assign).toHaveBeenCalledExactlyOnceWith("/mosaic/trial_1");
    expect(ended).toHaveBeenCalledExactlyOnceWith(false);
    expect(document.getElementById(TOUR_ID)).toBeNull();
    assign.mockRestore();
  });

  it("counts leaving from the last step as finishing", async () => {
    const assign = vi.spyOn(window.location, "assign").mockImplementation(() => {});
    const ended = vi.fn();
    const confirm = dialog();
    stop = startTour([profiles], { shown, walk: true, onEnd: ended });

    goTo("/mosaic");
    await confirm.answer(true);

    expect(ended).toHaveBeenCalledExactlyOnceWith(true);
    assign.mockRestore();
  });

  it("outlines the control itself, until the tour is over", () => {
    stop = startTour([profiles, logs], { shown, walk: true });
    expect(find("#opener").hasAttribute("data-tour-ringed")).toBe(true);

    button("Next").click();
    expect(find("#opener").hasAttribute("data-tour-ringed")).toBe(false);
    expect(find("#section").hasAttribute("data-tour-ringed")).toBe(true);

    stop();
    expect(document.querySelector("[data-tour-ringed]")).toBeNull();
  });

  const pointAt = (selector: string): void => void find(selector).dispatchEvent(new MouseEvent("mouseover", { bubbles: true }));

  it("tints a tooltip of something else, where it covers the control too", () => {
    document.body.insertAdjacentHTML("beforeend", '<div id="tip" class="tooltip-panel" style="position: fixed">Help</div>');
    at("#tip", new DOMRect(510, 130, 100, 100));
    document.elementsFromPoint = () => [find("#tip")];
    stop = startTour([profiles], { shown, walk: true });
    pointAt("#heading");
    vi.advanceTimersByTime(FOLLOW_MS);

    expect(find(`#${TOUR_ID} [data-tour-veil]`).style.clipPath).toBe("");
    expect(find(`#${TOUR_ID} [data-tour-patch]`).style.clipPath).toBe('path("M510 130H544V144H510Z")');
  });

  it("cuts the control's own tooltips out of the tint, and no menu", () => {
    document.body.insertAdjacentHTML(
      "beforeend",
      '<div id="menu" class="dropdown-panel" data-tour-area="Signals" style="position: absolute">Signals</div>' +
        '<div id="tip" class="tooltip-panel" style="position: fixed">Help</div>' +
        '<div id="note" class="panel" style="position: fixed">What a signal is</div>',
    );
    at("#menu", new DOMRect(300, 90, 30, 20));
    at("#tip", new DOMRect(510, 90, 30, 20));
    // over the tooltip's lower right corner, which must not be tinted again for being in two holes
    at("#note", new DOMRect(530, 100, 30, 20));
    document.elementsFromPoint = () => [];
    stop = startTour([profiles], { shown, walk: true });
    pointAt("#opener");
    vi.advanceTimersByTime(FOLLOW_MS);
    // still theirs once the pointer has moved off onto them
    pointAt("#tip");
    vi.advanceTimersByTime(FOLLOW_MS);

    // placed in the window, so a body scrolling beside a docked sidebar does not clip it
    const veil = find(`#${TOUR_ID} [data-tour-veil]`);
    expect(veil.className).toContain("fixed");
    expect(veil.style.position).toBe("");
    // the tooltip whole, then what the note adds under it and beside it
    expect(veil.style.clipPath).toMatch(/99999ZM14 -6H44V14H14ZM34 14H64V24H34ZM44 4H64V14H44Z"\)$/);

    find("#tip").setAttribute("data-hidden", "");
    find("#note").setAttribute("data-hidden", "");
    vi.advanceTimersByTime(FOLLOW_MS);
    expect(veil.style.clipPath).toBe("");
  });

  it("tints what is opened over the control, where it covers it", () => {
    document.body.insertAdjacentHTML("beforeend", '<div id="menu" class="dropdown-panel" style="position: absolute">Signals</div>');
    at("#menu", new DOMRect(510, 130, 100, 100));
    let top = "#menu";
    document.elementsFromPoint = () => [find(top)];
    stop = startTour([profiles], { shown, walk: true });
    vi.advanceTimersByTime(FOLLOW_MS);

    const patch = find(`#${TOUR_ID} [data-tour-patch]`);
    expect(patch.hidden).toBe(false);
    expect(patch.style.clipPath).toBe('path("M510 130H544V144H510Z")');

    // one the control is on top of covers nothing
    top = "#opener";
    vi.advanceTimersByTime(FOLLOW_MS);
    expect(patch.hidden).toBe(true);
  });

  it("gives the tint the corners of the box it is around", () => {
    find("#opener").style.borderTopLeftRadius = "16px";
    stop = startTour([profiles], { shown, walk: true });

    expect(find(`#${TOUR_ID} [data-tour-veil]`).style.borderRadius).toBe("20px");
  });

  it("rings the whole of a section it only tells about", () => {
    stop = startTour([logs], { shown, walk: true });

    expect(boxOf("ring")).toEqual([196, 6, 608, 408]);
    expect(card()).not.toContain("Logs > Logs");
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

  it("stays between the sidebars", () => {
    const between = { ...view, width: 700, left: 250 };
    expect(cardPosition({ top: 100, bottom: 130, left: 900 }, size, between)).toEqual({ top: 142, left: 392 });
    expect(cardPosition({ top: 100, bottom: 130, left: 10 }, size, between)).toEqual({ top: 142, left: 258 });
    // no room left of the panel once the sidebar is counted, so it goes right of it
    const panel = { top: 100, bottom: 600, left: 400, right: 450 };
    expect(cardPosition({ top: 300, bottom: 330, left: 420 }, size, { ...view, left: 250 }, [panel])).toEqual({
      top: 300,
      left: 458,
    });
  });

  it("is under the control", () => {
    expect(cardPosition({ top: 100, bottom: 130, left: 200 }, size, view)).toEqual({ top: 142, left: 200 });
  });

  it("is above it at the bottom of the window and stays inside the right edge", () => {
    expect(cardPosition({ top: 750, bottom: 780, left: 900 }, size, view)).toEqual({ top: 638, left: 692 });
  });
});
