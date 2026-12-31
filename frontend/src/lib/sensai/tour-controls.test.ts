// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";

import { MAX_CONTROLS, MAX_NAME, controlName, findControl, findOpeners, listControls } from "./tour-controls";

// happy-dom lays nothing out, so a test says what is hidden
const shown = (el: Element): boolean => !el.closest("[data-hidden]");

function page(html: string): void {
  document.body.innerHTML = html;
}

const only = (html: string): string => {
  page(html);
  return controlName(document.querySelector("button, input, a")!);
};

beforeEach(() => page(""));

describe("what a control is called", () => {
  it("goes by data-tour, then aria-label, then its words, then its title", () => {
    expect(only('<button data-tour="X-Axis" aria-label="a" title="t">time</button>')).toBe("X-Axis");
    expect(only('<button aria-label="Close" title="t">x</button>')).toBe("Close");
    expect(only('<button title="Apply the range">  Apply\n </button>')).toBe("Apply");
    expect(only('<button title="Undo"><svg><title>arrow</title></svg></button>')).toBe("Undo");
  });

  it("passes over a count or a symbol for the title", () => {
    expect(only('<button title="X-Axis Filters">2</button>')).toBe("X-Axis Filters");
    expect(only('<button title="Remove">×</button>')).toBe("Remove");
  });

  it("leaves the tooltip inside a button out of its name", () => {
    expect(only('<button>Run<span class="tooltip-panel">Runs it now</span></button>')).toBe("Run");
  });

  it("calls a dropdown or a toggle by the caption above it, not by the value picked", () => {
    expect(only('<label>Hover <button title="Reset to default"></button></label><button>Closest</button>')).toBe("Reset to default");
    page('<label>Hover <button title="Reset to default"></button></label><button id="pick">Closest</button>');
    expect(controlName(document.getElementById("pick")!)).toBe("Hover");
    expect(only('<span class="field-label">Sort by</span><div><button>Trial number</button></div>')).toBe("Sort by");
    expect(only('<span data-caption>Gridlines</span><button>Major</button>')).toBe("Gridlines");
    expect(only('<label>Show Spikes</label><div><button class="toggle"></button></div>')).toBe("Show Spikes");
  });

  it("does not give every button of a row the caption over them", () => {
    page('<label>Plot Type</label><div><button title="Cartesian"></button><button title="Polar"></button></div>');
    expect(Array.from(document.querySelectorAll("button"), controlName)).toEqual(["Cartesian", "Polar"]);
  });

  it("calls a field by its label, its caption or its placeholder", () => {
    expect(only('<label>Title <input /></label>')).toBe("Title");
    expect(only('<label>X-Axis Label</label><div><input placeholder="time" /></div>')).toBe("X-Axis Label");
    expect(only('<input placeholder="Filter..." />')).toBe("Filter...");
  });

  it("cuts a long name", () => {
    expect(only(`<button>${"a".repeat(MAX_NAME + 20)}</button>`)).toHaveLength(MAX_NAME);
  });
});

describe("the controls of a page", () => {
  it("says which section or panel each is in, and whether it can be seen", () => {
    page(`
      <header><button title="Settings"></button></header>
      <section data-toc="Plot"><button title="Undo"></button></section>
      <div data-tour-area="Notes" data-hidden><button>Add</button></div>
      <button title="Back to top"></button>
    `);
    expect(listControls(document, shown)).toEqual([
      { name: "Settings", area: "Header", shown: true },
      { name: "Undo", area: "Plot", shown: true },
      { name: "Add", area: "Notes", shown: false },
      { name: "Back to top", area: "", shown: true },
    ]);
  });

  it("leaves out what is marked to skip, the tour itself and what has no name", () => {
    page(`
      <div data-tour-skip><button>Trial 4</button></div>
      <div id="sensai-tour"><button>Skip</button></div>
      <button></button>
      <input type="hidden" />
    `);
    expect(listControls(document, shown)).toEqual([]);
  });

  it("lists a repeated control once, as seen when any of them is", () => {
    page('<div data-hidden><button title="Edit"></button></div><button title="Edit"></button>');
    expect(listControls(document, shown)).toEqual([{ name: "Edit", area: "", shown: true }]);
  });

  it("keeps the ones that can be seen when a page has too many", () => {
    const hidden = Array.from({ length: MAX_CONTROLS }, (_, i) => `<button>hidden ${i}</button>`).join("");
    page(`<div data-hidden>${hidden}</div><button>last</button>`);
    const controls = listControls(document, shown);
    expect(controls).toHaveLength(MAX_CONTROLS);
    expect(controls.at(-1)).toEqual({ name: "last", area: "", shown: true });
  });
});

describe("what opens a hidden control", () => {
  const nested = `
    <button data-tour="Manage Notes"></button>
    <div data-tour-area="Notes" data-tour-opener="Manage Notes" data-hidden>
      <h2><button class="expander-header">Advanced</button></h2>
      <div class="expander-body-wrap"><div><button id="deep" title="Reset"></button></div></div>
    </div>
  `;

  it("is each closed panel and section around it, outermost first", () => {
    page(nested);
    const openers = findOpeners(document.getElementById("deep")!, document, shown);
    expect(openers.map(controlName)).toEqual(["Manage Notes", "Advanced"]);
  });

  it("is listed with the control, by the one to click first", () => {
    page(nested);
    const reset = listControls(document, shown).find((c) => c.name === "Reset");
    expect(reset).toEqual({ name: "Reset", area: "Notes", shown: false, opener: "Manage Notes" });
  });
});

describe("one of several controls alike", () => {
  const trials = `
    <section data-toc="Failed Trials">
      <div data-tour-skip>
        <a href="#" id="t3" data-tour="Trial" data-tour-kind="trial" data-tour-key="3">003</a>
        <a href="#" id="t7" data-tour="Trial" data-tour-kind="trial" data-tour-key="7">007</a>
      </div>
    </section>
  `;

  it("is found by its ID, in a list that is not read otherwise too", () => {
    page(trials);
    expect(listControls(document, shown)).toEqual([]);
    expect(findControl({ name: "Trial", area: "Failed Trials", id: "7" }, document, shown)?.id).toBe("t7");
  });

  it("is that one or none, never another", () => {
    page(trials);
    expect(findControl({ name: "Trial", area: "Failed Trials", id: "9" }, document, shown)).toBeNull();
    expect(findControl({ name: "Trial", area: "Error Trials", id: "7" }, document, shown)).toBeNull();
  });

  it("takes the ID from the box around it", () => {
    page(`
      <div data-tour-kind="signal" data-tour-key="a"><button id="a" aria-label="Move signal left"></button></div>
      <div data-tour-kind="signal" data-tour-key="b">
        <button id="b" aria-label="Move signal left"></button>
        <button aria-label="Remove b" data-tour-item="Remove"></button>
      </div>
    `);
    expect(findControl({ name: "Move signal left", area: "", id: "b" }, document, shown)?.id).toBe("b");
    // one named after its item needs no ID
    expect(listControls(document, shown)).toEqual([
      { name: "Move signal left", area: "", shown: true, kind: "signal" },
      { name: "Remove b", area: "", shown: true },
    ]);
  });
});

describe("an entry of a control", () => {
  const page_ = `
    <section data-toc="Animation">
      <div data-tour="Speed"><button id="two">2x</button><button id="four">4x</button></div>
      <button data-tour="Choose video">front.mp4</button>
      <div data-hidden data-tour-skip data-tour-list="Choose video">
        <button id="side">side.mp4</button>
        <label id="named" data-tour-key="Controller">Controller 12</label>
      </div>
    </section>
  `;
  const entry = (name: string, id: string) => findControl({ name, area: "Animation", id }, document, shown)?.id;

  it("goes by its words or its key, in the control's box or in a list that belongs to it", () => {
    page(page_);
    expect(entry("Speed", "4X")).toBe("four");
    expect(entry("Choose video", "side.mp4")).toBe("side");
    expect(entry("Choose video", "controller")).toBe("named");
    expect(entry("Speed", "side.mp4")).toBeUndefined();
  });

  it("is reached by pressing the control its list belongs to", () => {
    page(page_);
    const openers = findOpeners(document.getElementById("side")!, document, shown);
    expect(openers.map(controlName)).toEqual(["Choose video"]);
  });
});

describe("finding a step's control", () => {
  it("takes the one that can be seen, whatever the case of its name", () => {
    page('<div data-hidden><button id="a" title="Edit"></button></div><button id="b" title="Edit"></button>');
    expect(findControl({ name: "edit", area: "" }, document, shown)?.id).toBe("b");
  });

  it("goes by the area too, and is null when there is none", () => {
    page('<section data-toc="Plot"><button id="a" title="Edit"></button></section>');
    expect(findControl({ name: "Edit", area: "Plot" }, document, shown)?.id).toBe("a");
    expect(findControl({ name: "Edit", area: "Logs" }, document, shown)).toBeNull();
  });
});
