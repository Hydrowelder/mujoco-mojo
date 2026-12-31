// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";

import {
  draggedWidth,
  headingName,
  installColumns,
  installTables,
  MIN_COL_PX,
  MIN_FILL_PX,
  readWidths,
  widthsKey,
} from "./table-columns";

beforeEach(() => {
  localStorage.clear();
  document.body.innerHTML = "";
});

// happy-dom has no layout, so each header's width is stated
function makeTable(headers = '<th data-col="name">Name</th><th data-col="unit">Unit</th><th>Rest</th>'): HTMLTableElement {
  document.body.innerHTML = `<table><thead><tr>${headers}</tr></thead><tbody><tr><td>a</td><td>b</td><td>c</td></tr></tbody></table>`;
  const table = document.querySelector("table")!;
  for (const cell of table.querySelectorAll("th")) Object.defineProperty(cell, "offsetWidth", { value: 100, configurable: true });
  return table;
}

const header = (table: HTMLTableElement, i: number) => table.querySelectorAll("th")[i]!;
const handle = (table: HTMLTableElement, i: number) => header(table, i).querySelector<HTMLElement>(".col-handle");
const saved = () => readWidths(localStorage.getItem(widthsKey("t")));
const pointer = (type: string, clientX: number) => new PointerEvent(type, { clientX, button: 0, bubbles: true, cancelable: true });

function drag(table: HTMLTableElement, column: number, dx: number) {
  handle(table, column)!.dispatchEvent(pointer("pointerdown", 500));
  window.dispatchEvent(pointer("pointermove", 500 + dx));
  window.dispatchEvent(pointer("pointerup", 500 + dx));
}

describe("readWidths", () => {
  it("keeps only what can be a width", () => {
    expect(readWidths('{"a": 120, "b": "wide", "c": 3}')).toEqual({ a: 120 });
  });

  it.each([null, "not json", "7", "null"])("is empty for %s", (raw) => {
    expect(readWidths(raw)).toEqual({});
  });
});

describe("draggedWidth", () => {
  it("moves with the pointer, down to the narrowest a column can be", () => {
    expect(draggedWidth(100, 30)).toBe(130);
    expect(draggedWidth(100, -500)).toBe(MIN_COL_PX);
  });
});

describe("installColumns", () => {
  it("puts a handle on every column but the last, which takes what is left", () => {
    const table = makeTable();
    installColumns(table, "t", () => {});

    expect([0, 1, 2].map((i) => !!handle(table, i))).toEqual([true, true, false]);
  });

  it("leaves the browser to size a table nobody has resized", () => {
    const table = makeTable();
    installColumns(table, "t", () => {});

    expect(table.style.tableLayout).toBe("");
  });

  it("starts from the widths the headers give", () => {
    const table = makeTable('<th data-col="name" data-width="160">Name</th><th>Rest</th>');
    installColumns(table, "t", () => {});

    expect(header(table, 0).style.width).toBe("160px");
    expect(table.style.tableLayout).toBe("fixed");
    expect(table.style.minWidth).toBe(`${160 + MIN_FILL_PX}px`);
  });

  it("can fill with a column other than the last, and leave one at its width", () => {
    const table = makeTable('<th data-fill>Name</th><th data-col="stat">Stat</th><th data-width="40" data-fixed></th>');
    installColumns(table, "t", () => {});

    expect([0, 1, 2].map((i) => !!handle(table, i))).toEqual([false, true, false]);
    expect(header(table, 2).style.width).toBe("40px");
  });

  it("pins the others where they are as one is dragged, and saves them", () => {
    const table = makeTable();
    installColumns(table, "t", () => {});

    drag(table, 0, 40);

    expect(header(table, 0).style.width).toBe("140px");
    expect(header(table, 1).style.width).toBe("100px");
    expect(saved()).toEqual({ name: 140, unit: 100 });
  });

  it("puts the saved widths back", () => {
    localStorage.setItem(widthsKey("t"), '{"name": 222}');
    const table = makeTable();
    installColumns(table, "t", () => {});

    expect(header(table, 0).style.width).toBe("222px");
  });

  it("ignores any button but the left one", () => {
    const table = makeTable();
    installColumns(table, "t", () => {});

    handle(table, 0)!.dispatchEvent(new PointerEvent("pointerdown", { button: 2, clientX: 500 }));
    window.dispatchEvent(pointer("pointermove", 600));

    expect(table.style.tableLayout).toBe("");
  });

  it("fits a column to its contents on a double click", () => {
    const table = makeTable();
    installColumns(table, "t", () => {});
    // what the browser gives the column once the table is sized to its contents
    Object.defineProperty(header(table, 0), "offsetWidth", {
      get: () => (table.style.width === "max-content" ? 180 : 100),
    });

    handle(table, 0)!.dispatchEvent(new MouseEvent("dblclick"));

    expect(saved()["name"]).toBe(180);
    expect(header(table, 0).style.width).toBe("180px");
    expect(table.style.width).toBe("");
  });

  it("resizes the tables of rendered markdown once each, keeping no widths", () => {
    const table = makeTable();
    table.classList.add("data-table");

    installTables(document.body);
    installTables(document.body);
    drag(table, 0, 40);

    expect(table.querySelectorAll(".col-handle")).toHaveLength(2);
    expect(header(table, 0).style.width).toBe("140px");
    expect(localStorage.length).toBe(0);
  });

  it("keeps a rendered table's widths under its headings when asked", () => {
    const table = makeTable();
    table.classList.add("data-table");

    installTables(document.body, headingName);
    drag(table, 0, 40);

    expect(readWidths(localStorage.getItem(widthsKey("note:Name|Unit|Rest")))["name"]).toBe(140);
  });

  it("takes its handles away again", () => {
    const table = makeTable();
    let undo = () => {};
    installColumns(table, "t", (fn) => (undo = fn));

    undo();

    expect(table.querySelector(".col-handle")).toBeNull();
  });
});
