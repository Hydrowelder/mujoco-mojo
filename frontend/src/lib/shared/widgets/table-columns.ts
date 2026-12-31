// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the columns of a data table (styles/main.css, "Data tables"): each is resized by dragging the right
// edge of its header and fitted to its contents by a double click, and the widths are kept for next
// time. registered by store.ts as `x-columns="<saved name>"`. on a header cell:
//   data-col    names the column
//   data-width  its starting width
//   data-fill   takes what is left (else the last column does), down to its data-width
//   data-fixed  cannot be resized

export const MIN_COL_PX = 56;
// what the filling column keeps before the table scrolls sideways instead
export const MIN_FILL_PX = 160;

export function widthsKey(name: string): string {
  return `mojo-columns-${name}`;
}

// the saved widths, leaving out whatever cannot be one
export function readWidths(raw: string | null): Record<string, number> {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw ?? "{}");
  } catch {
    return {};
  }
  if (typeof parsed !== "object" || parsed === null) return {};
  return Object.fromEntries(
    Object.entries(parsed).filter(
      (entry): entry is [string, number] => typeof entry[1] === "number" && entry[1] >= MIN_COL_PX,
    ),
  );
}

export function draggedWidth(start: number, dx: number): number {
  return Math.max(MIN_COL_PX, start + dx);
}

const HANDLE = "col-handle";

// the first header row's cells. by selector, since happy-dom gives a `thead` no `rows`
const headersOf = (table: HTMLTableElement): HTMLElement[] =>
  Array.from(table.querySelector("thead > tr")?.children ?? []) as HTMLElement[];

const columnId = (header: HTMLElement, index: number): string => header.dataset["col"] ?? String(index);

// a column can be hidden by a breakpoint or a condition, and then takes no room
const isShown = (header: HTMLElement): boolean => getComputedStyle(header).display !== "none";

// the width the browser would give a column to show the widest thing in it
function fittedWidth(table: HTMLTableElement, header: HTMLElement): number {
  const { tableLayout, width, minWidth } = table.style;
  const headerWidth = header.style.width;
  Object.assign(table.style, { tableLayout: "auto", width: "max-content", minWidth: "0px" });
  // "auto" and not "", which would let a width class on the header count
  header.style.width = "auto";
  const fitted = header.offsetWidth;
  Object.assign(table.style, { tableLayout, width, minWidth });
  header.style.width = headerWidth;
  return Math.max(MIN_COL_PX, fitted);
}

export function installColumns(table: HTMLTableElement, name: string, cleanup: (undo: () => void) => void): void {
  const headers = headersOf(table);
  const fill = headers.find((header) => header.dataset["fill"] !== undefined) ?? headers.at(-1);
  const sized = headers
    .map((header, i) => ({ header, id: columnId(header, i) }))
    .filter(({ header }) => header !== fill);
  const starting = Object.fromEntries(
    sized.flatMap(({ header, id }) => {
      const width = Number(header.dataset["width"]);
      return width > 0 ? [[id, width]] : [];
    }),
  );
  const widths: Record<string, number> = {
    ...starting,
    ...(name ? readWidths(localStorage.getItem(widthsKey(name))) : {}),
  };

  // with no widths the browser sizes the columns to their contents, which holds until one is dragged
  const apply = () => {
    if (Object.keys(widths).length === 0) return;
    let total = 0;
    for (const { header, id } of sized) {
      const width = widths[id];
      if (width === undefined) continue;
      header.style.width = `${width}px`;
      if (isShown(header)) total += width;
    }
    table.style.tableLayout = "fixed";
    table.style.minWidth = `${total + (Number(fill?.dataset["width"]) || MIN_FILL_PX)}px`;
  };

  // pins every column at the width it has now, so that changing one leaves the others alone
  const freeze = () => {
    for (const { header, id } of sized) {
      if (header.offsetWidth > 0) widths[id] ??= header.offsetWidth;
    }
  };

  const save = () => {
    if (!name) return;
    try {
      localStorage.setItem(widthsKey(name), JSON.stringify(widths));
    } catch {
      // the widths then last until the page is left
    }
  };

  const resizable = sized.filter(({ header }) => header.dataset["fixed"] === undefined);
  const handles = resizable.map(({ header, id }) => {
    const handle = document.createElement("span");
    handle.className = HANDLE;
    handle.setAttribute("aria-hidden", "true");
    handle.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      event.preventDefault();
      freeze();
      apply();
      const startX = event.clientX;
      const startWidth = widths[id] ?? header.offsetWidth;
      // a table drawn scaled, as on a zoomed canvas, takes the pointer's travel in its own pixels
      const seen = header.getBoundingClientRect().width;
      const scale = seen && header.offsetWidth ? seen / header.offsetWidth : 1;
      const move = (moved: PointerEvent) => {
        widths[id] = draggedWidth(startWidth, (moved.clientX - startX) / scale);
        apply();
      };
      const up = () => {
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", up);
        save();
      };
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", up);
    });
    handle.addEventListener("dblclick", () => {
      freeze();
      widths[id] = fittedWidth(table, header);
      apply();
      save();
    });
    header.append(handle);
    return handle;
  });

  apply();
  cleanup(() => handles.forEach((handle) => handle.remove()));
}

// the tables of rendered markdown. their widths are not kept, since the next one has other columns, unless `nameOf`
// gives the table a name to keep them under
export function installTables(container: Element, nameOf: (table: HTMLTableElement) => string = () => ""): void {
  for (const table of container.querySelectorAll<HTMLTableElement>("table.data-table:not([data-columns])")) {
    table.setAttribute("data-columns", "");
    installColumns(table, nameOf(table), () => {});
  }
}

// a table known by the words of its headings, which stay while its rows change
export const headingName = (table: HTMLTableElement): string =>
  `note:${headersOf(table)
    .map((header) => header.textContent.trim())
    .join("|")}`;
