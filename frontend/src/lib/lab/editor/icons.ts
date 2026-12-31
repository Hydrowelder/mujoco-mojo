// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the drawings beside the items of the Lab's menus, as lines on a 24 by 24 field. one the canvas also has a button for
// (add, fit, format) is the button's own path, which icons.test.ts holds them to

export const ICONS = {
  add: "M12 4.5v15m7.5-7.5h-15",
  alignBottom: "M4 20h16M8 6v10M16 10v6",
  alignLeft: "M4 4v16M8 8h10M8 16h6",
  alignRight: "M20 4v16M6 8h10M10 16h6",
  alignTop: "M4 4h16M8 8v10M16 8v6",
  bypass: "M3 16h4a5 5 0 0 1 10 0h4M18 13l3 3-3 3",
  collapse: "M6 15l6-6 6 6",
  copy: "M9 9h11v11H9zM5 15H4V4h11v1",
  clone: "M9 9h11v11H9zM5 15H4V4h11v1M14.500 12v5M12 14.500h5",
  disconnect: "M10 7l1-1a4.200 4.200 0 0 1 6 6l-1 1M14 17l-1 1a4.200 4.200 0 0 1-6-6l1-1M4 4l16 16",
  edit: "M14 3H6v18h12V7zM14 3v4h4M9 12h6M9 16h6",
  expand: "M6 9l6 6 6-6",
  extract: "M14 4h6v6M20 4l-9 9M18 14v6H4V6h6",
  fit: "M4 8V4m0 0h4M4 4l5 5m11-1V4m0 0h-4m4 0l-5 5M4 16v4m0 0h4m-4 0l5-5m11 5l-5-5m5 5v-4m0 4h-4",
  font: "M4 19l6-14 6 14M6.500 14h7M17 19v-7M20 19v-7M17 15h3",
  format: "M3 6h18M3 12h18M3 18h18M17 3l4 3-4 3",
  frame: "M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4M10 4h4M10 20h4M4 10v4M20 10v4",
  grid: "M3 9h18M3 15h18M9 3v18M15 3v18",
  group: "M3 3h18v18H3zM7 7h4v4H7zM13 13h4v4h-4z",
  map: "M9 4l6 2 6-2v14l-6 2-6-2-6 2V6zM9 4v14M15 6v14",
  paste: "M9 5H6v16h12V5h-3M9 3h6v4H9z",
  pin: "M9 3h6l-1 6 3 4H7l3-4zM12 13v8",
  remove: "M4 7h16M10 11v6M14 11v6M6 7l1 14h10l1-14M9 7V4h6v3",
  rename: "M4 20h4L19 9l-4-4L4 16zM13 7l4 4",
  resize: "M14 4h6v6M20 4l-7 7M10 20H4v-6M4 20l7-7",
  selectAll: "M4 4h16v16H4zM8 12l3 3 5-6",
  shape: "M4 13h7v7H4zM17 13a3.500 3.500 0 1 0 0.010 0zM12 3l4 7H8z",
  ungroup: "M3 3h8v8H3zM13 13h8v8h-8z",
  unpin: "M9 3h6l-1 6 3 4H7l3-4zM12 13v8M4 4l16 16",
} as const;

export type IconName = keyof typeof ICONS;

// drawn afresh for each menu, since an element can be in one place only
export const icon = (name: IconName) => (): SVGElement => {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "lab-menu-icon");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.dataset["icon"] = name;
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", ICONS[name]);
  svg.append(path);
  return svg;
};
