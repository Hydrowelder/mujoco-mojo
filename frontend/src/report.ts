// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the runtime report's page (utils/report_html.py inlines this and styles/report.css into one file). the report is
// markdown rendered to plain HTML, which reads fine as it is, and this dresses it as the Dojo draws the same things:
// each section is an expander, the progress bar is the Monitor's, and the trial numbers are the trial badges.
//
// its own build (vite.report.config.ts), since the pages' bundles share chunks that one inlined file could not import.
// the class names below are the Dojo's own, written as partials/_expander.html and monitor.html write them, and
// styles/report.css scans this file for them

import { outcomeGradient } from "./lib/monitor/stats";
import { themeColor } from "./lib/shell/theme-colors";
import "./styles/report.css";

// the icon the Dojo draws before each heading of the same meaning (monitor.html, mosaic.html and the trial viewer's
// sections), keyed by the report's own section names
const SECTION_ICONS: Record<string, string> = {
  "Job Summary": "M3 9a1 1 0 011-1h16a1 1 0 011 1v6a1 1 0 01-1 1H4a1 1 0 01-1-1V9zM6 12h8",
  "Run Times": "M12 8v4l3 3M21 12a9 9 0 11-18 0 9 9 0 0118 0z",
  Requirements:
    "M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2m-6 9l2 2 4-4",
  "Recorded Metrics": "M3 3v18h18M7 17v-4M11 17V9M15 17v-6M19 17V7",
  "Failed Trials": "M6 18L18 6M6 6l12 12",
  "Errored Trials":
    "M12 9v4m0 4h.01M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z",
};

// which badge each list of trials is drawn with
const TRIAL_BADGES: Record<string, string> = { "Failed Trials": "badge-failure", "Errored Trials": "badge-error" };

const SVG = "http://www.w3.org/2000/svg";

function icon(path: string, classes: string, strokeWidth: string): SVGSVGElement {
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("class", classes);
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", strokeWidth);
  svg.setAttribute("viewBox", "0 0 24 24");
  const d = document.createElementNS(SVG, "path");
  d.setAttribute("stroke-linecap", "round");
  d.setAttribute("stroke-linejoin", "round");
  d.setAttribute("d", path);
  svg.append(d);
  return svg;
}

function el(tag: string, classes: string): HTMLElement {
  const node = document.createElement(tag);
  node.className = classes;
  return node;
}

// a heading and what follows it, as partials/_expander.html's `collapsible` draws them
function expander(heading: HTMLElement, title: string): HTMLElement {
  const section = el("section", "expander-section");
  heading.before(section);

  const button = el("button", "expander-header text-xl text-accent-500 tracking-tight hover:text-accent-400");
  button.setAttribute("type", "button");
  button.setAttribute("aria-expanded", "true");
  const label = el("span", "flex items-center gap-2");
  const chevron = icon("M19 9l-7 7-7-7", "expander-chevron", "2.5");
  label.append(chevron);
  const path = SECTION_ICONS[title];
  if (path) label.append(icon(path, "w-6 h-6 shrink-0 pointer-events-none", "2.5"));
  label.append(title);
  button.append(label);
  heading.replaceChildren(button);

  const wrap = el("div", "expander-body-wrap expander-spill expander-open");
  const clip = el("div", "expander-body");
  const body = el("div", "pt-4 space-y-4");
  clip.append(body);
  wrap.append(clip);
  section.append(heading, wrap);

  button.addEventListener("click", () => {
    const open = !wrap.classList.contains("expander-open");
    wrap.classList.toggle("expander-open", open);
    chevron.classList.toggle("-rotate-90", !open);
    button.setAttribute("aria-expanded", String(open));
  });
  return body;
}

// every `##` heading and what follows it up to the next heading or rule becomes one section. the markdown's own rules
// between sections are dropped, since the sections are spaced from each other
function sectionize(root: HTMLElement): Map<string, HTMLElement> {
  const bodies = new Map<string, HTMLElement>();
  let body: HTMLElement | null = null;
  for (const child of [...root.children]) {
    if (child instanceof HTMLHeadingElement && child.tagName === "H2") {
      // the markdown names a section with an emoji, which the icon takes the place of
      const title = (child.textContent ?? "").replace(/^[^\p{L}\p{N}]+/u, "").trim();
      body = expander(child, title);
      bodies.set(title, body);
    } else if (child.tagName === "HR") {
      child.remove();
      body = null;
    } else if (body) {
      body.append(child);
    }
  }
  return bodies;
}

// a `<progress>` the markdown wrote becomes a bar that fills in as the Monitor's does. the one that is not in a table
// is the job's own, which is drawn as the Monitor draws it, in the colors of the outcomes it holds
function drawProgress(progress: HTMLProgressElement): void {
  const share = progress.max > 0 ? Math.min(progress.value / progress.max, 1) : 0;
  const inTable = progress.closest("td") !== null;

  const track = el(
    "span",
    inTable
      ? "inline-block w-32 h-2 ml-2 rounded-full bg-track overflow-hidden align-middle"
      : "block w-full bg-surface rounded-full h-8 overflow-hidden border border-line shadow-md transition-all duration-300 hover:scale-[1.02] hover:shadow-lg cursor-default",
  );
  const fill = el(
    "span",
    inTable
      ? "block h-full rounded-full transition-all duration-500"
      : "block h-full transition-all duration-500 shadow-[0_0_20px_color-mix(in_srgb,var(--color-success-500)_25%,transparent)]",
  );
  const { success, failed, error } = progress.dataset;
  fill.style.background =
    success === undefined
      ? progress.style.accentColor || themeColor("accent-500")
      : outcomeGradient([
          { color: themeColor("success"), n: Number(success) },
          { color: themeColor("danger"), n: Number(failed) },
          { color: themeColor("warning"), n: Number(error) },
        ]);
  fill.style.width = "0%";
  track.append(fill);
  progress.replaceWith(track);
  // a frame later, so the bar grows from nothing to its share
  requestAnimationFrame(() => requestAnimationFrame(() => (fill.style.width = `${share * 100}%`)));
}

// a line of trial numbers is a row of the badges the Monitor and the Mosaic draw them with
function drawTrials(body: HTMLElement, badge: string): void {
  for (const line of body.querySelectorAll("p")) {
    const numbers = [...line.children];
    if (numbers.length === 0 || !numbers.every((child) => child.tagName === "CODE")) continue;
    line.className = "flex flex-wrap gap-3";
    line.replaceChildren(
      ...numbers.map((number) => {
        const chip = el("span", badge);
        chip.textContent = number.textContent;
        return chip;
      }),
    );
  }
}

function enhance(): void {
  const root = document.querySelector<HTMLElement>("main.report");
  if (!root) return;
  const bodies = sectionize(root);
  for (const progress of root.querySelectorAll("progress")) drawProgress(progress);
  for (const [title, badge] of Object.entries(TRIAL_BADGES)) {
    const body = bodies.get(title);
    if (body) drawTrials(body, badge);
  }
}

enhance();
