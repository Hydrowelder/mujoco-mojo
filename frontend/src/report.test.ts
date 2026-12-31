// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { beforeEach, describe, expect, it, vi } from "vitest";

// the page the renderer writes (utils/report_html.py), cut to what the script reads
const PAGE = `
<main class="report">
  <h1>Simulation Campaign Report</h1>
  <p>before the first section</p>
  <hr>
  <h2>Job Summary</h2>
  <blockquote><p>Progress <strong>50.0%</strong> <progress value="0.5" max="1" data-success="3" data-failed="1" data-error="0">50%</progress></p></blockquote>
  <div class="table-wrap card"><table><tr><td>Successes</td><td>3 <progress value="3" max="4" style="accent-color: #10b981;">3</progress></td></tr></table></div>
  <hr>
  <h2>❌ Failed Trials</h2>
  <p><strong>2</strong> trials</p>
  <p><code>00</code>, <code>03</code></p>
  <hr>
  <h2>⚠️ Errored Trials</h2>
  <p><code>05</code></p>
</main>`;

beforeEach(async () => {
  vi.resetModules();
  document.body.innerHTML = PAGE;
  // a frame later, as the browser would
  vi.stubGlobal("requestAnimationFrame", (run: FrameRequestCallback) => {
    run(0);
    return 0;
  });
  await import("./report");
});

const sections = () => [...document.querySelectorAll("section.expander-section")];

describe("the runtime report's script", () => {
  it("makes each `##` section an expander, and leaves what comes before the first alone", () => {
    expect(sections().map((s) => s.querySelector("h2")?.textContent)).toEqual([
      "Job Summary",
      "Failed Trials",
      "Errored Trials",
    ]);
    const root = document.querySelector("main.report")!;
    expect([...root.children].map((c) => c.tagName)).toEqual(["H1", "P", "SECTION", "SECTION", "SECTION"]);
  });

  it("drops the markdown's rules, since the sections are spaced", () => {
    expect(document.querySelector("hr")).toBeNull();
  });

  it("gives each heading the Dojo's header, with its chevron and icon, and the section's content in its body", () => {
    const [summary] = sections();
    const header = summary!.querySelector("button.expander-header");
    expect(header?.className).toContain("text-accent-500");
    expect(header?.querySelectorAll("svg")).toHaveLength(2);
    expect(header?.querySelector(".expander-chevron")).not.toBeNull();
    expect(summary!.querySelector(".expander-body-wrap .expander-body")?.textContent).toContain("Successes");
  });

  it("opens and closes a section like the Dojo's, with the classes its animation runs on", () => {
    const [summary] = sections();
    const button = summary!.querySelector("button")!;
    const wrap = summary!.querySelector(".expander-body-wrap")!;
    const chevron = summary!.querySelector(".expander-chevron")!;
    expect(wrap.classList.contains("expander-open")).toBe(true);

    button.click();
    expect(wrap.classList.contains("expander-open")).toBe(false);
    expect(chevron.classList.contains("-rotate-90")).toBe(true);
    expect(button.getAttribute("aria-expanded")).toBe("false");

    button.click();
    expect(wrap.classList.contains("expander-open")).toBe(true);
    expect(chevron.classList.contains("-rotate-90")).toBe(false);
  });

  it("draws the job's progress as the Monitor's bar, filled to its share", () => {
    expect(document.querySelector("progress")).toBeNull();
    const bar = document.querySelector("blockquote .rounded-full.h-8");
    expect(bar?.className).toContain("hover:scale-[1.02]");
    const fill = bar!.firstElementChild as HTMLElement;
    expect(fill.style.width).toBe("50%");
    // the gradient the Monitor draws from its counts, which three outcomes would make
    expect(fill.style.background).toContain("linear-gradient(to right");
  });

  it("draws a bar in a table smaller, in the color the markdown gave it", () => {
    const fill = document.querySelector("td .rounded-full > .rounded-full") as HTMLElement;
    expect(fill.style.width).toBe("75%");
    // a browser writes the color as rgb(), happy-dom keeps the hex
    expect(fill.style.background).toMatch(/#10b981|rgb\(16, 185, 129\)/i);
  });

  it("draws the trial numbers of a failed and an errored list as the Dojo's badges", () => {
    const [, failed, errored] = sections();
    expect([...failed!.querySelectorAll(".badge-failure")].map((b) => b.textContent)).toEqual(["00", "03"]);
    expect([...errored!.querySelectorAll(".badge-error")].map((b) => b.textContent)).toEqual(["05"]);
    // the count above them is not one of them
    expect(failed!.querySelectorAll("span.badge-failure")).toHaveLength(2);
    expect(failed!.querySelector("code")).toBeNull();
  });
});
