import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { describe, expect, it } from "vitest";

// what the committed build holds of the runtime report (styles/report.css and report.ts), which utils/report_html.py inlines into a
// page that has no other file to ask for, so anything either points at by url() or import would be missing from it
const dist = resolve(import.meta.dirname, "../../../dist");
const css = readFileSync(resolve(dist, "report.css"), "utf-8");
const js = readFileSync(resolve(dist, "report.js"), "utf-8");

describe("the built runtime report stylesheet", () => {
  it("holds the Dojo's tokens in both themes, so the report is drawn in the Dojo's colors", () => {
    expect(css).toContain("--color-accent-500:");
    expect(css).toContain("--color-surface:");
    expect(css).toMatch(/\.dark\{[^}]*--color-surface:/);
  });

  it("draws the elements markdown renders", () => {
    for (const selector of [".report h2", ".report table", ".report th", ".report .alert-warning", ".report details"]) {
      expect(css, selector).toContain(selector);
    }
    // the chip the Dojo's own rendered markdown uses (styles/markdown.css), not a copy of it
    expect(css).toMatch(/\.report code\{[^}]*font-family:var\(--font-mono\)/);
  });

  // nothing scans the page for classes, so one the script or the renderer uses and the Dojo's templates do not would be silently missing
  it("has every Dojo class the script and the renderer draw with", () => {
    for (const name of [
      "expander-header",
      "expander-chevron",
      "expander-body-wrap",
      "expander-open",
      "expander-section",
      "card",
      "badge-failure",
      "badge-error",
      "-rotate-90",
      "bg-track",
      "h-8",
      "w-32",
      "gap-3",
      "flex-wrap",
      "text-accent-500",
    ]) {
      expect(css, name).toContain(`.${name}`);
    }
    expect(css).toContain("hover\\:scale-\\[1\\.02\\]");
    expect(css).toContain("hover\\:text-accent-400");
  });

  it("carries the Dojo's font inside it, with no url that a page of its own could not follow", () => {
    expect(css.match(/@font-face\{[^}]*Roboto Variable/g) ?? []).toHaveLength(2);
    expect(css).not.toMatch(/url\((?!data:)/);
  });

  it("has no unresolved Tailwind directive left", () => {
    expect(css).not.toContain("@apply");
    expect(css).not.toContain("@theme");
  });
});

describe("the built runtime report script", () => {
  it("is one script that runs where it is pasted, with nothing to import", () => {
    expect(js.startsWith("(function(){")).toBe(true);
    expect(js).not.toMatch(/\bimport\b\s*[{("']/);
    expect(js).not.toContain("</script");
  });

  it("uses the Dojo's own gradient for the progress bar, not a copy of it", () => {
    expect(js).toContain("linear-gradient(to right");
  });
});
