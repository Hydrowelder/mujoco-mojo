// @vitest-environment happy-dom
import { foldedRanges } from "@codemirror/language";
import { afterEach, describe, expect, it } from "vitest";

import { foldAll, unfoldAll } from "./codemirror";
import { showScript } from "./code-view";

afterEach(() => {
  document.body.innerHTML = "";
});

const SCRIPT = ["def records(df):", "    tags = []", "    return [", "        1,", "    ]", ""].join("\n");

function shown(): { parent: HTMLElement; view: ReturnType<typeof showScript> } {
  const parent = document.createElement("div");
  document.body.appendChild(parent);
  return { parent, view: showScript(parent, SCRIPT) };
}

describe("showScript", () => {
  it("shows the script, read only", () => {
    const { view } = shown();

    expect(view.state.doc.toString()).toBe(SCRIPT);
    expect(view.state.readOnly).toBe(true);
    expect(view.contentDOM.getAttribute("contenteditable")).toBe("false");
  });

  it("can be focused, so the fold keys work", () => {
    expect(shown().view.contentDOM.getAttribute("tabindex")).toBe("0");
  });

  it("wraps a long line", () => {
    expect(shown().view.lineWrapping).toBe(true);
  });

  it("has line numbers and a gutter to fold with", () => {
    const { parent } = shown();

    expect(parent.querySelector(".cm-lineNumbers")).not.toBeNull();
    expect(parent.querySelector(".cm-foldGutter")).not.toBeNull();
  });

  it("folds its blocks by their indentation, and opens them again", () => {
    const { view } = shown();

    foldAll(view);
    expect(foldedRanges(view.state).size).toBeGreaterThan(0);

    unfoldAll(view);
    expect(foldedRanges(view.state).size).toBe(0);
  });

  it("colors Python through token classes", () => {
    const { parent } = shown();

    const classes = new Set([...parent.querySelectorAll(".cm-line [class]")].flatMap((el) => [...el.classList]));
    expect([...classes].some((c) => c.startsWith("tok-"))).toBe(true);
  });
});
