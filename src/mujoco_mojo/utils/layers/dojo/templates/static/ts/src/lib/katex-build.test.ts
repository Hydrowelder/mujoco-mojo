import { existsSync, readFileSync, readdirSync } from "node:fs";
import { resolve } from "node:path";

import { describe, expect, it } from "vitest";

// what the committed build holds of KaTeX. it is asked for MathML only, which the browser draws with its own math fonts, so
// the package carries KaTeX's script and nothing else of it: its fonts and its stylesheet were three quarters of its size
const dist = resolve(import.meta.dirname, "../../../dist");
const config = readFileSync(resolve(import.meta.dirname, "../../vite.config.ts"), "utf-8");
const pageScript = readFileSync(resolve(dist, "sensai.js"), "utf-8");
const scripts = [dist, resolve(dist, "assets")].flatMap((folder) =>
  readdirSync(folder)
    .filter((name) => name.endsWith(".js"))
    .map((name) => resolve(folder, name)),
);
// what SensAI and the Mosaic both typeset with, found by what it does since the build names the scripts they share
const mathScript =
  scripts.map((script) => readFileSync(script, "utf-8")).find((text) => /import\(`\.\/katex\.js`\)/.test(text)) ?? "";

describe("the built KaTeX, which the Dojo serves from /mojo-static/dist/", () => {
  it("is one script, fetched when there is math to show and not with the page", () => {
    expect(existsSync(resolve(dist, "assets/katex.js"))).toBe(true);
    // the math script reaches it through a dynamic import, which is what makes it lazy
    expect(mathScript).toMatch(/import\(`\.\/katex\.js`\)/);
    expect(mathScript).not.toMatch(/from\s*[`"']\.\/katex\.js/);
    // and none of the other bundles hold it, whatever the build named the ones they share
    expect(scripts.length).toBeGreaterThan(10);
    for (const script of scripts) {
      if (script.endsWith("katex.js")) continue;
      expect(readFileSync(script, "utf-8"), script).not.toContain("KaTeX parse error");
    }
  });

  it("brings no fonts with it", () => {
    expect(readdirSync(dist).filter((name) => /katex/i.test(name))).toEqual([]);
    expect(readdirSync(dist).filter((name) => /\.(woff2?|ttf|otf|eot)$/i.test(name))).toEqual([]);
  });

  it("brings no stylesheet with it", () => {
    expect(existsSync(resolve(dist, "katex.css"))).toBe(false);
    expect(readdirSync(dist).filter((name) => /^katex.*\.css$/i.test(name))).toEqual([]);
    // neither script asks for one along with it, by name or among the files its lazy imports preload. vite's own
    // preload code mentions `.css`, and the math script can be the one that holds it
    for (const script of [pageScript, mathScript]) {
      expect(script).not.toMatch(/katex[\w.-]*\.css/i);
      const preloads = /__vite__mapDeps=.*?m\.f=\[([^\]]*)\]/.exec(script)?.[1] ?? "";
      expect(preloads).not.toMatch(/\.css|katex/i);
    }
    // and what every page loads has none of KaTeX's rules in it
    expect(readFileSync(resolve(dist, "main.css"), "utf-8")).not.toMatch(/\.katex/);
  });

  it("is run in a way that needs neither: MathML output is what the script is asked for", () => {
    const script = readFileSync(resolve(dist, "assets/katex.js"), "utf-8");
    const source = readFileSync(resolve(import.meta.dirname, "math.ts"), "utf-8");

    // KaTeX itself still holds the code for its HTML output, as it always does: what keeps it from
    // being used is the option the Dojo gives it, so that is what is checked
    expect(script).toContain("katex-html");
    expect(source).toMatch(/output:\s*"mathml"/);
  });
});

describe("the build's configuration", () => {
  it("has nothing in it for KaTeX: no plugin for its fonts, and no settings made for its stylesheet", () => {
    // a plugin for its fonts, or a setting for its stylesheet, would name it. the config does name a font file type now, for the Roboto the Dojo ships (see font-build.test.ts), so a font type is not what says it
    expect(config).not.toMatch(/katex/i);
  });

  it("is not told to build for a folder, which only the stylesheet and its fonts needed", () => {
    expect(config).not.toMatch(/^ {2}base:/m);
  });
});
