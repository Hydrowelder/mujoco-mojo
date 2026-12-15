import { readFileSync, readdirSync } from "node:fs";
import { resolve } from "node:path";

import { describe, expect, it } from "vitest";

// dist/ is served at /mojo-static/dist/, and Vite asks for a lazy chunk's dependencies from the build's base, which is "/" unless
// vite.config.ts says otherwise: each was a 404 at /assets/<name>.js that the browser logs as a blocked module, and nothing was preloaded
const dist = resolve(import.meta.dirname, "../../../dist");
const built = [dist, resolve(dist, "assets")].flatMap((dir) =>
  readdirSync(dir)
    .filter((name) => name.endsWith(".js"))
    .map((name) => readFileSync(resolve(dir, name), "utf-8")),
);

describe("the built preload helper", () => {
  it("is in the build, so the check below looks at something", () => {
    expect(built.some((source) => source.includes("modulepreload"))).toBe(true);
  });

  it("asks for a chunk's dependencies where the Dojo serves them", () => {
    const helpers = built.filter((source) => source.includes("modulepreload"));
    for (const source of helpers) {
      expect(source).toContain("`/mojo-static/dist/`+");
      expect(source).not.toMatch(/return`\/`\+\w/);
    }
  });
});
