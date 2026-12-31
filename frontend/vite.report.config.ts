// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { resolve } from "path";
import { defineConfig } from "vite";
import tailwindcss from "@tailwindcss/vite";

// the runtime report's script and stylesheet (src/report.ts, which imports styles/report.css): `report.js` and
// `report.css` in dist/, which utils/report_html.py inlines into one page. a build of its own, run after
// vite.config.ts by `npm run build`, because the pages' bundles share chunks with each other that a file pasted
// into a page could not import, and this one has to stand alone
export default defineConfig({
  plugins: [tailwindcss()],
  build: {
    outDir: resolve(import.meta.dirname, "../src/mujoco_mojo/utils/layers/dojo/templates/static/dist"),
    // the pages' build has just written dist/, and this adds to it
    emptyOutDir: false,
    // as in vite.config.ts: the font is inlined into the stylesheet, since the page has no other file to take it from
    assetsInlineLimit: (file) => (file.endsWith(".woff2") ? true : undefined),
    target: "es2020",
    lib: {
      entry: resolve(import.meta.dirname, "src/report.ts"),
      // a script that runs where it is pasted, with nothing to import
      formats: ["iife"],
      name: "mojoReport",
      fileName: () => "report.js",
      cssFileName: "report",
    },
  },
});
