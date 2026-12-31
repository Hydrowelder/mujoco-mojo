// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { resolve } from "path";
import { readFileSync } from "fs";
import { defineConfig } from "vite";
import tailwindcss from "@tailwindcss/vite";

// GRAVITY for the docs site (src/gravity.ts): `gravity.js` and `gravity.css` in docs/javascripts/gravity/, committed
// like static/dist. a build of its own, since the site has none of the Dojo's shared chunks

// canvas-confetti ships in it, and its license asks to travel with every copy
const license = readFileSync(resolve(import.meta.dirname, "node_modules/canvas-confetti/LICENSE"), "utf-8").trim();

export default defineConfig({
  plugins: [tailwindcss()],
  build: {
    outDir: resolve(import.meta.dirname, "../docs/javascripts/gravity"),
    emptyOutDir: true,
    target: "es2020",
    rolldownOptions: { output: { postBanner: `/*! includes canvas-confetti\n\n${license}\n*/` } },
    lib: {
      entry: resolve(import.meta.dirname, "src/gravity.ts"),
      formats: ["iife"],
      name: "mojoGravity",
      fileName: () => "gravity.js",
      cssFileName: "gravity",
    },
  },
});
