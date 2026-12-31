// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// lints the tailwind classes of the jinja templates and of `@apply` in the stylesheets, as the editor's tailwind
// extension does. run by `npm run lint:tailwind` from the repo root, since eslint skips files outside the folder
// it runs in, and the templates and stylesheets are in different trees.

import css from "@eslint/css";
import htmlParser from "@html-eslint/parser";
import tailwind from "eslint-plugin-better-tailwindcss";
import { defineConfig } from "eslint/config";
import { tailwind4 } from "tailwind-csstree";

export default defineConfig({
  plugins: { css, "better-tailwindcss": tailwind },
  // tailwindcss is looked up from here, not from the templates folder
  settings: { "better-tailwindcss": { cwd: import.meta.dirname, entryPoint: "src/styles/main.css" } },
  rules: {
    // one class written another way, as the editor suggests. it does not merge two classes into one. name no class in
    // this file, since tailwind reads it and would generate it
    "better-tailwindcss/enforce-canonical-classes": ["error", { collapse: false, logical: false }],
    "better-tailwindcss/no-conflicting-classes": "error",
    "better-tailwindcss/no-duplicate-classes": "error",
    // the order tailwind's own prettier plugin sorts into, applied by `npm run format`
    "better-tailwindcss/enforce-consistent-class-order": ["error", { order: "official" }],
  },
}, {
  files: ["**/*.html"],
  languageOptions: {
    parser: htmlParser,
    // keeps jinja's tags out of the class names, so that sorting cannot move a class across one. comments are not
    // listed, since the parser then rejects one that mentions `{{`
    parserOptions: { templateEngineSyntax: { "{{": "}}", "{%": "%}" } },
  },
}, {
  files: ["**/*.css"],
  language: "css/css",
  languageOptions: { customSyntax: tailwind4, tolerant: true },
});
