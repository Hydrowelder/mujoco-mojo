import { readFileSync, readdirSync } from "fs";
import { resolve } from "path";
import { defineConfig, type Plugin } from "vite";
import tailwindcss from "@tailwindcss/vite";
import { viteStaticCopy } from "vite-plugin-static-copy";
import entries from "./entries.json" with { type: "json" };

// entries.json maps each built file name to its source. It is the one list
// shared by this build (below) and by shared.py's asset(), which points the
// templates at these sources instead of the built files while the dev server
// is in use (scripts/dev_dojo.sh).

// where the Dojo itself listens while the dev server fronts it
// (scripts/dev_dojo.sh sets this)
const DOJO_TARGET = process.env.DOJO_TARGET ?? "http://127.0.0.1:8000";

// how each Dojo path is proxied. the browser's own Host header is kept
// (changeOrigin is what Vite's string form of an entry turns on, and it
// rewrites Host to the Dojo's address): the Dojo builds absolute URLs from it,
// like the redirect from /monitor to /monitor/, and with Host rewritten that
// sent the browser off Vite to the Dojo's own port, which serves none of the
// sources
const toDojo = { target: DOJO_TARGET, changeOrigin: false };

// the Jinja templates are siblings of this ts/ directory, not descendants of
// it, so they sit outside Vite's module graph
const TEMPLATES_DIR = resolve(import.meta.dirname, "../..");

// a built file name's key in Rollup's `input`: JS entries are keyed by name
// without the extension (entryFileNames adds `.js` back), while main.css is
// keyed `main_css` since `main` is already taken by store.ts (see
// assetFileNames below).
function inputKey(file: string): string {
  return file.endsWith(".css")
    ? file.replace(/\.css$/, "_css")
    : file.replace(/\.js$/, "");
}

// Vite never notices a template edit on its own (see TEMPLATES_DIR), and the
// Alpine markup in them is half of any UI change. Once the folder is watched,
// Vite reloads the page whenever an .html file in it is saved, and Jinja
// re-reads the file on the next request by itself.
function watchTemplates(): Plugin {
  return {
    name: "dojo-watch-templates",
    apply: "serve",
    configureServer(server) {
      server.watcher.add(TEMPLATES_DIR);
    },
  };
}

// the file with LF line endings, which is how git keeps it. litegraph.js's npm build has CRLF
// on some lines, so a copy left as it is differs from the committed one on any checkout that
// has no `core.autocrlf` (CI's), and the check that `static/dist` is current fails on it
const withLf = (content: string): string => content.replace(/\r\n/g, "\n");

// colors LiteGraph writes into its drawing code instead of reading from its settings, which
// a light theme needs: a button widget's fill, the outline of a drag selection and of a link
function themeableLiteGraph(content: string): string {
  const patches: [RegExp, string][] = [
    [/(this\.highlighted_links\[link\.id\]\) \{\s*color = )"#FFF";/, "$1LiteGraph.LINK_HIGHLIGHT_COLOR;"],
    [/(ctx\.strokeStyle = )"rgba\(0,0,0,0\.5\)";(\s*ctx\.stroke\(\);\s*\}\s*ctx\.lineWidth = this\.connections_width)/, "$1LiteGraph.LINK_BORDER_COLOR;$2"],
    [/(ctx\.strokeStyle = outline_color;\s*ctx\.fillStyle = )"#222";/, "$1background_color;"],
    [/(ctx\.strokeStyle = )"#FFF";(\s*ctx\.strokeRect\(\s*this\.dragging_rectangle)/, "$1LiteGraph.NODE_BOX_OUTLINE_COLOR;$2"],
  ];
  return patches.reduce((text, [find, replacement]) => {
    if (!find.test(text)) throw new Error(`litegraph.js no longer has ${String(find)}`);
    return text.replace(find, replacement);
  }, withLf(content));
}

// the list Vite writes of the packages it bundled (build.license), which thirdPartyLicenses() reads
const BUNDLED_LICENSES = "bundled-licenses.json";

// packages whose code reaches dist/ without passing through the bundler, so Vite's list misses them
const UNBUNDLED = [
  "@fontsource-variable/roboto", // inlined into main.css as a data url
  "litegraph.js", // copied into vendored/
  "mathjax", // copied into vendored/
  "tailwindcss", // its base styles are in main.css
];

interface LicenseEntry {
  name: string;
  version: string;
  identifier?: string;
  text?: string;
}

function readPackageLicense(name: string): LicenseEntry {
  const dir = resolve(import.meta.dirname, "node_modules", name);
  const pkg = JSON.parse(readFileSync(resolve(dir, "package.json"), "utf-8")) as {
    version: string;
    license?: string;
  };
  // the same file names Vite looks for
  const file = readdirSync(dir).find((f) => /^(licen[cs]e|copying)/i.test(f));
  return {
    name,
    version: pkg.version,
    identifier: pkg.license,
    text: file && readFileSync(resolve(dir, file), "utf-8"),
  };
}

// a license text as lines of a code block nested in an admonition. trailing spaces are dropped
// so no whitespace hook rewrites the committed file and leaves it differing from a fresh build
function indentedText(text: string): string[] {
  return withLf(text)
    .trim()
    .split("\n")
    .map((line) => line.trimEnd())
    .map((line) => (line ? `    ${line}` : ""));
}

// a markdown table with every column padded to its widest cell, laid out as scripts/gen_cli_reference.py's _table
function markdownTable(headers: string[], rows: string[][]): string[] {
  const widths = headers.map((h, i) => Math.max(h.length, ...rows.map((r) => (r[i] ?? "").length)));
  const line = (cells: string[]): string => `| ${cells.map((c, i) => c.padEnd(widths[i] ?? 0)).join(" | ")} |`;
  return [line(headers), line(widths.map((w) => `:${"-".repeat(w - 1)}`)), ...rows.map(line)];
}

function licensesMarkdown(entries: LicenseEntry[]): string {
  const npm = (e: LicenseEntry): string => `https://www.npmjs.com/package/${e.name}/v/${e.version}`;
  const lines = [
    "## Third-party software",
    "",
    "The Dojo's web pages include the open-source packages below, whose code ships with Mojo in `mujoco_mojo/utils/layers/dojo/templates/static/dist/`. That folder also holds this list as `THIRD_PARTY_LICENSES.md`. Each package's npm page, linked from its name, has its source code.",
    "",
    ...markdownTable(
      ["Package", "Version", "License"],
      entries.map((e) => [`[${e.name}](${npm(e)})`, e.version, e.identifier ?? "-"]),
    ),
    "",
    "### License texts",
  ];
  for (const e of entries) {
    lines.push("", `??? quote "${e.name} ${e.version}"`, "");
    if (e.text) {
      lines.push("    ```text", ...indentedText(e.text), "    ```");
    } else {
      lines.push(`    The package ships no license text of its own. Its package.json names its license as ${e.identifier ?? "nothing"}.`);
    }
  }
  return lines.join("\n") + "\n";
}

// THIRD_PARTY_LICENSES.md in dist/: the name, version, license and license text of each package
// whose code ships there. it runs after Vite writes its list (order "post") and drops the list
// from the output, so only the markdown ships
function thirdPartyLicenses(): Plugin {
  return {
    name: "dojo-third-party-licenses",
    apply: "build",
    generateBundle: {
      order: "post",
      handler(_, bundle) {
        const list = bundle[BUNDLED_LICENSES];
        if (list?.type !== "asset") {
          throw new Error(`build.license wrote no ${BUNDLED_LICENSES}`);
        }
        delete bundle[BUNDLED_LICENSES];
        const source = typeof list.source === "string" ? list.source : new TextDecoder().decode(list.source);
        const key = (e: LicenseEntry): string => `${e.name}@${e.version}`;
        // a plain sort, not localeCompare, so the order is the same on every machine
        const entries = [...(JSON.parse(source) as LicenseEntry[]), ...UNBUNDLED.map(readPackageLicense)].sort(
          (a, b) => (key(a) < key(b) ? -1 : key(a) > key(b) ? 1 : 0),
        );
        this.emitFile({ type: "asset", fileName: "THIRD_PARTY_LICENSES.md", source: licensesMarkdown(entries) });
      },
    },
  };
}

// Dojo has no HTML entry points of its own (Jinja2 templates own the
// <script>/<link> tags and reference these outputs by fixed path), so every
// page bundle and the CSS bundle are listed explicitly as Rollup inputs
// rather than using Vite's default index.html-driven app mode.
export default defineConfig({
  // plotly.js's polar trace code (scatterpolar -> its d3 dependencies)
  // references the bare Node global `global` at module-eval time; browsers
  // have no such global, so without this it throws "global is not defined"
  // as soon as that chunk loads, before any chart is even drawn. The dev
  // server doesn't rewrite its pre-bundled dependencies this way; it defines
  // `global` at runtime instead, from the env module its client loads first
  // (hence base.html loading /@vite/client ahead of every other script).
  define: {
    global: "globalThis",
  },
  plugins: [
    tailwindcss(),
    // dist/ is served at /mojo-static/dist/. A lazy chunk's dependencies are
    // preloaded from the build's base, which is "/" by default, so each was
    // asked for at /assets/<name>.js, a 404 the browser logs as a blocked
    // module and which meant no preloading at all. The dev server keeps "/",
    // where the page loads the sources from Vite itself
    {
      name: "mojo-build-base",
      config: (_, { command }) =>
        command === "build" ? { base: "/mojo-static/dist/" } : {},
    },
    watchTemplates(),
    thirdPartyLicenses(),
    // litegraph.js's npm build is a bare global-assigning IIFE with no
    // module exports (verified: `(function(global) { var LiteGraph =
    // (global.LiteGraph = {...}) })(this)`), so it can't be bundled via
    // `import` the way the other libraries are -- it's copied as-is into
    // the build output and loaded via a classic <script> tag instead, same
    // as it was vendored before, just npm-managed for version tracking now.
    viteStaticCopy({
      targets: [
        {
          src: "node_modules/litegraph.js/build/litegraph.js",
          dest: "vendored",
          rename: { stripBase: true },
          transform: themeableLiteGraph,
        },
        {
          src: "node_modules/litegraph.js/css/litegraph.css",
          dest: "vendored",
          rename: { stripBase: true },
        },
        // self-contained (its glyphs are inside it), so math needs no other request
        {
          src: "node_modules/mathjax/es5/tex-svg.js",
          dest: "vendored",
          rename: { stripBase: true, name: "mathjax-tex-svg.js" },
        },
        // marks static/dist/ as a package for hatchling's wheel build to
        // pick up, matching static/__init__.py and static/vendored/__init__.py
        {
          src: "static-pkg/__init__.py",
          dest: ".",
          rename: { stripBase: true },
        },
      ],
    }),
  ],
  resolve: {
    alias: {
      // plotly.js's registry.js has an unconditional-at-parse-time (but
      // dead at runtime for us) `require("maplibre-gl/dist/maplibre-gl.css")`
      // reached only when registering a "map" (mapbox/maplibre) trace type
      // -- Dojo only registers bar/scatter/scatterpolar (see lib/plotly.ts),
      // so that branch never actually runs, but Vite's static analysis
      // still bundled the 70kB CSS file into the build. Aliased to an inert
      // module so it costs nothing instead.
      "maplibre-gl/dist/maplibre-gl.css": resolve(import.meta.dirname, "src/lib/empty.ts"),
    },
  },
  // `npm run dev` (via scripts/dev_dojo.sh): the browser talks to this server,
  // which serves the TypeScript sources straight from src/ (the templates
  // point at them when MOJO_DOJO_DEV is set, see shared.py) and proxies every
  // path the Dojo owns through to it, so nothing needs building to test an
  // edit. The built dist/ is only what ships.
  server: {
    port: 5173,
    // dist/ is rebuilt by `npm run build` and must not trigger a reload, and
    // the __pycache__ folders are churn from the Dojo itself.
    watch: { ignored: ["**/static/dist/**", "**/__pycache__/**"] },
    proxy: {
      // the Dojo's root, which redirects to /monitor
      "^/$": toDojo,
      "/monitor": toDojo,
      "/mosaic": toDojo,
      "/morph": toDojo,
      "/settings": toDojo,
      "/search-offer": toDojo,
      "/sensai": toDojo,
      "/changelog": toDojo,
      "/mojo-static": toDojo,
      // the well-known paths browsers probe directly (see main.py)
      "/favicon.ico": toDojo,
      "/apple-touch-icon.png": toDojo,
      "/favicon-32x32.png": toDojo,
      "/favicon-16x16.png": toDojo,
      // the Optuna dashboard (morph.py) is mounted at the Dojo's root
      "/dashboard": toDojo,
      "/api": toDojo,
      "/static": toDojo,
    },
  },
  optimizeDeps: {
    // with no index.html there is nothing for Vite to crawl for the
    // dependencies to pre-bundle, so it would discover each one as the page
    // first imports it and reload the page every time it found another. Naming
    // the entries up front lets it find them all at startup.
    entries: Object.values(entries).filter((src) => src.endsWith(".ts")),
  },
  build: {
    outDir: resolve(import.meta.dirname, "../dist"),
    // the fonts of styles/fonts.css are inlined into main.css as data URLs, at
    // any size. dist/ is served at /mojo-static/dist/, not at the site's root
    // where Vite writes a CSS url() by default, so a font file there would be a
    // 404, and the cure for that (a relative base, or renderBuiltUrl) changes
    // how Vite resolves the preload hints of every JS chunk too. inlined, a
    // font needs no URL, and it is there when the CSS is, so the text is never
    // drawn in one font and then swapped to another
    assetsInlineLimit: (file) => (file.endsWith(".woff2") ? true : undefined),
    emptyOutDir: true,
    license: { fileName: BUNDLED_LICENSES },
    sourcemap: true,
    target: "es2020",
    rollupOptions: {
      input: Object.fromEntries(
        Object.entries(entries).map(([file, src]) => [
          inputKey(file),
          resolve(import.meta.dirname, src),
        ]),
      ),
      output: {
        // fixed, non-hashed names for every entry: templates reference
        // these paths directly (no manifest-based resolution), same
        // convention flask-website's own Vite setup uses.
        entryFileNames: "[name].js",
        // same reasoning extended to shared/vendor chunks (plotly, and
        // whatever else Rollup splits out across entries): static/dist/ is
        // committed to git (see CLAUDE.md), so a content hash here doesn't
        // just bust CDN caches the way it would on a normal deployed site --
        // it renames a multi-hundred-KB file on essentially every build,
        // even ones that never touch that chunk's actual code, because the
        // hash also shifts whenever the shared-chunk graph or build config
        // changes elsewhere. A stable name means git only sees a real diff
        // when the chunk's own output actually changes.
        chunkFileNames: "assets/[name].js",
        // the CSS entry's input key can't just be "main" (the store.ts JS
        // entry already claims that key in `input` above), so it's keyed
        // "main_css" and renamed back to main.css here.
        assetFileNames: (asset) =>
          asset.name === "main_css.css" ? "main.css" : "[name][extname]",
      },
    },
  },
});
