// MathJax, which plotly needs to draw math (KaTeX makes no SVG), fetched the first time a plot has some. it is a
// classic <script> that vite.config.ts copies from its npm package, since it sets up its own global

import { added } from "./add-element";
import { fetchedOnce } from "./fetched-once";

export const MATHJAX_SCRIPT = "/mojo-static/dist/vendored/mathjax-tex-svg.js";

export const loadMathJax = fetchedOnce(async () => {
  // MathJax reads its settings from this global and then builds itself into it
  const settings = {
    // only plotly typesets: left on, MathJax would rewrite every `$` pair on the page
    startup: { typeset: false },
    // a shared plot carries someone else's titles and notes, so TeX cannot be allowed to load extensions,
    // which add links and styling
    tex: { packages: { "[-]": ["require", "autoload"] } },
  };
  window.MathJax = settings;
  const script = Object.assign(document.createElement("script"), { src: MATHJAX_SCRIPT });
  try {
    await added(script, MATHJAX_SCRIPT);
  } catch (error) {
    script.remove();
    // plotly would take the bare settings for an unsupported MathJax
    delete window.MathJax;
    throw error;
  }
  // the script has put MathJax itself where the settings were
  await window.MathJax?.startup?.promise;
});
