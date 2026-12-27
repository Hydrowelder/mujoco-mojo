// MathJax, which plotly needs to draw math (KaTeX makes no SVG), fetched from the jsDelivr CDN the first time there
// is some. it is 2 MB and only typesets math, which shows as typed without it

import { cdnScript } from "../../shared/loading/cdn";
import { fetchedOnce } from "../../shared/loading/fetched-once";

// to move to another version, change both, as in mermaid-loader.ts. this build holds its own glyphs
export const MATHJAX_SCRIPT = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js";
export const MATHJAX_INTEGRITY = "sha384-KKWa9jJ1MZvssLeOoXG6FiOAZfAgmzsIIfw8BXwI9+kYm0lPCbC6yTQPBC00F1/L";

const script = cdnScript(MATHJAX_SCRIPT, MATHJAX_INTEGRITY);

export const loadMathJax = fetchedOnce(async () => {
  // asked first, so a plot is not left waiting on a network that never answers
  await script.reach();
  // MathJax reads its settings from this global and then builds itself into it
  const settings = {
    // only plotly typesets: left on, MathJax would rewrite every `$` pair on the page
    startup: { typeset: false },
    // a shared plot carries someone else's titles and notes, so TeX cannot be allowed to load extensions,
    // which add links and styling
    tex: { packages: { "[-]": ["require", "autoload"] } },
  };
  window.MathJax = settings;
  try {
    await script.add();
  } catch (error) {
    // plotly would take the bare settings for an unsupported MathJax
    delete window.MathJax;
    throw error;
  }
  // the script has put MathJax itself where the settings were
  await window.MathJax?.startup?.promise;
});
