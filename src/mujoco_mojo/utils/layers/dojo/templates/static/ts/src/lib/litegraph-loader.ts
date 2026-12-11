// LiteGraph, the Signal Lab's node editor, fetched the first time the lab opens and not with the trial viewer: it is
// the largest file the page would load, and most visits never open the lab. its npm build assigns a global and has
// no module exports, so it is added as a classic <script>, from where vite.config.ts copies it

import { added } from "./add-element";
import { fetchedOnce } from "./fetched-once";

export const LITEGRAPH_SCRIPT = "/mojo-static/dist/vendored/litegraph.js";
export const LITEGRAPH_STYLE = "/mojo-static/dist/vendored/litegraph.css";

// the script and its stylesheet, once. a failure (the page went offline) takes both tags off again, so the next
// call adds them afresh rather than leaving a stylesheet with no script
export const loadLiteGraph = fetchedOnce(async () => {
  const style = Object.assign(document.createElement("link"), { rel: "stylesheet", href: LITEGRAPH_STYLE });
  const script = Object.assign(document.createElement("script"), { src: LITEGRAPH_SCRIPT });
  try {
    await Promise.all([added(style, LITEGRAPH_STYLE), added(script, LITEGRAPH_SCRIPT)]);
  } catch (error) {
    style.remove();
    script.remove();
    throw error;
  }
});
