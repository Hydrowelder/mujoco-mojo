// LiteGraph, the Signal Lab's node editor, fetched the first time the lab opens and not with the trial viewer: it is
// the largest file the page would load, and most visits never open the lab. its npm build assigns a global and has
// no module exports, so it is added as a classic <script>, from where vite.config.ts copies it

import { fetchedOnce } from "./fetched-once";

export const LITEGRAPH_SCRIPT = "/mojo-static/dist/vendored/litegraph.js";
export const LITEGRAPH_STYLE = "/mojo-static/dist/vendored/litegraph.css";

// adds `element` to the page's head and settles once the browser has loaded or failed to load what it names
function added(element: HTMLScriptElement | HTMLLinkElement, url: string): Promise<void> {
  return new Promise((resolve, reject) => {
    element.addEventListener("load", () => resolve(), { once: true });
    element.addEventListener("error", () => reject(new Error(`could not load ${url}`)), { once: true });
    document.head.appendChild(element);
  });
}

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
