// mermaid, fetched from the jsDelivr CDN the first time there is a diagram to draw. it is several megabytes and only
// draws diagrams, which show as their source without it

import { cdnScript } from "../loading/cdn";
import { fetchedOnce } from "../loading/fetched-once";

// to move to another version, change both: the hash is `sha384-` and then
// `openssl dgst -sha384 -binary mermaid.min.js | openssl base64 -A` of the file at the new address
export const MERMAID_SCRIPT = "https://cdn.jsdelivr.net/npm/mermaid@12.4.1/dist/mermaid.min.js";
export const MERMAID_INTEGRITY = "sha384-z0cuOi4jvuyyFKlaE/uufTDT1IuX+FasUgwIYWcQpTQbzihEruzZs4waB7YMxREO";

const script = cdnScript(MERMAID_SCRIPT, MERMAID_INTEGRITY);

export const loadMermaid = fetchedOnce(() => script.add());

// whether diagrams can be drawn
export async function canDrawDiagrams(): Promise<boolean> {
  if (window.mermaid) return true;
  try {
    await script.reach();
    return true;
  } catch {
    return false;
  }
}
