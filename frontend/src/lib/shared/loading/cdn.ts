// a script the Dojo takes from a CDN and does not ship, for something large that only draws what shows as typed
// without it. a copy the user has put in their library folder is taken instead

import { added } from "./add-element";
import { fetchedOnce } from "./fetched-once";

// how long to wait to hear that a file is there, and how long a no is taken for the answer
export const REACH_MS = 1500;
export const RETRY_MS = 30_000;

// asks for the file's headers only, so finding out costs no download
async function answers(address: string): Promise<void> {
  const found = await fetch(address, {
    method: "HEAD",
    cache: "no-store",
    referrerPolicy: "no-referrer",
    signal: AbortSignal.timeout(REACH_MS),
  });
  if (!found.ok) throw new Error(`${address} answered ${found.status}`);
}

async function append(src: string, integrity: string): Promise<void> {
  const script = Object.assign(document.createElement("script"), {
    src,
    // a file that is not the one named is not run
    integrity,
    crossOrigin: "anonymous",
    // the CDN is not told the Dojo's address
    referrerPolicy: "no-referrer",
  });
  try {
    await added(script, src);
  } catch (error) {
    script.remove();
    throw error;
  }
}

export function cdnScript(src: string, integrity: string) {
  // where the Dojo serves the user's copy, which has the name the CDN's file has
  const own = `/mojo-libraries/${src.slice(src.lastIndexOf("/") + 1)}`;
  let refused = -Infinity;

  const find = fetchedOnce(async () => {
    try {
      return await answers(own).then(
        () => own,
        () => answers(src).then(() => src),
      );
    } catch (error) {
      refused = Date.now();
      throw error;
    }
  });
  // a network that drops requests is waited on once and not at every call, since a plot holds its drawing for this
  const where = () => (Date.now() - refused < RETRY_MS ? Promise.reject(new Error(`could not reach ${src}`)) : find());

  return {
    // settles if the file is there to be had, and a yes is remembered
    reach: (): Promise<void> => where().then(() => {}),

    async add(): Promise<void> {
      const from = await where();
      try {
        await append(from, integrity);
      } catch (error) {
        if (from === src) throw error;
        // the user's copy would not run, most likely being another version
        await answers(src);
        await append(src, integrity);
      }
    },
  };
}
