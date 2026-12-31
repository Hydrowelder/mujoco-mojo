// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// a script the Dojo takes from a CDN and does not ship, for something large that only draws what shows as typed
// without it. a copy the user has put in their library folder is taken instead

import { CDN } from "../../generated/cdn.generated";
import { added } from "./add-element";
import { cdnAddress } from "./cdn-address";
import { fetchedOnce } from "./fetched-once";

// how long to wait to hear that a file is there, and how long a no is taken for the answer
export const REACH_MS = 1500;
export const RETRY_MS = 30_000;

// asks for the file's headers only, so finding out costs no download
export async function answers(address: string): Promise<void> {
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

function tell(message: string): void {
  if (typeof Alpine === "undefined") return;
  const dojo = Alpine.store("dojo") as { toast?: (m: string, t: string) => void; addNotification?: (m: string, t: string) => void } | undefined;
  dojo?.toast?.(message, "error");
  dojo?.addNotification?.(message, "error");
}

export function cdnScript(name: "mermaid" | "mathjax") {
  const library = CDN[name];
  const [file, integrity] = Object.entries(library.files)[0]!;
  const setting = `dojo.cdn.${name}_url`;
  // where the Dojo serves the user's copy
  const own = `/mojo-libraries/${name}/${file}`;
  let refused = -Infinity;
  let told = false;

  // once a page, or every plot would say it again
  function tellOnce(problem: string): void {
    if (told) return;
    told = true;
    tell(`${library.title} ${library.version} is needed, and ${problem}`);
  }

  const find = fetchedOnce(async () => {
    const src = cdnAddress(name);
    try {
      return await answers(own).then(
        () => own,
        () => answers(src).then(() => src),
      );
    } catch (error) {
      refused = Date.now();
      // being offline is expected, but an address someone set that does not answer is not
      if (src !== library.url) tellOnce(`${src} did not answer. Check the ${setting} setting.`);
      throw error;
    }
  });
  // a network that drops requests is waited on once and not at every call, since a plot holds its drawing for this
  const where = () => (Date.now() - refused < RETRY_MS ? Promise.reject(new Error(`could not reach ${cdnAddress(name)}`)) : find());

  return {
    // settles if the file is there to be had, and a yes is remembered
    reach: (): Promise<void> => where().then(() => {}),

    async add(): Promise<void> {
      const src = cdnAddress(name);
      const from = await where();
      try {
        try {
          await append(from, integrity);
        } catch (error) {
          if (from === src) throw error;
          // the user's copy would not run, most likely being another version
          await answers(src);
          await append(src, integrity);
        }
      } catch (error) {
        tellOnce(`the ${file} found would not run. Check the ${setting} setting, or your copy in the library folder.`);
        throw error;
      }
    },
  };
}
