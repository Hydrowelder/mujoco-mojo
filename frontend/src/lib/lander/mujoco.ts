// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// MuJoCo's WebAssembly build, taken from a CDN when the lander is first opened

import { CDN } from "../generated/cdn.generated";
import { answers } from "../shared/loading/cdn";
import { cdnAddress } from "../shared/loading/cdn-address";
import { fetchedOnce } from "../shared/loading/fetched-once";
import type { Mujoco } from "./sim";

async function fetched(address: string, integrity: string): Promise<ArrayBuffer> {
  // a network that drops requests has to end in "No signal", which can be retried, rather than waiting forever
  const signal = AbortSignal.timeout(60_000);
  const found = await fetch(address, { integrity, signal, referrerPolicy: "no-referrer" });
  if (!found.ok) throw new Error(`${address} answered ${found.status}`);
  return found.arrayBuffer();
}

async function file(name: keyof typeof CDN.mujoco.files): Promise<ArrayBuffer> {
  const integrity = CDN.mujoco.files[name];
  // the user's copy is taken first. only the Dojo has a library folder, not the docs site
  if (window.__mojoCdn) {
    const own = `/mojo-libraries/mujoco/${name}`;
    try {
      await answers(own);
      return await fetched(own, integrity);
    } catch {
      // there is none, or it is another version
    }
  }
  return fetched(cdnAddress("mujoco").replace(/\/?$/, "/") + name, integrity);
}

export const loadMujoco = fetchedOnce(async (): Promise<Mujoco> => {
  const [script, wasmBinary] = await Promise.all([file("mujoco.js"), file("mujoco.wasm")]);
  // imported from the bytes just checked, since import() itself takes no integrity
  const address = URL.createObjectURL(new Blob([script], { type: "text/javascript" }));
  try {
    const script = (await import(/* @vite-ignore */ address)) as {
      default: (options: object) => Promise<Mujoco>;
    };
    // locateFile keeps it from looking for the wasm beside the blob
    return await script.default({ wasmBinary, locateFile: (name: string) => name });
  } finally {
    URL.revokeObjectURL(address);
  }
});
