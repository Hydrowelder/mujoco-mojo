// MuJoCo's WebAssembly build, taken from a CDN when the lander is first opened

import { fetchedOnce } from "../shared/loading/fetched-once";
import type { Mujoco } from "./sim";

const BASE = "https://cdn.jsdelivr.net/npm/@mujoco/mujoco@4.2.0/";
const SCRIPT_INTEGRITY = "sha384-aeQLup/Bq42086tcDbtGcXQrPzovT4QXNFIqmml5MmWx7Lbh54H/AWAFa9l5E4Jn";
const WASM_INTEGRITY = "sha384-b+aDe8u3tQ+ETwTJidjWl/BV9LuA7/JWUJ4hE3qX1FmthBzkoFw3GhujAm2ch4iV";

async function file(name: string, integrity: string): Promise<ArrayBuffer> {
  // a network that drops requests has to end in "No signal", which can be retried, rather than waiting forever
  const signal = AbortSignal.timeout(60_000);
  const found = await fetch(BASE + name, { integrity, signal, referrerPolicy: "no-referrer" });
  if (!found.ok) throw new Error(`${name} answered ${found.status}`);
  return found.arrayBuffer();
}

export const loadMujoco = fetchedOnce(async (): Promise<Mujoco> => {
  const [script, wasmBinary] = await Promise.all([
    file("mujoco.js", SCRIPT_INTEGRITY),
    file("mujoco.wasm", WASM_INTEGRITY),
  ]);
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
