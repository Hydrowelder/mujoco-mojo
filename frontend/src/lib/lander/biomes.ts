// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the country each world goes through on its way around, told from its pad. scatter.ts has what stands in each, and
// scenery.ts draws its ground

import { wrapped } from "./sim";

export interface Biome {
  name: string;
  tint: string; // washed over the soil
  rim?: string; // the surface's edge, if not the world's own
}

// each biome with where it ends, as a share of the way around from the pad, from -0.5 behind it to 0.5
type Ring = [upTo: number, biome: Biome][];

const biome = (name: string, tint = "rgba(0,0,0,0)", rim?: string): Biome => ({ name, tint, rim });

// a world with the pad's own country in the middle and another to each side
const sides = (behind: Biome, home: Biome, ahead: Biome): Ring => [[-0.15, behind], [0.15, home], [0.5, ahead]];

const range = biome("mountains", "rgba(110,110,125,0.65)", "#9b9ba8");

const RINGS: Record<string, Ring> = {
  Venus: sides(biome("tesserae", "rgba(70,45,30,0.45)", "#b07a48"), biome("plains"), biome("lava", "rgba(40,10,0,0.55)", "#ff8a2a")),
  Earth: [
    [-0.3, range],
    [-0.1, biome("desert", "rgba(214,170,90,0.7)", "#e3c27a")],
    [0.1, biome("meadow")],
    [0.3, biome("forest", "rgba(20,70,35,0.4)", "#2f8f45")],
    [0.5, range],
  ],
  Moon: sides(biome("mare", "rgba(20,24,34,0.45)", "#8c929c"), biome("regolith"), biome("highlands", "rgba(230,230,235,0.2)", "#e4e6ea")),
  Mars: sides(biome("badlands", "rgba(90,25,10,0.45)", "#c2542c"), biome("flats"), biome("dunes", "rgba(235,170,90,0.45)", "#f2b06a")),
  Europa: sides(biome("chaos", "rgba(150,90,60,0.4)", "#d9b8a0"), biome("ice"), biome("penitentes", "rgba(170,225,255,0.3)")),
  Titan: sides(biome("cryovolcano", "rgba(150,170,180,0.3)", "#cfd8c8"), biome("cobbles"), biome("sands", "rgba(45,25,10,0.55)", "#7a5424")),
};

// the biome at `x` m along a world `period` m around, whose pad is at `pad`
export function countryOf(world: string, pad: number, period: number): (x: number) => Biome {
  const ring = RINGS[world]!;
  return (x) => {
    const from = wrapped(x - pad, period) / period;
    return (ring.find(([upTo]) => from < upTo) ?? ring.at(-1)!)[1];
  };
}
