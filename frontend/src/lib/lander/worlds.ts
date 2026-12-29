// the places a lander can set down, in order out from the Sun. scenery.ts has how each looks

// smooth noise between -1 and 1 along x, with bumps about `length` meters apart
export type Noise = (x: number, length: number) => number;

export interface World {
  name: string;
  gravity: number; // m/s²
  density: number; // of the air, kg/m³
  wind: number; // strongest steady wind, m/s. gusts add up to half as much
  thrust: number; // engine at full, m/s²
  padHalf: number; // half the pad's width, m
  liquid?: number; // height in m at and below which the ground is a lake
  height(x: number, noise: Noise): number; // m
}

// multiplied out, since browsers may round `**` differently
const spike = (v: number): number => v * v * v;

// a bowl with a raised rim, 1 wide at its lip
const crater = (d: number): number => (d < 1 ? d * d * 8 - 6 : Math.max(0, 1.4 - d) * 5);

export const WORLDS: readonly World[] = [
  {
    name: "Venus", gravity: 8.87, density: 65, wind: 1, thrust: 19.5, padHalf: 6,
    height: (x, noise) => 14 + noise(x, 90) * 8 + Math.abs(noise(x, 11)) * 3,
  },
  {
    name: "Earth", gravity: 9.81, density: 1.2, wind: 8, thrust: 21, padHalf: 6,
    height: (x, noise) => 12 + noise(x, 70) * 7 + noise(x, 12) * 1.5,
  },
  {
    name: "Moon", gravity: 1.62, density: 0, wind: 0, thrust: 4.5, padHalf: 7,
    height: (x, noise) => 14 + noise(x, 60) * 5 + noise(x, 9) + crater(Math.abs(noise(x, 45)) * 3),
  },
  {
    name: "Mars", gravity: 3.72, density: 0.02, wind: 20, thrust: 8.2, padHalf: 7,
    height: (x, noise) => 18 + noise(x, 80) * 8 + Math.abs(noise(x, 16)) * 4 - (Math.abs(noise(x, 130)) < 0.15 ? 12 : 0),
  },
  {
    name: "Europa", gravity: 1.31, density: 0, wind: 0, thrust: 4.5, padHalf: 6,
    height: (x, noise) => 10 + spike(1 - Math.abs(noise(x, 22))) * 16 + noise(x, 5),
  },
  {
    name: "Titan", gravity: 1.35, density: 5.3, wind: 2, thrust: 4.5, padHalf: 6,
    liquid: 9,
    height: (x, noise) => 12 + noise(x, 55) * 9 + noise(x, 8) * 1.5,
  },
];
