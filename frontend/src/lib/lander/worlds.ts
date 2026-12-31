// the places a lander can set down, in order out from the Sun. scenery.ts has how each looks

import type { Capsule } from "./aero";

// Curiosity's: a 70° sphere-cone trimmed to a lift over drag of about a quarter. the probes to Venus and Titan flew
// pointier ones with no lift, which could not be steered, so here all three share it
const CAPSULE = { cone: 70, nose: 0.5, trim: 16 };

// smooth noise between -1 and 1 along x, with bumps about `length` meters apart
export type Noise = (x: number, length: number) => number;

export interface World {
  name: string;
  gravity: number; // m/s²
  density: number; // of the air, kg/m³
  scaleHeight?: number; // m up in which the air thins by a factor of e: the real one, a hundredth the size
  wind: number; // strongest steady wind, m/s. gusts add up to half as much
  mass: number; // of its lander as its flight starts, without any shell, kg
  thrust: number; // its engines at full, N
  orbit: number; // the speed its flight starts at, in orbit, m/s
  tank: { propellant: number; seconds: number }; // kg that burns away, and the s of full thrust it lasts
  electric?: boolean; // whether motors fly it, off a battery
  // a heat shield and backshell it arrives in: kg, the s its thrusters can fire, its shape to the air, the nominal
  // diameter of its parachute, m, and how thick its air is flown, as a share of what a hundredth-size world would have
  shell?: { mass: number; burn: number; capsule: Capsule; chute: number; thick: number };
  crane?: number; // the length of the bridle a sky crane lowers its rover on, m
  drag: number; // how big it is to the air, as a share of the model's size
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
    // DAVINCI's sphere, which has no engine: its thrust and tank are the game's. its shell and chute are the size of
    // Pioneer Venus's large probe's. its air is thinned a thousandfold, or it would stop at the top of it
    name: "Venus", gravity: 8.87, density: 65, scaleHeight: 159, wind: 1, mass: 200, thrust: 3900, drag: 0.25, padHalf: 6,
    orbit: 80, tank: { propellant: 40, seconds: 40 },
    shell: { mass: 150, burn: 8, capsule: { ...CAPSULE, diameter: 1.4, gamma: 1.3 }, chute: 4.9, thick: 0.001 },
    height: (x, noise) => 14 + noise(x, 90) * 8 + Math.abs(noise(x, 11)) * 3,
  },
  {
    // DC-XA with some of its propellant left, on four RL10A-5 engines at sea level. its heat shield is built in
    // its drag is far over its size, so that a fall from where it starts stays slow enough for the engines to stop
    name: "Earth", gravity: 9.81, density: 1.2, scaleHeight: 85, wind: 8, mass: 14000, thrust: 219200, drag: 80, padHalf: 6,
    orbit: 120, tank: { propellant: 4900, seconds: 40 },
    height: (x, noise) => 12 + noise(x, 70) * 7 + noise(x, 12) * 1.5,
  },
  {
    // Apollo's lunar module in orbit with its descent stage full, and its descent engine. tanks drain far faster than the
    // real ones, and orbits are far slower, so that a braking burn takes less than half a minute
    name: "Moon", gravity: 1.62, density: 0, wind: 0, mass: 15200, thrust: 45040, drag: 1, padHalf: 7,
    orbit: 80, tank: { propellant: 8200, seconds: 60 },
    height: (x, noise) => 14 + noise(x, 60) * 5 + noise(x, 9) + crater(Math.abs(noise(x, 45)) * 3),
  },
  {
    // Curiosity (899 kg) under its descent stage (829 kg, and 390 kg of propellant), on eight engines of 3,100 N, inside a
    // heat shield (385 kg) and backshell (349 kg). its air is thicker than to scale, or the chute would open too low for
    // the sky crane to get to work, which is Mars's own trouble
    name: "Mars", gravity: 3.72, density: 0.02, scaleHeight: 111, wind: 20, mass: 2118, thrust: 24800, drag: 1, padHalf: 5,
    orbit: 80, tank: { propellant: 390, seconds: 24 }, crane: 7.5,
    shell: { mass: 734, burn: 8, capsule: { ...CAPSULE, diameter: 4.5, gamma: 1.3 }, chute: 19.7, thick: 2.5 },
    height: (x, noise) => 18 + noise(x, 80) * 8 + Math.abs(noise(x, 16)) * 4 - (Math.abs(noise(x, 130)) < 0.15 ? 12 : 0),
  },
  {
    // the concept's mass on the surface and some propellant over it. no thrust is published, so it is the game's
    name: "Europa", gravity: 1.31, density: 0, wind: 0, mass: 500, thrust: 1575, drag: 1, padHalf: 6,
    orbit: 80, tank: { propellant: 150, seconds: 60 },
    height: (x, noise) => 10 + spike(1 - Math.abs(noise(x, 22))) * 16 + noise(x, 5),
  },
  {
    // Dragonfly, on four pairs of rotors of 800 N each, off a battery, so it burns no mass away. its shell and chute are
    // the size of Huygens's, and its air is thinned as Venus's is
    name: "Titan", gravity: 1.35, density: 5.3, scaleHeight: 200, wind: 2, mass: 875, thrust: 3200, drag: 1, padHalf: 6,
    orbit: 80, tank: { propellant: 0, seconds: 60 }, electric: true,
    shell: { mass: 500, burn: 8, capsule: { ...CAPSULE, diameter: 2.7, gamma: 1.4 }, chute: 8.3, thick: 0.002 },
    liquid: 9,
    height: (x, noise) => 12 + noise(x, 55) * 9 + noise(x, 8) * 1.5,
  },
];
