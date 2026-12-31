// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the places a lander can set down, in order out from the Sun. scenery.ts has how each looks

import type { Capsule } from "./aero";

// Curiosity's: a 70° sphere-cone trimmed to a lift over drag of about a quarter. the probes to Venus and Titan flew
// pointier ones with no lift, which could not be steered, so here all three share it
export const CAPSULE = { cone: 70, nose: 0.5, trim: 16 };

// smooth noise between -1 and 1 along x, with bumps about `length` meters apart
export type Noise = (x: number, length: number) => number;

export interface World {
  name: string;
  gravity: number; // m/s²
  density: number; // of the air, kg/m³
  scaleHeight?: number; // m up in which the air thins by a factor of e: the real one, a hundredth the size
  wind: number; // strongest steady wind, m/s. gusts add up to half as much
  aloft?: number; // strongest wind high over the ground, m/s, on top of that one
  // for a lander with no engine: its drag plates' drag coefficient times their area, m², and the lift over drag its flap
  // gives when all the way out
  glider?: { plate: number; glide: number };
  mass: number; // of its lander as its flight starts, without any shell, kg
  thrust: number; // its engines at full, N
  orbit: number; // the speed its flight starts at, in orbit, m/s
  // the speed, m/s, and height, m, the instruments show for where its flight starts, and the speed of sound in its air, m/s
  real: { speed: number; height: number; sound?: number };
  par: number; // points a near-perfect flight earns, which a score is ranked against
  tank: { propellant: number; seconds: number }; // kg that burns away, and the s of full thrust it lasts
  electric?: boolean; // whether motors fly it, off a battery
  // a heat shield and backshell it arrives in: kg, the s its thrusters can fire, its shape to the air, the nominal
  // diameter of its parachute, m, and how thick its air is flown, as a share of what a hundredth-size world would have
  shell?: { mass: number; burn: number; capsule: Capsule; chute: number; thick: number };
  crane?: { bridle: number; rover: number }; // a sky crane's: the length of the lines it lowers its rover on, m, and the rover, kg
  drag: number; // how big it is to the air, as a share of the model's size
  padHalf: number; // half the pad's width, m
  liquid?: number; // height in m at and below which the ground is a lake
  // a pad on a floe, on water around it, which swings `swing` m to either side at `drift` m/s at its fastest
  floe?: { drift: number; swing: number };
  plumes?: number[]; // where geysers erupt, m from the middle of where the pad is
  // m, at x, which is `away` from the pad as a share of the way around, 0 to 0.5
  height(x: number, noise: Noise, away: number): number;
}

// multiplied out, since browsers may round `**` differently
const spike = (v: number): number => v * v * v;

// a bowl with a raised rim, 1 wide at its lip
const crater = (d: number): number => (d < 1 ? d * d * 8 - 6 : Math.max(0, 1.4 - d) * 5);

export const WORLDS: readonly World[] = [
  {
    // DAVINCI's sphere, which has no engine, as none of the probes that have landed there had: it falls on its drag plates.
    // its shell and chute are the size of Pioneer Venus's large probe's. its air is thinned five hundredfold, or it would
    // stop at the top of it, and is all worked out here, not by MuJoCo
    name: "Venus", par: 1500, gravity: 8.87, density: 65, scaleHeight: 159, wind: 1, aloft: 10, mass: 200, thrust: 0, drag: 0, padHalf: 6,
    orbit: 80, real: { speed: 7200, height: 200_000, sound: 250 }, tank: { propellant: 0, seconds: 1 },
    glider: { plate: 0.85, glide: 0.6 },
    shell: { mass: 150, burn: 8, capsule: { ...CAPSULE, diameter: 1.4, gamma: 1.3 }, chute: 4.9, thick: 0.002 },
    height: (x, noise) => 14 + noise(x, 90) * 8 + Math.abs(noise(x, 11)) * 3,
  },
  {
    // DC-XA with some of its propellant left, on four RL10A-5 engines at sea level. its heat shield is built in
    // its drag is far over its size, so that a fall from where it starts stays slow enough for the engines to stop
    name: "Earth", par: 1600, gravity: 9.81, density: 1.2, scaleHeight: 85, wind: 8, mass: 14000, thrust: 219200, drag: 80, padHalf: 6,
    orbit: 120, real: { speed: 7800, height: 200_000, sound: 340 }, tank: { propellant: 4900, seconds: 40 },
    // mountains rise on the far side of the world from the pad, where its biomes put them
    height: (x, noise, away) =>
      12 + noise(x, 70) * 7 + noise(x, 12) * 1.5 +
      Math.max(0, Math.min(1, (away - 0.3) / 0.06)) * (6 + spike(1 - Math.abs(noise(x, 100))) * 26 + Math.abs(noise(x, 25)) * 5),
  },
  {
    // Apollo's lunar module in orbit with its descent stage full, and its descent engine. tanks drain far faster than the
    // real ones, and orbits are far slower, so that a braking burn takes less than half a minute
    name: "Moon", par: 1550, gravity: 1.62, density: 0, wind: 0, mass: 15200, thrust: 45040, drag: 1, padHalf: 7,
    orbit: 80, real: { speed: 1680, height: 15_000 }, tank: { propellant: 8200, seconds: 60 },
    height: (x, noise) => 14 + noise(x, 60) * 5 + noise(x, 9) + crater(Math.abs(noise(x, 45)) * 3),
  },
  {
    // Curiosity (899 kg) under its descent stage (829 kg, and 390 kg of propellant), on eight engines of 3,100 N, inside a
    // heat shield (385 kg) and backshell (349 kg). its air is thicker than to scale, or the chute would open too low for
    // the sky crane to get to work, which is Mars's own trouble
    name: "Mars", par: 1550, gravity: 3.72, density: 0.02, scaleHeight: 111, wind: 20, mass: 2118, thrust: 24800, drag: 1, padHalf: 5,
    orbit: 80, real: { speed: 3400, height: 125_000, sound: 240 }, tank: { propellant: 390, seconds: 24 },
    crane: { bridle: 7.5, rover: 899 },
    shell: { mass: 734, burn: 8, capsule: { ...CAPSULE, diameter: 4.5, gamma: 1.3 }, chute: 19.7, thick: 2.5 },
    height: (x, noise) => 18 + noise(x, 80) * 8 + Math.abs(noise(x, 16)) * 4 - (Math.abs(noise(x, 130)) < 0.15 ? 12 : 0),
  },
  {
    // the concept's mass on the surface and some propellant over it. no thrust is published, so it is the game's.
    // its pad is a floe on a lead of open water, between geysers such as telescopes have seen signs of
    name: "Europa", par: 1500, gravity: 1.31, density: 0, wind: 0, mass: 500, thrust: 1575, drag: 1, padHalf: 6,
    orbit: 80, real: { speed: 1430, height: 15_000 }, tank: { propellant: 150, seconds: 60 },
    liquid: 8, floe: { drift: 1.8, swing: 40 }, plumes: [-140, -75, 70],
    height: (x, noise) => 10 + spike(1 - Math.abs(noise(x, 22))) * 16 + noise(x, 5),
  },
  {
    // Dragonfly, on four pairs of rotors of 800 N each, off a battery, so it burns no mass away. its shell and chute are
    // the size of Huygens's, and its air is thinned as Venus's is
    name: "Titan", par: 1300, gravity: 1.35, density: 5.3, scaleHeight: 200, wind: 2, mass: 875, thrust: 3200, drag: 1, padHalf: 6,
    orbit: 80, real: { speed: 1600, height: 1_000_000, sound: 200 }, tank: { propellant: 0, seconds: 60 }, electric: true,
    shell: { mass: 500, burn: 8, capsule: { ...CAPSULE, diameter: 2.7, gamma: 1.4 }, chute: 8.3, thick: 0.002 },
    liquid: 9,
    height: (x, noise) => 12 + noise(x, 55) * 9 + noise(x, 8) * 1.5,
  },
];
