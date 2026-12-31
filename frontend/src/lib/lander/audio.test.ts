// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import { STAGES } from "./ascent";
import { notes, phrase, tension, VOICES } from "./audio";
import { FUEL } from "./sim";
import { WORLDS } from "./worlds";

const flight = (altitude: number, speed: number, fuel = FUEL) => ({ altitude, vx: 0, vz: -speed, fuel, tank: FUEL });

describe("how tense a flight is", () => {
  it("is nothing high up and still, and rises with speed, nearness, and short fuel", () => {
    expect(tension(flight(80, 0))).toBe(0);
    expect(tension(flight(80, 8))).toBeGreaterThan(tension(flight(80, 2)));
    expect(tension(flight(10, 2))).toBeGreaterThan(tension(flight(50, 2)));
    expect(tension(flight(30, 2, 3))).toBeGreaterThan(tension(flight(30, 2)));
    expect(tension(flight(0, 30, 0))).toBe(1);
  });
});

describe("the engines", () => {
  it("have a voice of their own for every stage and every lander that burns, the first stage alone crackling", () => {
    const burning = WORLDS.filter((w) => w.thrust && !w.electric).map((w) => w.name);
    expect(Object.keys(VOICES).sort()).toEqual([...STAGES.map((s) => s.name), "shell", ...burning].sort());
    const pitches = Object.values(VOICES).flatMap((v) => v.hum?.pitch ?? []);
    expect(new Set(pitches).size).toBe(pitches.length);
    expect(Object.keys(VOICES).filter((name) => VOICES[name]!.crackle)).toEqual([STAGES[0]!.name]);
  });

  it("have no tone in the biggest of them, and nothing low in a shell's thrusters", () => {
    for (const name of [STAGES[0]!.name, "Earth", "Mars"]) expect(VOICES[name]!.hum).toBeUndefined();
    expect(VOICES.shell!.hum ?? VOICES.shell!.deep).toBeUndefined();
    expect(VOICES.shell!.floor).toBeGreaterThan(1000);
  });
});

describe("the music", () => {
  // two chords' worth, so the beats with the long bass and those without are both in it
  const all = (level: number) => Array.from({ length: 16 }, (_, beat) => notes(beat, level)).flat();
  const played = (level: number) => all(level).filter((n) => !n.drum);
  const drums = (level: number) => all(level).flatMap((n) => n.drum ?? []);

  it("is the arpeggio and its long bass alone when calm", () => {
    expect(played(0)).toHaveLength(16 + 2);
  });

  it("gains a low pulse as tension rises, and nothing higher, none of it silent", () => {
    // two pulses a beat
    expect([0.3, 1].map((level) => played(level).length)).toEqual([18 + 32, 18 + 32]);
    const low = (level: number) => Math.min(...played(level).map((n) => n.frequency));
    const high = (level: number) => Math.max(...played(level).map((n) => n.frequency));
    expect(low(0.3)).toBe(low(0));
    expect(high(1)).toBe(high(0));
    // a fade to nothing cannot be scheduled
    expect(all(0.1001).every((n) => n.level > 0)).toBe(true);
  });

  it("brings in a kick and a snare, taking turns, once a flight is tense", () => {
    expect(drums(0.3)).toEqual([]);
    expect(drums(1)).toEqual(Array.from({ length: 4 }, () => ["kick", "snare"]).flat());
  });
});

describe("the closing phrase", () => {
  const tones = (landed: boolean) => phrase(landed).filter((n) => !n.drum);
  const last = (landed: boolean) => tones(landed).filter((n) => n.at === Math.max(...tones(landed).map((t) => t.at)));

  it("climbs to a chord for a landing, and falls low for anything else", () => {
    expect(Math.min(...last(true).map((n) => n.frequency))).toBeLessThan(tones(true)[0]!.frequency);
    expect(Math.max(...last(true).map((n) => n.frequency))).toBeGreaterThan(tones(true)[0]!.frequency);
    expect(Math.max(...last(false).map((n) => n.frequency))).toBeLessThan(tones(false)[0]!.frequency);
  });
});
