// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the lander's sound, all made in the browser: a slow synth arpeggio, joined by a low pulse and then a plain drum line as a flight gets tense, a rocket's rumble or a rotorcraft's motors, and a phrase for how a flight ends

import { random, type Flight } from "./sim";

// A minor, F, C, G, as the notes of each chord in Hz
const CHORDS = [
  [220, 261.63, 329.63],
  [174.61, 220, 261.63],
  [261.63, 329.63, 392],
  [196, 246.94, 293.66],
];
const BEAT = 0.32; // s
const AHEAD = 0.5; // how far ahead notes are scheduled, s
const DUCK = 3.5; // s the music stands aside for a closing phrase

export interface Note {
  at: number; // beats into its beat
  frequency: number; // Hz
  length: number; // beats
  level: number;
  drum?: "kick" | "snare";
}

// how tense a flight is, from 0 (high up and slow) to 1: close to the ground, fast, or both, and short of fuel
export function tension({ altitude, vx, vz, fuel, tank }: Pick<Flight, "altitude" | "vx" | "vz" | "fuel" | "tank">): number {
  const near = 1 - Math.min(1, Math.max(0, altitude) / 60);
  const fast = Math.min(1, Math.hypot(vx, vz) / 12);
  return Math.min(1, 0.55 * near + 0.55 * fast + (fuel < tank / 5 ? 0.15 : 0));
}

// what plays in one beat. each layer past the arpeggio and its long bass fades in over a stretch of tension
export function notes(beat: number, level: number): Note[] {
  const chord = CHORDS[Math.floor(beat / 8) % CHORDS.length]!;
  const layer = (from: number, over: number, volume: number): number => volume * Math.min(1, Math.max(0, (level - from) / over));
  const note = (at: number, frequency: number, length: number, volume: number): Note => ({ at, frequency, length, level: volume });

  const played = [
    note(0, chord[[0, 1, 2, 1][beat % 4]!]! * 2, 2.5, 0.05),
    // one low note that keeps coming back, leaning on the first of each pair
    note(0, chord[0]! / 2, 0.7, layer(0.1, 0.6, 0.1)),
    note(0.5, chord[0]! / 2, 0.7, layer(0.1, 0.6, 0.065)),
  ];
  if (beat % 8 === 0) played.push(note(0, chord[0]! / 2, 8, 0.08));
  // a kick and a snare, taking turns every other beat
  if (beat % 4 === 0) played.push({ ...note(0, 120, 0.5, layer(0.35, 0.35, 0.16)), drum: "kick" });
  if (beat % 4 === 2) played.push({ ...note(0, 1800, 0.4, layer(0.35, 0.35, 0.06)), drum: "snare" });
  return played.filter((n) => n.level > 0);
}

// the phrase that closes a flight: a fanfare climbing to a held major chord for a landing, or low notes falling and sagging
export function phrase(landed: boolean): Note[] {
  const note = (at: number, frequency: number, length: number, level = 0.09): Note => ({ at, frequency, length, level });
  const kick = (at: number): Note => ({ ...note(at, 140, 1, 0.3), drum: "kick" });
  if (landed) {
    return [
      note(0, 261.63, 0.5), note(0.4, 329.63, 0.5), note(0.8, 392, 0.5),
      kick(1.2), note(1.2, 130.81, 6), note(1.2, 392, 6, 0.06), note(1.2, 523.25, 6), note(1.2, 659.25, 6, 0.06),
    ];
  }
  return [note(0, 196, 1.5, 0.12), note(1.5, 155.56, 1.5, 0.12), kick(3), note(3, 130.81, 5, 0.12), note(3, 65.41, 5, 0.12)];
}

// what a rocket engine sounds like: a roar of noise, and what goes with it
export interface Voice {
  roar: number; // Hz above which the roar is cut off
  floor?: number; // Hz below which it is cut off too
  level: number;
  // a tone under the roar: its pitch in Hz, and how strong its first harmonic is, its second, and so on
  hum?: { pitch: number; harmonics: number[] };
  deep?: number; // how loud a rumble lies under the roar
  crackle?: number; // how loudly it snaps and pops
}

// the Saturn V's stages, a shell's thrusters, and each lander's engines. a big engine is all noise, since a tone under it
// sounds like a fan or a motor, and the first stage crackles besides. a shell's little thrusters only hiss
export const VOICES: Record<string, Voice> = {
  "S-IC": { roar: 600, level: 0.55, deep: 1.6, crackle: 0.8 },
  "S-II": { roar: 800, level: 0.22, hum: { pitch: 66, harmonics: [1, 0.5, 0.2] } },
  "S-IVB": { roar: 1100, level: 0.18, hum: { pitch: 82, harmonics: [1, 0.25, 0.25] } },
  shell: { roar: 6000, floor: 1500, level: 0.07 },
  Earth: { roar: 750, level: 0.38, deep: 1.1 },
  Moon: { roar: 340, level: 0.24, hum: { pitch: 49, harmonics: [1, 0.2, 0.5] } },
  Mars: { roar: 380, level: 0.42, deep: 1.3 },
  Europa: { roar: 650, level: 0.21, hum: { pitch: 73, harmonics: [1, 0, 0.6, 0, 0.3] } },
};

// an electric rotorcraft's motors, lifting or only turning it, and how high each whines
export const ROTORS: Record<string, number> = { rotors: 1, turning: 0.82 };

export interface Sound {
  // a rocket's engines by the name of their voice, or a rotorcraft's motors by what they are doing
  engine(on: boolean, voice?: string): void;
  boom(): void; // the shock as a climb goes supersonic
  mood(level: number): void; // the tension the music works toward
  crash(): void;
  verdict(landed: boolean): void;
  beep(): void; // a number of the countdown
  clunk(): void; // a stage letting go
  winch(on: boolean): void; // a sky crane paying out its lines
  wake(): void; // lets it be heard, which a phone allows only from a touch
  close(): void;
}

export function startSound(): Sound {
  const ctx = new AudioContext();

  // long enough that its loop is not heard coming round
  const noise = ctx.createBuffer(1, 4 * ctx.sampleRate, ctx.sampleRate);
  const rand = random("rumble");
  noise.getChannelData(0).forEach((_, i, samples) => (samples[i] = rand() * 2 - 1));

  // the music has a volume of its own, so it can stand aside
  const music = new GainNode(ctx);
  music.connect(ctx.destination);

  // a sound that fades in over `attack` and out by `length`, first holding for the `held` share of it
  function play(
    source: AudioScheduledSourceNode, into: AudioNode, at: number, length: number, level: number,
    { attack = 0.02, held = 0, out = ctx.destination }: { attack?: number; held?: number; out?: AudioNode } = {},
  ): void {
    const envelope = new GainNode(ctx, { gain: 0 });
    envelope.gain.setValueAtTime(0, at);
    envelope.gain.linearRampToValueAtTime(level, at + attack);
    if (held) envelope.gain.setValueAtTime(level, at + held * length);
    envelope.gain.exponentialRampToValueAtTime(0.0001, at + length);
    into.connect(envelope).connect(out);
    source.start(at);
    source.stop(at + length);
  }

  // a kick is a tone that drops in pitch, and a snare a short band of noise
  function hit({ drum, frequency, length, level }: Note, at: number, out: AudioNode): void {
    const long = length * BEAT;
    if (drum === "snare") {
      const hiss = new AudioBufferSourceNode(ctx, { buffer: noise });
      const band = new BiquadFilterNode(ctx, { type: "bandpass", frequency });
      hiss.connect(band);
      return play(hiss, band, at, long, level, { attack: 0.005, out });
    }
    const skin = new OscillatorNode(ctx, { frequency });
    skin.frequency.setValueAtTime(frequency, at);
    skin.frequency.exponentialRampToValueAtTime(frequency * 0.4, at + long);
    play(skin, skin, at, long, level, { attack: 0.005, out });
  }

  // a closing phrase, brassy for a landing and dull for anything else
  function finale(landed: boolean, start: number): void {
    music.gain.cancelScheduledValues(ctx.currentTime);
    music.gain.setTargetAtTime(0, ctx.currentTime, 0.1);
    music.gain.setTargetAtTime(1, start + DUCK, 0.8);
    for (const note of phrase(landed)) {
      const at = start + note.at * BEAT;
      if (note.drum) {
        hit(note, at, ctx.destination);
        continue;
      }
      const long = note.length * BEAT;
      const horn = new OscillatorNode(ctx, { type: "sawtooth", frequency: note.frequency });
      // the last low notes of a failure slide down as they die
      if (!landed && note.length > 2) horn.frequency.setTargetAtTime(note.frequency * 0.89, at + long / 3, long / 4);
      const mute = new BiquadFilterNode(ctx, { type: "lowpass", frequency: landed ? 1600 : 600 });
      horn.connect(mute);
      play(horn, mute, at, long, note.level, { attack: 0.03, held: 0.55 });
    }
  }

  let beat = 0;
  let next = ctx.currentTime + 0.1;
  let target = 0;
  let level = 0;
  const schedule = (): void => {
    // notes missed while the tab was hidden are skipped, not played at once
    next = Math.max(next, ctx.currentTime);
    while (next < ctx.currentTime + AHEAD) {
      // it builds quickly and dies down slowly
      level += (target - level) * (target > level ? 0.5 : 0.15);
      for (const note of notes(beat, level)) {
        const at = next + note.at * BEAT;
        if (note.drum) {
          hit(note, at, music);
          continue;
        }
        const tone = new OscillatorNode(ctx, { type: "triangle", frequency: note.frequency });
        play(tone, tone, at, note.length * BEAT, note.level, { out: music });
      }
      next += BEAT;
      beat++;
    }
  };
  schedule();
  const timer = setInterval(schedule, 100);

  // looped noise, cut off above and below
  const source = new AudioBufferSourceNode(ctx, { buffer: noise, loop: true });
  const rumble = new GainNode(ctx, { gain: 0 });
  const floor = new BiquadFilterNode(ctx, { type: "highpass", frequency: 10 });
  const roar = new BiquadFilterNode(ctx, { type: "lowpass" });
  source.connect(floor).connect(roar).connect(rumble).connect(ctx.destination);
  source.start();

  // two low filters in a row, which take away far more of what is above them than one
  function muffled(from: AudioNode, frequency: number): AudioNode {
    const cut = (): BiquadFilterNode => new BiquadFilterNode(ctx, { type: "lowpass", frequency });
    return from.connect(cut()).connect(cut());
  }

  // the tone under a roar, which goes through the same volume. made only once an engine has one
  function startHum() {
    const tone = new OscillatorNode(ctx);
    const level = new GainNode(ctx, { gain: 0 });
    tone.connect(level).connect(rumble);
    tone.start();
    return { tone, level };
  }
  let hum: ReturnType<typeof startHum> | undefined;

  // the rumble under a roar: the same noise with all but its lowest taken away
  function startDeep(): GainNode {
    const level = new GainNode(ctx, { gain: 0 });
    muffled(source, 90).connect(level).connect(ctx.destination);
    return level;
  }
  let deep: GainNode | undefined;

  // crackle, as a big engine's exhaust makes it: short unevenly spaced bursts, heard from far enough off that the air
  // has taken their edges
  function startCrackle(): GainNode {
    const long = ctx.createBuffer(1, 4 * ctx.sampleRate, ctx.sampleRate);
    const samples = long.getChannelData(0);
    const at = random("crackle");
    const rise = 0.0015 * ctx.sampleRate;
    for (let i = 0; i < samples.length; i += Math.floor(ctx.sampleRate * (0.006 + 0.05 * at() ** 2))) {
      const size = 0.15 + 0.85 * at() ** 3;
      const fade = (0.004 + 0.01 * at()) * ctx.sampleRate;
      // added, so a burst that starts before the last has died does not cut it off
      for (let j = 0; j < 5 * fade && i + j < samples.length; j++) {
        samples[i + j]! += size * Math.min(1, j / rise) * Math.exp(-j / fade) * (2 * at() - 1);
      }
    }
    const pops = new AudioBufferSourceNode(ctx, { buffer: long, loop: true });
    const level = new GainNode(ctx, { gain: 0 });
    muffled(pops, 900).connect(level).connect(ctx.destination);
    pops.start();
    return level;
  }
  let crackle: GainNode | undefined;

  // electric motors: two whines a fifth apart, their loudness chopped by the blades going by. made only once they are
  // needed, since oscillators cost their keep even when silent
  function startMotors() {
    const motor = new GainNode(ctx, { gain: 0 });
    const blades = new GainNode(ctx, { gain: 0.65 });
    const chop = new OscillatorNode(ctx, { frequency: 24 });
    chop.connect(new GainNode(ctx, { gain: 0.35 })).connect(blades.gain);
    chop.start();
    const casing = new BiquadFilterNode(ctx, { type: "lowpass", frequency: 1400 });
    casing.connect(blades).connect(motor).connect(ctx.destination);
    const whines = [233, 352].map((frequency) => {
      const whine = new OscillatorNode(ctx, { type: "sawtooth", frequency: frequency / 2 });
      whine.connect(casing);
      whine.start();
      return { whine, frequency };
    });
    return { motor, whines };
  }
  let motors: ReturnType<typeof startMotors> | undefined;
  let running = ""; // which of the engines is on, so that nothing is scheduled while that stays the same

  // a winch: a geared motor's whine, rattled by its pawl going over the teeth. made only once it is needed
  function startWinch() {
    const level = new GainNode(ctx, { gain: 0 });
    const pawl = new GainNode(ctx, { gain: 0.55 });
    const teeth = new OscillatorNode(ctx, { type: "square", frequency: 13 });
    teeth.connect(new GainNode(ctx, { gain: 0.45 })).connect(pawl.gain);
    teeth.start();
    const drum = new BiquadFilterNode(ctx, { type: "bandpass", frequency: 800, Q: 1.2 });
    drum.connect(pawl).connect(level).connect(ctx.destination);
    for (const frequency of [128, 196]) {
      const gear = new OscillatorNode(ctx, { type: "sawtooth", frequency });
      gear.connect(drum);
      gear.start();
    }
    return level;
  }
  let winch: GainNode | undefined;
  let winding = false;

  return {
    winch: (on) => {
      if (on === winding) return;
      winding = on;
      if (on) winch ??= startWinch();
      winch?.gain.setTargetAtTime(on ? 0.22 : 0, ctx.currentTime, 0.06);
    },
    engine: (on, name = "") => {
      const now = ctx.currentTime;
      const wanted = on ? name : "";
      if (wanted === running) return;
      running = wanted;
      const voice = VOICES[wanted];
      rumble.gain.setTargetAtTime(voice?.level ?? 0, now, 0.04);
      // an engine going out leaves the filters and the hum as they are, to die away sounding as they did
      if (voice) {
        roar.frequency.setTargetAtTime(voice.roar, now, 0.04);
        floor.frequency.setTargetAtTime(voice.floor ?? 10, now, 0.04);
        if (voice.hum) {
          hum ??= startHum();
          hum.tone.frequency.setValueAtTime(voice.hum.pitch, now);
          const sines = new Float32Array([0, ...voice.hum.harmonics]);
          hum.tone.setPeriodicWave(ctx.createPeriodicWave(new Float32Array(sines.length), sines));
        }
        hum?.level.gain.setTargetAtTime(voice.hum ? 0.3 : 0, now, 0.04);
      }
      if (voice?.deep) deep ??= startDeep();
      deep?.gain.setTargetAtTime(voice?.deep ?? 0, now, 0.1);
      if (voice?.crackle) crackle ??= startCrackle();
      crackle?.gain.setTargetAtTime(voice?.crackle ?? 0, now, 0.1);
      const pitch = ROTORS[wanted];
      if (pitch) motors ??= startMotors();
      if (!motors) return;
      motors.motor.gain.setTargetAtTime(pitch ? 0.09 : 0, now, 0.08);
      // the rotors take a moment to spin up, and wind down as they stop
      for (const { whine, frequency } of motors.whines) {
        whine.frequency.setTargetAtTime(frequency * (pitch ?? 0.5), now, 0.12);
      }
    },
    // one deep thud
    boom: () => {
      const now = ctx.currentTime;
      hit({ drum: "kick", at: 0, frequency: 100, length: 2.5, level: 1.2 }, now, ctx.destination);
      const burst = new AudioBufferSourceNode(ctx, { buffer: noise });
      const muffle = new BiquadFilterNode(ctx, { type: "lowpass", frequency: 260 });
      burst.connect(muffle);
      // most of the noise is filtered away, so it is turned well up
      play(burst, muffle, now, 0.6, 3.5, { attack: 0.004 });
    },
    mood: (to) => void (target = to),
    // noise that dulls as it dies away, and then the failure's phrase
    crash: () => {
      const now = ctx.currentTime;
      const burst = new AudioBufferSourceNode(ctx, { buffer: noise });
      const muffle = new BiquadFilterNode(ctx, { type: "lowpass" });
      muffle.frequency.setValueAtTime(2000, now);
      muffle.frequency.exponentialRampToValueAtTime(80, now + 0.9);
      burst.connect(muffle);
      play(burst, muffle, now, 0.9, 0.5, { attack: 0.005 });
      finale(false, now + 0.7);
    },
    verdict: (landed) => finale(landed, ctx.currentTime),
    beep: () => {
      const tone = new OscillatorNode(ctx, { frequency: 880 });
      play(tone, tone, ctx.currentTime, 0.12, 0.08, { attack: 0.005 });
    },
    // a charge going off, and the thud of what it cuts loose
    clunk: () => {
      const now = ctx.currentTime;
      hit({ drum: "snare", at: 0, frequency: 900, length: 1, level: 0.3 }, now, ctx.destination);
      hit({ drum: "kick", at: 0, frequency: 110, length: 1.5, level: 0.7 }, now, ctx.destination);
    },
    wake: () => void ctx.resume(),
    close: () => {
      clearInterval(timer);
      void ctx.close();
    },
  };
}
