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

export interface Sound {
  engine(on: boolean, electric?: boolean): void; // a rocket's, or an electric rotorcraft's motors
  mood(level: number): void; // the tension the music works toward
  crash(): void;
  verdict(landed: boolean): void;
  beep(): void; // a number of the countdown
  clunk(): void; // a stage letting go
  close(): void;
}

export function startSound(): Sound {
  const ctx = new AudioContext();

  const noise = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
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

  // looped noise through a low filter
  const source = new AudioBufferSourceNode(ctx, { buffer: noise, loop: true });
  const rumble = new GainNode(ctx, { gain: 0 });
  source.connect(new BiquadFilterNode(ctx, { type: "lowpass", frequency: 500 })).connect(rumble).connect(ctx.destination);
  source.start();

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

  return {
    engine: (on, electric = false) => {
      const now = ctx.currentTime;
      const wanted = on ? (electric ? "electric" : "rocket") : "";
      if (wanted === running) return;
      running = wanted;
      rumble.gain.setTargetAtTime(wanted === "rocket" ? 0.25 : 0, now, 0.04);
      if (wanted === "electric") motors ??= startMotors();
      if (!motors) return;
      motors.motor.gain.setTargetAtTime(wanted === "electric" ? 0.09 : 0, now, 0.08);
      // the rotors take a moment to spin up, and wind down as they stop
      for (const { whine, frequency } of motors.whines) {
        whine.frequency.setTargetAtTime(wanted === "electric" ? frequency : frequency / 2, now, 0.12);
      }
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
      hit({ drum: "kick", at: 0, frequency: 110, length: 1.5, level: 0.4 }, now, ctx.destination);
    },
    close: () => {
      clearInterval(timer);
      void ctx.close();
    },
  };
}
