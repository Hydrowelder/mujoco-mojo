// the lander's sound, all made in the browser: a slow synth arpeggio and the engine's rumble

import { random } from "./sim";

// A minor, F, C, G, as the notes of each chord in Hz
const CHORDS = [
  [220, 261.63, 329.63],
  [174.61, 220, 261.63],
  [261.63, 329.63, 392],
  [196, 246.94, 293.66],
];
const BEAT = 0.32; // s
const AHEAD = 0.5; // how far ahead notes are scheduled, s

export interface Sound {
  engine(on: boolean): void;
  close(): void;
}

export function startSound(): Sound {
  const ctx = new AudioContext();

  function note(frequency: number, at: number, length: number, level: number): void {
    const tone = new OscillatorNode(ctx, { type: "triangle", frequency });
    const envelope = new GainNode(ctx, { gain: 0 });
    envelope.gain.setValueAtTime(0, at);
    envelope.gain.linearRampToValueAtTime(level, at + 0.02);
    envelope.gain.exponentialRampToValueAtTime(0.0001, at + length);
    tone.connect(envelope).connect(ctx.destination);
    tone.start(at);
    tone.stop(at + length);
  }

  let beat = 0;
  let next = ctx.currentTime + 0.1;
  const schedule = (): void => {
    // notes missed while the tab was hidden are skipped, not played at once
    next = Math.max(next, ctx.currentTime);
    for (; next < ctx.currentTime + AHEAD; next += BEAT, beat++) {
      const chord = CHORDS[Math.floor(beat / 8) % CHORDS.length]!;
      note(chord[[0, 1, 2, 1][beat % 4]!]! * 2, next, BEAT * 2.5, 0.05);
      if (beat % 8 === 0) note(chord[0]! / 2, next, BEAT * 8, 0.08);
    }
  };
  schedule();
  const timer = setInterval(schedule, 100);

  // looped noise through a low filter
  const noise = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
  const rand = random("rumble");
  noise.getChannelData(0).forEach((_, i, samples) => (samples[i] = rand() * 2 - 1));
  const source = new AudioBufferSourceNode(ctx, { buffer: noise, loop: true });
  const rumble = new GainNode(ctx, { gain: 0 });
  source.connect(new BiquadFilterNode(ctx, { type: "lowpass", frequency: 500 })).connect(rumble).connect(ctx.destination);
  source.start();

  return {
    engine: (on) => rumble.gain.setTargetAtTime(on ? 0.25 : 0, ctx.currentTime, 0.04),
    close: () => {
      clearInterval(timer);
      void ctx.close();
    },
  };
}
