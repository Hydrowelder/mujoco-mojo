// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the Monitor's completion chime, made in the browser with the Web Audio API so no sound file ships with
// Mojo: a rising major arpeggio of struck, bell-like notes. a custom sound (dojo.chime_source) plays through
// the page's <audio> element instead.

export interface ChimeNote {
  frequency: number; // Hz
  start: number; // seconds after the chime begins
  decay: number; // seconds the fundamental takes to fade out
}

export interface ChimePartial {
  ratio: number; // multiple of the note's frequency
  level: number; // loudness at the strike, against the fundamental's 1
}

// C6, E6, G6, then a longer C7
export const CHIME_NOTES: readonly ChimeNote[] = [
  { frequency: 1046.5, start: 0, decay: 0.9 },
  { frequency: 1318.51, start: 0.09, decay: 0.9 },
  { frequency: 1567.98, start: 0.18, decay: 0.9 },
  { frequency: 2093.0, start: 0.27, decay: 1.6 },
];

// a higher partial fades sooner (its decay is the note's divided by its ratio), which is what makes a note
// sound struck rather than held
export const CHIME_PARTIALS: readonly ChimePartial[] = [
  { ratio: 1, level: 1 },
  { ratio: 2, level: 0.35 },
  { ratio: 3, level: 0.12 },
];

// low enough that every partial of every note at its peak at once would still be below full scale
export const CHIME_VOLUME = 0.15;

const ATTACK = 0.005;
// an exponential ramp cannot reach 0, so a note fades to this instead
const SILENT = 0.0001;
// how long a context that a browser started suspended gets to start before the chime is given up
const START_WAIT_MS = 200;

// seconds from the first strike until the last partial has faded out
export function chimeLength(): number {
  return Math.max(...CHIME_NOTES.map((note) => note.start + note.decay));
}

// schedules every partial of every note on `ctx`, `at` seconds into the context's clock
export function scheduleChime(ctx: BaseAudioContext, destination: AudioNode, at: number): void {
  const master = ctx.createGain();
  master.gain.value = CHIME_VOLUME;
  master.connect(destination);
  for (const note of CHIME_NOTES) {
    for (const partial of CHIME_PARTIALS) {
      const start = at + note.start;
      const end = start + note.decay / partial.ratio;
      const envelope = ctx.createGain();
      envelope.gain.setValueAtTime(0, start);
      envelope.gain.linearRampToValueAtTime(partial.level, start + ATTACK);
      envelope.gain.exponentialRampToValueAtTime(SILENT, end);
      envelope.connect(master);
      const tone = ctx.createOscillator();
      tone.frequency.value = note.frequency * partial.ratio;
      tone.connect(envelope);
      tone.start(start);
      tone.stop(end);
    }
  }
}

// plays the chime once, or nothing when the browser keeps audio off (no click on the page yet), as an
// <audio> element's play() would. the context is closed afterwards, since a page may hold only a few
export async function playChime(): Promise<void> {
  const ctx = new AudioContext();
  if (ctx.state !== "running") {
    // resume() can wait for a click indefinitely, so it is not awaited on its own
    await Promise.race([ctx.resume(), new Promise((done) => setTimeout(done, START_WAIT_MS))]);
  }
  if (ctx.state !== "running") {
    await ctx.close();
    return;
  }
  scheduleChime(ctx, ctx.destination, ctx.currentTime);
  setTimeout(() => void ctx.close(), chimeLength() * 1000 + START_WAIT_MS);
}
