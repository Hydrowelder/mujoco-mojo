// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import { afterEach, describe, expect, it, vi } from "vitest";

import { CHIME_NOTES, CHIME_PARTIALS, CHIME_VOLUME, chimeLength, playChime, scheduleChime } from "./chime";

// a stand-in for the Web Audio nodes, recording what was scheduled on them
interface FakeParam {
  value: number;
  events: [string, number, number][];
}

function fakeParam(): FakeParam & Record<string, unknown> {
  const param: FakeParam & Record<string, unknown> = { value: 1, events: [] };
  for (const name of ["setValueAtTime", "linearRampToValueAtTime", "exponentialRampToValueAtTime"]) {
    param[name] = (value: number, time: number) => param.events.push([name, value, time]);
  }
  return param;
}

interface FakeNode {
  kind: "gain" | "oscillator";
  gain: FakeParam;
  frequency: FakeParam;
  outputs: FakeNode[];
  started?: number;
  stopped?: number;
}

function fakeContext(): { ctx: BaseAudioContext; nodes: FakeNode[] } {
  const nodes: FakeNode[] = [];
  const make = (kind: FakeNode["kind"]): FakeNode => {
    const node: FakeNode & Record<string, unknown> = {
      kind,
      gain: fakeParam(),
      frequency: fakeParam(),
      outputs: [],
      connect: (to: FakeNode) => {
        node.outputs.push(to);
        return to;
      },
      start: (at: number) => (node.started = at),
      stop: (at: number) => (node.stopped = at),
    };
    nodes.push(node);
    return node;
  };
  const ctx = { createGain: () => make("gain"), createOscillator: () => make("oscillator") };
  return { ctx: ctx as unknown as BaseAudioContext, nodes };
}

describe("the chime's notes", () => {
  it("rise, one after another", () => {
    for (let i = 1; i < CHIME_NOTES.length; i++) {
      expect(CHIME_NOTES[i]!.frequency).toBeGreaterThan(CHIME_NOTES[i - 1]!.frequency);
      expect(CHIME_NOTES[i]!.start).toBeGreaterThan(CHIME_NOTES[i - 1]!.start);
    }
  });

  it("is short, so it is over well before the confetti", () => {
    expect(chimeLength()).toBeLessThan(2.5);
  });

  it("cannot clip, even if every partial of every note peaked at once", () => {
    const peak = CHIME_NOTES.length * CHIME_PARTIALS.reduce((sum, p) => sum + p.level, 0) * CHIME_VOLUME;
    expect(peak).toBeLessThanOrEqual(1);
  });
});

describe("scheduleChime", () => {
  it("plays every partial of every note at its frequency, from its note's start", () => {
    const { ctx, nodes } = fakeContext();
    scheduleChime(ctx, {} as AudioNode, 10);

    const tones = nodes.filter((n) => n.kind === "oscillator");
    expect(tones).toHaveLength(CHIME_NOTES.length * CHIME_PARTIALS.length);
    const expected = CHIME_NOTES.flatMap((note) =>
      CHIME_PARTIALS.map((p) => [note.frequency * p.ratio, 10 + note.start]),
    );
    expect(tones.map((t) => [t.frequency.value, t.started])).toEqual(expected);
  });

  it("strikes each partial and lets it fade out before its tone stops", () => {
    const { ctx, nodes } = fakeContext();
    scheduleChime(ctx, {} as AudioNode, 0);

    for (const tone of nodes.filter((n) => n.kind === "oscillator")) {
      const envelope = tone.outputs[0]!;
      const [set, attack, fade] = envelope.gain.events;
      expect(set).toEqual(["setValueAtTime", 0, tone.started]);
      expect(attack![0]).toBe("linearRampToValueAtTime");
      expect(fade![0]).toBe("exponentialRampToValueAtTime");
      expect(fade![1]).toBeLessThan(0.001);
      expect(fade![2]).toBe(tone.stopped);
    }
  });

  it("sends everything through one gain at the chime's volume, into the destination", () => {
    const { ctx, nodes } = fakeContext();
    const destination = {} as AudioNode;
    scheduleChime(ctx, destination, 0);

    const master = nodes[0]!;
    expect(master.gain.value).toBe(CHIME_VOLUME);
    expect(master.outputs).toEqual([destination]);
    const envelopes = nodes.filter((n) => n.kind === "gain" && n !== master);
    expect(envelopes.every((e) => e.outputs.length === 1 && e.outputs[0] === master)).toBe(true);
  });
});

describe("playChime", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  function stubContext(state: AudioContextState, resumes: boolean) {
    const { ctx, nodes } = fakeContext();
    const audio = Object.assign(ctx, {
      state,
      currentTime: 0,
      destination: {},
      resume: vi.fn(() => {
        if (!resumes) return new Promise(() => {});
        audio.state = "running";
        return Promise.resolve();
      }),
      close: vi.fn(() => Promise.resolve()),
    });
    // a function, not an arrow, since playChime calls it with `new`
    vi.stubGlobal(
      "AudioContext",
      vi.fn(function () {
        return audio;
      }),
    );
    return { audio, nodes };
  }

  it("plays and closes the context once the chime is over", async () => {
    vi.useFakeTimers();
    const { audio, nodes } = stubContext("running", true);
    await playChime();

    expect(nodes.some((n) => n.kind === "oscillator")).toBe(true);
    expect(audio.close).not.toHaveBeenCalled();
    vi.advanceTimersByTime(chimeLength() * 1000 + 1000);
    expect(audio.close).toHaveBeenCalled();
  });

  it("starts a context the browser left suspended when it is allowed to", async () => {
    const { audio, nodes } = stubContext("suspended", true);
    await playChime();

    expect(audio.resume).toHaveBeenCalled();
    expect(nodes.some((n) => n.kind === "oscillator")).toBe(true);
  });

  it("gives up quietly when the browser keeps audio off, rather than playing on the next click", async () => {
    vi.useFakeTimers();
    const { audio, nodes } = stubContext("suspended", false);
    const playing = playChime();
    await vi.advanceTimersByTimeAsync(1000);
    await playing;

    expect(nodes).toEqual([]);
    expect(audio.close).toHaveBeenCalled();
  });
});
