// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// GRAVITY's screen: a dialog over the whole page, its keys, and its frames. loaded when first opened

import confetti from "canvas-confetti";

import { CDN } from "../generated/cdn.generated";
import { ease, goalNear, padNear } from "./arrival";
import { Ascent, mach, ORBITAL, SPIN, STAGES, TO_THE_MOON } from "./ascent";
import { startSound, tension, type Sound } from "./audio";
import { countryOf } from "./biomes";
import { CRAFT, drawBackshell, drawFlap, drawLander } from "./craft";
import { drawFloe, drawGhost, drawPlumes } from "./europa";
import { drawHud, drawMap, label, promptLine, small, tapes, touchScreen } from "./hud";
import { ARRIVAL, breakUp, COUNT, drawArrival, drawAscent, drawPadScene, IGNITION } from "./launch";
import { loadMujoco } from "./mujoco";
import { drawPan, PAN, type Picture, type Vista } from "./pan";
import { rankBar, rankOf, showRank } from "./rank";
import { addResult, loadRecord, saveRecord } from "./record";
import { drawScatter } from "./scatter";
import { far, shownDistance, shownSpeed } from "./scale";
import { drawForecast, drawGround, drawPadMarker, drawSky, drawSpace, drawWind, LOOKS, tallFor, viewAt } from "./scenery";
import { AWAY, BURN_BONUS, CHUTE_SPEED, course, CRASH, Flight, groundAt, LIMITS, LOWER_SPEED, PER_RELIGHT, PER_SECOND, PROBE, REST, SKID, STEP, windAt, type Mujoco } from "./sim";
import { drawBowShock, drawChute, drawEntry, drawLowering, drawPlasma, drawRig, drawShed, drawSurvivor, LEAVING } from "./stages";
import { token } from "./token";
import { WORLDS, type World } from "./worlds";
import { drawnSolid, drawWreck, type Impact, shatter, Wreck } from "./wreck";

// where the screen is: on the pad, climbing, looking at how the climb went, on the way to the Moon, or flying a lander
type Phase = "pad" | "ascent" | "result" | "arrival" | "flight";

const KEYS: Record<string, "up" | "left" | "right"> = {
  ArrowUp: "up", KeyW: "up",
  ArrowLeft: "left", KeyA: "left",
  ArrowRight: "right", KeyD: "right",
};
const OUTCOMES = { Succeeded: "text-success-500", "Failed requirements": "text-danger-500", Errored: "text-warning-500" };
const BEAT = 0.5; // s each part of a score takes to go in
const WATCH = 2.2; // s a crash is watched before its verdict shows
// frames a second, and fewer when little is moving, so that a fast screen does not cost a warm laptop
const [FRAMES, CALM_FRAMES] = [60, 30];
const PIXELS = 2e6; // most the scene is drawn at, past which a dense screen's extra ones are not worth their heat
// where the verdict sits: a crash's sits low, so that the wreck shows over it, and a rover's to the side of its waving
const MIDDLE = ["top-1/2", "left-1/2", "-translate-1/2", "max-h-[95%]"];
const LOW = ["bottom-3", "left-1/2", "-translate-x-1/2", "max-h-[min(45%,21rem)]"];
const SIDE = ["top-1/2", "right-3", "-translate-y-1/2", "max-h-[95%]"];
// a scorecard under a wreck needs more height than a briefing does
const UNDER = ["bottom-3", "left-1/2", "-translate-x-1/2", "max-h-[70%]"];
// widths at which a scorecard takes two columns. the one aside waits for a window that keeps the rover in sight
const WIDE = "sm:w-[34rem]";
const WIDE_ASIDE = "xl:w-[34rem]";
// and what lifts a briefing clear of the buttons under the thumbs on a touch screen
const CLEAR = ["pointer-coarse:bottom-20", "pointer-coarse:portrait:bottom-40"];

// a button held or pressed by a thumb
const thumb = (does: string, name: string, text: string): string =>
  `<button type="button" ${does} aria-label="${name}" class="pointer-events-auto h-16 min-w-16 touch-none rounded-full border border-slate-500 bg-slate-900/70 px-3 text-sm font-black text-slate-100 active:bg-accent-500/60">${text}</button>`;

const ball = (name: string): string => {
  const [lit, shade] = LOOKS[name]!.ball;
  return `<span class="mr-1.5 inline-block size-3 rounded-full align-[-1px] pointer-coarse:mr-0 pointer-coarse:size-4" style="background: radial-gradient(circle at 35% 35%, ${lit}, ${shade})"></span>`;
};

// a button of the bar, which on a touch screen is only its icon
const PICK = "btn-secondary-sm inline-flex items-center justify-center pointer-coarse:size-9 pointer-coarse:p-0";
const ROCKET = `<svg aria-hidden="true" class="hidden size-5 pointer-coarse:block" viewBox="0 0 24 24" fill="currentColor"><path d="M12 2c3 2.5 4.5 6 4.5 10v5h-9v-5C7.5 8 9 4.5 12 2ZM6 13v6l-3 3v-6Zm12 0 3 3v6l-3-3ZM9.5 19h5L12 23Z"/></svg>`;

// a key that a touch screen has as the button for staging
const STAGE_KEY = `<span class="pointer-coarse:hidden"><kbd>Space</kbd></span><span class="hidden font-bold pointer-coarse:inline">Stage</span>`;

// where a forecast comes down `after` s, told from the pad: short of it or past it, going the way the flight is, but to
// one side of it for a probe out of its shell, which can go either way
function miss(flight: Flight, x: number, after: number): string {
  const { course, vx, world, shelled } = flight;
  const { pad } = course;
  const off = goalNear({ ...course, pad: { ...pad, x: flight.padAt(after) } }, x).x - x; // m the pad will be to the right of there
  if (Math.abs(off) <= pad.half) return "ON THE PAD";
  const by = far(shownDistance(world, Math.abs(off)));
  if (world.glider && !shelled) return `${by} ${off > 0 ? "LEFT" : "RIGHT"} OF PAD`;
  return `${by} ${off * (vx < 0 ? -1 : 1) > 0 ? "SHORT OF" : "PAST"} PAD`;
}

// a key as the Dojo draws one
const cap = (name: string): string => `<kbd>${name}</kbd>`;

// a part of the info tooltip, which holds what is the same on every world
const about = (title: string, text: string): string =>
  `<p class="mt-2 font-black tracking-widest text-slate-400 uppercase">${title}</p><p>${text}</p>`;

const SCREEN = `
  <canvas data-scene class="fixed top-0 left-0 h-dvh w-full outline-none" tabindex="-1"></canvas>
  <canvas data-confetti class="pointer-events-none absolute inset-0 size-full"></canvas>
  <div data-bar class="absolute inset-x-0 top-0 flex flex-wrap items-center gap-2 p-3 pointer-coarse:gap-1 pointer-coarse:p-2">
    <span class="mr-2 font-black tracking-widest uppercase pointer-coarse:hidden">Gravity</span>
    <button type="button" data-launch class="${PICK}">${cap("L")}${ROCKET}<span class="ml-2 pointer-coarse:sr-only">Launch</span></button>
    ${WORLDS.map((w, i) => `<button type="button" data-world="${i}" class="${PICK}">${cap(`${i + 1}`)}<span class="ml-2 pointer-coarse:ml-0">${ball(w.name)}<span class="pointer-coarse:sr-only">${w.name}</span></span></button>`).join("")}
  </div>
  <div data-note class="pointer-events-none absolute top-16 left-4 font-mono text-xs whitespace-pre text-slate-200 [text-shadow:0_0_3px_black]"></div>
  <div data-panel class="@container absolute w-96 max-w-[calc(100%-1.5rem)] overflow-y-auto rounded-2xl border border-slate-700 bg-slate-900/90 p-5 text-center [@media(max-height:519px)]:p-3" hidden></div>
  <div data-touch class="pointer-events-none absolute inset-x-0 bottom-3 hidden items-end justify-between px-3 select-none [-webkit-touch-callout:none] pointer-coarse:flex portrait:bottom-20">
    <div class="flex gap-2">${thumb('data-hold="up"', "Thrust", "↑")}${thumb("data-act", "Stage", "STAGE")}</div>
    <div class="mr-6 flex gap-2">${thumb('data-hold="left"', "Turn left", "←")}${thumb('data-hold="right"', "Turn right", "→")}</div>
  </div>
  <div class="group absolute right-3 bottom-3">
    <svg tabindex="0" aria-label="How this works" class="size-5 cursor-help text-ink-muted transition-colors hover:text-accent-400" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
      <circle cx="12" cy="12" r="10" />
      <path stroke-linecap="round" stroke-linejoin="round" d="M12 16v-4m0-4h.01" />
    </svg>
    <div class="tooltip-panel top-auto right-0 bottom-full mt-0 mb-2 max-h-[75dvh] w-80 overflow-y-auto text-xs leading-relaxed text-ink-body group-focus-within:tooltip-shown">
      ${about("Launch", `Hold ${cap("↑")} to count down a Saturn V. Steer with ${cap("←")} ${cap("→")}, and press ${STAGE_KEY} to drop a spent stage. Its masses and thrusts are the real ones, with time sped up. The Earth's spin already has it going ${SPIN} m/s to the right.`)}
      ${about("Landers", `Each starts in orbit, and its clock at its first burn. ${STAGE_KEY} does whatever comes next: open a chute, cut it away, or start lowering a sky crane's rover. The dashed line is where you would come down if you did nothing more. The instruments read in each world's real figures, though what you fly is far smaller, and are true close to the ground. Once a rover is down and still it is cut free, and its crane has to get ${AWAY} m to the side.`)}
      ${about("No engine", `Venus's probe is carried by the winds aloft while under its chute, and the dashed line is where it would fall if cut loose now. After that ${cap("←")} ${cap("→")} work a flap that glides it.`)}
      ${about("Europa", "The pad is a floe adrift on open water, so your drift is measured from it. It tips under a lander set down off its middle, far enough off to slide you into the sea. Geysers erupt on a rhythm, steaming just before, and the dashed line does not foresee them.")}
      ${about("Score", `Every second costs ${PER_SECOND} points. Fuel left, a soft touchdown, and landing near the middle earn more, and so do long burns: a single one earns ${BURN_BONUS}, less ${PER_RELIGHT} for each time you light the engine again. A sky crane's stop counting once its rover starts down. With no engine, it is the middle that counts. The total ranks from F to S as a share of each world's par.`)}
      ${about("Crashes", `The hull touching the ground, touching down faster than ${CRASH} m/s (${SKID} m/s sideways) or before a heat shield or chute is off, and a sky crane itself touching anything. A probe's crush ring takes up to ${PROBE.crash} m/s (${PROBE.skid} m/s sideways), and its ball may touch.`)}
      ${about("Steering", "The tilt stays until you turn back, and so do a heat shield's bank and a flap.")}
      <div class="pointer-coarse:hidden">${about("Keys", `${cap("R")} restarts, ${cap("M")} mutes, ${cap("L")} goes to the launch pad, ${cap("1")} to ${cap("6")} change world, and ${cap("Esc")} closes.`)}</div>
      ${about("Under the hood", "The lander's model was generated with MuJoCo Mojo, and MuJoCo itself solves its dynamics and contacts right here in your browser. The courses change every day, and everyone gets the same ones.")}
    </div>
  </div>
`;

// the briefing a small screen has room for
function short(world: World): string {
  const goal = world.glider
    ? "No engine: cut your chute and glide onto the pad."
    : world.crane
      ? "Lower the rover onto the pad, then fly clear."
      : world.floe
        ? "Land on the drifting floe."
        : "Land on the pad.";
  return `<div data-game-keys><p class="text-base font-black">${world.name}</p>
    <p class="text-xs">You fly <b>${CRAFT[world.name]!.name}</b></p>
    <p class="mt-1 text-xs">${world.shell ? `${cap("←")} ${cap("→")} bank your shell. ` : ""}${goal}</p>
    <p class="mt-1 text-xs font-bold">Press ${cap("↑")} to take over.</p></div>`;
}

function briefing(world: World, date: string): string {
  const mass = (world.mass + (world.shell?.mass ?? 0)).toLocaleString("en-US");
  const how = world.shell ? `${cap("←")} ${cap("→")} bank your shell, and ${STAGE_KEY} drops what you are done with.` : "The clock starts with your first burn.";
  const goal = world.glider
    ? "There is no engine: ride the upper wind on your chute, then cut it and glide onto the pad."
    : world.crane
      ? `Then ${STAGE_KEY} lowers the rover. Set it on the pad, and fly the crane away.`
      : `${world.floe ? "The pad is a drifting floe that tips off center: match its drift, and watch the geysers. " : ""}Land on the pad under ${LIMITS.vertical} m/s down, ${LIMITS.horizontal} m/s sideways, and ${LIMITS.tilt}° of tilt.`;
  const power = world.glider ? "no engine" : `${(world.thrust / 1000).toFixed(1)} kN`;
  return `<div data-game-keys><p class="text-lg font-black">${world.name}</p>
    <p class="text-sm font-bold text-accent-400">Daily course for ${date}</p>
    <p class="mt-2 text-sm">You fly <b>${CRAFT[world.name]!.name}</b></p>
    <p class="text-xs text-slate-400">${mass} kg · ${power} · ${world.gravity} m/s²</p>
    <p class="mt-2 text-xs">You are in orbit, ${far(world.real.height)} up at ${world.real.speed.toLocaleString("en-US")} m/s. ${how} ${goal}</p>
    <p class="mt-3 text-sm font-bold">${cap("↑")} thrusts, and ${cap("←")} ${cap("→")} ${world.shell ? "bank" : "turn"}. Press one to take over.</p></div>`;
}

// what there is to let go of, and whether it can be yet
function prompt({ world, cover, speed, rig, lowered, rover, x, settling }: Flight): string | undefined {
  const key = touchScreen() ? "STAGE" : "SPACE";
  if (cover === "shell") {
    const opens = Math.round(shownSpeed(world, CHUTE_SPEED)).toLocaleString("en-US");
    return speed > CHUTE_SPEED ? `← → BANK TO STEER · CHUTE OPENS BELOW ${opens} m/s` : `${key} OPENS THE DROGUE CHUTE`;
  }
  if (cover === "chute") return world.glider ? `${key} CUTS THE CHUTE · THE LINE IS WHERE YOU WOULD FALL` : `${key} CUTS THE CHUTE AWAY`;
  if (world.glider) return "← → WORK THE FLAP";
  if (!world.crane) return;
  if (lowered) return `FLY THE SKY CRANE CLEAR · ${Math.ceil(AWAY - Math.abs(x - rover!.x))} m TO GO`;
  if (rig && settling) return "ROVER DOWN · GET READY TO FLY CLEAR";
  if (rig) return rig.paying ? "HOLD STEADY WHILE THE WINCH RUNS" : "SET THE ROVER DOWN GENTLY";
  return speed > LOWER_SPEED ? `SLOW BELOW ${LOWER_SPEED} m/s TO LOWER THE ROVER` : `${key} LOWERS THE ROVER`;
}

// how a climb went, with `best` the speed there was to beat
function report(ascent: Ascent, best: number | undefined): string {
  const speed = Math.round(ascent.vx);
  const amount = (value: number): string => value.toLocaleString("en-US");
  const fresh = !ascent.crashed && speed > (best ?? SPIN);
  return `<p class="text-lg font-black ${ascent.crashed ? "text-warning-500" : "text-success-500"}">${ascent.crashed ? "The stack hit the ground" : "Engine cut-off"}</p>
    ${ascent.crashed ? "" : `<p class="mt-2 text-3xl font-black">${amount(speed)} m/s</p>`}
    <p class="mt-2 text-sm font-bold text-accent-400">${fresh ? "New best today!" : best === undefined ? "" : `Best today: ${amount(best)} m/s`}</p>
    <p class="mt-1 text-xs text-slate-400 [@media(max-height:519px)]:hidden">Low orbit takes about ${amount(ORBITAL)} m/s, and the Moon about ${amount(TO_THE_MOON)}.</p>
    <div class="mt-3 flex justify-center gap-2">
      <button type="button" data-launch class="btn-secondary-sm inline-flex items-center gap-2">${cap("R")}Launch again</button>
      <button type="button" data-moon class="btn-secondary-sm inline-flex items-center gap-2">${cap("Enter")}On to the Moon</button>
    </div>`;
}

// the Dojo's sound switch, which its mute button flips
export interface Speaker {
  muted(): boolean;
  toggle(): void;
}

let open = false;

export function openLander(speaker: Speaker): void {
  if (open) return;
  open = true;

  const dialog = document.createElement("dialog");
  dialog.className = "dark m-0 h-dvh max-h-none w-full max-w-none overflow-hidden bg-black p-0 text-slate-100";
  dialog.setAttribute("aria-label", "Gravity");
  dialog.setAttribute("data-tour-skip", "");
  dialog.setAttribute("data-gravity", "");
  dialog.innerHTML = SCREEN;
  const part = <T extends HTMLElement>(selector: string): T => dialog.querySelector<T>(selector)!;
  // the page's own mute and close buttons
  const controls = document.getElementById("lander-controls") as HTMLTemplateElement;
  part("[data-bar]").appendChild(controls.content.cloneNode(true));
  document.body.appendChild(dialog);
  const focused = document.activeElement as HTMLElement | null;
  dialog.showModal();
  // the page behind is covered, so it is not worth painting
  const behind = document.body.style.visibility;
  document.body.style.visibility = "hidden";
  dialog.style.visibility = "visible";

  const scene = part<HTMLCanvasElement>("[data-scene]");
  const panel = part("[data-panel]");
  const note = part("[data-note]");
  const touch = part("[data-touch]");
  const thumbs = touchScreen();
  let ctx = scene.getContext("2d")!; // or a layer, while one is drawn
  const burst = confetti.create(part<HTMLCanvasElement>("[data-confetti]"), { resize: true });

  const record = loadRecord();
  const moon = WORLDS.findIndex((w) => w.name === "Moon");
  // the flight the launch leads into
  const moonDay = course(WORLDS[moon]!, `${record.date}:Moon`);
  const held = { up: false, left: false, right: false };
  let mujoco: Mujoco | null = null;
  let unreachable = false;
  let flight: Flight | null = null;
  let chosen = moon;
  let phase: Phase = "pad";
  let count = 0; // s of the countdown
  let ascent = new Ascent();
  let ended = 0; // s since the climb was over
  let arrival = 0; // s into the way to the Moon
  let elapsed = 0; // s the screen has been up
  let trial = 0; // 0 until the first key of a flight
  let sound: Sound | null = null;
  let last = performance.now();
  let owed = 0;
  let before = { x: 0, z: 0, pitch: 0 }; // where the lander was a physics step ago
  let tall = 150; // height of the view, m
  let frame = 0;
  let blown = 0; // how far the air has traveled, m
  // a score still adding up
  let tally: { t: number; parts: number[]; score: number; toBeat: number | undefined; par: number } | null = null;
  let wreck: Wreck | null = null;
  let watching = 0; // s until the verdict of a wreck or of a crane seen off shows
  let waving = 0; // s since a rover was cut free
  let lowering = 0; // s since its crane got clear
  let level = -1; // the world on screen, or -1 for the launch
  // the way there, while it shows
  let pan: {
    t: number; way: 1 | -1; old: Picture;
    front: CanvasRenderingContext2D; sky: CanvasRenderingContext2D; land: CanvasRenderingContext2D;
  } | null = null;
  let vista: Vista | undefined; // what lies behind the frame last drawn

  function say(html: string, place = MIDDLE): void {
    panel.classList.remove(...MIDDLE, ...LOW, ...SIDE, ...UNDER, ...CLEAR, WIDE, WIDE_ASIDE);
    panel.classList.add(...place);
    panel.innerHTML = html;
    panel.hidden = !html;
  }

  function sync(): void {
    if (speaker.muted()) {
      sound?.close();
      sound = null;
    } else {
      sound ??= startSound();
    }
  }

  // a clear layer the size of the screen, drawn in the same pixels
  function layer(): CanvasRenderingContext2D {
    const canvas = document.createElement("canvas");
    [canvas.width, canvas.height] = [scene.width, scene.height];
    const on = canvas.getContext("2d")!;
    const ratio = scene.width / (scene.clientWidth || scene.width);
    on.setTransform(ratio, 0, 0, ratio, 0, 0);
    return on;
  }

  // draws what stands in the level as it is now onto `on`, and returns what lies behind it
  function apart(on: CanvasRenderingContext2D, dt: number): Vista | undefined {
    const screen = ctx;
    ctx = on;
    vista = undefined;
    draw(dt, true);
    ctx = screen;
    return vista;
  }

  function settle(): void {
    pan = null;
    panel.style.opacity = note.style.opacity = "";
  }

  // starts the flight to another level from this one. the arrival at the Moon has its own way there, and from there
  function leave(to: Phase): void {
    const next = to === "flight" || to === "arrival" ? chosen : -1;
    const from = level;
    level = next;
    if (next === from) return;
    settle();
    if (to === "arrival" || phase === "arrival" || window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return;
    const old = layer();
    const behind = apart(old, 0);
    if (!behind) return;
    // outward from the Sun is to the right, and the launch is left of every world
    pan = { t: 0, way: next > from ? 1 : -1, old: { vista: behind, front: old.canvas }, front: layer(), sky: layer(), land: layer() };
    panel.style.opacity = note.style.opacity = "0";
  }

  // moves the screen on to `to`, dropping whatever was being flown, and marks the bar's button for it
  function show(to: Phase): void {
    leave(to);
    phase = to;
    say("");
    trial = 0;
    owed = 0;
    tally = null;
    ended = 0;
    wreck?.free();
    wreck = null;
    watching = 0;
    waving = 0;
    lowering = 0;
    flight?.free();
    flight = null;
    sound?.engine(false);
    const landing = to === "flight" || to === "arrival";
    dialog.querySelectorAll<HTMLElement>("[data-world]").forEach((button, i) => button.classList.toggle("ring-2", landing && i === chosen));
    part("[data-bar] [data-launch]").classList.toggle("ring-2", !landing);
    scene.focus();
  }

  function toPad(): void {
    show("pad");
    count = 0;
    ascent = new Ascent();
  }

  function toMoon(): void {
    chosen = moon;
    arrival = 0;
    show("arrival");
  }

  // a new flight on the chosen world, already going by in orbit, which waits for a key to be taken over
  function reset(index = chosen): void {
    chosen = index;
    show("flight");
    if (!mujoco) {
      say(
        unreachable
          ? `<p class="font-black">No signal</p><p class="mt-2 text-sm text-slate-300">MuJoCo ${CDN.mujoco.version} comes from a CDN, and could not be loaded.</p><button type="button" data-again class="btn-secondary-sm mt-3 inline-flex items-center gap-2">${cap("R")}Try again</button>`
          : `<p class="text-sm">Acquiring signal...</p>`,
      );
      return;
    }
    const world = WORLDS[chosen]!;
    const day = course(world, `${record.date}:${world.name}`);
    flight = new Flight(mujoco, world, day);
    before = pose(flight);
    tall = tallFor(day.start.z, day.pad.z);
    // low, so that the lander shows over it
    const cramped = small(scene.clientWidth, scene.clientHeight);
    say(cramped ? short(world) : briefing(world, record.date), [...LOW, ...CLEAR]);
  }

  async function load(): Promise<void> {
    unreachable = false;
    try {
      mujoco = await loadMujoco();
    } catch (error) {
      console.warn("GRAVITY could not load MuJoCo", error);
      unreachable = true;
    }
    // a flight that was waiting for it
    if (dialog.open && phase === "flight") reset();
  }

  // adds the points up a part at a time, and only then says how the total stands against `toBeat`, the best before it
  function tallyUp(dt: number): void {
    if (!tally) return;
    const { parts, score, toBeat } = tally;
    tally.t += dt;
    const at = tally.t / BEAT; // how many parts have gone in, the last maybe partway
    panel.querySelectorAll("[data-point]").forEach((row, i) => row.classList.toggle("invisible", i > at));
    const sum = parts.reduce((total, value, i) => total + value * Math.max(0, Math.min(1, at - i)), 0);
    part("[data-score]").textContent = `${Math.max(0, Math.round(sum))} pts`;
    showRank(panel, Math.max(0, Math.round(sum)), tally.par);
    if (at < parts.length) return;
    if (toBeat !== undefined) {
      part("[data-call]").textContent = score > toBeat ? "New best score!" : score < toBeat ? `${toBeat - score} pts short of your best` : "Tied your best";
      if (score > toBeat) part("[data-score]").classList.add("text-success-500");
    }
    part("[data-after]").classList.remove("invisible");
    void burst({ particleCount: 160, spread: 100, origin: { y: 0.6 } });
    tally = null;
  }

  // the climb is over, one way or the other
  function conclude(): void {
    phase = "result";
    sound?.engine(false);
    const best = record.launch;
    say(report(ascent, best), LOW);
    // without MuJoCo there is only the blast to show
    if (ascent.crashed && mujoco) wreck = breakUp(mujoco, ascent, `launch:${record.date}`);
    if (ascent.crashed) return sound?.crash();
    sound?.verdict(true);
    // the spin alone is no achievement
    if (Math.round(ascent.vx) <= (best ?? SPIN)) return;
    record.launch = Math.round(ascent.vx);
    saveRecord(record);
    void burst({ particleCount: 160, spread: 100, origin: { y: 0.6 } });
  }

  function finish(done: Flight): void {
    const verdict = done.verdict!;
    const world = done.world.name;
    const landed = verdict.outcome === "Succeeded";
    const previous = record.best[world];
    const toBeat = previous?.score;
    const gained = landed && previous ? previous.time - done.time : 0; // s off the fastest
    if (landed) {
      addResult(record, world, verdict.score, done.time);
      saveRecord(record);
      tally = { t: 0, parts: verdict.points.map(([, value]) => value), score: verdict.score, toBeat, par: done.world.par };
    }
    // a crash has had its phrase already, with its noise
    if (!wreck) sound?.verdict(landed);
    const fuel = Math.round((100 * done.fuel) / done.tank);
    const spent = done.world.glider ? "" : ` · ${fuel}% fuel · ${done.burns} ${done.burns === 1 ? "burn" : "burns"}`;
    const rank = rankOf(verdict.score, done.world.par).letter;
    const line = `GRAVITY ${record.date} · ${world} · trial ${trial} · ${verdict.outcome} · rank ${rank} · ${verdict.score} pts · ${done.time.toFixed(1)} s${spent}`;
    const best = record.best[world];
    const craft = CRAFT[world]!;
    // a short screen has no room to spare a scorecard anywhere but the middle
    const low = scene.clientHeight < 520;
    const aside = !!done.lowered && !wreck && !low;
    const place = low ? MIDDLE : wreck ? UNDER : aside ? SIDE : MIDDLE;
    say(`<div class="@md:grid @md:grid-cols-2 @md:items-center @md:gap-x-5">
        <div>
          <p class="text-lg font-black ${OUTCOMES[verdict.outcome]}">${verdict.outcome}</p>
          <p class="text-sm text-slate-300">${verdict.reason}</p>
          <ul class="mt-3 space-y-1 text-left font-mono text-xs">${verdict.checks
            .map((c) => `<li class="${c.passed ? "text-success-500" : "text-danger-500"}">${c.passed ? "✓" : "✗"} ${c.name}: ${c.value}</li>`)
            .join("")}</ul>
          <p class="mt-3 text-2xl font-black">${done.time.toFixed(1)} s</p>
          ${gained > 0 ? `<p data-faster class="text-sm font-bold text-success-500">New fastest today, by ${gained.toFixed(1)} s!</p>` : ""}
        </div>
        <div>
          <ul class="mt-2 font-mono text-xs text-slate-300">${verdict.points
            .map(([name, value]) => `<li data-point class="invisible flex justify-between"><span>${name}</span><span>${value > 0 ? "+" : ""}${value}</span></li>`)
            .join("")}</ul>
          <p class="mt-1 flex justify-between border-t border-slate-700 pt-1 text-2xl font-black"><span>Total</span><span data-score>${landed ? 0 : verdict.score} pts</span></p>
          <p data-call class="text-sm font-bold text-accent-400">${landed && toBeat !== undefined ? `Score to beat: ${toBeat} pts` : ""}</p>
          ${rankBar()}
        </div>
      </div>
      <div data-after class="${landed ? "invisible" : ""}">
        <p class="mt-1 text-xs text-slate-400">${best ? `Today: fastest ${best.time.toFixed(1)} s · best ${best.score} pts` : "No landing yet today"}</p>
        <input data-line readonly aria-label="Result" value="${line}" class="mt-2 w-full rounded bg-slate-800 px-2 py-1 font-mono text-xs [@media(max-height:519px)]:sr-only" />
      </div>
      <div class="mt-3 flex flex-wrap items-center justify-center gap-2">
        <button type="button" data-again class="btn-secondary-sm inline-flex items-center gap-2">${cap("R")}Fly again</button>
        <button type="button" data-copy class="btn-secondary-sm inline-flex items-center gap-2">${cap("C")}<span>Copy result</span></button>
        <a href="https://en.wikipedia.org/wiki/${craft.wiki}" target="_blank" rel="noopener noreferrer" class="ml-1 text-xs text-accent-400 underline">${craft.name} on Wikipedia</a>
      </div>`, [...place, aside ? WIDE_ASIDE : WIDE]);
    // a landing's fills as its score counts up
    showRank(panel, 0, done.world.par);
  }

  // a flight that has its verdict. a crash comes apart first, and a crane flown clear is watched leaving
  function end(done: Flight): void {
    if (done.verdict!.outcome !== "Errored") {
      if (done.lowered) watching = LEAVING;
      else finish(done);
      return;
    }
    const { world, arrival, shelled } = done;
    const part = done.broke ?? undefined;
    // the rover's share of the mass, once the two are apart
    const rover = part ? world.crane!.rover : 0;
    const { x, z, pitch } = part === "rover" ? done.rover! : done;
    const at: Impact = { x, z, pitch, arrival, mass: part === "rover" ? rover : done.mass - rover, shelled, part };
    const seed = `wreck:${trial}`;
    wreck = new Wreck(mujoco!, world, done.footing, shatter(seed, drawnSolid(world.name, shelled, part)), at, seed);
    watching = WATCH;
    sound?.crash();
  }

  // drops what comes off next, if it can yet
  function stage(): void {
    if (phase === "ascent") {
      if (ascent.separate()) sound?.clunk();
      return;
    }
    if (phase !== "flight" || !flight || !trial) return;
    if (flight.act()) sound?.clunk();
  }

  function pose(of: Flight): typeof before {
    return { x: of.x, z: of.z, pitch: of.pitch };
  }

  function begin(): void {
    before = pose(flight!);
    trial = ++record.trials;
    saveRecord(record);
    say("");
  }

  // a flight that waits under its briefing
  function takeOver(): void {
    if (flight && !trial && !panel.hidden) begin();
  }

  // the buttons for thumbs: what they hold down, and what comes off next
  function onThumb(e: PointerEvent): void {
    const button = (e.target as HTMLElement).closest("button");
    if (!button) return;
    const down = e.type === "pointerdown";
    const key = button.dataset.hold as keyof typeof held | undefined;
    if (down) {
      e.preventDefault();
      sound?.wake();
    }
    if (key) {
      held[key] = down;
      if (down) takeOver();
    } else if (down) stage();
  }

  for (const type of ["pointerdown", "pointerup", "pointercancel", "lostpointercapture"] as const) touch.addEventListener(type, onThumb);
  // a long press is a hold, not a menu
  touch.addEventListener("contextmenu", (e) => e.preventDefault());
  // there is no Enter to skip the way to the Moon with
  scene.addEventListener("click", () => {
    if (thumbs && phase === "arrival") reset(moon);
  });

  function onKey(e: KeyboardEvent): void {
    // the page under the game hears no keys
    e.stopImmediatePropagation();
    const down = e.type === "keydown";
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const key = KEYS[e.code];
    if (down && e.code === "Escape") {
      e.preventDefault();
      dialog.close();
    } else if (down && e.code === "KeyM") {
      speaker.toggle();
      sync();
    } else if (e.code === "Space") {
      // on the way up and on the way down alike
      e.preventDefault();
      if (down && !e.repeat) stage();
    } else if (key) {
      e.preventDefault();
      held[key] = down;
      // a key still held from before does not start the next flight
      if (down && !e.repeat) takeOver();
    } else if (down && e.code === "KeyL") {
      toPad();
    } else if (down && e.code === "KeyR") {
      if (phase !== "flight") return toPad();
      if (!mujoco) void load();
      reset();
    } else if (down && e.code === "Enter" && (phase === "pad" || phase === "arrival" || phase === "result")) {
      e.preventDefault();
      if (e.repeat) return;
      // skips the launch, or what is left of the way there
      if (phase === "result") toMoon();
      else reset(moon);
    } else if (down && e.code === "KeyC") {
      // there only while a verdict is up
      dialog.querySelector<HTMLButtonElement>("[data-copy]")?.click();
    } else if (down && WORLDS[Number(e.key) - 1]) {
      reset(Number(e.key) - 1);
    }
  }

  dialog.addEventListener("click", (e) => {
    const button = (e.target as HTMLElement).closest("button");
    // the thumbs' buttons go by their pointers, not clicks
    if (!button || touch.contains(button)) return;
    if (button.dataset.world) reset(Number(button.dataset.world));
    else if ("launch" in button.dataset) toPad();
    else if ("moon" in button.dataset) toMoon();
    else if ("again" in button.dataset) {
      if (!mujoco) void load();
      reset();
    }
    else if ("close" in button.dataset) dialog.close();
    else if ("copy" in button.dataset) {
      // what is still hidden cannot be selected, so the count ends now
      tallyUp(Infinity);
      // selected inside the dialog, since the page under a modal dialog cannot be
      part<HTMLInputElement>("[data-line]").select();
      button.querySelector("span")!.textContent = document.execCommand("copy") ? "Copied" : "Copy failed";
    } else {
      // the mute button, which has flipped the switch by now
      sync();
      scene.focus();
    }
  });

  // the lines at the top left, rewritten only when they change, since each rewrite lays the page out again
  function write(text: string): void {
    if (note.textContent !== text) note.textContent = text;
  }

  // `bare` leaves out the sky, the ground, and the instruments
  function draw(dt: number, bare = false): void {
    const [w, h] = [scene.clientWidth, scene.clientHeight];
    // a closing dialog has no size, and a frame can land before its close event stops them
    if (!w || !h) return;
    const ratio = Math.min(window.devicePixelRatio || 1, Math.max(1, Math.sqrt(PIXELS / (w * h))));
    if (scene.width !== Math.round(w * ratio) || scene.height !== Math.round(h * ratio)) {
      scene.width = Math.round(w * ratio);
      scene.height = Math.round(h * ratio);
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    if (phase !== "flight" || !flight) write("");
    if (flight?.lowered) waving += dt;
    if (flight?.lowered && flight.verdict) lowering += dt;
    // no pointer over the scene while something is under way. it still shows over the buttons
    const busy = phase === "ascent" || phase === "arrival" || (phase === "pad" && count > 0) || (trial > 0 && !flight?.verdict);
    scene.style.cursor = busy ? "none" : "";
    if (phase === "pad") {
      vista = drawPadScene(ctx, w, h, count, elapsed, bare);
      return;
    }
    if (phase === "ascent" || phase === "result") {
      vista = drawAscent(ctx, w, h, ascent, elapsed, record.launch, ended, wreck, bare);
      return;
    }
    if (phase === "arrival") return drawArrival(ctx, w, h, Math.min(arrival, ARRIVAL), moonDay, ascent.pitch);
    // a flight being left is still in its own world, whichever has been chosen since
    const world = flight?.world ?? WORLDS[chosen]!;
    if (!flight) return drawSky(ctx, world.name, w, h, h * 0.8);

    const { pad } = flight.course;
    // a screen's frames fall between physics steps, so the lander is drawn partway through the last one. without this it
    // stutters wherever the refresh rate does not divide the step rate
    const share = flight.verdict ? 1 : owed / STEP;
    const now = pose(flight);
    const between = (from: number, to: number): number => from + (to - from) * share;
    const [x, z, pitch] = [between(before.x, now.x), between(before.z, now.z), between(before.pitch, now.pitch)];
    // smoothly, so uneven ground does not shake the view
    tall += (tallFor(z, pad.z) - tall) * (1 - Math.exp(-3 * dt));
    // once a crane is clear, the view goes back to its rover, which is waving
    const gone = flight.lowered && flight.verdict && !wreck ? flight.rover : null;
    const back = gone ? ease(lowering / LEAVING) : 0;
    const flown = viewAt(w, h, x + ((gone?.x ?? x) - x) * back, z + ((gone?.z ?? z) - z) * back, tall);
    // a wreck is kept below the note at the top and above where its verdict sits, all the while so the view moves once
    const view = wreck ? wreck.view(flown, { left: 0, top: 70, right: w, bottom: h - 12 - Math.min(0.45 * h, 336) }) : flown;
    const { scale, sx, sy } = view;

    blown += flight.wind * dt;
    const eye = { along: view.middle, up: z - pad.z - REST };
    const day = flight.course;
    const ground = (at: number): number => groundAt(day, at);
    const country = countryOf(world.name, day.pad.x, day.period);
    const [horizon, gusted] = [sy(pad.z), blown];
    const behind: Vista = {
      sky: (on, along, across) => {
        // 0.4 of the way down the screen is where the pad is once the lander stands on it
        drawSky(on, world.name, w, h, horizon, { ...eye, along: eye.along + along }, gusted, h * 0.4, across);
        // high over a world with air, the sky gives way to space, well before the ground comes into sight
        if (world.density) drawSpace(on, world.name, w, h, ease((z - pad.z - 140) / 220), view.middle);
      },
      surface: (across) => sy(ground(view.middle + (across - w / 2) / scale)),
      land: (on, surface, shift) => {
        const moved = { ...view, sx: (at: number) => sx(at) - shift };
        drawGround(on, world.name, (at) => (sy(0) - surface(sx(at))) / scale, pad.z, world.liquid, moved, country);
      },
    };
    vista = behind;
    if (!bare) behind.sky(ctx, 0, 0);
    // behind the ground, which hides what would blow under it
    drawWind(ctx, world.name, w, h, flight.wind, blown, eye);
    if (!bare) drawGround(ctx, world.name, ground, pad.z, world.liquid, view, country);
    const { floe } = flight;
    const marked = goalNear({ ...day, pad: flight.pad }, view.middle);
    if (floe) drawFloe(ctx, view, { ...floe, x: marked.x }, world.liquid!);
    drawScatter(ctx, world.name, view, ground, marked, world.liquid, 0, country);
    ctx.save();
    if (floe) {
      // the pad tips with the floe it is on, about the floe's middle
      ctx.translate(sx(marked.x), sy(floe.z));
      ctx.rotate(floe.pitch);
      ctx.translate(-sx(marked.x), -sy(floe.z));
    }
    // the windsock is on the ground, under whatever blows aloft
    drawPadMarker(ctx, view, marked, world.wind ? windAt(world, day, flight.time) / world.wind : undefined);
    ctx.restore();
    drawPlumes(ctx, view, day, (at) => Math.max(ground(at), world.liquid ?? 0), flight.since);
    drawShed(ctx, view, flight, ground);
    // none close to the ground, where it would only flicker about the lander's feet
    const ahead = bare || flight.verdict || flight.rig || flight.altitude < 5 ? undefined : flight.forecast();
    const impact = ahead?.impact;
    if (ahead) drawForecast(ctx, view, ahead.path, impact ? [impact.x, impact.z] : undefined);
    // and where the floe will have got to by then
    if (floe && impact) drawGhost(ctx, view, padNear({ ...day, pad: { ...day.pad, x: flight.padAt(impact.time) } }, marked.x).x, day.pad.z, token("success"));

    const craft: [number, number] = [sx(x), sy(z)];
    if (wreck) {
      drawSurvivor(ctx, view, flight, wreck.age);
      drawWreck(ctx, view, wreck, flight.time);
    } else if (gone) drawLowering(ctx, view, flight, lowering, waving);
    else {
      const { heat, cover, rover } = flight;
      const flown = trial > 0 && !flight.verdict;
      if (heat > 0.3) {
        // the glow lights up all around
        ctx.fillStyle = `rgba(255,90,20,${0.17 * (heat - 0.3)})`;
        ctx.fillRect(0, 0, w, h);
      }
      drawPlasma(ctx, ...craft, Math.atan2(-flight.vz, flight.vx), Math.max(16, (cover ? 3.5 : 2.6) * scale), heat, elapsed);
      if (cover === "chute") drawChute(ctx, ...craft, scale, flight);
      // the flight's clock stops as the rover is cut free, so what flickers and waves goes on from it
      if (rover) drawRig(ctx, view, { x, z, pitch }, rover, flown && flight.thrusting, flown ? flight.jet : 0, flight.time + waving, waving);
      else {
        ctx.save();
        ctx.translate(...craft);
        ctx.rotate(pitch);
        ctx.scale(scale, scale);
        if (cover === "shell") drawEntry(ctx, flown && flight.thrusting, flight.time);
        else drawLander(ctx, world.name, flown && flight.thrusting, flown ? flight.jet : 0, flight.time);
        if (cover === "chute") drawBackshell(ctx);
        if (!cover && world.glider) drawFlap(ctx, flight.flap);
        ctx.restore();
      }
      drawBowShock(ctx, ...craft, scale, flight, pitch);

      // while the rover is on its lines it is what has to land, so the instruments are its
      const felt = flight.lowered ? flight : (rover ?? flight);
      if (!bare) drawHud(ctx, w, h, craft, {
        world,
        vx: felt.vx,
        vz: felt.vz,
        altitude: Math.max(0, felt.altitude),
        rise: felt.z - REST - day.pad.z - felt.altitude,
        tilt: (flight.pitch * 180) / Math.PI,
        bank: cover === "shell" ? (flight.bank * 180) / Math.PI : undefined,
        fuel: cover === "shell" ? flight.burn / world.shell!.burn : world.glider ? undefined : flight.fuel / flight.tank,
        flap: world.glider && !cover ? flight.flap : undefined,
        probe: !!world.glider,
        gauge: cover === "shell" ? "SHELL FUEL" : world.electric ? "BATTERY" : "FUEL",
        dropAt: cover === "shell" ? CHUTE_SPEED : undefined,
        time: flight.time,
        // neither is shown while a score counts up, which it would give away
        best: tally ? undefined : record.best[world.name]?.time,
        mass: flight.mass,
        waiting: !flight.started,
        prompt: trial && !flight.verdict ? prompt(flight) : undefined,
        impact: impact ? { time: impact.time, speed: impact.speed, where: miss(flight, impact.x, impact.time) } : undefined,
        deck: floe?.vx,
        burns: world.glider ? undefined : flight.burns,
      });
      if (ahead) {
        drawMap(ctx, w, h, world.name, {
          ground, liquid: world.liquid, pad: marked, craft: [x, z], path: ahead.path, impact: ahead.impact,
          onPad: !!impact && miss(flight, impact.x, impact.time) === "ON THE PAD",
        });
      }
    }
    const best = tally ? undefined : record.best[world.name];
    // a small screen keeps only the wind, inside of the tape at its edge
    const tight = small(w, h);
    note.classList.toggle("left-24", tight);
    note.classList.toggle("left-4", !tight);
    write([
      ...(tight ? [] : [`Trial ${trial || record.trials + 1} · ${world.name} · ${record.date}`]),
      ...(world.wind ? [`Wind ${flight.wind > 0 ? "→" : "←"} ${Math.abs(flight.wind).toFixed(1)} m/s`] : []),
      ...(best && !tight ? [`Fastest today ${best.time.toFixed(1)} s`, `Best score today ${best.score} pts`] : []),
    ].join("\n"));
    // the way to a pad that is off the screen, to a side or, from high up, below it
    const [beside, below] = [sx(marked.x) < 0 || sx(marked.x) > w, sy(marked.z) > h];
    if (!bare && !wreck && !flight.lowered && (beside || below)) {
      const away = marked.x - flight.x;
      const by = far(shownDistance(world, Math.abs(away)));
      ctx.fillStyle = token("success");
      ctx.font = `bold ${tight ? 14 : 18}px ui-monospace, monospace`;
      ctx.textAlign = !beside ? "center" : away < 0 ? "left" : "right";
      const text = !beside ? `▼ PAD ${by} ▼` : away < 0 ? `◀ PAD ${by}` : `PAD ${by} ▶`;
      // clear of the drift tape along the bottom and of any buttons for thumbs. a small screen has it inside of the tape
      // on that side, or over the prompt
      const edge = tight ? 84 : 12;
      const height = !tight ? h - (thumbs ? 160 : 92) : beside ? tapes(w, h).middle : promptLine(w, h) - 22;
      label(ctx, text, !beside ? Math.max(80, Math.min(w - 80, sx(marked.x))) : away < 0 ? edge : w - edge, height);
      ctx.textAlign = "left";
    }
  }

  // whether what is on the screen is all but still: the wait on the pad, or anything that is over
  function calm(): boolean {
    if (pan) return false;
    if (phase === "pad") return !count && !held.up;
    if (phase === "result") return ended > WATCH;
    return phase === "flight" && !!flight?.verdict && watching <= 0 && !tally;
  }

  function tick(now: number): void {
    frame = requestAnimationFrame(tick);
    // a screen's frames do not come at exact times, so one a little early still counts
    if (now - last < 1000 / (calm() ? CALM_FRAMES : FRAMES) - 4) return;
    // a hidden tab draws no frames, and the flight waits for it
    const dt = Math.min(0.05, Math.max(0, now - last) / 1000);
    last = now;
    elapsed += dt;
    const turn = Number(held.right) - Number(held.left);
    if (phase === "pad") {
      // the count runs while the key is held, and winds back if it is let go before the engines light
      const was = count;
      count = held.up || count >= IGNITION ? count + dt : Math.max(0, count - 3 * dt);
      if (count > was && (was === 0 || Math.ceil(COUNT - count) !== Math.ceil(COUNT - was))) sound?.beep();
      sound?.engine(count >= IGNITION, STAGES[0]!.name);
      if (count >= COUNT) phase = "ascent";
    } else if (phase === "ascent") {
      const under = mach(ascent) < 1;
      ascent.step(dt, turn);
      if (under && mach(ascent) >= 1) sound?.boom();
      sound?.engine(ascent.thrust > 0, STAGES[ascent.stage]!.name);
      if (ascent.over) conclude();
    } else if (phase === "result") {
      ended += dt;
    } else if (phase === "arrival") {
      arrival += dt;
      // the last picture holds until there is physics to fly, so that nothing on the screen changes
      if (arrival >= ARRIVAL && (mujoco || unreachable)) reset(moon);
    } else if (flight && !flight.verdict) {
      const carried = !flight.lowered;
      for (owed += dt; owed >= STEP && !flight.verdict; owed -= STEP) {
        before = pose(flight);
        flight.step(trial > 0 && held.up, trial > 0 ? turn : 0);
      }
      // a rotorcraft's motors also work to turn it
      const electric = !!flight.world.electric && !flight.cover;
      const voice = flight.cover ? "shell" : !electric ? flight.world.name : flight.thrusting ? "rotors" : "turning";
      sound?.engine(!flight.verdict && (flight.thrusting || (electric && flight.jet !== 0)), voice);
      // the rover has just been cut free
      if (carried && flight.lowered) sound?.clunk();
      if (flight.verdict) end(flight);
    } else if (flight?.lowered) {
      sound?.engine(!wreck && lowering < LEAVING, flight.world.name);
    }
    sound?.winch(!!flight?.rig?.paying && !flight.verdict);
    wreck?.advance(dt);
    if (flight && watching > 0) {
      watching -= dt;
      if (watching <= 0) finish(flight);
    }
    // calm until a flight's clock runs
    const tense = flight && trial && flight.started && !flight.verdict ? tension(flight) : 0;
    sound?.mood(phase === "ascent" ? 0.5 : tense);
    tallyUp(dt);
    if (pan) {
      pan.t += dt;
      const { t, way, old, front, sky, land } = pan;
      const [w, h] = [scene.clientWidth, scene.clientHeight];
      front.clearRect(0, 0, w, h);
      const behind = apart(front, dt);
      if (behind) drawPan(ctx, sky, land, w, h, old, { vista: behind, front: front.canvas }, way, t);
      // what there is to read comes up as the level does
      panel.style.opacity = note.style.opacity = `${ease((t / PAN - 0.7) / 0.3)}`;
      // without physics there is nothing to arrive at
      if (t >= PAN || !behind) settle();
    } else draw(dt);
    // there only while something can be flown
    const flying = phase === "pad" || phase === "ascent" || (phase === "flight" && !!flight && !flight.verdict);
    if (!flying && !touch.hidden) release();
    touch.hidden = !flying;
  }

  const release = (): void => void Object.assign(held, { up: false, left: false, right: false });
  window.addEventListener("keydown", onKey, true);
  window.addEventListener("keyup", onKey, true);
  window.addEventListener("blur", release);
  dialog.addEventListener("close", () => {
    cancelAnimationFrame(frame);
    window.removeEventListener("keydown", onKey, true);
    window.removeEventListener("keyup", onKey, true);
    window.removeEventListener("blur", release);
    sound?.close();
    flight?.free();
    wreck?.free();
    burst.reset();
    dialog.remove();
    document.body.style.visibility = behind;
    focused?.focus(); // closing the dialog could not, with the page still hidden
    open = false;
  });

  sync();
  toPad();
  frame = requestAnimationFrame(tick);
  void load();
}
