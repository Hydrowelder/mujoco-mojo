// GRAVITY's screen: a dialog over the whole page, its keys, and its frames. loaded when first opened

import confetti from "canvas-confetti";

import { CDN } from "../generated/cdn.generated";
import { ease, padNear } from "./arrival";
import { Ascent, mach, ORBITAL, SPIN, STAGES, TO_THE_MOON } from "./ascent";
import { startSound, tension, type Sound } from "./audio";
import { CRAFT, drawBackshell, drawFlap, drawLander } from "./craft";
import { drawFloe, drawGhost, drawPlumes } from "./europa";
import { drawHud, label } from "./hud";
import { ARRIVAL, breakUp, COUNT, drawArrival, drawAscent, drawPadScene, IGNITION } from "./launch";
import { loadMujoco } from "./mujoco";
import { addResult, loadRecord, saveRecord } from "./record";
import { drawScatter } from "./scatter";
import { drawForecast, drawGround, drawPadMarker, drawSky, drawSpace, drawWind, LOOKS, tallFor, viewAt } from "./scenery";
import { AWAY, BURN_BONUS, CHUTE_SPEED, course, CRASH, Flight, groundAt, LIMITS, LOWER_SPEED, PER_RELIGHT, PER_SECOND, PROBE, REST, SKID, STEP, windAt, wrapped, type Mujoco } from "./sim";
import { drawChute, drawEntry, drawLowering, drawPlasma, drawRig, drawShed, drawSurvivor, LEAVING } from "./stages";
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
const MIDDLE = ["top-1/2", "left-1/2", "-translate-1/2", "max-h-[80%]"];
const LOW = ["bottom-3", "left-1/2", "-translate-x-1/2", "max-h-[min(45%,21rem)]"];
const SIDE = ["top-1/2", "right-3", "-translate-y-1/2", "max-h-[80%]"];

const ball = (name: string): string => {
  const [lit, shade] = LOOKS[name]!.ball;
  return `<span class="mr-1.5 inline-block size-3 rounded-full align-[-1px]" style="background: radial-gradient(circle at 35% 35%, ${lit}, ${shade})"></span>`;
};

// where a forecast comes down `after` s, told from the pad: short of it or past it, going the way the flight is, but to
// one side of it for a probe out of its shell, which can go either way
function miss(flight: Flight, x: number, after: number): string {
  const { course: { pad, period }, vx, world, shelled } = flight;
  const off = wrapped(flight.padAt(after) - x, period); // m the pad will be to the right of there
  if (Math.abs(off) <= pad.half) return "ON THE PAD";
  const far = `${Math.round(Math.abs(off)).toLocaleString("en-US")} m`;
  if (world.glider && !shelled) return `${far} ${off > 0 ? "LEFT" : "RIGHT"} OF PAD`;
  return `${far} ${off * (vx < 0 ? -1 : 1) > 0 ? "SHORT OF" : "PAST"} PAD`;
}

// a key as the Dojo draws one
const cap = (name: string): string => `<kbd>${name}</kbd>`;

// a part of the info tooltip, which holds what is the same on every world
const about = (title: string, text: string): string =>
  `<p class="mt-2 font-black tracking-widest text-slate-400 uppercase">${title}</p><p>${text}</p>`;

const SCREEN = `
  <canvas data-scene class="fixed top-0 left-0 h-dvh w-full outline-none" tabindex="-1"></canvas>
  <canvas data-confetti class="pointer-events-none absolute inset-0 size-full"></canvas>
  <div data-bar class="absolute inset-x-0 top-0 flex flex-wrap items-center gap-2 p-3">
    <span class="mr-2 font-black tracking-widest uppercase">Gravity</span>
    <button type="button" data-launch class="btn-secondary-sm inline-flex items-center">${cap("L")}<span class="ml-2">Launch</span></button>
    ${WORLDS.map((w, i) => `<button type="button" data-world="${i}" class="btn-secondary-sm inline-flex items-center">${cap(`${i + 1}`)}<span class="ml-2">${ball(w.name)}${w.name}</span></button>`).join("")}
  </div>
  <div data-note class="pointer-events-none absolute top-16 left-4 font-mono text-xs whitespace-pre text-slate-200 [text-shadow:0_0_3px_black]"></div>
  <div data-panel class="absolute w-96 max-w-[calc(100%-1.5rem)] overflow-y-auto rounded-2xl border border-slate-700 bg-slate-900/90 p-5 text-center" hidden></div>
  <div class="group absolute right-3 bottom-3">
    <svg tabindex="0" aria-label="How this works" class="size-5 cursor-help text-ink-muted transition-colors hover:text-accent-400" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
      <circle cx="12" cy="12" r="10" />
      <path stroke-linecap="round" stroke-linejoin="round" d="M12 16v-4m0-4h.01" />
    </svg>
    <div class="tooltip-panel top-auto right-0 bottom-full mt-0 mb-2 max-h-[75dvh] w-80 overflow-y-auto text-xs leading-relaxed text-ink-body group-focus-within:tooltip-shown">
      ${about("Launch", `Hold ${cap("↑")} to count down a Saturn V. Steer with ${cap("←")} ${cap("→")}, and press ${cap("Space")} to drop a spent stage. Its masses and thrusts are the real ones, with time sped up. The Earth's spin already has it going ${SPIN} m/s to the right.`)}
      ${about("Landers", `Each starts in orbit, and its clock at its first burn. ${cap("Space")} does whatever comes next: open a chute, cut it away, or start lowering a sky crane's rover. The dashed line is where you would come down if you did nothing more. Once a rover is down and still it is cut free, and its crane has to get ${AWAY} m to the side.`)}
      ${about("No engine", `Venus's probe is carried by the winds aloft while under its chute, and the dashed line is where it would fall if cut loose now. After that ${cap("←")} ${cap("→")} work a flap that glides it.`)}
      ${about("Europa", "The pad is a floe adrift on open water, so your drift is measured from it. It tips under a lander set down off its middle, far enough off to slide you into the sea. Geysers erupt on a rhythm, steaming just before, and the dashed line does not foresee them.")}
      ${about("Score", `Every second costs ${PER_SECOND} points. Fuel left, a soft touchdown, and landing near the middle earn more, and so do long burns: a single one earns ${BURN_BONUS}, less ${PER_RELIGHT} for each time you light the engine again. With no engine, it is the middle that counts.`)}
      ${about("Crashes", `The hull touching the ground, touching down faster than ${CRASH} m/s (${SKID} m/s sideways) or before a heat shield or chute is off, and a sky crane itself touching anything. A probe's crush ring takes up to ${PROBE.crash} m/s (${PROBE.skid} m/s sideways), and its ball may touch.`)}
      ${about("Keys", `The tilt stays until you turn back, and so do a heat shield's bank and a flap. ${cap("R")} restarts, ${cap("M")} mutes, ${cap("L")} goes to the launch pad, ${cap("1")} to ${cap("6")} change world, and ${cap("Esc")} closes.`)}
      ${about("Under the hood", "The lander's model was generated with MuJoCo Mojo, and MuJoCo itself solves its dynamics and contacts right here in your browser. The courses change every day, and everyone gets the same ones.")}
    </div>
  </div>
`;

function briefing(world: World, date: string): string {
  const mass = (world.mass + (world.shell?.mass ?? 0)).toLocaleString("en-US");
  const how = world.shell ? `${cap("←")} ${cap("→")} bank your shell, and ${cap("Space")} drops what you are done with.` : "The clock starts with your first burn.";
  const goal = world.glider
    ? "There is no engine: ride the upper wind on your chute, then cut it and glide onto the pad."
    : world.crane
      ? `Then ${cap("Space")} lowers the rover. Set it on the pad, and fly the crane away.`
      : `${world.floe ? "The pad is a drifting floe that tips off center: match its drift, and watch the geysers. " : ""}Land on the pad under ${LIMITS.vertical} m/s down, ${LIMITS.horizontal} m/s sideways, and ${LIMITS.tilt}° of tilt.`;
  const power = world.glider ? "no engine" : `${(world.thrust / 1000).toFixed(1)} kN`;
  return `<div data-game-keys><p class="text-lg font-black">${world.name}</p>
    <p class="text-sm font-bold text-accent-400">Daily course for ${date}</p>
    <p class="mt-2 text-sm">You fly <b>${CRAFT[world.name]!.name}</b></p>
    <p class="text-xs text-slate-400">${mass} kg · ${power} · ${world.gravity} m/s²</p>
    <p class="mt-2 text-xs">You are in orbit. ${how} ${goal}</p>
    <p class="mt-3 text-sm font-bold">${cap("↑")} thrusts, and ${cap("←")} ${cap("→")} ${world.shell ? "bank" : "turn"}. Press one to take over.</p></div>`;
}

// what there is to let go of, and whether it can be yet
function prompt({ world, cover, speed, rig, lowered, rover, x, settling }: Flight): string | undefined {
  if (cover === "shell") {
    return speed > CHUTE_SPEED ? `← → BANK TO STEER · CHUTE OPENS BELOW ${CHUTE_SPEED} m/s` : "SPACE OPENS THE DROGUE CHUTE";
  }
  if (cover === "chute") return world.glider ? "SPACE CUTS THE CHUTE · THE LINE IS WHERE YOU WOULD FALL" : "SPACE CUTS THE CHUTE AWAY";
  if (world.glider) return "← → WORK THE FLAP";
  if (!world.crane) return;
  if (lowered) return `FLY THE SKY CRANE CLEAR · ${Math.ceil(AWAY - Math.abs(x - rover!.x))} m TO GO`;
  if (rig && settling) return "ROVER DOWN · GET READY TO FLY CLEAR";
  if (rig) return rig.paying ? "HOLD STEADY WHILE THE WINCH RUNS" : "SET THE ROVER DOWN GENTLY";
  return speed > LOWER_SPEED ? `SLOW BELOW ${LOWER_SPEED} m/s TO LOWER THE ROVER` : "SPACE LOWERS THE ROVER";
}

// how a climb went, with `best` the speed there was to beat
function report(ascent: Ascent, best: number | undefined): string {
  const speed = Math.round(ascent.vx);
  const amount = (value: number): string => value.toLocaleString("en-US");
  const fresh = !ascent.crashed && speed > (best ?? SPIN);
  return `<p class="text-lg font-black ${ascent.crashed ? "text-warning-500" : "text-success-500"}">${ascent.crashed ? "The stack hit the ground" : "Engine cut-off"}</p>
    ${ascent.crashed ? "" : `<p class="mt-2 text-3xl font-black">${amount(speed)} m/s</p>`}
    <p class="mt-2 text-sm font-bold text-accent-400">${fresh ? "New best today!" : best === undefined ? "" : `Best today: ${amount(best)} m/s`}</p>
    <p class="mt-1 text-xs text-slate-400">Low orbit takes about ${amount(ORBITAL)} m/s, and the Moon about ${amount(TO_THE_MOON)}.</p>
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
  const ctx = scene.getContext("2d")!;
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
  let tally: { t: number; parts: number[]; score: number; toBeat: number | undefined } | null = null; // a score still adding up
  let wreck: Wreck | null = null;
  let watching = 0; // s until the verdict of a wreck or of a crane seen off shows
  let waving = 0; // s since a rover was cut free
  let lowering = 0; // s since its crane got clear

  function say(html: string, place = MIDDLE): void {
    panel.classList.remove(...MIDDLE, ...LOW, ...SIDE);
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

  // moves the screen on to `to`, dropping whatever was being flown, and marks the bar's button for it
  function show(to: Phase): void {
    phase = to;
    say("");
    trial = 0;
    owed = 0;
    tally = null;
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
          ? `<p class="font-black">No signal</p><p class="mt-2 text-sm text-slate-300">MuJoCo ${CDN.mujoco.version} comes from a CDN, and could not be loaded. Press ${cap("R")} to try again.</p>`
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
    say(briefing(world, record.date), LOW);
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
    ended = 0;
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
      tally = { t: 0, parts: verdict.points.map(([, value]) => value), score: verdict.score, toBeat };
    }
    // a crash has had its phrase already, with its noise
    if (!wreck) sound?.verdict(landed);
    const fuel = Math.round((100 * done.fuel) / done.tank);
    const spent = done.world.glider ? "" : ` · ${fuel}% fuel · ${done.burns} ${done.burns === 1 ? "burn" : "burns"}`;
    const line = `GRAVITY ${record.date} · ${world} · trial ${trial} · ${verdict.outcome} · ${verdict.score} pts · ${done.time.toFixed(1)} s${spent}`;
    const best = record.best[world];
    const craft = CRAFT[world]!;
    say(`<p class="text-lg font-black ${OUTCOMES[verdict.outcome]}">${verdict.outcome}</p>
      <p class="text-sm text-slate-300">${verdict.reason}</p>
      <ul class="mt-3 space-y-1 text-left font-mono text-xs">${verdict.checks
        .map((c) => `<li class="${c.passed ? "text-success-500" : "text-danger-500"}">${c.passed ? "✓" : "✗"} ${c.name}: ${c.value}</li>`)
        .join("")}</ul>
      <p class="mt-3 text-2xl font-black">${done.time.toFixed(1)} s</p>
      ${gained > 0 ? `<p data-faster class="text-sm font-bold text-success-500">New fastest today, by ${gained.toFixed(1)} s!</p>` : ""}
      <ul class="mt-2 font-mono text-xs text-slate-300">${verdict.points
        .map(([name, value]) => `<li data-point class="invisible flex justify-between"><span>${name}</span><span>${value > 0 ? "+" : ""}${value}</span></li>`)
        .join("")}</ul>
      <p class="mt-1 flex justify-between border-t border-slate-700 pt-1 text-2xl font-black"><span>Total</span><span data-score>${landed ? 0 : verdict.score} pts</span></p>
      <p data-call class="text-sm font-bold text-accent-400">${landed && toBeat !== undefined ? `Score to beat: ${toBeat} pts` : ""}</p>
      <div data-after class="${landed ? "invisible" : ""}">
        ${
          best
            ? `<p class="mt-2 text-xs text-slate-400">Fastest today: ${best.time.toFixed(1)} s</p><p class="text-xs text-slate-400">Best score today: ${best.score} pts</p>`
            : `<p class="mt-2 text-xs text-slate-400">No landing yet today</p>`
        }
        <input data-line readonly aria-label="Result" value="${line}" class="mt-3 w-full rounded bg-slate-800 px-2 py-1 font-mono text-xs" />
      </div>
      <div class="mt-3 flex justify-center gap-2">
        <button type="button" data-again class="btn-secondary-sm inline-flex items-center gap-2">${cap("R")}Fly again</button>
        <button type="button" data-copy class="btn-secondary-sm inline-flex items-center gap-2">${cap("C")}<span>Copy result</span></button>
      </div>
      <a href="https://en.wikipedia.org/wiki/${craft.wiki}" target="_blank" rel="noopener noreferrer" class="mt-3 inline-block text-xs text-accent-400 underline">${craft.name} on Wikipedia</a>`, wreck ? LOW : done.lowered ? SIDE : MIDDLE);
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
      if (down && !e.repeat && flight && !trial && !panel.hidden) begin();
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
    if (!button) return;
    if (button.dataset.world) reset(Number(button.dataset.world));
    else if ("launch" in button.dataset) toPad();
    else if ("moon" in button.dataset) toMoon();
    else if ("again" in button.dataset) reset();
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

  function draw(dt: number): void {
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
    if (phase === "pad") return drawPadScene(ctx, w, h, count, elapsed);
    if (phase === "ascent" || phase === "result") return drawAscent(ctx, w, h, ascent, elapsed, record.launch, ended, wreck);
    if (phase === "arrival") return drawArrival(ctx, w, h, Math.min(arrival, ARRIVAL), moonDay, ascent.pitch);
    const world = WORLDS[chosen]!;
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
    // 0.4 of the way down the screen is where the pad is once the lander stands on it
    drawSky(ctx, world.name, w, h, sy(pad.z), eye, blown, h * 0.4);
    // high over a world with air, the sky gives way to space, well before the ground comes into sight
    if (world.density) drawSpace(ctx, world.name, w, h, ease((z - pad.z - 140) / 220), view.middle);
    // behind the ground, which hides what would blow under it
    drawWind(ctx, world.name, w, h, flight.wind, blown, eye);
    drawGround(ctx, world.name, ground, pad.z, world.liquid, view);
    const { floe } = flight;
    const marked = padNear({ ...day, pad: flight.pad }, view.middle);
    if (floe) drawFloe(ctx, view, { ...floe, x: marked.x }, world.liquid!);
    drawScatter(ctx, world.name, view, ground, marked, world.liquid);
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
    const ahead = flight.verdict || flight.rig || flight.altitude < 5 ? undefined : flight.forecast();
    const impact = ahead?.impact;
    if (ahead) drawForecast(ctx, view, ahead.path, impact ? [impact.x, impact.z] : undefined);
    // and where the floe will have got to by then
    if (floe && impact) drawGhost(ctx, view, padNear({ ...day, pad: { ...day.pad, x: flight.padAt(impact.time) } }, view.middle).x, day.pad.z, token("success"));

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

      // while the rover is on its lines it is what has to land, so the instruments are its
      const felt = flight.lowered ? flight : (rover ?? flight);
      drawHud(ctx, w, h, craft, {
        vx: felt.vx,
        vz: felt.vz,
        altitude: Math.max(0, felt.altitude),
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
    }
    const best = tally ? undefined : record.best[world.name];
    write([
      `Trial ${trial || record.trials + 1} · ${world.name} · ${record.date}`,
      ...(world.wind ? [`Wind ${flight.wind > 0 ? "→" : "←"} ${Math.abs(flight.wind).toFixed(1)} m/s`] : []),
      ...(best ? [`Fastest today ${best.time.toFixed(1)} s`, `Best score today ${best.score} pts`] : []),
    ].join("\n"));
    // the way to a pad that is off the screen, to a side or, from high up, below it
    const [aside, below] = [sx(marked.x) < 0 || sx(marked.x) > w, sy(marked.z) > h];
    if (!wreck && !flight.lowered && (aside || below)) {
      const away = marked.x - flight.x;
      const far = Math.round(Math.abs(away)).toLocaleString("en-US");
      ctx.fillStyle = token("success");
      ctx.font = "bold 18px ui-monospace, monospace";
      ctx.textAlign = !aside ? "center" : away < 0 ? "left" : "right";
      const text = !aside ? `▼ PAD ${far} m ▼` : away < 0 ? `◀ PAD ${far} m` : `PAD ${far} m ▶`;
      // clear of the drift tape along the bottom
      label(ctx, text, !aside ? Math.max(80, Math.min(w - 80, sx(marked.x))) : away < 0 ? 12 : w - 12, h - 92);
      ctx.textAlign = "left";
    }
  }

  // whether what is on the screen is all but still: the wait on the pad, or anything that is over
  function calm(): boolean {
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
    draw(dt);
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
