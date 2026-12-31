// GRAVITY's screen: a dialog over the whole page, its keys, and its frames. loaded when first opened

import confetti from "canvas-confetti";

import { CDN } from "../generated/cdn.generated";
import { startSound, tension, type Sound } from "./audio";
import { CRAFT, drawLander } from "./craft";
import { drawHud } from "./hud";
import { CUTOFF, drawLaunch, IGNITION, LAUNCH } from "./launch";
import { loadMujoco } from "./mujoco";
import { addResult, loadRecord, saveRecord } from "./record";
import { drawGround, drawPadMarker, drawSky, drawWind, LOOKS, tallFor, viewAt } from "./scenery";
import { course, CRASH, Flight, FUEL, LIMITS, PER_SECOND, REST, STEP, type Mujoco } from "./sim";
import { token } from "./token";
import { WORLDS, type World } from "./worlds";
import { drawnSolid, drawWreck, shatter, Wreck } from "./wreck";

const KEYS: Record<string, "up" | "left" | "right"> = {
  ArrowUp: "up", KeyW: "up", Space: "up",
  ArrowLeft: "left", KeyA: "left",
  ArrowRight: "right", KeyD: "right",
};
const OUTCOMES = { Succeeded: "text-success-500", "Failed requirements": "text-danger-500", Errored: "text-warning-500" };
const TALLY = 3; // s a score takes to count up
const WATCH = 2.2; // s a crash is watched before its verdict shows
// where the verdict sits: a crash's sits low, so that the wreck shows over it
const MIDDLE = ["top-1/2", "-translate-1/2", "max-h-[80%]"];
const LOW = ["bottom-3", "-translate-x-1/2", "max-h-[min(45%,21rem)]"];

const ball = (name: string): string => {
  const [lit, shade] = LOOKS[name]!.ball;
  return `<span class="mr-1.5 inline-block size-3 rounded-full align-[-1px]" style="background: radial-gradient(circle at 35% 35%, ${lit}, ${shade})"></span>`;
};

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
    ${WORLDS.map((w, i) => `<button type="button" data-world="${i}" class="btn-secondary-sm inline-flex items-center">${cap(`${i + 1}`)}<span class="ml-2">${ball(w.name)}${w.name}</span></button>`).join("")}
  </div>
  <div data-note class="pointer-events-none absolute top-16 left-4 font-mono text-xs whitespace-pre text-slate-200 [text-shadow:0_0_3px_black]"></div>
  <div data-panel class="absolute left-1/2 w-96 overflow-y-auto rounded-2xl border border-slate-700 bg-slate-900/90 p-5 text-center" hidden></div>
  <div class="group absolute right-3 bottom-3">
    <svg tabindex="0" aria-label="How this works" class="size-5 cursor-help text-ink-muted transition-colors hover:text-accent-400" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
      <circle cx="12" cy="12" r="10" />
      <path stroke-linecap="round" stroke-linejoin="round" d="M12 16v-4m0-4h.01" />
    </svg>
    <div class="tooltip-panel top-auto right-0 bottom-full mt-0 mb-2 max-h-[75dvh] w-80 overflow-y-auto text-xs leading-relaxed text-ink-body group-focus-within:tooltip-shown">
      ${about("Score", `Every second costs ${PER_SECOND} points. Fuel left, a soft touchdown, and landing near the middle earn more.`)}
      ${about("Crashes", `The hull touching the ground, or touching down faster than ${CRASH} m/s.`)}
      ${about("Keys", `The tilt stays until you turn back. ${cap("R")} restarts, ${cap("M")} mutes, ${cap("1")} to ${cap("6")} change world, and ${cap("Esc")} closes.`)}
      ${about("Under the hood", "The lander's model was generated with MuJoCo Mojo, and MuJoCo itself solves its dynamics and contacts right here in your browser. The courses change every day, and everyone gets the same ones.")}
    </div>
  </div>
`;

function briefing(world: World, date: string): string {
  const air = world.density ? `air ${world.density} kg/m³` : "no air";
  const wind = world.wind ? `, gusts to ${world.wind * 1.5} m/s` : "";
  return `<div data-game-keys><p class="text-lg font-black">${world.name}</p>
    <p class="text-sm font-bold text-accent-400">Daily course for ${date}</p>
    <p class="mt-2 text-sm">You fly <b>${CRAFT[world.name]!.name}</b></p>
    <p class="text-xs text-slate-400">${world.mass.toLocaleString("en-US")} kg · ${(world.thrust / 1000).toFixed(1)} kN · ${world.gravity} m/s² · ${air}${wind}</p>
    <p class="mt-2 text-sm">Land quickly, with both feet on the pad, at ${LIMITS.vertical} m/s down, ${LIMITS.horizontal} m/s sideways, and ${LIMITS.tilt}° of tilt or less.</p>
    <p class="mt-3 text-sm font-bold">${cap("↑")} thrusts, and ${cap("←")} ${cap("→")} turn. Press one to start.</p></div>`;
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
  dialog.showModal();

  const scene = part<HTMLCanvasElement>("[data-scene]");
  const panel = part("[data-panel]");
  const note = part("[data-note]");
  const ctx = scene.getContext("2d")!;
  const burst = confetti.create(part<HTMLCanvasElement>("[data-confetti]"), { resize: true });

  const record = loadRecord();
  // the flight the launch leads into
  const moonDay = course(WORLDS.find((w) => w.name === "Moon")!, `${record.date}:Moon`);
  const held = { up: false, left: false, right: false };
  let mujoco: Mujoco | null = null;
  let unreachable = false;
  let flight: Flight | null = null;
  let chosen = WORLDS.findIndex((w) => w.name === "Moon");
  let launch: number | null = 0; // seconds into the launch, null once it is over
  let trial = 0; // 0 until the first key of a flight
  let sound: Sound | null = null;
  let last = performance.now();
  let owed = 0;
  let before = { x: 0, z: 0, pitch: 0 }; // where the lander was a physics step ago
  let tall = 150; // height of the view, m
  let frame = 0;
  let blown = 0; // how far the air has traveled, m
  let tally: { t: number; score: number; toBeat: number | undefined } | null = null; // a score still counting up
  let wreck: Wreck | null = null;
  let watching = 0; // s until a wreck's verdict shows

  function say(html: string, low = false): void {
    panel.classList.remove(...(low ? MIDDLE : LOW));
    panel.classList.add(...(low ? LOW : MIDDLE));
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

  // a new flight on the chosen world, which waits for a key
  function reset(index = chosen): void {
    chosen = index;
    launch = null;
    dialog.querySelectorAll<HTMLElement>("[data-world]").forEach((button, i) => button.classList.toggle("ring-2", i === chosen));
    scene.focus();
    trial = 0;
    owed = 0;
    tally = null;
    wreck?.free();
    wreck = null;
    watching = 0;
    sound?.engine(false);
    if (!mujoco) {
      say(
        unreachable
          ? `<p class="font-black">No signal</p><p class="mt-2 text-sm text-slate-300">MuJoCo ${CDN.mujoco.version} comes from a CDN, and could not be loaded. Press ${cap("R")} to try again.</p>`
          : `<p class="text-sm">Acquiring signal...</p>`,
      );
      return;
    }
    flight?.free();
    const world = WORLDS[chosen]!;
    flight = new Flight(mujoco, world, course(world, `${record.date}:${world.name}`));
    say(briefing(world, record.date));
  }

  async function load(): Promise<void> {
    unreachable = false;
    try {
      mujoco = await loadMujoco();
    } catch (error) {
      console.warn("GRAVITY could not load MuJoCo", error);
      unreachable = true;
    }
    // the launch leads into the first flight by itself
    if (dialog.open && launch === null) reset();
  }

  // the score counting up on the screen, with `toBeat` the best there was before it
  function count(dt: number): void {
    if (!tally) return;
    const { score, toBeat } = tally;
    tally.t += dt;
    const share = Math.min(1, tally.t / TALLY);
    // slower as it nears the end, which is where it passes the best or falls short of it
    const shown = Math.round(score * (1 - (1 - share) ** 3));
    part("[data-score]").textContent = `${shown} pts`;
    const call = part("[data-call]");
    if (toBeat !== undefined && shown > toBeat) {
      call.textContent = "New best score!";
      part("[data-score]").classList.add("text-success-500");
    }
    if (share < 1) return;
    if (toBeat !== undefined && score <= toBeat) call.textContent = score < toBeat ? `${toBeat - score} pts short of your best` : "Tied your best";
    part("[data-after]").classList.remove("invisible");
    void burst({ particleCount: 160, spread: 100, origin: { y: 0.6 } });
    tally = null;
  }

  function finish(done: Flight): void {
    const verdict = done.verdict!;
    const world = done.world.name;
    const landed = verdict.outcome === "Succeeded";
    const toBeat = record.best[world]?.score;
    if (landed) {
      addResult(record, world, verdict.score, done.time);
      saveRecord(record);
      tally = { t: 0, score: verdict.score, toBeat };
    }
    // a crash has had its phrase already, with its noise
    if (!wreck) sound?.verdict(landed);
    const fuel = Math.round((100 * done.fuel) / FUEL);
    const line = `GRAVITY ${record.date} · ${world} · trial ${trial} · ${verdict.outcome} · ${verdict.score} pts · ${done.time.toFixed(1)} s · ${fuel}% fuel`;
    const best = record.best[world];
    const craft = CRAFT[world]!;
    say(`<p class="text-lg font-black ${OUTCOMES[verdict.outcome]}">${verdict.outcome}</p>
      <p class="text-sm text-slate-300">${verdict.reason}</p>
      <ul class="mt-3 space-y-1 text-left font-mono text-xs">${verdict.checks
        .map((c) => `<li class="${c.passed ? "text-success-500" : "text-danger-500"}">${c.passed ? "✓" : "✗"} ${c.name}: ${c.value}</li>`)
        .join("")}</ul>
      <div class="mt-3 flex justify-center gap-8 text-2xl font-black"><p>${done.time.toFixed(1)} s</p><p data-score>${landed ? 0 : verdict.score} pts</p></div>
      <p data-call class="text-sm font-bold text-accent-400">${landed && toBeat !== undefined ? `Score to beat: ${toBeat} pts` : ""}</p>
      <div data-after class="${landed ? "invisible" : ""}">
        <ul class="mt-2 font-mono text-xs text-slate-300">${verdict.points
          .map(([name, value]) => `<li class="flex justify-between"><span>${name}</span><span>${value > 0 ? "+" : ""}${value}</span></li>`)
          .join("")}</ul>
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
      <a href="https://en.wikipedia.org/wiki/${craft.wiki}" target="_blank" rel="noopener noreferrer" class="mt-3 inline-block text-xs text-accent-400 underline">${craft.name} on Wikipedia</a>`, wreck !== null);
  }

  // a flight that has its verdict. a crash comes apart first
  function end(done: Flight): void {
    if (done.verdict!.outcome !== "Errored") return finish(done);
    const { world, course: day } = done;
    const seed = `wreck:${trial}`;
    wreck = new Wreck(mujoco!, world, day.ground, shatter(seed, drawnSolid(world.name)), done, seed);
    watching = WATCH;
    sound?.crash();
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
    } else if (down && launch !== null) {
      // any other key skips the launch
      e.preventDefault();
      reset();
    } else if (key) {
      e.preventDefault();
      held[key] = down;
      // a key still held from before does not start the next flight
      if (down && !e.repeat && flight && !trial && !panel.hidden) begin();
    } else if (down && e.code === "KeyR") {
      if (!mujoco) void load();
      reset();
    } else if (down && e.code === "KeyC") {
      // there only while a verdict is up
      dialog.querySelector<HTMLButtonElement>("[data-copy]")?.click();
    } else if (down && WORLDS[Number(e.key) - 1]) {
      reset(Number(e.key) - 1);
    }
  }

  dialog.addEventListener("click", (e) => {
    const button = (e.target as HTMLElement).closest("button");
    if (!button) {
      if (launch !== null) reset();
    } else if (button.dataset.world) reset(Number(button.dataset.world));
    else if ("again" in button.dataset) reset();
    else if ("close" in button.dataset) dialog.close();
    else if ("copy" in button.dataset) {
      // what is still hidden cannot be selected, so the count ends now
      count(TALLY);
      // selected inside the dialog, since the page under a modal dialog cannot be
      part<HTMLInputElement>("[data-line]").select();
      button.querySelector("span")!.textContent = document.execCommand("copy") ? "Copied" : "Copy failed";
    } else {
      // the mute button, which has flipped the switch by now
      sync();
      scene.focus();
    }
  });

  function draw(dt: number): void {
    const ratio = window.devicePixelRatio || 1;
    const [w, h] = [scene.clientWidth, scene.clientHeight];
    // a closing dialog has no size, and a frame can land before its close event stops them
    if (!w || !h) return;
    if (scene.width !== Math.round(w * ratio) || scene.height !== Math.round(h * ratio)) {
      scene.width = Math.round(w * ratio);
      scene.height = Math.round(h * ratio);
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    note.textContent = "";
    // no pointer over the scene during the launch or a flight. it still shows over the buttons
    scene.style.cursor = launch !== null || (trial && !flight?.verdict) ? "none" : "";
    if (launch !== null) return drawLaunch(ctx, w, h, Math.min(launch, LAUNCH), moonDay);
    const world = WORLDS[chosen]!;
    if (!flight) return drawSky(ctx, world.name, w, h, h * 0.8);

    const { ground, pad } = flight.course;
    // a screen's frames fall between physics steps, so the lander is drawn partway through the last one. without this it
    // stutters wherever the refresh rate does not divide the step rate
    const share = trial && !flight.verdict ? owed / STEP : 1;
    const now = pose(flight);
    const between = (from: number, to: number): number => from + (to - from) * share;
    const [x, z, pitch] = [between(before.x, now.x), between(before.z, now.z), between(before.pitch, now.pitch)];
    // smoothly, so uneven ground does not shake the view
    tall += (tallFor(z, pad.z) - tall) * (1 - Math.exp(-3 * dt));
    const flown = viewAt(w, h, x, z, tall);
    // a wreck is kept below the note at the top and above where its verdict sits, all the while so the view moves once
    const view = wreck ? wreck.view(flown, { left: 0, top: 70, right: w, bottom: h - 12 - Math.min(0.45 * h, 336) }) : flown;
    const { scale, sx, sy } = view;

    blown += flight.wind * dt;
    const eye = { along: view.middle, up: z - pad.z - REST };
    // 0.4 of the way down the screen is where the pad is once the lander stands on it
    drawSky(ctx, world.name, w, h, sy(pad.z), eye, blown, h * 0.4);
    // behind the ground, which hides what would blow under it
    drawWind(ctx, world.name, w, h, flight.wind, blown, eye);
    drawGround(ctx, world.name, ground, world.liquid, view);
    drawPadMarker(ctx, view, pad, world.wind ? flight.wind / world.wind : undefined);

    const craft: [number, number] = [sx(x), sy(z)];
    if (wreck) drawWreck(ctx, view, wreck, flight.time);
    else {
      ctx.save();
      ctx.translate(...craft);
      ctx.rotate(pitch);
      ctx.scale(scale, scale);
      const flying = trial && !flight.verdict;
      drawLander(ctx, world.name, !!flying && flight.thrusting, flying ? flight.jet : 0, flight.time);
      ctx.restore();

      drawHud(ctx, w, h, craft, {
        vx: flight.vx,
        vz: flight.vz,
        altitude: Math.max(0, flight.altitude),
        tilt: (flight.pitch * 180) / Math.PI,
        fuel: flight.fuel / FUEL,
        time: flight.time,
        // neither is shown while a score counts up, which it would give away
        best: tally ? undefined : record.best[world.name]?.time,
      });
    }
    const best = tally ? undefined : record.best[world.name];
    note.textContent = [
      `Trial ${trial || record.trials + 1} · ${world.name} · ${record.date}`,
      ...(world.wind ? [`Wind ${flight.wind > 0 ? "→" : "←"} ${Math.abs(flight.wind).toFixed(1)} m/s`] : []),
      ...(best ? [`Fastest today ${best.time.toFixed(1)} s`, `Best score today ${best.score} pts`] : []),
    ].join("\n");
    // the way to a pad that is off the screen
    const off = wreck ? 0 : Number(sx(pad.x) > w) - Number(sx(pad.x) < 0);
    if (off) {
      const far = Math.abs(pad.x - flight.x).toFixed(0);
      ctx.fillStyle = token("success");
      ctx.font = "bold 14px ui-monospace, monospace";
      ctx.textAlign = off < 0 ? "left" : "right";
      ctx.fillText(off < 0 ? `◀ PAD ${far} m` : `PAD ${far} m ▶`, off < 0 ? 12 : w - 12, h * 0.85);
      ctx.textAlign = "left";
    }
  }

  function tick(now: number): void {
    // a hidden tab draws no frames, and the flight waits for it
    const dt = Math.min(0.05, Math.max(0, now - last) / 1000);
    last = now;
    if (launch !== null) {
      launch += dt;
      sound?.engine(launch > IGNITION && launch < CUTOFF);
      // the last picture holds until there is physics to fly, so that nothing on the screen changes
      if (launch >= LAUNCH && (mujoco || unreachable)) {
        tall = tallFor(moonDay.start.z, moonDay.pad.z);
        reset();
      }
    } else if (flight && trial && !flight.verdict) {
      const turn = Number(held.right) - Number(held.left);
      for (owed += dt; owed >= STEP && !flight.verdict; owed -= STEP) {
        before = pose(flight);
        flight.step(held.up, turn);
      }
      sound?.engine(flight.thrusting && !flight.verdict);
      if (flight.verdict) end(flight);
    }
    if (wreck && flight) {
      wreck.advance(dt);
      if (watching > 0) {
        watching -= dt;
        if (watching <= 0) finish(flight);
      }
    }
    // calm outside a flight
    sound?.mood(launch === null && flight && trial && !flight.verdict ? tension(flight) : 0);
    count(dt);
    draw(dt);
    frame = requestAnimationFrame(tick);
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
    open = false;
  });

  scene.focus();
  sync();
  frame = requestAnimationFrame(tick);
  void load();
}
