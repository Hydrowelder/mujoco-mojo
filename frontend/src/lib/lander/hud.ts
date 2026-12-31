// flight instruments as an airplane's head-up display has them: moving tapes for the speeds and the height, and an arc for tilt

import { LIMITS, PROBE } from "./sim";
import { token } from "./token";

type Ctx = CanvasRenderingContext2D;

export interface Readout {
  vx: number;
  deck?: number; // m/s a floating pad drifts, which the drift tape is then measured from
  vz: number;
  altitude: number;
  tilt: number; // degrees, positive to the right
  bank?: number; // degrees a shell is rolled from lifting straight up, shown in place of the tilt
  fuel?: number; // 0 to 1, left out for a lander with no engine
  flap?: number; // -1 to 1, a probe's, shown in place of the tilt
  probe?: boolean; // whether what has to land is on a crush ring
  time: number; // s into the flight
  best?: number; // the fastest landing to beat, s
  mass: number; // kg
  gauge?: string; // what the fuel gauge shows, if not the lander's fuel
  waiting?: boolean; // whether the clock has yet to start
  burns?: number; // times the engine has been lit
  prompt?: string; // what there is to drop, and whether it can be yet
  dropAt?: number; // the speed to get under before something can be dropped, m/s
  // the forecast's meeting with the ground: s from now, m/s then, and where that is from the pad
  impact?: { time: number; speed: number; where: string };
}

// text with a dark edge, so that it reads over any sky. a canvas's shadow blur does the same at many times the cost
export function label(ctx: Ctx, text: string, x: number, y: number): void {
  ctx.save();
  ctx.strokeStyle = "rgba(2,6,23,0.75)";
  ctx.lineWidth = 3;
  ctx.lineJoin = "round";
  ctx.strokeText(text, x, y);
  ctx.restore();
  ctx.fillText(text, x, y);
}

interface Tape {
  label: string;
  value: number;
  step: number; // between numbered marks
  unit: number; // pixels per unit of the value
  across?: boolean; // runs left to right, else bottom to top
  limit?: [number, number]; // the values that would pass a landing
  least?: number;
}

const clamp = (value: number, most: number): number => Math.max(-most, Math.min(most, value));

// centered on (x, y), `length` long. the value stands still in a box and the marks move past it
function tape(ctx: Ctx, x: number, y: number, length: number, t: Tape): void {
  const { value, step, unit, across, limit, least = -Infinity } = t;
  const [w, h] = across ? [length, 34] : [64, length];
  const at = (v: number): [number, number] => (across ? [x + (v - value) * unit, y] : [x, y - (v - value) * unit]);
  const good = token("success");
  const color = !limit || (value >= limit[0] && value <= limit[1]) ? good : token("danger");

  ctx.save();
  ctx.fillStyle = "rgba(2,6,23,0.45)";
  ctx.fillRect(x - w / 2, y - h / 2, w, h);
  ctx.beginPath();
  ctx.rect(x - w / 2, y - h / 2, w, h);
  ctx.clip();
  if (limit) {
    const [[ax, ay], [bx, by]] = [at(limit[0]), at(limit[1])];
    ctx.fillStyle = `${good}40`;
    if (across) ctx.fillRect(ax, y - h / 2, bx - ax, h);
    else ctx.fillRect(x - w / 2, by, w, ay - by);
  }
  ctx.fillStyle = ctx.strokeStyle = good;
  const half = length / 2 / unit;
  for (let v = Math.ceil(Math.max(least, value - half) / step) * step; v <= value + half; v += step) {
    const [mx, my] = at(v);
    ctx.fillRect(across ? mx : mx + 20, across ? y + 10 : my, across ? 1 : 10, across ? 7 : 1);
    ctx.fillText(String(v), across ? mx : mx - 6, across ? y - 5 : my);
  }
  ctx.restore();

  ctx.fillStyle = "#020617";
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.fillRect(x - 32, y - 11, 64, 22);
  ctx.strokeRect(x - 32, y - 11, 64, 22);
  ctx.fillStyle = color;
  ctx.fillText(value.toFixed(1), x, y);
  ctx.fillStyle = good;
  label(ctx, t.label, x, y - h / 2 - 11);
}

function tiltArc(ctx: Ctx, x: number, y: number, tilt: number): void {
  const radius = 90;
  // the arc is drawn twice as wide as the tilt it shows
  const angle = (degrees: number) => ((degrees * 2 - 90) * Math.PI) / 180;
  const good = token("success");
  const color = Math.abs(tilt) <= LIMITS.tilt ? good : token("danger");
  const spoke = (degrees: number, from: number, to: number) => {
    const [c, s] = [Math.cos(angle(degrees)), Math.sin(angle(degrees))];
    ctx.moveTo(x + c * from, y + radius + s * from);
    ctx.lineTo(x + c * to, y + radius + s * to);
  };
  ctx.strokeStyle = good;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(x, y + radius, radius, angle(-30), angle(30));
  for (let d = -30; d <= 30; d += 10) spoke(d, radius, radius + 7);
  ctx.stroke();
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.arc(x, y + radius, radius, angle(-LIMITS.tilt), angle(LIMITS.tilt));
  ctx.stroke();
  ctx.strokeStyle = ctx.fillStyle = color;
  ctx.lineWidth = 3;
  ctx.beginPath();
  spoke(clamp(tilt, 30), radius - 16, radius - 3);
  ctx.stroke();
  label(ctx, `TILT ${Math.abs(tilt).toFixed(0)}°`, x, y + 32);
}

// how far to a side a probe's flap is, on a bar centered on (x, y)
function flapBar(ctx: Ctx, x: number, y: number, flap: number): void {
  const half = 90;
  const good = token("success");
  ctx.strokeStyle = ctx.fillStyle = good;
  ctx.lineWidth = 1;
  ctx.strokeRect(x - half, y, 2 * half, 9);
  ctx.fillRect(x, y, half * flap, 9);
  ctx.fillRect(x - 1, y - 4, 2, 17);
  const way = !flap ? "CENTERED" : `${Math.round(100 * Math.abs(flap))}% ${flap < 0 ? "LEFT" : "RIGHT"}`;
  label(ctx, `FLAP ${way}`, x, y + 24);
}

// a shell seen from behind, with an arrow the way its lift points. centered on (x, y)
function bankDial(ctx: Ctx, x: number, y: number, bank: number): void {
  const [radius, angle] = [26, (bank * Math.PI) / 180];
  const good = token("success");
  const [tipX, tipY] = [x + radius * Math.sin(angle), y - radius * Math.cos(angle)];
  ctx.strokeStyle = ctx.fillStyle = good;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(tipX, tipY);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(tipX, tipY, 5, 0, 2 * Math.PI);
  ctx.arc(x, y, 3, 0, 2 * Math.PI);
  ctx.fill();
  const way = bank < 60 ? "LIFT UP" : bank > 120 ? "LIFT DOWN" : "LIFT ASIDE";
  label(ctx, `BANK ${bank.toFixed(0)}° · ${way}`, x, y + radius + 14);
}

// `craft` is where the lander is on screen, which the flight path marker leads from
export function drawHud(ctx: Ctx, w: number, h: number, craft: [number, number], r: Readout): void {
  ctx.save();
  ctx.font = "12px ui-monospace, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const side = Math.min(w * 0.36, 330);
  const length = Math.min(h * 0.45, 300);
  const fall = r.probe ? PROBE.vertical : LIMITS.vertical;
  tape(ctx, w / 2 - side, h * 0.48, length, { label: "V/S m/s", value: r.vz, step: 2, unit: 12, limit: [-fall, fall] });
  tape(ctx, w / 2 + side, h * 0.48, length, { label: "ALT m", value: r.altitude, step: 10, unit: 3, least: 0 });
  tape(ctx, w / 2, h - 34, Math.min(w * 0.4, 340), {
    label: r.deck === undefined ? "DRIFT m/s" : "DRIFT ON PAD m/s", value: r.vx - (r.deck ?? 0), step: 2, unit: 14, across: true,
    limit: r.probe ? undefined : [-LIMITS.horizontal, LIMITS.horizontal],
  });
  if (r.bank !== undefined) bankDial(ctx, w / 2, 78, r.bank);
  else if (r.flap !== undefined) flapBar(ctx, w / 2, 74, r.flap);
  else tiltArc(ctx, w / 2, 78, r.tilt);

  const good = token("success");
  ctx.strokeStyle = ctx.fillStyle = good;
  // the clock, under the tilt, and the time to beat under that
  ctx.save();
  ctx.font = "bold 30px ui-monospace, monospace";
  label(ctx, `${r.time.toFixed(1)} s`, w / 2, 146);
  ctx.font = "12px ui-monospace, monospace";
  if (r.best !== undefined) label(ctx, `BEST ${r.best.toFixed(1)} s`, w / 2, 168);
  if (r.waiting) label(ctx, "CLOCK STARTS WITH YOUR FIRST BURN", w / 2, r.best === undefined ? 168 : 184);
  if (r.prompt) label(ctx, r.prompt, w / 2, 208);
  ctx.restore();
  label(ctx, `MASS ${Math.round(r.mass).toLocaleString("en-US")} kg`, w / 2 + side, h * 0.48 + length / 2 + 48);
  if (r.burns !== undefined) label(ctx, `BURNS ${r.burns}`, w / 2 + side, h * 0.48 + length / 2 + 64);
  if (r.fuel !== undefined) {
    label(ctx, r.gauge ?? "FUEL", w / 2 + side, h * 0.48 + length / 2 + 16);
    ctx.strokeRect(w / 2 + side - 32, h * 0.48 + length / 2 + 26, 64, 9);
    if (r.fuel < 0.2) ctx.fillStyle = token("danger");
    ctx.fillRect(w / 2 + side - 32, h * 0.48 + length / 2 + 26, 64 * r.fuel, 9);
  }

  // how fast it is going, under the vertical speed
  const speed = Math.hypot(r.vx, r.vz);
  ctx.fillStyle = good;
  label(ctx, "SPEED", w / 2 - side, h * 0.48 + length / 2 + 16);
  ctx.save();
  ctx.font = "bold 24px ui-monospace, monospace";
  if (r.dropAt !== undefined && speed > r.dropAt) ctx.fillStyle = token("warning");
  label(ctx, `${speed.toFixed(speed < 10 ? 1 : 0)} m/s`, w / 2 - side, h * 0.48 + length / 2 + 38);
  ctx.restore();
  if (r.impact) {
    const { time, speed: at, where } = r.impact;
    label(ctx, `IMPACT ${time.toFixed(0)} s · ${at.toFixed(0)} m/s`, w / 2 - side, h * 0.48 + length / 2 + 62);
    label(ctx, where, w / 2 - side, h * 0.48 + length / 2 + 78);
  }

  // flight path marker: where the lander is headed
  if (speed > 1) {
    const [x, y] = [craft[0] + clamp(r.vx * 7, 120), craft[1] - clamp(r.vz * 7, 120)];
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(x, y, 6, 0, 2 * Math.PI);
    for (const [dx, dy] of [[-1, 0], [1, 0], [0, -1]] as const) {
      ctx.moveTo(x + dx * 6, y + dy * 6);
      ctx.lineTo(x + dx * 14, y + dy * 14);
    }
    ctx.stroke();
  }
  ctx.restore();
}
