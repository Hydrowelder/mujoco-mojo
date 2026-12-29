// the launch from Earth that opens the game, with its title over it

import { waver } from "./craft";
import { drawSky, drawStars, LOOKS } from "./scenery";
import { random } from "./sim";
import { token } from "./token";

type Ctx = CanvasRenderingContext2D;

const COUNT = 2.1; // s of countdown
export const IGNITION = 1.5; // s, the engine lights just before the count ends
export const LAUNCH = 5.5; // s from the start of the countdown to space

function circle(ctx: Ctx, color: string | CanvasGradient, x: number, y: number, radius: number): void {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.fill();
}

function shape(ctx: Ctx, color: string | CanvasGradient, points: [number, number][]): void {
  ctx.fillStyle = color;
  ctx.beginPath();
  points.forEach(([x, y]) => ctx.lineTo(x, y));
  ctx.fill();
}

// shading from one side to the other, which makes a flat shape look round
function curved(ctx: Ctx, half: number, lit: string, mid: string, shade: string): CanvasGradient {
  const paint = ctx.createLinearGradient(-half, 0, half, 0);
  paint.addColorStop(0, mid);
  paint.addColorStop(0.35, lit);
  paint.addColorStop(1, shade);
  return paint;
}

// drawn from the bottom of its body, in units of half its width
function drawRocket(ctx: Ctx): void {
  // swept fins, behind the body
  for (const side of [-1, 1]) {
    ctx.fillStyle = side < 0 ? "#ef4444" : "#b91c1c";
    ctx.beginPath();
    ctx.moveTo(side * 0.9, -2.8);
    ctx.quadraticCurveTo(side * 2.2, -1.6, side * 2.3, 1.1);
    ctx.lineTo(side * 1.7, 1.1);
    ctx.quadraticCurveTo(side * 1.5, 0.1, side * 0.8, -0.1);
    ctx.fill();
  }
  // engine nozzle
  shape(ctx, curved(ctx, 0.75, "#94a3b8", "#475569", "#1e293b"), [[-0.5, 0], [0.5, 0], [0.75, 0.8], [-0.75, 0.8]]);
  // body, a little wider at its middle
  ctx.fillStyle = curved(ctx, 1.05, "#ffffff", "#cbd5e1", "#64748b");
  ctx.beginPath();
  ctx.moveTo(-0.85, 0);
  ctx.quadraticCurveTo(-1.2, -3, -0.9, -6.2);
  ctx.lineTo(0.9, -6.2);
  ctx.quadraticCurveTo(1.2, -3, 0.85, 0);
  ctx.fill();
  // nose cone
  ctx.fillStyle = curved(ctx, 0.9, "#fca5a5", "#ef4444", "#991b1b");
  ctx.beginPath();
  ctx.moveTo(-0.9, -6.2);
  ctx.quadraticCurveTo(-0.75, -8.4, 0, -9.4);
  ctx.quadraticCurveTo(0.75, -8.4, 0.9, -6.2);
  ctx.fill();
  // bands
  ctx.fillStyle = "#334155";
  ctx.fillRect(-0.92, -6.3, 1.84, 0.2);
  ctx.fillStyle = "#ef4444";
  ctx.fillRect(-0.97, -1.2, 1.94, 0.4);
  // the fin facing us
  shape(ctx, "#dc2626", [[0, -2.4], [0.17, -0.6], [0.17, 0.9], [-0.17, 0.9], [-0.17, -0.6]]);
  // window
  circle(ctx, "#64748b", 0, -4.6, 0.65);
  circle(ctx, token("accent-500"), 0, -4.6, 0.47);
  circle(ctx, "#ffffff", -0.17, -4.77, 0.14);
}

// the launch table and the tower beside it. `arm` runs from 1, reaching the rocket, to 0, swung away
function drawPad(ctx: Ctx, x: number, floor: number, r: number, arm: number, t: number): void {
  const [near, far, top] = [x + 3.6 * r, x + 5.2 * r, floor - 12 * r];
  ctx.strokeStyle = "#64748b";
  ctx.lineWidth = r * 0.15;
  ctx.beginPath();
  // braces zigzag up between the two posts
  ctx.moveTo(near, floor);
  for (let i = 1; i <= 8; i++) ctx.lineTo(i % 2 ? far : near, floor - i * 1.5 * r);
  ctx.stroke();
  ctx.fillStyle = "#94a3b8";
  ctx.fillRect(near - r * 0.15, top, r * 0.3, floor - top);
  ctx.fillRect(far - r * 0.15, top, r * 0.3, floor - top);
  ctx.fillRect(near - r * 0.3, top, far - near + r * 0.6, r * 0.3);
  ctx.fillRect(near - 2.55 * r * arm, floor - 7.4 * r, 2.55 * r * arm, r * 0.35);
  // warning light
  circle(ctx, (t * 2) % 1 < 0.5 ? "#ef4444" : "#7f1d1d", (near + far) / 2, top - r * 0.35, r * 0.3);
  // table and its legs
  ctx.fillStyle = "#475569";
  ctx.fillRect(x - 2.8 * r, floor - 1.4 * r, 5.6 * r, 0.5 * r);
  for (const side of [-1, 1]) ctx.fillRect(x + side * 2.2 * r - 0.3 * r, floor - 0.9 * r, 0.6 * r, 0.9 * r);
}

// a flame from a nozzle at (x, y)
function flame(ctx: Ctx, color: string, x: number, y: number, width: number, length: number): void {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(x - width, y);
  ctx.bezierCurveTo(x - width * 1.6, y + length * 0.35, x - width * 0.35, y + length * 0.7, x, y + length);
  ctx.bezierCurveTo(x + width * 0.35, y + length * 0.7, x + width * 1.6, y + length * 0.35, x + width, y);
  ctx.fill();
}

// the game's name, which drops in as the count starts
function drawTitle(ctx: Ctx, w: number, h: number, t: number): void {
  const size = Math.min(112, w * 0.14, h * 0.12);
  const y = h * 0.18 - Math.max(0, 1 - t / 0.7) ** 3 * h * 0.3;
  const x = w / 2;
  ctx.textAlign = "center";
  ctx.font = `900 ${size}px "Roboto Variable", sans-serif`;
  // offset copies read as depth
  for (const [color, offset] of [["#0f172a", 0.1], [token("accent-500"), 0.05], ["#ffffff", 0]] as const) {
    ctx.fillStyle = color;
    ctx.fillText("GRAVITY", x + size * offset, y + size * offset);
  }
}

// `t` seconds into the launch
export function drawLaunch(ctx: Ctx, w: number, h: number, t: number): void {
  const flying = Math.max(0, t - COUNT);
  const burning = Math.max(0, t - IGNITION);
  const climb = flying ** 2 * h * 0.16;
  const floor = h * 0.86 + climb;
  // the hills fall away more slowly than the ground does
  drawSky(ctx, "Earth", w, h, floor, undefined, 0, h * 0.86);
  // the sky thins to space
  const space = Math.min(1, climb / (h * 1.4));
  ctx.globalAlpha = space;
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, w, h);
  drawStars(ctx, w, h);
  ctx.globalAlpha = 1;
  ctx.fillStyle = LOOKS.Earth!.soil[0];
  ctx.fillRect(0, floor, w, h);

  const r = Math.min(h * 0.028, w * 0.04); // half the rocket's width
  const x = w / 2;
  drawPad(ctx, x, floor, r, Math.max(0, Math.min(1, (IGNITION - t) / 0.6)), t);
  // it shakes while burning, and rises up the screen before the view follows it
  const shake = burning ? (((t * 53) % 1) - 0.5) * r * 0.12 : 0;
  const base = h * 0.86 - 2.5 * r - Math.min(climb, h * 0.16);
  const nozzle = base + 0.8 * r;

  const smoke = random("smoke");
  const puff = (px: number, py: number, radius: number, alpha: number): void => {
    circle(ctx, `rgba(226,232,240,${alpha * (1 - space)})`, px, py, radius);
  };
  // a trail under the rocket
  for (let i = 0; flying && i < 45; i++) {
    const [phase, side] = [smoke(), smoke() - 0.5];
    const age = (flying * 1.3 + phase) % 1;
    puff(x + side * r * (1 + age * 5), Math.min(floor, nozzle + 4 * r + age * h * 0.25), r * (0.4 + age * 1.5), 0.55 * (1 - age));
  }

  ctx.save();
  ctx.translate(x + shake, base);
  ctx.scale(r, r);
  drawRocket(ctx);
  ctx.restore();

  if (burning) {
    const power = flying ? 1 : burning / (COUNT - IGNITION) / 2;
    const length = 6.5 * r * power * waver(t);
    const glow = ctx.createRadialGradient(x, nozzle + r, 0, x, nozzle + r, 6 * r);
    glow.addColorStop(0, `rgba(251,191,36,${0.5 * power})`);
    glow.addColorStop(1, "rgba(251,191,36,0)");
    circle(ctx, glow, x, nozzle + r, 6 * r);
    flame(ctx, token("warning"), x + shake, nozzle, 0.7 * r, length);
    flame(ctx, "#fb923c", x + shake, nozzle, 0.5 * r, length * 0.7);
    flame(ctx, "#fff6c2", x + shake, nozzle, 0.3 * r, length * 0.4);
  }

  // clouds of smoke roll out along the ground
  for (let i = 0; burning && i < 80; i++) {
    const [phase, out, lift] = [smoke(), smoke() * 2 - 1, smoke()];
    const age = (burning * 1.1 + phase) % 1;
    const radius = r * (0.4 + age * 1.6) * Math.min(1, burning);
    puff(x + out * (2 + age * 14) * r, floor - r * (0.5 + 2 * age * lift), radius, 0.6 * (1 - age));
  }

  drawTitle(ctx, w, h, t);
  ctx.fillStyle = "white";
  ctx.font = "900 48px sans-serif";
  if (t < COUNT) ctx.fillText(String(3 - Math.floor((t / COUNT) * 3)), x, h * 0.3);
  else if (flying < 1.2) ctx.fillText("LIFTOFF", x, h * 0.3);
  ctx.font = "13px ui-monospace, monospace";
  ctx.fillText("Press any key to skip", x, h - 24);
  ctx.textAlign = "left";
}
