import { describe, expect, it } from "vitest";

import { coneShock, cornerShock } from "./shock";

const rad = (degrees: number): number => (degrees * Math.PI) / 180;
const degrees = (angle: number): number => (angle * 180) / Math.PI;

// the values are read from NACA Report 1135's tables and charts
describe("shock angles", () => {
  it.each([[2, 10, 39.3], [3, 20, 37.8], [5, 10, 19.4]])("at Mach %d off a %d° corner", (mach, half, beta) => {
    expect(degrees(cornerShock(mach, rad(half)))).toBeCloseTo(beta, 1);
  });

  it.each([[2, 10, 31.2], [2, 20, 37.8], [3, 10, 21.8]])("at Mach %d off a %d° cone", (mach, half, beta) => {
    expect(Math.abs(degrees(coneShock(mach, rad(half))) - beta)).toBeLessThan(0.5);
  });

  it("leans back toward the Mach angle as a body gets slimmer or faster, and lies closer off a cone than a corner", () => {
    expect(degrees(cornerShock(2, rad(0.01)))).toBeCloseTo(30, 1);
    expect(coneShock(4, rad(15))).toBeLessThan(coneShock(2, rad(15)));
    expect(coneShock(2, rad(15))).toBeLessThan(cornerShock(2, rad(15)));
  });

  it("stands square to the flow up to the speed of sound, and off the body while too slow to stay on it", () => {
    expect(cornerShock(0.9, rad(10))).toBe(Math.PI / 2);
    // a corner of 25° is more than Mach 2 can turn air by, so its shock is steeper than the one that turns it the most
    expect(degrees(cornerShock(2, rad(25)))).toBeGreaterThan(65);
  });

  it.each([cornerShock, coneShock])("never jumps as the speed rises, %o", (solve) => {
    let [before, most] = [solve(1.001, rad(20)), 0];
    for (let mach = 1.002; mach < 4; mach += 0.001) {
      const now = solve(mach, rad(20));
      [before, most] = [now, Math.max(most, Math.abs(degrees(now - before)))];
    }
    expect(most).toBeLessThan(1);
  });
});
