// the order a bare `sort()` puts strings in, by UTF-16 code unit, for lists where a locale's order would differ
export function byCodeUnit(a: string, b: string): number {
  if (a === b) return 0;
  return a < b ? -1 : 1;
}
