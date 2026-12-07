// a yes-or-no choice kept in storage as "1" or "0": the fallback when nothing is saved
// or storage cannot be read, and a failed write is ignored

export function loadFlag(key: string, fallback = false): boolean {
  try {
    const saved = localStorage.getItem(key);
    return saved === null ? fallback : saved === "1";
  } catch {
    return fallback;
  }
}

export function saveFlag(key: string, value: boolean): void {
  try {
    localStorage.setItem(key, value ? "1" : "0");
  } catch {
    /* ignore */
  }
}
