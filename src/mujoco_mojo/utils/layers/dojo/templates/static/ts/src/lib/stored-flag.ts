// a yes-or-no choice kept in storage as "1" or "0": false when nothing is saved
// or storage cannot be read, and a failed write is ignored

export function loadFlag(key: string): boolean {
  try {
    return localStorage.getItem(key) === "1";
  } catch {
    return false;
  }
}

export function saveFlag(key: string, value: boolean): void {
  try {
    localStorage.setItem(key, value ? "1" : "0");
  } catch {
    /* ignore */
  }
}
