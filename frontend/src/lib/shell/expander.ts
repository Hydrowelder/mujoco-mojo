// the state of a section that collapses (partials/_expander.html), which is open until left closed

import { loadFlag, saveFlag } from "../shared/stored-flag";

export function expander(key: string) {
  return {
    open: loadFlag(key, true),
    toggle() {
      this.open = !this.open;
      saveFlag(key, this.open);
    },
  };
}
