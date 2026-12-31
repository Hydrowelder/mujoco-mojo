// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the plot tabs SensAI is shown besides the one on screen, so a request can point at a
// signal another plot shows ("the filtered curve in my first plot")

import { loadTabsFromStorage } from "../shared/widgets/tab-session";

// how many other plots go with a message, so a long session does not make it heavy
export const MAX_OTHER_PLOTS = 8;

const PLOT_TABS_KEY = "mojo:plot:tabs";
const PLOT_ACTIVE_KEY = "mojo:plot:activeTab";

interface StoredPlotTab {
  id: string;
  config?: unknown;
}

// the configs of the saved plot tabs but the active one, whose config is sent on its own
// and is the live copy. a tab with no config is left out
export function readOtherPlots(): object[] {
  const { tabs, activeId } = loadTabsFromStorage<StoredPlotTab>(PLOT_TABS_KEY, PLOT_ACTIVE_KEY, () => ({
    tabs: [],
    activeId: "",
  }));
  return tabs
    .filter((t) => t.id !== activeId && typeof t.config === "object" && t.config !== null)
    .slice(0, MAX_OTHER_PLOTS)
    .map((t) => t.config as object);
}
