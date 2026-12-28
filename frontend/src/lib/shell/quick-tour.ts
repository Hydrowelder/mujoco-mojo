// a page's quick tour (partials/_quick_tour.html): offered by a card until it is taken or turned off, which the
// server saves in the settings, and replayed by the page's Quick tour button. not now holds as long as the tab does.
// each page's steps are in quick-tours.json

import type { DojoStore } from "../../models";
import type { TourStep } from "../sensai/tour-controls";
import { fetchedOnce } from "../shared/loading/fetched-once";
import written from "./quick-tours.json";
import { errorText } from "./store-logic";

export const LATER_KEY = "mojo-quick-tour-later";

export interface QuickTourConfig {
  page: string;
  offer: boolean;
}

// a control outside any panel is written without its area
type Written = Omit<TourStep, "area"> & { area?: string };

const TOURS: Record<string, Written[]> = written;

export const stepsOf = (page: string): TourStep[] => (TOURS[page] ?? []).map((step) => ({ area: "", ...step }));

const loadTour = fetchedOnce(() => import("../sensai/tour"));

const dojo = (): DojoStore => Alpine.store("dojo") as DojoStore;

function putOff(): boolean {
  try {
    return sessionStorage.getItem(LATER_KEY) === "1";
  } catch {
    return false;
  }
}

export function quickTour(config: QuickTourConfig) {
  return {
    offering: false,

    init() {
      const later = putOff();
      this.offering = config.offer && !later;
      console.log(
        `quick tour (${config.page}): ${this.offering ? "showing the card" : "no card"}, offered by the server: ${config.offer}, put off in this tab: ${later}`,
      );
      // other offers wait while this one or its tour is up
      dojo().quickTour = this.offering;
    },

    later() {
      try {
        sessionStorage.setItem(LATER_KEY, "1");
      } catch {
        /* storage unavailable */
      }
      this._dismiss();
    },

    never() {
      this._dismiss();
      void this._stopOffering(null);
    },

    async play() {
      this.offering = false;
      try {
        const { startTour, settled } = await loadTour();
        const steps = stepsOf(config.page);
        await settled(steps[0]!);
        // one with nothing to show ends before startTour returns
        let ended = false;
        startTour(steps, {
          walk: true,
          onEnd: (finished) => {
            ended = true;
            dojo().quickTour = false;
            // one stopped part way is offered again
            if (finished && config.offer) {
              config.offer = false;
              void this._stopOffering(config.page);
            }
          },
        });
        dojo().quickTour = !ended;
      } catch (err) {
        dojo().quickTour = false;
        dojo().toast(errorText(err, "Failed to start the tour"), "error");
      }
    },

    _dismiss() {
      this.offering = false;
      dojo().quickTour = false;
    },

    // null turns off the offers of every page
    async _stopOffering(page: string | null) {
      try {
        const resp = await fetch("/quick-tour", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ page }),
        });
        if (!resp.ok) throw new Error(`Request failed (${resp.status})`);
      } catch (err) {
        dojo().toast(errorText(err, "Failed to save your answer"), "error");
      }
    },
  };
}
