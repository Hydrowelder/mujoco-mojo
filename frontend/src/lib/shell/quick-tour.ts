// a page's quick tour (partials/_quick_tour.html): offered by a card until it is taken or turned off, which the
// server saves in the settings, and replayed by the page's Quick tour button. not now holds as long as the tab does.
// the Signal Lab has one of its own, offered while it is open. each tour's steps are in quick-tours.json

import type { DojoStore } from "../../models";
import type { TourIntro } from "../sensai/tour";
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

const TOURS: Record<string, TourIntro & { steps: Written[] }> = written;

export const stepsOf = (page: string): TourStep[] => (TOURS[page]?.steps ?? []).map((step) => ({ area: "", ...step }));

// what a tour says it is about before its first step
export function introOf(page: string): TourIntro | undefined {
  const tour = TOURS[page];
  return tour && { title: tour.title, about: tour.about, covers: tour.covers };
}

const loadTour = fetchedOnce(() => import("../sensai/tour"));

const dojo = (): DojoStore => Alpine.store("dojo") as DojoStore;

// whether a tour's offer belongs on what is showing: the Signal Lab's over the Lab, any other over its page
export const offerShows = (page: string, labOpen: boolean): boolean => (page === "signal_lab") === labOpen;

function putOff(page: string): boolean {
  try {
    return sessionStorage.getItem(`${LATER_KEY}-${page}`) === "1";
  } catch {
    return false;
  }
}

export function quickTour(config: QuickTourConfig) {
  return {
    offering: false,

    // whether the card is up. it stays out of the way of a tour that is playing
    get showing(): boolean {
      return this.offering && !dojo().tourPlaying && offerShows(config.page, dojo().labOpen);
    },

    init() {
      const later = putOff(config.page);
      this.offering = config.offer && !later;
      console.log(
        `quick tour (${config.page}): ${this.offering ? "card ready" : "no card"}, offered by the server: ${config.offer}, put off in this tab: ${later}`,
      );
      // other offers wait while a card or a tour is up
      if (this.offering) dojo().tourOffers.push(config.page);
    },

    later() {
      try {
        sessionStorage.setItem(`${LATER_KEY}-${config.page}`, "1");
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
      this._dismiss();
      try {
        const { startTour, settled } = await loadTour();
        const steps = stepsOf(config.page);
        await settled(steps[0]!);
        // one with nothing to show ends before startTour returns
        let ended = false;
        startTour(steps, {
          walk: true,
          intro: introOf(config.page),
          onEnd: (finished) => {
            ended = true;
            dojo().tourPlaying = false;
            // one stopped part way is offered again
            if (finished && config.offer) {
              config.offer = false;
              void this._stopOffering(config.page);
            }
          },
        });
        dojo().tourPlaying = !ended;
      } catch (err) {
        dojo().tourPlaying = false;
        dojo().toast(errorText(err, "Failed to start the tour"), "error");
      }
    },

    _dismiss() {
      this.offering = false;
      dojo().tourOffers = dojo().tourOffers.filter((page) => page !== config.page);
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
