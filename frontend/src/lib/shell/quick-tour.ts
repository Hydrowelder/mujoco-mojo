// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// a page's quick tour (partials/_quick_tour.html): offered by a card until it is taken or turned off, which the
// server saves in the settings, and replayed by the page's Quick tour button. not now holds as long as the tab does.
// the Signal Lab has one of its own, offered while it is open. each tour's steps are in quick-tours.json, and name
// what is in the demo job it is shown on (lib/shell/tour-demo.ts)

import type { DojoStore } from "../../models";
import type { TourGoals, TourIntro } from "../sensai/tour";
import type { TourStep } from "../sensai/tour-controls";
import { fetchedOnce } from "../shared/loading/fetched-once";
import written from "./quick-tours.json";
import { errorText } from "./store-logic";
import { demoPath, goToDemo, holdDemo, pendingTour } from "./tour-demo";

export const LATER_KEY = "mojo-quick-tour-later";
// how often, and how long, a demo still being run is asked for
export const DEMO_WAIT_MS = 1000;
const DEMO_TRIES = 90;

const LAB_GOALS: TourGoals = {
  met: (goal) => !!window.mojoLabGoalMet?.(goal),
  make: (goal) => window.mojoLabMakeGoal?.(goal),
  wrong: (goal) => window.mojoLabGoalWrong?.(goal) ?? "",
  reached: (goal) => window.mojoLabGoalReached?.(goal),
};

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

function putOffNow(page: string): void {
  try {
    sessionStorage.setItem(`${LATER_KEY}-${page}`, "1");
  } catch {
    /* storage unavailable */
  }
}

export function quickTour(config: QuickTourConfig) {
  return {
    offering: false,
    starting: false,

    // whether the card is up. it stays out of the way of a tour that is playing
    get showing(): boolean {
      return this.offering && !dojo().tourPlaying && offerShows(config.page, dojo().labOpen);
    },

    init() {
      // on the demo, the tour that brought the page here plays and no card is offered
      if (window.__mojoOnDemo) {
        if (pendingTour()?.page === config.page) void this.play();
        return;
      }
      const later = putOff(config.page);
      this.offering = config.offer && !later;
      console.log(
        `quick tour (${config.page}): ${this.offering ? "card ready" : "no card"}, offered by the server: ${config.offer}, put off in this tab: ${later}`,
      );
      // other offers wait while a card or a tour is up
      if (this.offering) dojo().tourOffers.push(config.page);
    },

    later() {
      putOffNow(config.page);
      this._dismiss();
    },

    never() {
      this._dismiss();
      void this._stopOffering(null);
    },

    async play() {
      if (this.starting) return;
      this.starting = true;
      this._dismiss();
      let leave: (() => void) | undefined;
      try {
        if (!window.__mojoOnDemo && (await this._toDemo())) return;
        const { startTour, settled } = await loadTour();
        const steps = stepsOf(config.page);
        await settled(steps[0]!);
        if (pendingTour()?.page === config.page) leave = holdDemo(window.__mojoDemoCookie ?? "");
        // one with nothing to show ends before startTour returns
        let ended = false;
        startTour(steps, {
          walk: true,
          intro: introOf(config.page),
          // Next builds in the Lab, so only on the demo, where none of it is the user's
          goals: config.page === "signal_lab" && window.__mojoOnDemo ? LAB_GOALS : undefined,
          onEnd: (finished) => {
            ended = true;
            dojo().tourPlaying = false;
            // one stopped part way is offered again
            if (finished && config.offer) {
              config.offer = false;
              void this._stopOffering(config.page);
            }
            leave?.();
          },
        });
        dojo().tourPlaying = !ended;
      } catch (err) {
        dojo().tourPlaying = false;
        dojo().toast(errorText(err, "Failed to start the tour"), "error");
        leave?.();
      } finally {
        this.starting = false;
      }
    },

    // waits for the demo and goes to it. false where this browser may not, so the tour is taken on the job at hand
    async _toDemo(): Promise<boolean> {
      for (let tries = 0; tries < DEMO_TRIES; tries++) {
        const resp = await fetch("/quick-tour/demo", { method: "POST" });
        if (resp.status === 403) return false;
        const demo = (await resp.json()) as { ready?: boolean; trial?: string; detail?: string };
        if (!resp.ok) throw new Error(demo.detail ?? `Request failed (${resp.status})`);
        if (demo.ready) {
          // it is not offered again on the way back
          putOffNow(config.page);
          const tour = { page: config.page, back: location.href, path: demoPath(config.page, demo.trial ?? "") };
          goToDemo(tour, window.__mojoDemoCookie ?? "");
          return true;
        }
        if (tries === 0) dojo().toast("Getting the tour's demo ready, which takes a few seconds", "info");
        await new Promise((resolve) => setTimeout(resolve, DEMO_WAIT_MS));
      }
      throw new Error("The tour's demo is taking too long to get ready");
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
          // the page may be left straight after
          keepalive: true,
        });
        if (!resp.ok) throw new Error(`Request failed (${resp.status})`);
      } catch (err) {
        dojo().toast(errorText(err, "Failed to save your answer"), "error");
      }
    },
  };
}
