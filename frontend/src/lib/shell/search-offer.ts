// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the offer to get search by meaning ready (partials/_search_offer.html): asked of the server as a page loads and
// answered with yes, not now or never. not now holds for as long as the browser tab does

import type { DojoStore } from "../../models";
import { errorText } from "./store-logic";

export const LATER_KEY = "mojo-search-offer-later";

export interface IndexOffer {
  title: string;
  message: string;
}

const dojo = (): DojoStore => Alpine.store("dojo") as DojoStore;

function putOff(): boolean {
  try {
    return sessionStorage.getItem(LATER_KEY) === "1";
  } catch {
    return false;
  }
}

export function searchOffer() {
  return {
    offer: null as IndexOffer | null,
    sending: false,

    async init() {
      if (putOff()) return;
      // an offer is never worth an error on the page
      try {
        const resp = await fetch("/search-offer");
        if (resp.ok) this.offer = (await resp.json()) as IndexOffer | null;
      } catch {
        this.offer = null;
      }
    },

    later() {
      try {
        sessionStorage.setItem(LATER_KEY, "1");
      } catch {
        /* storage unavailable */
      }
      this.offer = null;
    },

    async answer(answer: "yes" | "never") {
      if (this.sending) return;
      this.sending = true;
      try {
        const resp = await fetch("/search-offer", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ answer }),
        });
        if (!resp.ok) {
          const body = (await resp.json().catch(() => null)) as { detail?: string } | null;
          throw new Error(body?.detail ?? `Request failed (${resp.status})`);
        }
        dojo().toast(answer === "yes" ? "Indexing in the background" : "Will not ask again", "success");
      } catch (err) {
        dojo().toast(errorText(err, "Failed to answer"), "error");
      } finally {
        this.sending = false;
        this.offer = null;
      }
    },
  };
}
