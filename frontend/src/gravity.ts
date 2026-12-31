// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// GRAVITY as a page of its own, which the docs site frames from a link at the end of its Vertically Landed Rocket example
// (docs/javascripts/gravity-link.js, which also writes the page)

import "./styles/gravity.css";

import { openLander } from "./lib/lander/game";

const KEY = "mojo_gravity_muted";
let muted = localStorage.getItem(KEY) === "true";

// the mute button names what pressing it does
const label = (button: Element): void => void (button.textContent = muted ? "Sound on" : "Mute");

const speaker = {
  muted: () => muted,
  toggle: () => {
    muted = !muted;
    localStorage.setItem(KEY, String(muted));
    document.querySelectorAll("[data-mute]").forEach(label);
  },
};

openLander(speaker);

const button = document.querySelector("[data-mute]")!;
label(button);
button.addEventListener("click", speaker.toggle);
// the site takes the frame away. "/" is this frame's own origin, which is the site's, and a file:// page has none to name
document.querySelector("dialog")!.addEventListener("close", () => window.parent.postMessage("mojo-gravity-close", "/"));
