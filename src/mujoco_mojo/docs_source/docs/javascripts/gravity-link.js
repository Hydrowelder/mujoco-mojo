// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// GRAVITY, the Dojo's lander game, opens over the page from the link that ends the Vertically Landed Rocket example. the game is built from the Dojo's frontend into javascripts/gravity/, and none of it loads until the link is pressed
(() => {
    const here = new URL(".", document.currentScript?.src ?? location.href);

    function play() {
        const frame = document.createElement("iframe");
        frame.title = "Gravity";
        frame.style.cssText = "position: fixed; inset: 0; width: 100%; height: 100%; border: 0; z-index: 1000; background: black";
        frame.srcdoc = `<!doctype html><html class="dark"><head><meta charset="utf-8"><link rel="stylesheet" href="${new URL("gravity/gravity.css", here)}"></head><body>
            <template id="lander-controls"><div class="ml-auto flex items-center gap-2">
                <kbd>M</kbd><button type="button" data-mute class="btn-secondary-sm"></button>
                <kbd class="ml-2">Esc</kbd><button type="button" data-close class="btn-secondary-sm">Close</button>
            </div></template>
            <script src="${new URL("gravity/gravity.js", here)}"></scr` + `ipt></body></html>`;
        const closed = (event) => {
            if (event.source !== frame.contentWindow || event.data !== "mojo-gravity-close") return;
            window.removeEventListener("message", closed);
            frame.remove();
        };
        window.addEventListener("message", closed);
        frame.addEventListener("load", () => frame.contentWindow.focus());
        document.body.append(frame);
    }

    // heard on the way down, ahead of the site's instant navigation, and once for every page it brings in
    document.addEventListener(
        "click",
        (event) => {
            if (!event.target.closest?.("a.gravity-play")) return;
            event.preventDefault();
            event.stopPropagation();
            play();
        },
        true,
    );
})();
