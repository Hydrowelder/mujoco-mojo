// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import Alpine from "alpinejs";
import { formatTimeAgo, notifTimeAgo } from "./lib/shared/format";
import { fetchWithTimeout } from "./lib/shared/loading/fetch-timeout";
import {
  nearestColorName,
  resolveColorHex,
  isHexColor,
  collapseColorAlias,
  createSettingsPanelState,
  settingsDropdown,
} from "./lib/shell/settings-panel";
import { themeColor } from "./lib/shell/theme-colors";
import { HOLD_MS, installHoldButton } from "./lib/shell/hold-button";
import { installRevealActive } from "./lib/shell/tab-reveal";
import { tableOfContents } from "./lib/shell/toc";
import { announceResize } from "./lib/shell/dock";
import { pageScrollX, pageScrollY } from "./lib/shell/page-scroll";
import { searchOffer } from "./lib/shell/search-offer";
import { offerShows, quickTour } from "./lib/shell/quick-tour";
import { settleDemo } from "./lib/shell/tour-demo";
import { loadFlag } from "./lib/shared/stored-flag";
import { chooseTheme, savedTheme, type ThemeChoice } from "./lib/shell/theme";
import { indexProgress, searchStatus } from "./lib/shell/index-progress";
import { expander } from "./lib/shell/expander";
import { installSideScroll } from "./lib/shell/wheel-scroll";
import { installColumns } from "./lib/shared/widgets/table-columns";
import { SIDEBAR_WIDTHS, describeEdge } from "./lib/shell/sidebar-width";
import {
  isPlotlyPrefix,
  markAllRead,
  newNotification,
  notificationText,
  notifierMessage,
  parseNotifications,
  plotlyLogMessage,
  plotlyLogType,
  prependNotification,
  shouldForwardLog,
} from "./lib/shell/notifications";
import {
  afterHealthCheck,
  cancelResult,
  changelogNotice,
  clearNewFlags,
  confirmResult,
  connectionChange,
  errorText,
  initialFullscreen,
  jobOutcomes,
  markChangelogSeen,
  newRunDetected,
  nextPhraseIndex,
  pageReadyDelay,
  parseSyncEvent,
  randomPhraseIndex,
  secondsSince,
  shouldAutoOpenChangelog,
  shouldStartSync,
  versionToMarkSeen,
} from "./lib/shell/store-logic";
import type {
  ChangelogResponse,
  ColumnManifest,
  DojoStore,
  JobStatus,
  NotificationEntry,
} from "./models";
// window.mojoCreateColorPicker (used by both _settings_panel.html below and
// _macros.html's color_picker macro) was only ever registered as a side
// effect of trial-viewer.ts importing this module - fine for the Plot
// Editor's color pickers, which only ever render on the trial-viewer page
// anyway, but the Settings panel is a global, every-page feature (opened
// from base.html's gear icon), so its color-widget wheel silently never
// rendered at all on any page that doesn't also load trial-viewer.js (e.g.
// Monitor, Mosaic). Importing it here too - main.js loads on every page -
// fixes that; ES modules are idempotent, so trial-viewer.ts keeping its own
// import as well is harmless, not a double-registration.
import type { VersusState } from "./lib/plot/config/profile";
import { installNumberStep } from "./lib/shell/number-step";
import { installShortcutSearch } from "./lib/shell/shortcut-search";
import { installEscapeGuard, isTextBox } from "./lib/shell/escape-guard";
import "./lib/shared/widgets/color-picker";

// the npm/module build doesn't auto-start itself the way the old vendored
// CDN script did, so this is now the one place that does it explicitly --
// see types/global.d.ts for why every other entry bundle keeps referencing
// the bare `Alpine` global instead of importing its own separate copy.
window.Alpine = Alpine;

// ahead of Alpine's start, so no component reads what a quick tour's demo sets aside
settleDemo({
  onDemo: !!window.__mojoOnDemo,
  cookie: window.__mojoDemoCookie ?? "",
  path: location.pathname,
  reload: () => location.reload(),
});
// the first paint went by what was there before the demo's setup took its place
window.__mojoPageCovered = !!window.__mojoHasLab && loadFlag("mojo:lab:open");

// Expose time helpers as globals - HTML templates call them in x-text expressions.
window.formatTimeAgo = formatTimeAgo;
window.notifTimeAgo = notifTimeAgo;

// _macros.html's color_picker x-init isn't bundled TS, so it needs the same
// hex-normalizing themeColor() every TS caller uses (see lib/shell/theme-colors.ts)
// rather than its own raw getComputedStyle() read, which would resolve
// Tailwind's default palette to a lab() string in modern browsers -- a
// format iro.js can't parse.
window.themeColor = themeColor;
// how far the page is scrolled, for the menus the templates teleport to the body
window.mojoScrollX = pageScrollX;
window.mojoScrollY = pageScrollY;
window.settingsDropdown = settingsDropdown;
window.tableOfContents = tableOfContents;
window.mojoSearchOffer = searchOffer;
window.mojoQuickTour = quickTour;
window.mojoIndexProgress = indexProgress;
window.mojoSearchStatus = searchStatus;
// the state of every section that collapses
window.mojoExpander = expander;

// _settings_panel.html's color-picker wiring isn't bundled TS either (it's
// built per-field at runtime from the schema, unlike _macros.html's
// compile-time color_picker macro), so it needs these exposed the same way.
window.mojoNearestColorName = nearestColorName;
window.mojoResolveColorHex = resolveColorHex;
window.mojoIsHexColor = isHexColor;
window.mojoCollapseColorAlias = collapseColorAlias;

// a number box with `data-step` (and `data-min`, `data-max`) steps on the arrow keys (lib/shell/number-step.ts)
installNumberStep(document);
installShortcutSearch(document);

// how long after a page is ready its sidebars can still play their entrance (styles/main.css)
const ARRIVE_MS = 1000;

// escape in a text box leaves the box, on every page (lib/shell/escape-guard.ts). Morph's inline script asks `isTextBox`
// for the dashboard it frames
installEscapeGuard(() => !!(Alpine.store("dojo") as DojoStore | undefined)?.dialog.show);
window.mojoIsTextBox = isTextBox;

// `x-hscroll` on a strip that scrolls sideways lets the mouse wheel scroll it, for a mouse with
// no sideways wheel (lib/shell/wheel-scroll.ts)
document.addEventListener("alpine:init", () => {
  Alpine.directive("hscroll", (el, { modifiers }, { cleanup }) =>
    installSideScroll(el, cleanup, modifiers),
  );

  // `x-edge-value="toc|sensai|lab"` on a sidebar's resize handle tells a screen reader its width
  Alpine.directive("edge-value", (el, { expression }, { cleanup }) =>
    describeEdge(el, SIDEBAR_WIDTHS[expression]!, cleanup),
  );

  // `x-columns="<saved name>"` on a data table lets its columns be resized (lib/shared/widgets/table-columns.ts)
  Alpine.directive("columns", (el, { expression }, { cleanup }) =>
    installColumns(el as HTMLTableElement, expression, cleanup),
  );

  // `x-hold="<expression>"` on a danger button runs the expression only once the button has been held, filling
  // as it is (lib/shell/hold-button.ts)
  Alpine.directive("hold", (el, { expression }, { evaluate, cleanup }) =>
    installHoldButton(el, () => void evaluate(expression), cleanup),
  );

  // `x-reveal-active="<the open tab's id>"` on a strip of tabs scrolls it to the open tab,
  // including when the page has just loaded (lib/shell/tab-reveal.ts)
  Alpine.directive(
    "reveal-active",
    (el, { expression }, { evaluateLater, effect, cleanup }) => {
      const read = evaluateLater<string>(expression);
      installRevealActive(
        el,
        (listener) => effect(() => read((id) => listener(String(id ?? "")))),
        cleanup,
      );
    },
  );
});

document.addEventListener("alpine:init", () => {
  const dojoStore: DojoStore = {
    ...createSettingsPanelState(),

    changelogOpen: false,
    changelogLoading: false,
    changelogError: "",
    changelogNotice: "",
    changelogEntries: [],
    changelogInstalledVersion: "",
    changelogLatestVersion: null,
    changelogUpdateAvailable: false,
    changelogShowWhatsChanged: true,

    isPageReady: false,
    // Falls back to dojo.default_to_fullscreen (settings.py, seeded onto
    // window by base.html's own blocking <head> script) only when the user
    // has never actually touched fullscreen in this browser - once they
    // have (mojo_fullscreen exists in localStorage either way), that choice
    // always wins over the server default, same as today.
    isFullscreen: initialFullscreen(
      localStorage.getItem("mojo_fullscreen"),
      !!window.__mojoDefaultToFullscreen,
    ),
    theme: savedTheme(),
    setTheme(choice: ThemeChoice) {
      this.theme = choice;
      chooseTheme(choice);
    },
    overlayCount: 0,
    // base.html may already hold a sidebar's room, which these have to agree with to be able to give it back
    tocDocked: document.documentElement.style.getPropertyValue("--dock-left") !== "",
    sensaiDocked: document.documentElement.style.getPropertyValue("--dock-right") !== "",
    pageCovered: !!window.__mojoPageCovered,
    columnManifest: null as ColumnManifest | null,
    versus: null as VersusState | null,
    trialNum: null as number | null,
    // the tours with an offer not yet answered, and whether one is playing (lib/shell/quick-tour.ts)
    tourOffers: [] as string[],
    tourPlaying: false,
    // whether the Signal Lab covers the trial viewer, which starts that way when it was left open
    labOpen: !!window.__mojoPageCovered,
    get quickTour(): boolean {
      return this.tourPlaying || this.tourOffers.some((page: string) => offerShows(page, this.labOpen));
    },
    loadStartTime: Date.now(),
    isComplete: false,
    isMuted: localStorage.getItem("mojo_muted") !== "false",
    isAutoRefresh: localStorage.getItem("mojo_auto") !== "false",

    isConnected: false,
    _wasConnected: null as boolean | null,
    _failedChecks: 0,
    globalToast: {
      show: false,
      message: "",
      type: "info",
    },
    isSyncing: false,
    syncProgress: 0,
    secondsSinceUpdate: 0,
    lastUpdate: null as number | null,
    source: null as EventSource | null,

    showPhrase: true,
    loadingIndex: 0,
    loadingInterval: null as ReturnType<typeof setInterval> | null,
    loadingPhrases: [
      "Eliminating side fumbling in the kinematic tree...",
      "Cooling off the physics engine...",
      "Lubricating spurving bearings with phenylhydrobenzamine...",
      "Was it (x, y, z, w) or (w, x, y, z)...?",
      "Synchronizing cardinal grammeters with the warm-start...",
      "Fromaging the bituminous spandrels for stability...",
      "Reducing sinusoidal depleneration in the dingle arm...",
      "Checking the prefabulated amulite for micro-cracks...",
      "Recalculating Chomondeley's annual grillage coefficient...",
      "Polishing the hydrocoptic marzelvanes...",
      "Resolving contact constraints (it's complicated)...",
      "Nubbing the regurgitative purwell to the wennel-sprocket...",
      "Ensuring nofer trunnions are within tolerance...",
      "Consulting the transcendental hopper dadoscope...",
      "Minimizing side-fumbling in the ambifacient vaneshaft...",
      "Aligning the lotus-o-delta stator windings...",
      "Preparing for the inevitable...",
      "Correcting the Lotus-o-delta offset in the kinematic tree...",
      "Tightening the roffit bars on the spamshaft...",
      "Re-aligning the hydrocoptic marzelvanes...",
      "Calibrating the metapolar pilfrometer...",
      "Evaluating the diathecial evolute of retrograde temperature...",
      "De-nubbing the superaminative wennel-sprocket...",
      "Buffering the anhydrous nagling pins...",
      "Shimming the kyptonastic boiling tank...",
      "Analyzing quasi-pietic stresses in the gremlin studs...",
      "Applying drammock oil to the nivelsheave...",
      "Synchronizing the barescent skor motion...",
      "Filtering out reminative tetraiodohexamine...",
      "Stabilizing the modial interaction of magneto-reluctance...",
      "Compensating for capacitive directance...",
      "Scrubbing the manestically placed grouting brushes...",
      "Zeroing out the transcendental hopper dadoscope...",
      "Wrangling the inertia tensor...",
      "Converting Euler angles (and regretting it)...",
      "Refining the convex hull of the collision geometry...",
      "Validating the mass-proportional damping coefficients...",
      "Buffering the unilateral phase detectors...",
      "Extending the drawn reciprocating dingle arm...",
      "Optimizing the panendermic semiboloid slots...",
      "Bleeding air from the non-reversible tremie pipe...",
      "Adjusting the differential girdlespring tension...",
    ],

    init() {
      // Restore notification history persisted from a previous page/tab
      let rawNotifications: string | null = null;
      try {
        rawNotifications = localStorage.getItem("mojo_notif");
      } catch {
        /* storage unavailable */
      }
      const saved = parseNotifications(rawNotifications);
      if (saved) {
        this.notifications = saved.notifications;
        this.unreadCount = saved.unreadCount;
      }

      void this.checkServerHealth();
      setInterval(() => void this.checkServerHealth(), 5000);
      this.startGlobalSync();
      document.addEventListener("visibilitychange", () => {
        if (!document.hidden) void this.checkServerHealth();
      });
      this._installPlotlyLogCapture();
      void this.fetchChangelog();
    },

    async fetchChangelog() {
      this.changelogLoading = true;
      this.changelogError = "";
      this.changelogNotice = "";
      try {
        const resp = await fetchWithTimeout("/changelog/data", {}, 8000);
        if (!resp.ok) throw new Error(`Request failed (${resp.status})`);
        const data = (await resp.json()) as ChangelogResponse;
        this.changelogEntries = data.entries;
        this.changelogInstalledVersion = data.installed_version;
        this.changelogLatestVersion = data.latest_version;
        this.changelogUpdateAvailable = data.update_available;
        this.changelogShowWhatsChanged = data.show_whats_changed;
        this.changelogNotice = changelogNotice(data.status);
        // shared with the Settings panel's own fields - same underlying
        // fact about this request, whichever endpoint happens to load
        // first this session should seed it, not just /settings's own
        if (data.is_localhost) this.settingsIsLocalhost = true;
        if (data.error) this.changelogError = data.error;
        // is_new is read fresh from the server's own persisted "last seen
        // version" file (utils/changelog.py), updated the moment
        // closeChangelog() marks a version seen - so this alone correctly
        // stays quiet on a later page load in the same session AND across
        // a full Dojo restart, with no separate client-side bookkeeping.
        else if (shouldAutoOpenChangelog(data, this.settingsOpen)) {
          this.openChangelog();
        }
      } catch (err) {
        this.changelogError = errorText(err, "Failed to load changelog");
      } finally {
        this.changelogLoading = false;
      }
    },

    openChangelog() {
      if (this.settingsOpen) this.closeSettings();
      this.changelogOpen = true;
      document.body.style.overflow = "hidden";
    },

    jumpToChangelogVersion(version: string) {
      document
        .getElementById(`changelog-v-${version}`)
        ?.scrollIntoView({ behavior: "smooth", block: "start" });
    },

    async closeChangelog() {
      this.changelogOpen = false;
      document.body.style.overflow = "";
      // only acknowledge when there was actually something new - no point
      // writing (and no point clearing the "New" tags) on a plain re-read
      // of an already-seen changelog
      const seen = versionToMarkSeen(this.changelogEntries);
      if (seen) {
        // best-effort - a failed mark-seen just means the "New" tags and
        // auto-open may reappear on a later refresh
        if (await markChangelogSeen(seen)) {
          this.changelogEntries = clearNewFlags(this.changelogEntries);
        }
      }
    },

    async setShowWhatsChanged(value: boolean) {
      const previous = this.changelogShowWhatsChanged;
      this.changelogShowWhatsChanged = value;
      try {
        const resp = await fetch("/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ dojo: { show_whats_changed: value } }),
        });
        if (!resp.ok) throw new Error(`Request failed (${resp.status})`);
      } catch (err) {
        this.changelogShowWhatsChanged = previous;
        this.toast(errorText(err, "Failed to update setting"), "error");
      }
    },

    // plotly.js routes all its logging through loggers that prepend "WARN:"
    // or "ERROR:" as the first console argument, so wrapping the console
    // methods it uses lets us surface its complaints as toasts without
    // touching any other console traffic
    _installPlotlyLogCapture() {
      const w = window as unknown as { _mojoPlotlyLogsHooked?: boolean };
      if (w._mojoPlotlyLogsHooked) return;
      w._mojoPlotlyLogsHooked = true;

      const recent = new Map<string, number>();
      const forward = (prefix: string, args: unknown[]) => {
        const msg = plotlyLogMessage(args);
        // rate-limit: plotly repeats the same warning on every re-render
        if (!shouldForwardLog(recent, msg, Date.now())) return;
        const type = plotlyLogType(prefix);
        this.toast(`${msg}`, type);
        this.addNotification(`${msg}`, type);
      };

      // warns go through console.trace (falling back to console.log),
      // errors through console.error
      (["trace", "log", "error"] as const).forEach((level) => {
        const orig = console[level].bind(console);
        console[level] = (...args: unknown[]) => {
          orig(...args);
          const first = typeof args[0] === "string" ? args[0] : "";
          if (isPlotlyPrefix(first)) {
            forward(first, args.slice(1));
          }
        };
      });

      // plotly's on-page notifier boxes ("Double-click to zoom back out",
      // "Taking snapshot...", ...) never touch the console: plotly appends
      // .plotly-notifier/.notifier-note divs straight to <body>. watch for
      // them, re-surface the text as a toast, and let CSS hide the originals
      // (see base.html)
      const notifierObserver = new MutationObserver((mutations) => {
        for (const m of mutations) {
          for (const node of m.addedNodes) {
            if (!(node instanceof HTMLElement)) continue;
            const notes = node.classList.contains("notifier-note")
              ? [node]
              : Array.from(node.querySelectorAll(".notifier-note"));
            for (const note of notes) {
              const msg = notifierMessage(note.textContent);
              if (msg) this.toast(`${msg}`, "info");
            }
          }
        }
      });
      notifierObserver.observe(document.body, {
        childList: true,
        subtree: true,
      });
    },

    toast(message: string, type: "success" | "error" | "info" = "info") {
      this.globalToast = { show: true, message, type };
      setTimeout(() => {
        this.globalToast = { ...this.globalToast, show: false };
      }, 3500);
    },

    async copyText(text: string, successMsg = "Copied to clipboard") {
      if (navigator.clipboard && window.isSecureContext) {
        try {
          await navigator.clipboard.writeText(text);
          this.toast(successMsg, "success");
          return true;
        } catch (err) {
          console.warn("Modern clipboard failed, falling back...", err);
        }
      }
      const textArea = document.createElement("textarea");
      textArea.value = text;
      textArea.style.cssText = "position:fixed;left:-9999px;top:0";
      document.body.appendChild(textArea);
      textArea.focus();
      textArea.select();
      let copied = false;
      try {
        if (document.execCommand("copy")) {
          this.toast(successMsg, "success");
          copied = true;
        } else throw new Error("execCommand returned false");
      } catch {
        this.toast("Failed to copy to clipboard", "error");
      }
      document.body.removeChild(textArea);
      return copied;
    },

    _setConnected(connected: boolean) {
      this.isConnected = connected;
      const change = connectionChange(this._wasConnected, connected);
      this._wasConnected = change.wasConnected;
      if (change.notice) {
        this.toast(change.notice.message, change.notice.type);
        this.addNotification(change.notice.message, change.notice.type);
      }
    },

    _applyHealthCheck(ok: boolean) {
      const { failed, connected } = afterHealthCheck(this._failedChecks, ok);
      this._failedChecks = failed;
      if (connected === null) return;
      this._setConnected(connected);
      if (!connected) this.stopGlobalSync();
    },

    async checkServerHealth() {
      if (document.hidden) return;
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 2000);
      try {
        const response = await fetch("/monitor/api/status/alive", {
          method: "GET",
          cache: "no-store",
          signal: controller.signal,
        });
        clearTimeout(timeoutId);
        this._applyHealthCheck(response.ok);
        if (!response.ok) return;
        const status = (await response.json()) as { is_complete?: boolean };
        // a new run started while we were idle after a completed job
        if (newRunDetected(this.isComplete, status.is_complete)) {
          this.isComplete = false;
          this.toast("New run detected", "info");
          this.addNotification("New run detected", "info");
        }
        // reopens a stream that a lost connection closed
        this.startGlobalSync();
      } catch {
        this._applyHealthCheck(false);
      }
    },

    setPageReady(val: boolean, force = false) {
      if (val) {
        const remaining = pageReadyDelay(force, this.loadStartTime, Date.now());
        setTimeout(() => {
          this.isPageReady = true;
          this.stopLoadingMessages();
          // late enough for sections drawn now to have arrived in the sidebar too
          setTimeout(() => document.documentElement.removeAttribute("data-arriving"), ARRIVE_MS);
        }, remaining);
      } else {
        this.loadStartTime = Date.now();
        this.isPageReady = false;
        this.startLoadingMessages();
      }
    },

    startLoadingMessages() {
      if (this.loadingInterval) return;
      this.loadingIndex = randomPhraseIndex(
        this.loadingPhrases.length,
        Math.random,
      );
      this.showPhrase = true;
      this.loadingInterval = setInterval(() => {
        this.showPhrase = false;
        setTimeout(() => {
          this.loadingIndex = nextPhraseIndex(
            this.loadingIndex,
            this.loadingPhrases.length,
            Math.random,
          );
          this.showPhrase = true;
        }, 300);
      }, 4000);
    },

    stopLoadingMessages() {
      if (this.loadingInterval) {
        clearInterval(this.loadingInterval);
        this.loadingInterval = null;
      }
    },

    toggleFullscreen() {
      this.isFullscreen = !this.isFullscreen;
      localStorage.setItem("mojo_fullscreen", String(this.isFullscreen));
      announceResize();
    },
    exitFullscreen() {
      // Escape reaches here on a page that is not fullscreen too
      const changed = this.isFullscreen;
      this.isFullscreen = false;
      localStorage.setItem("mojo_fullscreen", "false");
      if (changed) announceResize();
    },
    toggleMute() {
      this.isMuted = !this.isMuted;
      localStorage.setItem("mojo_muted", this.isMuted.toString());
    },

    async openLander() {
      // fetched only once someone finds it
      (await import("./lib/lander/game")).openLander({ muted: () => this.isMuted, toggle: () => this.toggleMute() });
    },

    toggleAuto() {
      this.isAutoRefresh = !this.isAutoRefresh;
      localStorage.setItem("mojo_auto", String(this.isAutoRefresh));
      if (this.isAutoRefresh) this.startGlobalSync();
      else this.stopGlobalSync();
    },

    startGlobalSync() {
      if (!shouldStartSync(!!this.source, this.isAutoRefresh, this.isComplete))
        return;
      this.source = new EventSource("/monitor/api/status/stream");

      this.source.onopen = () => {
        this._applyHealthCheck(true);
      };

      this.source.onmessage = (event: MessageEvent<string>) => {
        if (!event.data || !event.data.trim()) return;
        try {
          const ev = parseSyncEvent(event.data);
          if (ev.kind === "start") this.startSync();
          else if (ev.kind === "progress") this.setSyncProgress(ev.value);
          else if (ev.kind === "final") {
            this.endSync(Date.now(), ev.isComplete);
            this.applyJobOutcomes(ev.status);
            window.dispatchEvent(
              new CustomEvent("mojo-data-updated", { detail: ev.status }),
            );
          }
        } catch (err) {
          console.warn("[Mojo Sync] Received invalid payload.", {
            raw: event.data,
            error: err,
          });
        }
      };

      this.source.onerror = () => {
        console.error("[Mojo Sync] Connection lost. Attempting recovery...");
        this.isSyncing = false;
        this.stopGlobalSync();
        void this.checkServerHealth();
        setTimeout(() => this.startGlobalSync(), 5000);
      };
    },

    stopGlobalSync() {
      if (this.source) {
        this.source.close();
        this.source = null;
        this.isSyncing = false;
      }
    },

    startSync() {
      this.isSyncing = true;
      this.syncProgress = 0;
    },

    setSyncProgress(val: number) {
      this.syncProgress = val;
    },

    endSync(timestamp: number, isComplete: boolean) {
      this.syncProgress = 100;
      this.lastUpdate = timestamp;
      this.secondsSinceUpdate = 0;
      this.isComplete = isComplete;
      this.isSyncing = false;
      if (isComplete) this.stopGlobalSync();
      setTimeout(() => {
        this.syncProgress = 0;
      }, 700);
    },

    updateSync(timestamp: number, isComplete = false) {
      this.lastUpdate = timestamp;
      this.secondsSinceUpdate = 0;
      this.isComplete = isComplete;
      if (isComplete) this.stopGlobalSync();
    },

    // ── Trial outcome tracking ──────────────────────────────────────────────
    // shared across every page that colors something by trial status
    // (mosaic tiles, the trial-viewer versus-selector chips), so each page
    // doesn't fetch/derive its own copy independently.
    failureTrialNums: [] as number[],
    errorTrialNums: [] as number[],

    applyJobOutcomes(data: JobStatus | undefined) {
      if (!data) return;
      const outcomes = jobOutcomes(data);
      this.failureTrialNums = outcomes.failure;
      this.errorTrialNums = outcomes.error;
    },

    // ── Notification history ───────────────────────────────────────────────
    notifications: [] as NotificationEntry[],
    unreadCount: 0,
    notifOpen: false,
    notifTick: Date.now(),

    _saveNotifications() {
      try {
        localStorage.setItem(
          "mojo_notif",
          JSON.stringify({
            n: this.notifications,
            u: this.unreadCount,
          }),
        );
      } catch {
        /* quota exceeded - ignore */
      }
    },

    addNotification(message: string, type: string) {
      prependNotification(
        this.notifications,
        newNotification(
          message,
          type,
          !!(this.notifOpen),
          Date.now(),
          Math.random(),
        ),
      );
      if (!(this.notifOpen)) (this.unreadCount)++;
      this._saveNotifications();
    },

    copyNotification(entry: NotificationEntry) {
      return this.copyText(notificationText(entry));
    },

    openNotifications() {
      this.notifOpen = !this.notifOpen;
      if (this.notifOpen) {
        markAllRead(this.notifications);
        this.unreadCount = 0;
        this._saveNotifications();
      }
    },

    clearNotifications() {
      this.notifications = [] as NotificationEntry[];
      this.unreadCount = 0;
      this._saveNotifications();
    },

    // ── Generic confirm / prompt dialog ────────────────────────────────────
    // Doubles as a text-input prompt when `showInput` is set: confirm()
    // resolves with the trimmed input string (or null if blank), cancel()
    // resolves with null. Plain confirm dialogs resolve with booleans.
    dialog: {
      show: false,
      title: "",
      message: "",
      confirmLabel: "Confirm",
      cancelLabel: "Cancel",
      variant: "info",
      showInput: false,
      inputValue: "",
      inputPlaceholder: "",
      _resolve: null as ((v: unknown) => void) | null,
      // a danger dialog confirms once its button or Enter has been held this long, and the button fills meanwhile
      holdMs: HOLD_MS,
      holding: false,
      _holdTimer: null as ReturnType<typeof setTimeout> | null,
      _resetTimer: null as ReturnType<typeof setTimeout> | null,

      // a press of the confirm button or Enter: a danger dialog starts the hold, any other confirms at once
      pressConfirm() {
        if (this.variant !== "danger") {
          this.confirm();
          return;
        }
        if (this.holding) return;
        this._clearTimers();
        this.holding = true;
        this._holdTimer = setTimeout(() => this.confirm(), this.holdMs);
      },

      // letting go before the hold is over drains the fill again
      releaseConfirm() {
        if (this._holdTimer === null) return;
        this._clearTimers();
        this.holding = false;
      },

      _clearTimers() {
        if (this._holdTimer !== null) clearTimeout(this._holdTimer);
        if (this._resetTimer !== null) clearTimeout(this._resetTimer);
        this._holdTimer = null;
        this._resetTimer = null;
      },

      open(opts: {
        title: string;
        message: string;
        confirmLabel?: string;
        cancelLabel?: string;
        variant?: "danger" | "warning" | "info";
      }): Promise<boolean> {
        this._clearTimers();
        this.holding = false;
        this.title = opts.title;
        this.message = opts.message;
        this.confirmLabel = opts.confirmLabel ?? "Confirm";
        this.cancelLabel = opts.cancelLabel ?? "Cancel";
        this.variant = opts.variant ?? "info";
        this.showInput = false;
        this.show = true;
        return new Promise<boolean>((resolve) => {
          this._resolve = resolve as (v: unknown) => void;
        });
      },

      prompt(opts: {
        title: string;
        message?: string;
        confirmLabel?: string;
        cancelLabel?: string;
        variant?: "danger" | "warning" | "info";
        placeholder?: string;
        value?: string;
      }): Promise<string | null> {
        this._clearTimers();
        this.holding = false;
        this.title = opts.title;
        this.message = opts.message ?? "";
        this.confirmLabel = opts.confirmLabel ?? "Save";
        this.cancelLabel = opts.cancelLabel ?? "Cancel";
        this.variant = opts.variant ?? "info";
        this.showInput = true;
        this.inputValue = opts.value ?? "";
        this.inputPlaceholder = opts.placeholder ?? "";
        this.show = true;
        return new Promise<string | null>((resolve) => {
          this._resolve = resolve as (v: unknown) => void;
        });
      },

      confirm() {
        // the fill stays full while the dialog fades out, and empties once it is out of sight
        const wasHolding = this.holding;
        this._clearTimers();
        if (wasHolding) this._resetTimer = setTimeout(() => (this.holding = false), 300);
        this.show = false;
        const result: unknown = confirmResult(this.showInput, this.inputValue);
        this.showInput = false;
        this._resolve?.(result);
        this._resolve = null;
      },

      cancel() {
        this._clearTimers();
        this.holding = false;
        this.show = false;
        const result: unknown = cancelResult(this.showInput);
        this.showInput = false;
        this._resolve?.(result);
        this._resolve = null;
      },
    },
  };
  Alpine.store("dojo", dojoStore);

  // expose as a drop-in async alternative to the native confirm() dialog
  window.mojoConfirm = (opts) =>
    (
      Alpine.store("dojo") as DojoStore & {
        dialog: { open(opts: object): Promise<boolean> };
      }
    ).dialog.open(opts);

  // expose as a drop-in async alternative to the native prompt() dialog
  window.mojoPrompt = (opts) =>
    (
      Alpine.store("dojo") as DojoStore & {
        dialog: { prompt(opts: object): Promise<string | null> };
      }
    ).dialog.prompt(opts);

  const store = Alpine.store("dojo") as DojoStore & {
    lastUpdate: number | null;
    secondsSinceUpdate: number;
    loadStartTime: number;
    startLoadingMessages(): void;
    isPageReady: boolean;
  };

  setInterval(() => {
    if (store.lastUpdate) {
      store.secondsSinceUpdate = secondsSince(store.lastUpdate, Date.now());
    }
  }, 1000);

  // Tick every 30 s so notifTimeAgo expressions re-evaluate ("Just now" → "1m ago" etc.)
  setInterval(() => {
    store.notifTick = Date.now();
  }, 30_000);

  if (!store.isPageReady) {
    store.loadStartTime = Date.now();
    store.startLoadingMessages();
  }
});

// the vendored CDN build called this itself once loaded; the npm build
// requires an explicit call. This bundle (main.js) loads in <head>, ahead of
// the page-specific bundle (monitor.js/mosaic.js/trial-viewer.js/sensai.js)
// which is declared at the bottom of the body and sets window.<name> for the
// page's own x-data component -- so starting Alpine here immediately would
// scan the DOM and evaluate e.g. x-data="monitor()" before that global
// exists. Waiting for DOMContentLoaded defers the start until every deferred
// <script type="module"> on the page (main.js included) has finished
// executing, guaranteeing those globals are already in place.
document.addEventListener("DOMContentLoaded", () => Alpine.start());

// the sidebar frames drawn with the first paint (partials/_sidebar_frames.html) go as the real sidebars show, in a
// microtask so that Alpine has uncloaked those first and nothing is painted between the two
document.addEventListener("alpine:initialized", () =>
  queueMicrotask(() => document.querySelectorAll("[data-sidebar-frame]").forEach((frame) => frame.remove())),
);
