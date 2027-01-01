// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import type { DojoStore } from "./models";
import type { AlpineMagics } from "./types/global";
import { hydrateMarkdown, initCodeBlocks, loadCodeView, markdownBuilding } from "./lib/shared/markdown/hydrate";
import { fetchedOnce } from "./lib/shared/loading/fetched-once";
import { renderMath } from "./lib/shared/markdown/math";
import { renderMarkdown } from "./lib/shared/markdown/render";
import { setDock } from "./lib/shell/dock";
import { CHANGES_CHANNEL, chatFiles, jobName, sameChat, type ChatFiles, type ChatSummary } from "./lib/sensai/chat-files";
import { KEY_STEP, SENSAI_WIDTH, applyWidth, clampWidth, dragEdge, loadWidth, saveWidth } from "./lib/shell/sidebar-width";
import { canStart, listControls, takeTour, type TourStep } from "./lib/sensai/tour-controls";
import { readOtherPlots } from "./lib/sensai/plots";
import {
  moveLabInViewer,
  movedTo,
  openLabInViewer,
  readOpenLab,
  sendLabUpdate,
  type LabMove,
  type LabUpdate,
  type OpenLab,
} from "./lib/sensai/lab";
import {
  DEFAULT_OPEN_QUERY,
  DOCK_QUERY,
  MAX_TABS,
  applyToolEvent,
  blankTab,
  bubbleStyle,
  chatRequestBody,
  dojoPage,
  composerSize,
  contextLabel,
  createSseParser,
  enabledFromSettings,
  finalToolCalls,
  followTop,
  fullBubbleHeight,
  groupExchanges,
  headerTooltip,
  historyFileName,
  isAtBottom,
  isPastReplyStart,
  keepsFollowing,
  lastUserIndex,
  loadOpen,
  loadPinned,
  loadSensAITabs,
  mergeSavedTabs,
  messageLayout,
  parseContextUsage,
  promptScrollTop,
  readSavedTabs,
  rememberedScroll,
  resultContent,
  revealStep,
  saveOpen,
  saveSensAITabs,
  savePinned,
  stoppedReply,
  tabsExport,
  titleFromMessage,
  isStructured,
  toolCallsTitle,
  toolDotClass,
  toolPreview,
  toolRequestText,
  toolResultLabel,
  toolResultText,
  BUBBLE_SETTLE_MS,
  CONTINUE_MESSAGE,
  SCROLL_HOLD_MS,
  LOAD_CAP_MS,
  GLIDE_CAP_MS,
  NEAR_TOP_PX,
  STEP_REVEAL_MS,
  TABS_KEY,
  type EditStep,
  type Exchange,
  type SensAIMessage,
  type SensAITab,
  type PlotUpdateDetail,
  type SensAIToolCall,
  type SensAITour,
  type SseEvent,
} from "./lib/sensai/chat";
import {
  DEFAULT_PLACEHOLDER,
  HOLD_MS,
  advance,
  pickNext,
  startTyper,
  visibleText,
  type Typer,
} from "./lib/sensai/placeholder";
import { pickNextActiveOnClose } from "./lib/shared/widgets/tab-session";

interface SensAIConfig {
  enabled: boolean;
  // whether this browser is on the machine running the Dojo, the only one that may use SensAI
  is_localhost?: boolean;
}

function sensai() {
  return {
    open: false,
    // pinned keeps the sidebar open when the user clicks elsewhere or presses
    // Escape; only the SensAI button closes it then. a sidebar beside the page
    // is never closed that way, so the pin matters only while it is over it
    pinned: false,
    // whether the window is wide enough for the sidebar to sit beside the page
    // and move it aside, and not over it
    wide: true,
    // the width the user dragged the sidebar to, in pixels, or null for the default
    width: null as number | null,
    _stopDock: null as AbortController | null,
    // ends the Tutorial Mode tour being shown
    _stopTour: null as (() => void) | null,
    // each chat is a tab with its own messages. requests run one at a time, in
    // the order they were sent: a plot edit comes back as the whole plot built
    // from the config the request started with, so two running together would
    // overwrite each other's changes
    tabs: [] as SensAITab[],
    activeId: "",
    maxTabs: MAX_TABS,
    renamingId: null as string | null,
    // false for a browser on another machine, which the server refuses
    local: true,
    // the chats the Dojo keeps (lib/sensai/chat-files.ts)
    _files: null as ChatFiles | null,
    // tells the other browser tabs which chat changed, and hears it from them
    _channel: null as BroadcastChannel | null,
    // the name each chat had before its first question gave it one, for a question that is taken back
    _untitled: {} as Record<string, string>,
    // the listener that reads the chats again when the window comes back, kept to remove it
    _onFocus: null as (() => void) | null,
    // the list of closed chats, which can be opened again
    historyOpen: false,
    history: [] as ChatSummary[],
    // where the list goes on from, or null at its end
    historyOlder: null as string | null,
    _readingHistory: false,
    // the chat whose earlier messages are being read
    loadingOlder: null as string | null,
    jobName,
    // the chat whose request is running, and the chats waiting their turn
    runningId: null as string | null,
    queue: [] as string[],
    // the chat whose conversation is being summarized, which takes no message meanwhile
    compactingId: null as string | null,
    streaming: false,
    streamingContent: "",
    thinkingLabel: null as string | null,
    // the tool calls the running request has made so far, shown while it works and
    // kept with its reply once it is done
    toolCalls: [] as SensAIToolCall[],
    enabled: null as boolean | null,
    input: "",
    // the input's placeholder, which types out examples of what to ask while the
    // window is open (see lib/sensai/placeholder.ts)
    placeholder: DEFAULT_PLACEHOLDER,
    _typer: null as Typer | null,
    _typerTimer: null as number | null,
    // ends the hold that keeps the list at a chat's place while its contents settle, when there is one
    _holdStop: null as (() => void) | null,
    // the place it holds the list at
    _holdPlace: null as number | null,
    // the messages of a page just loaded are unseen, behind a spinner, until they are built and at their place
    loadingChats: false,
    atBottom: true,
    // the side the chat being shown slides in from, cleared once it has
    slide: "" as "" | "left" | "right",
    // whether the list keeps up with what a running request adds to it: so once it is
    // at its end, and no longer once it is scrolled up (see keepsFollowing)
    following: true,
    _lastScrollTop: 0,
    hasNewResponse: false,
    _revealQueue: "",
    _revealTimer: null as number | null,
    _abort: null as AbortController | null,
    // the Signal Lab tab the running request was sent with
    _sentLab: null as OpenLab | null,
    // what the running request has put on the page so far: the lab as it went into its
    // tab (with the graph it was made from, and whether the tab is laid out as it grows),
    // and the plot
    _streamedLab: null as { applied: LabUpdate; graph: object; arrange: boolean } | null,
    _streamedPlot: null as object | null,
    // a Move button is at work, so it takes no second press
    movingLabs: false,
    // the steps of the running request that are held back to be shown one at a time
    _stepQueue: [] as EditStep[],
    _stepTimer: null as number | null,
    _compactAbort: null as AbortController | null,
    // the listener that takes in the tabs another browser tab saves, kept to remove it
    _onStorage: null as ((event: StorageEvent) => void) | null,
    // the listener that saves where the list is as the page goes, kept to remove it
    _onPageHide: null as (() => void) | null,
    _draining: null as Promise<void> | null,
    headerTooltip,
    toolCallsTitle,
    toolDotClass,
    toolPreview,
    toolRequestText,
    toolResultText,
    toolResultLabel,

    get activeTab(): SensAITab | undefined {
      return this.tabs.find((t) => t.id === this.activeId);
    },

    // whether the sidebar belongs beside the page rather than over it
    get beside(): boolean {
      return this.wide;
    },

    // how full the context window is with the open chat's conversation, under the box
    get contextText(): string {
      return contextLabel(this.activeTab?.contextUsage);
    },

    get contextTooltip(): string {
      return this.activeTab?.contextUsage?.estimated
        ? "How much of the context window this chat takes up, with SensAI's own instructions. Your model's window is not known, so this assumes 200,000 tokens: set its context window in the SensAI settings."
        : "How much of the model's context window this chat takes up, with SensAI's own instructions. SensAI summarizes the earlier part once it passes Compact At in the SensAI settings.";
    },

    // the open chat's messages, which is what the message list shows
    get messages(): SensAIMessage[] {
      return this.activeTab?.messages ?? [];
    },

    // whether the open chat can take nothing yet, since its messages have not come
    get unready(): boolean {
      return Boolean(this.activeTab?.load);
    },

    // the number of the earliest message in the list, which keys on positions count from so that they hold as
    // earlier messages are put above
    get firstNumber(): number {
      return this.messages[0]?.number ?? 1;
    },

    // whether the open chat has messages from before the ones in the list
    get hasOlder(): boolean {
      return Boolean(this.activeTab?.older && !this.activeTab.load);
    },

    // the open chat as questions with their answers, which is how the list shows it
    get exchanges(): Exchange[] {
      return groupExchanges(this.messages);
    },

    // whether message `i` is the latest one the user sent, which starts open
    isLastUserMessage(i: number): boolean {
      return lastUserIndex(this.messages) === i;
    },

    // whether message `i` is the chat's latest and is a message that ran out of model
    // requests, which Continue goes on from
    canContinue(i: number): boolean {
      const tab = this.activeTab;
      if (!tab || tab.load || i !== tab.messages.length - 1 || !tab.messages[i]?.limit) return false;
      return !this.isBusy(tab.id);
    },

    // asks SensAI to go on where the last message ran out of requests, with a budget of its own
    continueChat() {
      return this.send(CONTINUE_MESSAGE);
    },

    isRunning(id: string): boolean {
      return this.runningId === id;
    },

    isQueued(id: string): boolean {
      return this.queue.includes(id);
    },

    // a chat with a request running or waiting, or being summarized, takes no second message
    isBusy(id: string): boolean {
      return this.isRunning(id) || this.isQueued(id) || this.compactingId === id;
    },

    async init() {
      this._files = chatFiles();
      const saved = loadSensAITabs();
      this.tabs = saved.tabs;
      this.activeId = saved.activeId;
      this.input = this.activeTab?.draft ?? "";
      // shown as on their way until the Dojo has sent them
      for (const tab of this.tabs) if (tab.saved) tab.load = "loading";
      this._saveTabs();
      // open and pinned until the user says otherwise, except on a small screen, or a browser on another machine,
      // which SensAI refuses
      const openByDefault =
        window.__mojoSensaiLocal === true && (window.matchMedia?.(DEFAULT_OPEN_QUERY).matches ?? false);
      this.pinned = loadPinned(openByDefault);
      this.width = loadWidth(SENSAI_WIDTH);
      applyWidth(SENSAI_WIDTH, this.width);
      const stopDock = new AbortController();
      this._stopDock = stopDock;
      const wide = window.matchMedia?.(DOCK_QUERY);
      this.wide = wide?.matches ?? true;
      wide?.addEventListener(
        "change",
        () => {
          this.wide = wide.matches;
          this._makeRoom();
        },
        { signal: stopDock.signal },
      );
      // another browser tab saving its tabs changes `sensai-tabs` here (a change this
      // tab makes itself raises no event in it), so this one takes them in
      this._onStorage = (event) => {
        if (event.key === TABS_KEY) this._adoptSavedChats();
      };
      window.addEventListener("storage", this._onStorage);
      // what was said is not in the browser's storage, so a tab that changes a chat says which
      if (typeof BroadcastChannel !== "undefined") {
        this._channel = new BroadcastChannel(CHANGES_CHANNEL);
        this._channel.onmessage = (event: MessageEvent<{ id?: string }>) => {
          const tab = this.tabs.find((t) => t.id === event.data.id);
          if (!tab) return;
          tab.saved = true;
          void this._refresh(tab.id);
        };
      }
      // a Dojo on another port is not on that channel, so coming back to the window reads the chats again
      this._onFocus = () => {
        if (this.local && this.enabled) void this._restoreChats();
      };
      window.addEventListener("focus", this._onFocus);
      this._onPageHide = () => {
        this._holdQueued();
        this._savePlace();
      };
      window.addEventListener("pagehide", this._onPageHide);
      (this as unknown as AlpineMagics).$watch("input", () => {
        const el = (this as unknown as AlpineMagics).$refs["inputArea"];
        if (el) this.resize(el);
      });
      // opened before the first await, so the panel is drawn with the page, in the room base.html held for it, and
      // does not slide in once the server has answered
      this.enabled = window.__mojoSensaiEnabled ?? null;
      if (this.enabled && loadOpen(openByDefault)) {
        this.open = true;
        this._makeRoom();
        // the list cannot go to its place before the chats are here, and the place saved must stand until then
        if (this.activeTab?.scrollTop !== undefined) this.loadingChats = true;
      }
      try {
        const resp = await fetch("/sensai/config");
        if (resp.ok) {
          const cfg = (await resp.json()) as SensAIConfig;
          this.enabled = cfg.enabled;
          this.local = cfg.is_localhost !== false;
          if (this.local && cfg.enabled) await this._restoreChats();
        }
      } catch {
        this.enabled = false;
      }

      // the window is as it was left, unless SensAI is turned off, when it is
      // neither shown nor animated (the saved choice is kept for when it is on)
      if (this.enabled !== false && loadOpen(openByDefault)) {
        this.open = true;
        this._makeRoom();
        this._showWindow(this.activeTab?.scrollTop !== undefined);
      } else {
        this.open = false;
        this.loadingChats = false;
        this._makeRoom();
      }

      // the rest of a tour that led to this page
      const pending = this.enabled !== false ? takeTour(dojoPage(window.location.pathname)) : null;
      if (pending) void this._playTour(pending.steps, pending.done);

      // keeps this FAB in sync with sensai.enabled if the user flips it
      // in the settings panel without reloading the page - see settings-panel.ts's
      // _applySettingsWrite for the dispatch side.
      window.addEventListener("mojo-settings-saved", (e) => {
        const detail = (e as CustomEvent<{ sensai?: { enabled?: boolean } }>).detail;
        const next = enabledFromSettings(detail);
        if (next !== undefined) this.enabled = next;
        if (next && this.local) void this._restoreChats();
        this._makeRoom();
      });
    },

    // tries again with the open chat, which the Dojo has not given
    async retry() {
      const tab = this.activeTab;
      if (!tab) return;
      tab.load = "loading";
      await this._restoreChats();
    },

    // brings the open chats up to date with the Dojo's, whichever job they were about
    async _restoreChats() {
      await Promise.all(this.tabs.filter((t) => t.saved).map((t) => this._refresh(t.id)));
    },

    // reads one open chat again. one with a request here is left as it is, and one deleted elsewhere is closed
    async _refresh(id: string): Promise<void> {
      const before = this.tabs.find((t) => t.id === id);
      if (!this._files || !before?.saved || this.isBusy(id)) return;
      const { messages } = before;
      const count = messages.length;
      const first = messages[0]?.number;
      // everything the list has is read again, for what was done to it elsewhere, and whatever is new comes with it
      const read = await this._files.read(id, { since: first ?? before.since });
      const tab = this.tabs.find((t) => t.id === id);
      if (!tab || this.isBusy(id) || tab.messages !== messages) return;
      // earlier messages came while it was read
      if (tab.messages[0]?.number !== first) return this._refresh(id);
      // something was said here while it was read, which the reading may not have
      if (messages.length !== count) return;
      if (read === "gone") {
        this._removeTab(id);
        return;
      }
      if (read === null) {
        if (tab.load) tab.load = "failed";
        return;
      }
      const renamed = tab.title !== read.title || (tab.autoTitled !== false) !== read.autoTitled;
      tab.title = read.title;
      tab.autoTitled = read.autoTitled;
      tab.contextUsage = read.contextUsage;
      tab.older = read.older;
      // the same messages are left alone, so that the page does not draw them again
      if (tab.load || !sameChat(tab, read)) {
        // while a page loads, its first layout is still to come
        const showing = id === this.activeId && this.open && !this.loadingChats;
        if (showing && !tab.load) this._rememberPlace();
        tab.messages = read.messages;
        delete tab.load;
        if (showing) this._layOutMessages(true);
      }
      if (renamed) this._saveTabs();
    },

    // reads the messages before the earliest one the open chat has, and puts them above it without moving what is on
    // the screen
    async loadOlder() {
      const tab = this.activeTab;
      const first = tab?.messages[0]?.number;
      if (!this._files || !tab?.older || first === undefined || tab.load || this.loadingChats || this.loadingOlder !== null) return;
      this.loadingOlder = tab.id;
      const read = await this._files.read(tab.id, { before: first });
      this.loadingOlder = null;
      if (!read || read === "gone") return;
      // the chat may have been left or read again meanwhile, and another one's place must not be moved
      const now = this.activeTab;
      if (!this.open || now?.id !== tab.id || now.messages[0]?.number !== first) return;
      const magics = this as unknown as AlpineMagics;
      const list = magics.$refs["messages"];
      const anchor = list?.querySelector<HTMLElement>(".sensai-exchange");
      const at = anchor?.getBoundingClientRect().top;
      now.messages.unshift(...read.messages);
      now.older = read.older;
      if (list && anchor && at !== undefined) void magics.$nextTick(() => this._holdAnchor(list, anchor, at));
    },

    // says to the other browser tabs that a chat changed
    _announce(id: string) {
      this._channel?.postMessage({ id });
    },

    // shows or hides the list of the saved chats that are not open
    async toggleHistory() {
      if (this.historyOpen) {
        this.historyOpen = false;
        return;
      }
      this.history = [];
      this.historyOlder = null;
      await this._readHistory(null);
      this.historyOpen = true;
    },

    // adds the chats before the ones listed, which the list asks for as it is scrolled to its end
    async moreHistory() {
      if (this.historyOlder !== null && !this._readingHistory) await this._readHistory(this.historyOlder);
    },

    async _readHistory(before: string | null) {
      this._readingHistory = true;
      const page = await this._files?.list(before);
      this._readingHistory = false;
      if (!page) return;
      const listed = new Set([...this.history, ...this.tabs].map((c) => c.id));
      this.history = [...this.history, ...page.chats.filter((c) => !listed.has(c.id))];
      this.historyOlder = page.older;
    },

    // opens a closed chat again, in the place of an empty chat when that is all there is
    async reopen(id: string) {
      this.historyOpen = false;
      const read = await this._files?.read(id);
      if (!read || read === "gone") {
        (Alpine.store("dojo") as DojoStore).toast("That chat could not be opened.", "error");
        return;
      }
      if (this.tabs.some((t) => t.id === id)) return;
      const tab: SensAITab = { id, saved: true, ...read };
      const only = this.tabs.length === 1 ? this.tabs[0]! : null;
      if (only && only.messages.length === 0 && !this.input.trim() && !this.isBusy(only.id)) {
        this.tabs = [tab];
        this.activeId = tab.id;
        this._showActiveTab();
        this._focusInput();
      } else if (this.tabs.length < MAX_TABS) {
        this.tabs.push(tab);
        this.switchTab(tab.id);
      }
    },

    // deletes a closed chat, which closing it does not
    async forget(id: string) {
      await this._files?.remove(id);
      this.history = this.history.filter((c) => c.id !== id);
      this._announce(id);
    },

    toggle() {
      this.open = !this.open;
      saveOpen(this.open);
      this._makeRoom();
      if (this.open) this._showWindow();
      else {
        this.historyOpen = false;
        this.loadingChats = false;
        this._stopHold();
        this._stopPlaceholder();
      }
    },

    close() {
      this.open = false;
      this.historyOpen = false;
      this.loadingChats = false;
      saveOpen(false);
      this._makeRoom();
      this._stopHold();
      this._stopPlaceholder();
    },

    // tells the page whether to keep room beside itself for the sidebar (lib/shell/dock.ts), and the plots, which follow only
    // the window's width, that it changed once the page has its new one
    _makeRoom() {
      const store = Alpine.store("dojo") as DojoStore;
      const docked = this.enabled !== false && this.open && this.beside;
      if (store.sensaiDocked === docked) return;
      store.sensaiDocked = docked;
      // the width is the variable that sizes the sidebar, so a drag on its edge moves the page with no more than that
      setDock("right", docked ? "var(--sensai-room)" : null);
      void (this as unknown as AlpineMagics).$nextTick(() => window.dispatchEvent(new Event("resize")));
    },

    // sets the width, which the page beside the sidebar follows through the CSS variable. null is the default
    _setWidth(px: number | null) {
      this.width = px === null ? null : clampWidth(SENSAI_WIDTH, px, window.innerWidth);
      applyWidth(SENSAI_WIDTH, this.width);
    },

    // saves the width, and tells the plots and the messages, which measure themselves against it, once it stops changing
    _widthChanged() {
      saveWidth(SENSAI_WIDTH, this.width);
      void (this as unknown as AlpineMagics).$nextTick(() => {
        window.dispatchEvent(new Event("resize"));
        window.dispatchEvent(new CustomEvent("sensai-remeasure"));
      });
    },

    // drags the sidebar's left edge
    startResize(e: PointerEvent) {
      dragEdge(SENSAI_WIDTH, e, (px) => this._setWidth(px), () => this._widthChanged());
    },

    // the arrow keys move the edge when it has the focus: left grows a sidebar on the right
    nudgeWidth(direction: -1 | 1, from: number) {
      this._setWidth((this.width ?? from) - direction * KEY_STEP);
      this._widthChanged();
    },

    // a double click puts the default back
    resetWidth() {
      this._setWidth(null);
      this._widthChanged();
    },

    // what happens when the window comes up, from a click or from being left open. it
    // goes to the last prompt, unless `putBack` asks for the place the open chat has
    // saved, which is where a page loaded with the window open left it
    _showWindow(putBack = false) {
      this.hasNewResponse = false;
      if (!putBack) this._scrollToLastPrompt();
      this._startPlaceholder();
      this._layOutMessages(putBack);
    },

    // lays the messages out once they are on the screen, and then puts the list back
    // where the open chat left it when `putBack` asks for that
    _layOutMessages(putBack: boolean) {
      const magics = this as unknown as AlpineMagics;
      // dispatch after next tick so the panel is back in layout flow and scrollHeights are valid
      void magics.$nextTick(() => {
        window.dispatchEvent(new CustomEvent("sensai-remeasure"));
        // after the messages have laid themselves out, which changes the height of the list
        if (!putBack) return;
        void magics.$nextTick(() => (this.loadingChats ? void this._showOnceBuilt() : this._restoreScroll()));
      });
    },

    // waits for the code blocks, math and diagrams of a page just loaded, then puts the list at its place and shows it
    async _showOnceBuilt() {
      const list = (this as unknown as AlpineMagics).$refs["messages"];
      const work = list ? markdownBuilding(list) : null;
      // with nothing to build, the list goes to its place now and not a moment later
      if (work) {
        let timer: number | undefined;
        const capped = new Promise<void>((resolve) => (timer = window.setTimeout(resolve, LOAD_CAP_MS)));
        await Promise.race([work, capped]);
        window.clearTimeout(timer);
      }
      // something else has shown the list since, and may have moved it
      if (!this.loadingChats) return;
      this.loadingChats = false;
      this._restoreScroll(true);
    },

    // called by Alpine when the component is removed from the page
    destroy() {
      this._stopTour?.();
      this._stopTour = null;
      this._stopDock?.abort();
      this._stopDock = null;
      setDock("right", null);
      this._stopHold();
      this._stopPlaceholder();
      if (this._onStorage) window.removeEventListener("storage", this._onStorage);
      this._onStorage = null;
      if (this._onPageHide) window.removeEventListener("pagehide", this._onPageHide);
      this._onPageHide = null;
      if (this._onFocus) window.removeEventListener("focus", this._onFocus);
      this._onFocus = null;
      this._channel?.close();
      this._channel = null;
    },

    // ---- the placeholder ----

    // the default text shows first and stays a moment, then the examples take
    // turns. nothing runs while the window is closed, and someone who asks the
    // browser for less motion gets the default text and no animation
    _startPlaceholder() {
      if (this._typerTimer !== null) return;
      if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return;
      this._typer = startTyper();
      this.placeholder = visibleText(this._typer);
      this._schedulePlaceholderStep(HOLD_MS);
    },

    _schedulePlaceholderStep(delay: number) {
      this._typerTimer = window.setTimeout(() => {
        if (!this._typer) return;
        const next = advance(this._typer, (previous) => pickNext(previous));
        this._typer = next.typer;
        this.placeholder = visibleText(next.typer);
        this._schedulePlaceholderStep(next.delay);
      }, delay);
    },

    _stopPlaceholder() {
      if (this._typerTimer !== null) window.clearTimeout(this._typerTimer);
      this._typerTimer = null;
      this._typer = null;
      this.placeholder = DEFAULT_PLACEHOLDER;
    },

    // what a click elsewhere on the page, or Escape, does: close the sidebar
    // when it is over the page, unless it is pinned. beside the page it stays
    dismiss() {
      if (!this.beside && !this.pinned) this.close();
    },

    togglePin() {
      this.pinned = !this.pinned;
      savePinned(this.pinned);
    },

    // ---- Signal Lab ----

    openInSignalLab(lab: LabUpdate) {
      if (openLabInViewer(lab)) {
        // over the page, the sidebar would cover the lab
        this.dismiss();
        return;
      }
      (Alpine.store("dojo") as DojoStore).toast(
        "The Signal Lab is on a trial's page. Open a trial and the lab is in its tabs.",
        "info",
      );
    },

    moveLine(move: LabMove): string {
      return `${move.source} → ${movedTo(move)}`;
    },

    movesMade(moves: LabMove[]): boolean {
      return moves.every((m) => m.done);
    },

    // the reply's Move button: nothing SensAI offers moves before this press
    async moveLabs(moves: LabMove[]) {
      if (this.movingLabs) return;
      this.movingLabs = true;
      // the chat can be another by the time a move is made
      const id = this.activeId;
      const number = this.messages.find((m) => m.lab_moves === moves)?.number;
      try {
        for (const [place, move] of moves.entries()) {
          if (move.done) continue;
          const moved = moveLabInViewer(move);
          if (!moved) {
            (Alpine.store("dojo") as DojoStore).toast("Labs are moved from a trial's page. Open a trial and press Move.", "info");
            return;
          }
          // the page says why one could not be moved
          if (await moved) {
            move.done = true;
            if (number !== undefined) {
              void this._files?.mark(id, number, { moves_done: [place] }).then(() => this._announce(id));
            }
          }
        }
      } finally {
        this.movingLabs = false;
      }
    },

    // ---- Tutorial Mode ----

    async showMe(tour: SensAITour) {
      // checked on the press and not the page it was planned on: the header and settings
      // are everywhere, and a line it starts from may have been deleted since
      if (!canStart(tour.steps, document, dojoPage(window.location.pathname))) {
        const start = tour.steps[0]?.name ?? "";
        (Alpine.store("dojo") as DojoStore).toast(`This tour starts at "${start}", which is not on this page.`, "info");
        return;
      }
      await this._playTour(tour.steps);
    },

    // plays a tour from this page, `done` steps into it when it was carried over from another
    async _playTour(steps: TourStep[], done = 0) {
      // over the page, the sidebar would cover what is being pointed at
      if (!this.beside) this.close();
      const { startTour, settled } = await loadTour();
      // a page the tour led to may still be filling in
      const page = dojoPage(window.location.pathname);
      if (done > 0) await settled(steps[0]!, { page });
      // after the waits, so that a second press does not leave the first one's tour running
      this._stopTour?.();
      this._stopTour = startTour(steps, { page, done });
    },

    // ---- chats (tabs) ----

    // takes in the tabs another browser tab saved, so the two show the same chats.
    // it reads what is saved now and not what the event carried, since
    // a later save may already have replaced it, and it writes nothing back: a save here
    // would raise the same event there, and the two would answer each other for ever.
    // a chat with a request here is left as it is (see mergeSavedTabs). the open chat
    // stays open, unless the other tab closed it: then the chat beside it is shown
    _adoptSavedChats() {
      const saved = readSavedTabs();
      if (!saved) return;
      const merged = mergeSavedTabs(this.tabs, saved, (id) => this.isBusy(id));
      if (!merged.changed) return;
      const was = this.tabs.findIndex((t) => t.id === this.activeId);
      this.tabs = merged.tabs;
      if (this.renamingId && !this.tabs.some((t) => t.id === this.renamingId)) {
        this.renamingId = null;
      }
      if (!this.tabs.some((t) => t.id === this.activeId)) {
        this.activeId = this.tabs[Math.min(Math.max(was, 0), this.tabs.length - 1)]!.id;
        this._showActiveTab();
      }
      for (const tab of this.tabs) if (tab.load === "loading") void this._refresh(tab.id);
    },

    newTab() {
      if (this.tabs.length >= MAX_TABS) return;
      const tab = blankTab(this.tabs);
      this.tabs.push(tab);
      this.switchTab(tab.id);
    },

    // a chat the user brings to the front is for typing in. not part of _showActiveTab,
    // which another browser tab closing a chat also runs
    _focusInput() {
      const magics = this as unknown as AlpineMagics;
      void magics.$nextTick(() => magics.$refs["inputArea"]?.focus());
    },

    switchTab(id: string) {
      if (id === this.activeId || !this.tabs.some((t) => t.id === id)) return;
      const from = this.activeTab;
      if (from) from.draft = this.input;
      this._rememberPlace();
      this.renamingId = null;
      const at = (chat: string) => this.tabs.findIndex((t) => t.id === chat);
      this.slide = at(id) > at(this.activeId) ? "right" : "left";
      this.activeId = id;
      this._showActiveTab();
      this._focusInput();
    },

    // records on the open chat where its list is now, which it gets back when it is
    // shown again. every chat is shown in the same list, so nothing else would keep it
    _rememberPlace() {
      const tab = this.activeTab;
      const list = (this as unknown as AlpineMagics).$refs["messages"];
      // while loading, the list is not at its place yet, and the saved one stands
      if (!tab || !list || this.loadingChats) return;
      tab.scrollTop = this._holdPlace ?? list.scrollTop;
      // a place up among the earlier messages needs them read again when the page is next loaded
      tab.since = this.atBottom ? undefined : tab.messages[0]?.number;
    },

    // saves the open chat's place as the page goes, for the next one to put the list
    // back. a closed window has no list on the screen to read
    _savePlace() {
      // with nothing saved the site data was cleared under this page, which must not put the chats back
      if (!this.open || localStorage.getItem(TABS_KEY) === null) return;
      const showing = this.activeId;
      // another browser tab's chats first, so that saving does not undo them
      this._adoptSavedChats();
      if (this.activeId !== showing) return;
      this._rememberPlace();
      this._saveTabs();
    },

    // what changes when another chat comes to the front: its unsent text goes
    // in the box, it is no longer unread, its messages are laid out afresh, and
    // the list is put back where that chat left it. it does not scroll to
    // anything of its own accord: a chat is where it was left
    _showActiveTab() {
      // the old chat's hold goes at once: its contents are about to be replaced, and it
      // would put the list back at the old place against the new ones
      this._stopHold();
      this.loadingChats = false;
      const tab = this.activeTab;
      this.input = tab?.draft ?? "";
      if (tab) tab.unread = false;
      this.atBottom = true;
      this.hasNewResponse = false;
      this._saveTabs();
      this._layOutMessages(true);
    },

    // puts the list where the open chat left it (the top for one that was never
    // scrolled), and keeps it there while the chat's contents take their final height.
    // `smoothly` scrolls there from where the list is, for a page that has just loaded
    _restoreScroll(smoothly = false) {
      const list = (this as unknown as AlpineMagics).$refs["messages"];
      if (!list) return;
      // a hold from putting it back before would otherwise be left watching
      this._stopHold();
      // a chat with no place of its own is shown from its start, unless its start has not been read
      if (this.activeTab?.older && this.activeTab.scrollTop === undefined) {
        this._scrollToLastPrompt();
        return;
      }
      const place = rememberedScroll(this.activeTab);
      const glides =
        smoothly && place !== list.scrollTop && !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
      if (glides) {
        const end = Math.min(place, list.scrollHeight - list.clientHeight);
        this.atBottom = isAtBottom(list.scrollHeight, end, list.clientHeight);
      } else {
        this._putListAt(list, place);
      }
      this.following = this.atBottom;
      this._lastScrollTop = list.scrollTop;
      this._holdListAt(list, place, glides);
    },

    // moves the list to `place` and says whether that is the bottom, which the scroll
    // button goes by
    _putListAt(list: HTMLElement, place: number) {
      list.scrollTop = place;
      this.atBottom = isAtBottom(list.scrollHeight, list.scrollTop, list.clientHeight);
    },

    // a chat's contents are made when it is shown and go on taking their final height for a
    // moment (code editors correct their estimate of themselves a frame later, math is
    // typeset once KaTeX has loaded), and every change above `place` moves what it points
    // at, so the list is put back at `place` whenever the contents change size. it is let
    // go when the user takes hold of it, when something else scrolls it, or after
    // SCROLL_HOLD_MS, whichever is first. `glides` scrolls there smoothly first, and the list is
    // left alone until it has arrived
    _holdListAt(list: HTMLElement, place: number, glides = false) {
      let gliding = glides;
      if (glides) list.scrollTo({ top: place, behavior: "smooth" });
      if (typeof ResizeObserver === "undefined") return;
      const keep = () => {
        if (!gliding && this._holdStop !== null && list.scrollTop !== place) this._putListAt(list, place);
      };
      const observer = new ResizeObserver(keep);
      const arrived = () => {
        gliding = false;
        keep();
      };
      // a browser with no `scrollend` event, and a scroll that had nowhere to go, are left to the timer
      let glideTimer: number | undefined;
      if (glides) {
        list.addEventListener("scrollend", arrived);
        glideTimer = window.setTimeout(arrived, GLIDE_CAP_MS);
      }
      for (const child of Array.from(list.children)) observer.observe(child);
      this._holdPlace = place;
      const release = () => this._stopHold();
      // the ways a person scrolls: the wheel, a finger, the scroll bar, and the keys (which reach the
      // list from whatever inside it has focus)
      const userEvents = ["wheel", "touchstart", "pointerdown", "keydown"] as const;
      for (const name of userEvents) list.addEventListener(name, release, { passive: true });
      const timer = window.setTimeout(release, glides ? GLIDE_CAP_MS + SCROLL_HOLD_MS : SCROLL_HOLD_MS);
      this._holdStop = () => {
        observer.disconnect();
        for (const name of userEvents) list.removeEventListener(name, release);
        if (glides) list.removeEventListener("scrollend", arrived);
        window.clearTimeout(glideTimer);
        window.clearTimeout(timer);
        this._holdStop = null;
        this._holdPlace = null;
      };
    },

    _stopHold() {
      this._holdStop?.();
    },

    // keeps `anchor` at `at` on the screen while what was put above it takes its final height, as `_holdListAt` does for
    // a place in the list. the browser may have moved the list with it already, and then there is nothing to do
    _holdAnchor(list: HTMLElement, anchor: HTMLElement, at: number) {
      this._stopHold();
      const keep = () => {
        const moved = anchor.getBoundingClientRect().top - at;
        if (moved) list.scrollTop += moved;
      };
      keep();
      if (typeof ResizeObserver === "undefined") return;
      const observer = new ResizeObserver(keep);
      for (const child of Array.from(list.children)) observer.observe(child);
      const release = () => this._stopHold();
      const userEvents = ["wheel", "touchstart", "pointerdown", "keydown"] as const;
      for (const name of userEvents) list.addEventListener(name, release, { passive: true });
      const timer = window.setTimeout(release, SCROLL_HOLD_MS);
      this._holdStop = () => {
        observer.disconnect();
        for (const name of userEvents) list.removeEventListener(name, release);
        window.clearTimeout(timer);
        this._holdStop = null;
      };
    },

    // closes a chat, stopping its request if one is running or waiting. the
    // last one left is replaced by an empty chat. the Dojo keeps it, for the history
    closeTab(id: string) {
      if (!this.tabs.some((t) => t.id === id)) return;
      this._cancel(id);
      if (this._removeTab(id)) this._focusInput();
    },

    // takes a tab away, and says whether that brought another chat to the front
    _removeTab(id: string): boolean {
      const idx = this.tabs.findIndex((t) => t.id === id);
      if (idx === -1) return false;
      const next = pickNextActiveOnClose(this.tabs, idx, this.activeId, () => blankTab([]));
      this.tabs = next.tabs;
      if (next.activeChanged) {
        this.renamingId = null;
        // the chat that was to the right has taken the closed one's place
        this.slide = next.tabs.findIndex((t) => t.id === next.nextActiveId) >= idx ? "right" : "left";
        this.activeId = next.nextActiveId;
        this._showActiveTab();
      } else {
        this._saveTabs();
      }
      return next.activeChanged;
    },

    startRename(id: string) {
      this.renamingId = id;
      void (this as unknown as AlpineMagics).$nextTick(() => {
        const el = (this as unknown as AlpineMagics).$refs["tabNameInput"] as
          | HTMLInputElement
          | undefined;
        el?.focus();
        el?.select();
      });
    },

    // an empty name keeps the old one; a typed one is the user's, so the
    // chat's first message no longer renames it
    renameTab(id: string, value: string) {
      this.renamingId = null;
      const tab = this.tabs.find((t) => t.id === id);
      const title = value.trim();
      if (!tab || !title) return;
      tab.title = title;
      tab.autoTitled = false;
      this._saveTabs();
      // one with nothing said in it yet takes its title along with its first message
      if (tab.saved) void this._files?.rename(id, title).then(() => this._announce(id));
    },

    // takes a chat's request off the queue, or stops it if it is the one running, and
    // stops a summary of it
    _cancel(id: string) {
      this.queue = this.queue.filter((q) => q !== id);
      if (this.runningId === id) this._abort?.abort();
      if (this.compactingId === id) this._compactAbort?.abort();
    },

    // stops what SensAI is doing for the open chat, which its Stop button asks for. the
    // server stops working on a request or a summary the browser drops
    stop() {
      const tab = this.activeTab;
      if (!tab) return;
      const waiting = this.isQueued(tab.id);
      this._cancel(tab.id);
      // a request that had started says it was stopped itself, once it has wound down
      if (waiting) {
        this._unask(tab);
        this._saveTabs();
        window.dispatchEvent(new CustomEvent("sensai-remeasure"));
      }
    },

    // takes back a question the Dojo never got, and puts it in the chat's box again
    _unask(tab: SensAITab) {
      const question = tab.messages[tab.messages.length - 1];
      if (question?.role !== "user" || !this.tabs.some((t) => t.id === tab.id)) return;
      tab.messages.pop();
      // its title was the question's start
      if (tab.autoTitled !== false && tab.messages.length === 0) tab.title = this._untitled[tab.id] ?? tab.title;
      const active = tab.id === this.activeId;
      const typed = active ? this.input : (tab.draft ?? "");
      tab.draft = typed ? `${question.content}\n${typed}` : question.content;
      if (active) this.input = tab.draft;
    },

    // what is still waiting its turn as the page goes was never sent, so it stays with what is unsent
    _holdQueued() {
      if (this.queue.length === 0 || localStorage.getItem(TABS_KEY) === null) return;
      const waiting = this.queue;
      this.queue = [];
      for (const tab of this.tabs.filter((t) => waiting.includes(t.id))) this._unask(tab);
      this._saveTabs();
    },

    // puts the reply of a stopped message in its chat, with whatever there was of it. a
    // chat that was closed is gone, and a message already answered needs none
    _noteStopped(tab: SensAITab, written = "", calls: SensAIToolCall[] = [], lab: LabUpdate | null = null, kept = false) {
      const open = this.tabs.some((t) => t.id === tab.id);
      const question = tab.messages[tab.messages.length - 1];
      if (!open || question?.role !== "user") return;
      const show = this._followReply(tab);
      this._addReply(tab, { ...stoppedReply(written, calls, Date.now(), kept), ...(lab ? { lab_update: lab } : {}) });
      show();
    },

    // adds a reply the Dojo has saved too, under the number after its question's. the lab it went into is only known here
    _addReply(tab: SensAITab, reply: SensAIMessage) {
      const asked = tab.messages[tab.messages.length - 1]?.number;
      const number = asked === undefined ? undefined : asked + 1;
      tab.messages.push(number === undefined ? reply : { ...reply, number });
      if (number !== undefined && reply.lab_update) void this._files?.mark(tab.id, number, { lab_update: reply.lab_update });
    },

    // puts a lab the running request changed into the Signal Lab as it is made. the first
    // step goes where a whole reply would, and each later one goes into the tab the
    // first made, which it takes over only while nobody has edited it since
    _streamLab(update: LabUpdate) {
      const last = this._streamedLab;
      if (!last) {
        const applied = sendLabUpdate(update, this._sentLab);
        this._streamedLab = { applied, graph: update.graph, arrange: update.tab_id === null };
        return;
      }
      const sent: OpenLab = { tab_id: last.applied.tab_id ?? "", name: last.applied.name, graph: last.graph };
      const applied = sendLabUpdate(
        { ...update, tab_id: last.applied.tab_id },
        sent,
        { name: last.applied.name, arrange: last.arrange },
      );
      this._streamedLab = { applied, graph: update.graph, arrange: last.arrange };
    },

    // puts the plot the running request changed on the page as it is made. it is saved
    // here too, since the next request in line reads the plot from storage, and every
    // step after the first replaces the one before in the undo history
    _streamPlot(config: object) {
      try {
        localStorage.setItem("mojo_mosaic_config", JSON.stringify(config));
      } catch { /* ignore */ }
      const detail: PlotUpdateDetail = { config, fold: this._streamedPlot !== null };
      this._streamedPlot = config;
      window.dispatchEvent(new CustomEvent("mojo-sensai-plot-config", { detail }));
    },

    // holds a step of the running request's edits and shows one every STEP_REVEAL_MS, so
    // the steps read as work being done even when the server sends several at once, as
    // the text does with its reveal
    _queueStep(step: EditStep) {
      this._stepQueue.push(step);
      if (this._stepTimer !== null) return;
      const next = () => {
        const queued = this._stepQueue.shift();
        if (!queued) {
          this._stepTimer = null;
          return;
        }
        this._showStep(queued);
        this._stepTimer = window.setTimeout(next, STEP_REVEAL_MS);
      };
      next();
    },

    _showStep(step: EditStep) {
      if (step.kind === "lab") this._streamLab(step.update);
      else this._streamPlot(step.config);
    },

    // shows what is still held, all at once and only as it ends, since every step is the
    // whole lab or plot and the ones before the last are not worth showing. the message is
    // over, or stopped, and nothing should trail behind its reply
    _flushSteps() {
      if (this._stepTimer !== null) {
        window.clearTimeout(this._stepTimer);
        this._stepTimer = null;
      }
      const held = this._stepQueue;
      this._stepQueue = [];
      const lab = held.filter((s) => s.kind === "lab").pop();
      const plot = held.filter((s) => s.kind === "plot").pop();
      if (lab) this._showStep(lab);
      if (plot) this._showStep(plot);
    },

    // forgets what the last request streamed
    _resetStreamed() {
      this._flushSteps();
      this._streamedLab = null;
      this._streamedPlot = null;
    },

    // ---- sending ----

    // adds the message to the open chat and puts the chat in line for its
    // reply. the returned promise settles once every request in line, this
    // one included, has finished
    async send(text?: string) {
      // another browser tab may have closed this chat, in case its save has not been taken
      // in yet. then another one is open now: the text stays in the box for it rather
      // than going to a chat the user did not choose
      const open = this.activeId;
      const typed = this.input;
      this._adoptSavedChats();
      if (this.activeId !== open) {
        this.input = typed;
        return;
      }
      const tab = this.activeTab;
      const message = (text ?? this.input).trim();
      if (!this.local || !tab || !message || this.isBusy(tab.id) || tab.load) return;

      tab.messages.push({ role: "user", content: message, ts: Date.now() });
      if (tab.autoTitled !== false && tab.messages.length === 1) {
        this._untitled[tab.id] = tab.title;
        tab.title = titleFromMessage(message);
      }
      // a message given outright (Continue) leaves what the user is typing alone
      if (text === undefined) {
        tab.draft = "";
        this.input = "";
      }
      this._saveTabs();
      this.queue.push(tab.id);
      const finished = this._drain();
      await (this as unknown as AlpineMagics).$nextTick();
      this._scrollToLastPrompt();
      await finished;
    },

    // runs the waiting requests one after another. a call while it is already
    // running joins that run instead of starting a second one
    _drain(): Promise<void> {
      if (this._draining) return this._draining;
      const run = (async () => {
        try {
          while (this.queue.length > 0) {
            const id = this.queue.shift()!;
            const tab = this.tabs.find((t) => t.id === id);
            if (tab) await this._run(tab);
          }
        } finally {
          this.runningId = null;
        }
      })();
      this._draining = run.finally(() => {
        this._draining = null;
      });
      return this._draining;
    },

    // sends one chat's latest message and puts what comes back in that chat,
    // whichever chat is open by then
    async _run(tab: SensAITab) {
      this.runningId = tab.id;
      this.streaming = false;
      this.streamingContent = "";
      this.thinkingLabel = null;
      this.toolCalls = [];
      this._resetStreamed();
      const controller = new AbortController();
      this._abort = controller;
      if (tab.id === this.activeId) this._scrollToLastPrompt();
      // once the server has taken the request, it is the one that saves what comes of it
      let taken = false;

      try {
        const pending = tab.messages[tab.messages.length - 1];
        if (!pending || pending.role !== "user") return;
        // asked ahead of reading the plot, so nothing comes between reading it and sending it
        const diagrams = await import("./lib/shared/markdown/mermaid-loader").then((loader) => loader.canDrawDiagrams()).catch(() => false);
        // read now, not when the message was sent: the request ahead of this
        // one may have changed the plot since
        const currentPlotConfigJson = localStorage.getItem("mojo_mosaic_config");
        this._sentLab = readOpenLab();

        const response = await fetch("/sensai/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(
            chatRequestBody(
              { id: tab.id, title: !tab.saved && tab.autoTitled === false ? tab.title : undefined },
              pending.content,
              currentPlotConfigJson,
              (Alpine.store("dojo") as DojoStore).columnManifest,
              (Alpine.store("dojo") as DojoStore).versus,
              (Alpine.store("dojo") as DojoStore).trialNum,
              dojoPage(window.location.pathname),
              listControls(),
              this._sentLab,
              readOtherPlots(),
              diagrams,
            ),
          ),
          signal: controller.signal,
        });

        if (!response.ok || !response.body) {
          let detail = "Request failed.";
          try {
            const err = (await response.json()) as { detail?: string };
            if (err.detail) detail = err.detail;
          } catch { /* ignore */ }
          this._refused(tab, detail);
          return;
        }

        taken = true;
        await this._streamSse(response.body, tab);
      } catch {
        // closing or clearing the chat stops its request on purpose, which is
        // not an error to report
        if (!controller.signal.aborted) {
          if (taken) {
            tab.messages.push({
              role: "assistant",
              content: "Network error. Please try again.",
              error: true,
              ts: Date.now(),
            });
          } else {
            this._refused(tab, "Network error. Please try again.");
          }
        }
      } finally {
        this._abort = null;
        if (controller.signal.aborted) {
          this._flushSteps();
          this._noteStopped(
            tab,
            this.streamingContent + this._revealQueue,
            this.toolCalls,
            this._streamedLab?.applied ?? null,
            this._streamedLab !== null || this._streamedPlot !== null,
          );
        }
        this._resetStreamed();
        this._saveTabs();
        this.streaming = false;
        this.streamingContent = "";
        this.thinkingLabel = null;
        this.toolCalls = [];
        this._flushReveal();
        window.dispatchEvent(new CustomEvent("sensai-remeasure"));
        if (!controller.signal.aborted) this._noteReply(tab);
        if (tab.saved) this._announce(tab.id);
      }
    },

    // a request the server never took: nothing is saved, so the question goes back in the box
    _refused(tab: SensAITab, why: string) {
      this._unask(tab);
      (Alpine.store("dojo") as DojoStore).toast(why, "error");
    },

    // summarizes the open chat's conversation so far, all but its first and latest
    // questions, which its Compact button asks for; the chat goes on from the summary
    async compact() {
      const tab = this.activeTab;
      if (!this.local || !tab?.saved || tab.load || tab.messages.length === 0 || this.isBusy(tab.id)) return;
      this.compactingId = tab.id;
      const controller = new AbortController();
      this._compactAbort = controller;
      const note = (content: string, error = false) =>
        tab.messages.push({ role: "assistant", content, ...(error ? { error: true } : {}), ts: Date.now() });
      try {
        const response = await fetch("/sensai/compact", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ chat_id: tab.id }),
          signal: controller.signal,
        });
        if (!response.ok) {
          let detail = "Could not summarize the conversation.";
          try {
            const err = (await response.json()) as { detail?: unknown };
            if (typeof err.detail === "string") detail = err.detail;
          } catch { /* ignore */ }
          note(detail, true);
          return;
        }
        const data = (await response.json()) as { note: string; context?: unknown; compacted?: unknown };
        if (data.compacted === true) tab.contextUsage = parseContextUsage(data.context) ?? tab.contextUsage;
        note(data.note);
      } catch {
        if (controller.signal.aborted) note("Stopped summarizing. The conversation is as it was.");
        else note("Network error. Please try again.", true);
      } finally {
        this._compactAbort = null;
        this.compactingId = null;
        this._saveTabs();
        window.dispatchEvent(new CustomEvent("sensai-remeasure"));
        this._announce(tab.id);
      }
    },

    // marks a reply the user has not seen: a chat that was not open gets a dot,
    // and the button shows one when the window is closed or scrolled up
    _noteReply(tab: SensAITab) {
      const elsewhere = tab.id !== this.activeId;
      if (elsewhere) tab.unread = true;
      if (!this.open || (!elsewhere && !this.atBottom)) this.hasNewResponse = true;
      if (elsewhere) this._saveTabs();
    },

    // applies one event from the server's stream to the chat that sent the
    // request; a throw while applying it is ignored, like a malformed line
    _handleSseEvent({ type: eventType, payload }: SseEvent, tab: SensAITab) {
      try {
        if (eventType === "accepted" && typeof payload.number === "number") {
          this._noteAccepted(tab, payload.number);
        } else if (eventType === "tool_call" && typeof payload.label === "string") {
          this.thinkingLabel = payload.label;
        } else if (eventType === "tool_start" || eventType === "tool_end") {
          this.toolCalls = applyToolEvent(this.toolCalls, eventType, payload);
          if (tab.id === this.activeId) this._keepUp();
        } else if (eventType === "lab_update") {
          // these two events carry the lab or the plot itself, not a reply around it
          this._queueStep({ kind: "lab", update: payload as unknown as LabUpdate });
        } else if (eventType === "plot_config_update") {
          this._queueStep({ kind: "plot", config: payload });
        } else if (eventType === "text_delta" && typeof payload.delta === "string") {
          if (!this.streaming) {
            this.streaming = true;
            this.thinkingLabel = null;
          }
          this._revealQueue += payload.delta;
          this._startReveal();
        } else if (eventType === "result") {
          const show = this._followReply(tab);
          this._flushReveal();
          this._flushSteps();
          const content = resultContent(payload.message, this.streamingContent);
          const toolCalls = finalToolCalls(payload.tool_calls, this.toolCalls);
          tab.contextUsage = parseContextUsage(payload.context) ?? tab.contextUsage;
          // each step was put on the page as it was made, so only a result that is not
          // the last of them (a message with no steps streamed, an older server) goes now
          const plot = payload.plot_config_update;
          if (plot && JSON.stringify(plot) !== JSON.stringify(this._streamedPlot)) this._streamPlot(plot);
          if (
            payload.lab_update &&
            JSON.stringify(payload.lab_update.graph) !== JSON.stringify(this._streamedLab?.graph)
          ) {
            this._streamLab(payload.lab_update);
          }
          const lab = this._streamedLab?.applied ?? null;
          this._addReply(tab, {
            role: "assistant",
            content,
            plot_config_update: payload.plot_config_update ?? null,
            routed_to: payload.routed_to,
            model: payload.model ?? undefined,
            ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
            ...(payload.tour?.length ? { tour: { steps: payload.tour } } : {}),
            ...(lab ? { lab_update: lab } : {}),
            ...(payload.lab_moves?.length ? { lab_moves: payload.lab_moves } : {}),
            ts: Date.now(),
          });
          if (payload.versus_update) {
            // after the plot update, which the comparison trials' data is fetched for.
            // the store is told now as well, since the viewer publishes its own once it
            // has loaded the trials and the next request in line must not start from the old one
            (Alpine.store("dojo") as DojoStore).versus = payload.versus_update;
            window.dispatchEvent(new CustomEvent("mojo-sensai-versus", {
              detail: payload.versus_update,
            }));
          }
          if (payload.routed_to === "undo") {
            window.dispatchEvent(new CustomEvent("mojo-sensai-undo"));
          }
          this.thinkingLabel = null;
          this.toolCalls = [];
          this.streaming = false;
          this.streamingContent = "";
          show();
        } else if (eventType === "error") {
          const show = this._followReply(tab);
          this._flushReveal();
          this._flushSteps();
          // what it tried before it failed is the most useful thing to show with the error
          const toolCalls = finalToolCalls(payload.tool_calls, this.toolCalls);
          this._addReply(tab, {
            role: "assistant",
            content: payload.detail ?? "An error occurred.",
            error: true,
            ...(payload.limit === true ? { limit: true } : {}),
            ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
            ...(this._streamedLab ? { lab_update: this._streamedLab.applied } : {}),
            ts: Date.now(),
          });
          this.thinkingLabel = null;
          this.toolCalls = [];
          this.streaming = false;
          this.streamingContent = "";
          show();
        }
      } catch { /* ignore */ }
    },

    // the Dojo has saved the question, under this number
    _noteAccepted(tab: SensAITab, number: number) {
      const question = tab.messages[tab.messages.length - 1];
      if (question?.role === "user") question.number = number;
      const first = !tab.saved;
      tab.saved = true;
      this._saveTabs();
      this._announce(tab.id);
      // a title typed while the request was on its way is not in the chat the Dojo just made
      if (first && tab.autoTitled === false) void this._files?.rename(tab.id, tab.title).then(() => this._announce(tab.id));
    },

    async _streamSse(body: ReadableStream<Uint8Array>, tab: SensAITab) {
      const reader = body.getReader();
      const decoder = new TextDecoder();
      const parser = createSseParser();

      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          for (const event of parser.feed(decoder.decode(value, { stream: true }))) {
            this._handleSseEvent(event, tab);
          }
        }
        for (const event of parser.end()) this._handleSseEvent(event, tab);
      } finally {
        reader.releaseLock();
      }
    },

    resize(el: HTMLElement) {
      const msgEl = (this as unknown as AlpineMagics).$refs["messages"];
      const wasAtBottom = this.atBottom;
      el.style.height = "auto";
      el.style.overflowY = "hidden";
      const size = composerSize(el.scrollHeight, getComputedStyle(el).lineHeight);
      el.style.height = size.height;
      el.style.overflowY = size.overflowY;
      // a chat that has just been shown is held at its own place, which this must not undo: a different
      // draft in the box than the chat before had is what brings it here
      if (wasAtBottom && msgEl && this._holdStop === null) {
        msgEl.scrollTop = msgEl.scrollHeight;
      }
    },

    onScroll(el: HTMLElement) {
      // only going up asks for more, so that putting the list back at a place near the top does not
      const up = el.scrollTop < this._lastScrollTop;
      this._noteScroll(el);
      this.atBottom = isAtBottom(el.scrollHeight, el.scrollTop, el.clientHeight);
      if (this.atBottom) this.hasNewResponse = false;
      if (up && el.scrollTop < NEAR_TOP_PX) void this.loadOlder();
    },

    scrollToBottom() {
      this._stopHold();
      this.loadingChats = false;
      const el = (this as unknown as AlpineMagics).$refs["messages"];
      if (el) el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
      this.atBottom = true;
      this.following = true;
      this.hasNewResponse = false;
    },

    // ---- keeping up with a request ----

    // takes in where the list has been scrolled to, which decides whether it keeps up
    _noteScroll(list: HTMLElement) {
      this.following = keepsFollowing(this.following, this._lastScrollTop, list);
      this._lastScrollTop = list.scrollTop;
    },

    // how far the list is scrolled when the start of the reply being written is right
    // below its question, which stays at the top; null while the open chat has none
    _replyStart(list: HTMLElement): number | null {
      if (!this.streaming || this.runningId !== this.activeId) return null;
      const reply = list.querySelector<HTMLElement>("[data-sensai-streaming]");
      if (!reply) return null;
      const questions = list.querySelectorAll<HTMLElement>('[data-role="user"]');
      const question = questions[questions.length - 1]?.offsetHeight ?? 0;
      const top = promptScrollTop(list.getBoundingClientRect().top, list.scrollTop, reply.getBoundingClientRect().top);
      return Math.max(0, top - question);
    },

    // after something was added to the chat being worked on: once it is on the page, a
    // list that is keeping up is taken to it
    _keepUp() {
      const magics = this as unknown as AlpineMagics;
      void magics.$nextTick(() => {
        const list = magics.$refs["messages"];
        if (!list || !this.open) return;
        // takes in a scroll the browser has not reported yet, so it is not undone
        this._noteScroll(list);
        if (this.following) {
          const top = followTop(list.scrollTop, list.scrollHeight - list.clientHeight, this._replyStart(list));
          if (top > list.scrollTop) {
            this._stopHold();
            list.scrollTop = top;
            this._lastScrollTop = list.scrollTop;
          }
        }
        // what was added below the view brings up the scroll button
        this.atBottom = isAtBottom(list.scrollHeight, list.scrollTop, list.clientHeight);
      });
    },

    // call before a reply takes the place of what showed while it was worked on, and what
    // it returns once it has: a list that was keeping up shows the reply from its start,
    // or stays at its end for a user who had gone on past that start
    _followReply(tab: SensAITab): () => void {
      const list = (this as unknown as AlpineMagics).$refs["messages"];
      const leave = () => undefined;
      if (!list || !this.open || tab.id !== this.activeId) return leave;
      this._noteScroll(list);
      if (!this.following) return leave;
      const start = this._replyStart(list);
      if (start === null || !isPastReplyStart(list.scrollTop, start)) return () => this._scrollToLastPrompt();
      return () => {
        // the list may be moved as what was showing goes away, which is not the user
        this.following = true;
        this._lastScrollTop = 0;
        this._keepUp();
      };
    },

    _saveTabs() {
      saveSensAITabs(this.tabs, this.activeId);
    },

    // where the window scrolls by itself (a message sent, a reply arriving, a
    // chat shown): the last prompt goes to the top of the list with the reply
    // below it, so an answer is read from its start. the browser stops at the
    // end of the list, so a short reply leaves the prompt lower down; the
    // button still goes to the very end (scrollToBottom)
    _scrollToLastPrompt() {
      void (this as unknown as AlpineMagics).$nextTick(() => {
        const el = (this as unknown as AlpineMagics).$refs["messages"];
        if (!el) return;
        const prompts = el.querySelectorAll<HTMLElement>('[data-role="user"]');
        this._scrollListTo(el, prompts[prompts.length - 1]);
      });
    },

    // what clicking a question does besides opening it: takes the list up to where
    // its exchange begins, which is the point when it is pinned at the top and the
    // list is far down its answer. a click that ends a selection of its text is
    // left alone
    showExchange(from: HTMLElement) {
      const list = (this as unknown as AlpineMagics).$refs["messages"];
      const exchange = from.closest<HTMLElement>(".sensai-exchange");
      if (!list || !exchange || window.getSelection()?.toString()) return;
      this._scrollListTo(list, exchange);
    },

    // scrolls the list so `prompt` is at its top (or to the end of the list when
    // there is none). a question pinned at the top is not where it began, so the
    // top of the exchange it is in is used when there is one
    _scrollListTo(list: HTMLElement, prompt: HTMLElement | undefined) {
      this._stopHold();
      this.loadingChats = false;
      const exchange = prompt?.closest<HTMLElement>(".sensai-exchange") ?? null;
      const where = exchange ?? prompt;
      // the list has no padding of its own above (a question that sticks to the top
      // has to be flush with it), so the space above a question is its exchange's.
      // the question is put at the very top, which is also where it sticks, so it
      // does not move when it goes from scrolling to stuck
      const lead = exchange ? Number.parseFloat(getComputedStyle(exchange).paddingTop) || 0 : 0;
      const top = where
        ? promptScrollTop(list.getBoundingClientRect().top, list.scrollTop, where.getBoundingClientRect().top) + lead
        : list.scrollHeight;
      // set by where it is going, since the smooth scroll takes a while to get there
      this.following = isAtBottom(list.scrollHeight, top, list.clientHeight);
      this._lastScrollTop = list.scrollTop;
      list.scrollTo({ top, behavior: "smooth" });
    },

    // Reveals streamingContent a few characters at a time on a fixed interval,
    // decoupled from how large each network chunk actually was - the model
    // (especially Gemini) often streams only a couple of large bursts per
    // reply rather than per-token, and dumping each straight into
    // streamingContent looked like it was appearing in big jumps. The step
    // size grows with the backlog so a large burst still drains in a second or
    // two (a thirtieth of what is left every 16 ms) instead of trailing far
    // behind the rest of the stream.
    _startReveal() {
      if (this._revealTimer !== null) return;
      this._revealTimer = window.setInterval(() => {
        if (this._revealQueue.length === 0) {
          window.clearInterval(this._revealTimer!);
          this._revealTimer = null;
          return;
        }
        const step = revealStep(this._revealQueue.length);
        this.streamingContent += this._revealQueue.slice(0, step);
        this._revealQueue = this._revealQueue.slice(step);
        if (this.runningId === this.activeId) this._keepUp();
      }, 16);
    },

    _flushReveal() {
      if (this._revealTimer !== null) {
        window.clearInterval(this._revealTimer);
        this._revealTimer = null;
      }
      this._revealQueue = "";
    },
  };
}

window.sensai = sensai;

async function downloadSensAIHistory(): Promise<void> {
  const now = new Date();
  const files = chatFiles();
  // what was said in each open chat is read from the Dojo, which is what keeps it
  const tabs = await Promise.all(
    loadSensAITabs().tabs.map(async (tab) => {
      if (!tab.saved) return tab;
      // from the first one on, which is all of them
      const read = await files.read(tab.id, { since: 1 });
      if (read === null) return null;
      return read === "gone" ? tab : { ...tab, messages: read.messages };
    }),
  );
  if (tabs.some((tab) => tab === null)) {
    (Alpine.store("dojo") as DojoStore).toast("The chat history could not be read from the Dojo.", "error");
    return;
  }
  const payload = tabsExport(
    tabs.filter((tab) => tab !== null),
    now,
  );

  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = historyFileName(now);
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);

  try {
    (Alpine.store("dojo") as { toast?: (m: string, t: string) => void }).toast?.(
      "SensAI chat history downloaded",
      "info",
    );
  } catch { /* store not ready */ }
}

window.downloadSensAIHistory = () => void downloadSensAIHistory();

// ---------------------------------------------------------------------------
// markdown rendering — used by assistant message bubbles
// ---------------------------------------------------------------------------


const loadTour = fetchedOnce(() => import("./lib/sensai/tour"));

// the editor in a tool call's request or result box. the template calls `show` again when the text changes, so the
// view is replaced, and only the latest call may draw, since CodeMirror arrives after the first one
function sensaiToolText() {
  // held here and not on the object, which Alpine would wrap
  let view: { destroy(): void } | null = null;
  let latest = 0;
  return {
    async show(el: HTMLElement, text: string) {
      const turn = ++latest;
      const codeView = await loadCodeView().catch(() => null);
      if (turn !== latest) return;
      view?.destroy();
      view = null;
      // the text on its own when CodeMirror could not be fetched
      el.textContent = codeView ? "" : text;
      if (codeView) view = codeView.showToolText(el, text, isStructured(text));
    },
    destroy() {
      latest++;
      view?.destroy();
      view = null;
    },
  };
}

window.sensaiToolText = sensaiToolText;
window.renderMarkdown = renderMarkdown;
window.initSensAICodeBlocks = initCodeBlocks;
window.initSensAIMath = renderMath;

// ---------------------------------------------------------------------------
// per-message collapse/expand state
// ---------------------------------------------------------------------------

interface SensAIMsgState {
  open: boolean;
  single: boolean;
  settled: boolean;
  fullHeight: number;
  _role: string;
}

// how long the copy button shows its check mark
const COPIED_MS = 1500;

function sensaiMsgData(role: string, isLastUser = false) {
  return {
    open: role !== "user" || isLastUser,
    single: false,
    // opening and closing animate between pixel heights (see bubbleStyle in
    // lib/sensai/chat.ts): the height the bubble opens to, and whether the change is over
    settled: true,
    fullHeight: 0,
    copied: false,
    // whether the reply's list of tool calls is open: it starts closed, since most
    // readers want the answer and only some want how it was reached
    toolsOpen: false,
    _role: role,
    get bubbleStyle(): string {
      return bubbleStyle({
        single: this.single,
        open: this.open,
        settled: this.settled,
        fullHeight: this.fullHeight,
      });
    },
    // the header's button: opens a closed bubble and closes an open one
    toggle() {
      if (!this.single) this.setOpen(!this.open);
    },
    // clicking a closed bubble opens it; an open one is left as it is (setOpen
    // does nothing when the bubble is already as asked)
    expand() {
      if (!this.single) this.setOpen(true);
    },
    // opens or closes the bubble, animating the change
    setOpen(next: boolean) {
      const self = this as unknown as SensAIMsgState & AlpineMagics;
      if (next === self.open) return;
      const bubble = self.$refs["bubble"];
      if (next) {
        self.fullHeight = bubble ? fullBubbleHeight(bubble) : 0;
        self.settled = false;
        self.open = true;
        // once it has opened it has no height limit, so what it holds can grow
        window.setTimeout(() => {
          if (self.open) self.settled = true;
        }, BUBBLE_SETTLE_MS);
      } else {
        // an open bubble has no height limit, which cannot be animated from: give
        // it its height in pixels and let the browser see that, then close it
        if (bubble && self.settled) {
          bubble.style.maxHeight = `${fullBubbleHeight(bubble)}px`;
          void bubble.offsetHeight;
        }
        self.settled = false;
        self.open = false;
      }
    },
    // what is done to a message once it is on the page: it is measured, its code
    // blocks become editors and its math is typeset (each waits for its library the
    // first time), and it is measured again after each, since both are taller than
    // their source
    hydrate(isLastUser = false) {
      const self = this as unknown as SensAIMsgState & AlpineMagics & { measure(last: boolean): void };
      self.measure(isLastUser);
      hydrateMarkdown(self.$el, () => self.measure(isLastUser));
    },
    // copies a message's own text (the markdown of a reply, not its rendering)
    async copy(text: string) {
      const ok = await (Alpine.store("dojo") as DojoStore).copyText(text, "Message copied");
      if (!ok) return;
      this.copied = true;
      setTimeout(() => {
        this.copied = false;
      }, COPIED_MS);
    },
    measure(isLastUser = false) {
      const self = this as unknown as SensAIMsgState & AlpineMagics;
      // assistant messages render into .sensai-md; user messages use a plain <p>
      const content = (
        self.$el.querySelector(".sensai-md") ??
        self.$el.querySelector("p")
      );
      if (!content || content.scrollHeight === 0) return;
      const layout = messageLayout(
        self._role,
        content.scrollHeight,
        getComputedStyle(content).lineHeight,
        isLastUser,
      );
      self.single = layout.single;
      self.open = layout.open;
      self.settled = true;
    },
  };
}

window.sensaiMsgData = sensaiMsgData;
