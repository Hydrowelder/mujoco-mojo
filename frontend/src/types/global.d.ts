// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

import type { Alpine as AlpineType } from "alpinejs";

declare global {
  // Only store.ts (bundled into main.js, loaded on every page) does the
  // real `import Alpine from "alpinejs"` and assigns it to window.Alpine --
  // every other entry bundle (monitor.js, trial-viewer.js, ...) loads
  // alongside main.js on the same page but is a *separate* Vite/Rollup
  // module graph, so a second `import` there would bundle a second, disjoint
  // copy of Alpine with its own disconnected store state. Referencing the
  // bare `Alpine` global (typed here, actually window.Alpine set by
  // store.ts) keeps every page sharing the one real instance, same as the
  // vendored CDN script's global did before this migration.
  const Alpine: AlpineType;

  // Globals exposed by the compiled bundles for Alpine x-data usage
  interface Window {
    Alpine: AlpineType;
    // set by lib/plot/text/mathjax-loader.ts, and only on a page whose plot has had math
    MathJax?: {
      version?: string;
      startup?: { typeset?: boolean; promise?: Promise<unknown> };
      tex?: { packages: Record<string, string[]> };
      // the TeX as a container holding an SVG, once MathJax has started
      tex2svg?: (tex: string, options?: { display?: boolean }) => Element;
    };
    // dojo.default_to_fullscreen (settings.py) - set by a plain inline
    // script in base.html's <head>, read once by store.ts when it builds
    // isFullscreen's initial value. A plain classic script (base.html's)
    // always finishes running before any type="module" script (main.js
    // included) even starts, since module scripts don't begin executing
    // until the whole document has finished parsing - so this is
    // guaranteed to be set by the time store.ts's alpine:init handler
    // reads it, regardless of where in the document either script tag
    // sits.
    __mojoDefaultToFullscreen?: boolean;
    // dojo settings (settings.py) - seeded by base.html, same
    // seed-once-then-let-localStorage-win pattern as __mojoDefaultToFullscreen.
    __mojoDefaultHideInvalidProfiles?: boolean;
    __mojoDefaultProfileSort?: string;
    __mojoDefaultProfileSortDir?: string;
    __mojoDefaultHideInvalidLabs?: boolean;
    __mojoDefaultLabSort?: string;
    __mojoDefaultLabSortDir?: string;
    __mojoFormatLabOnSave?: boolean;
    // seeded by base.html for its own layout check and for sensai.ts, which needs both before it has asked the server
    __mojoSensaiEnabled?: boolean;
    __mojoSensaiLocal?: boolean;
    __mojoHasSections?: boolean;
    __mojoHasLab?: boolean;
    __mojoPageCovered?: boolean;
    __mojoFullscreen?: boolean;
    formatTimeAgo(seconds: number): string;
    notifTimeAgo(timestamp: number, tick?: number): string;
    themeColor(name: string): string;
    trialViewer(trialId: string, externalUrl: string, showQuickFilters: boolean): object;
    monitor(): object;
    mosaic(): object;
    mojoExpander(storageKey: string): object;
    sensai(): object;
    sensaiMsgData(role: string): object;
    sensaiToolText(): { show(el: HTMLElement, text: string): Promise<void>; destroy(): void };
    settingsDropdown(): object;
    tableOfContents(): object;
    mojoSearchOffer(): object;
    mojoQuickTour(config: import("../lib/shell/quick-tour").QuickTourConfig): object;
    mojoIndexProgress(): object;
    mojoSearchStatus(): object;
    mojoScrollX(): number;
    mojoScrollY(): number;
    mojoIsTextBox(el: EventTarget | null): boolean;
    downloadSensAIHistory(): void;
    renderMarkdown(text: string): string;
    initSensAICodeBlocks(container: HTMLElement): Promise<boolean>;
    initSensAIMath(container: HTMLElement): Promise<boolean>;
    // iro.js color-picker construction, called from _macros.html's
    // color_picker macro (the $watch/color:change wiring around the
    // returned picker stays inline there since it needs Alpine's reactive
    // scope, which can't cross into a bundled TS module cleanly)
    mojoCreateColorPicker(
      el: HTMLElement,
      width: number,
      boxHeight: number,
      initialColor: string,
    ): { color: { hexString: string; set(v: string): void }; on(event: string, callback: (color: { hexString: string }) => void): void };
    // _settings_panel.html's per-field color picker isn't bundled TS either
    // (built at runtime from the schema). VisualizationSettings accepts
    // either a Color enum member name or a raw hex code, so these are purely
    // informational/display helpers, not value coercion: the closest named
    // Color to an arbitrary hex, and resolving a field's current value (a
    // name or a hex) to the hex string used to paint a swatch/the wheel.
    mojoNearestColorName(hex: string, choices: Record<string, string>): string;
    mojoResolveColorHex(
      value: string | null | undefined,
      choices: Record<string, string>,
    ): string | null;
    mojoIsHexColor(value: unknown): boolean;
    // collapses a hex that exactly matches a named swatch back to that name
    // (mirrors Color.parse's own alias-collapsing server-side), for
    // immediate feedback rather than waiting on a save+reload round trip.
    mojoCollapseColorAlias(
      value: string | null | undefined,
      choices: Record<string, string>,
    ): string | null | undefined;
    // Signal Lab - what the template and the page call, set by lib/lab/editor/bridge.ts once the editor is fetched
    mojoLabInit?(
      canvas: HTMLElement,
      columns: string[],
      saved: unknown,
      viewport?: { scale: number; offset: [number, number] } | null,
    ): void;
    mojoLabSetContext?(
      columns: string[],
      schemas: import("../lib/lab/schemas").LabSchema[],
      currentName: string,
      descriptions?: Record<string, string>,
      enums?: Record<string, import("../lib/plot/enum-axes").EnumMap>,
    ): void;
    mojoLabSetActiveHistoryTab?(tabId: string | null): void;
    mojoLabArrangeNew?(tab: { arrange?: boolean } | undefined): void;
    mojoLabOpenPicker?(
      event?: { clientX: number; clientY: number } | null,
      link?: { from?: { node: number; slot: number }; to?: { node: number; slot: number } },
    ): void;
    mojoLabIsCyclicInput?(column: string): boolean;
    // what a picker chose for a node
    mojoLabSelectNodeColumn?(nodeId: number, col: string): void;
    mojoLabSelectNodeQuat?(nodeId: number, base: string): void;
    mojoLabSelectNodeOrigin?(nodeId: number, base: string): void;
    mojoLabSelectNodeTemplate?(nodeId: number, name: string): void;
    // Replaces the active tab's clean baseline with its current live state
    // (e.g. after a successful save, or clearing the graph)
    mojoLabRebaseline?(): void;
    mojoLabHasUnsavedChanges?(): boolean;
    mojoLabUndo?(): void;
    mojoLabRedo?(): void;
    // when the change that undo would take back, or redo bring back, was made
    mojoLabUndoAt?(): number | null;
    mojoLabRedoAt?(): number | null;
    mojoLabOnStep?: (() => void) | null;
    // rewrites every state of the undo histories, for labs that were renamed
    mojoLabMapHistories?(rename: (state: string) => string): void;
    // Immediately runs any pending debounced undo-history snapshot
    mojoLabFlushSnapshot?(): void;
    // Drops a closed tab's undo/redo history stack
    mojoLabDiscardHistory?(tabId: string): void;
    mojoLabShownTab?(): string | null;
    // marks on the nodes of what is wrong with them, and going to one
    mojoLabMarkProblems?(problems: import("../lib/lab/problems").LabProblem[]): void;
    mojoLabNodeTitle?(nodeId: number): string;
    mojoLabRevealNode?(nodeId: number): void;
    // points a node out without going to it, or none
    mojoLabHighlightNode?(nodeId: number | null): void;
    // the nodes on the canvas, for finding one
    mojoLabCanvasNodes?(): import("../lib/lab/canvas/find").FindableNode[];
    // the Inspector nodes: their data from the server, how each plot is set to look, and the drawing of one
    mojoLabShowInspections?(inspections: import("../lib/lab/nodes/inspect").InspectorData[]): void;
    mojoLabInspectorLook?(nodeId: number): import("../lib/lab/nodes/inspect").InspectorLook | null;
    mojoLabSetInspectorLook?(nodeId: number, look: Partial<import("../lib/lab/nodes/inspect").InspectorLook>): void;
    mojoLabDrawInspector?(
      ctx: CanvasRenderingContext2D,
      box: import("../lib/lab/nodes/inspector-plot").Box,
      data: import("../lib/lab/nodes/inspect").InspectorData | undefined,
      look: import("../lib/lab/nodes/inspect").InspectorLook,
      waiting: string,
      loading: boolean,
    ): void;
    mojoLabSetInspecting?(loading: boolean): void;
    mojoLabToggleBypass?(): void;
    // the quick tour's goals on the canvas (lib/lab/editor/goals.ts)
    mojoLabGoalMet?(goal: string): boolean;
    mojoLabMakeGoal?(goal: string): void;
    mojoLabGoalWrong?(goal: string): string;
    mojoLabGoalReached?(goal: string): void;
    // whether this page shows the quick tours' demo job, and the cookie that asks for it (base.html)
    __mojoOnDemo?: boolean;
    __mojoDemoCookie?: string;
    // the `dojo.cdn` settings (base.html)
    __mojoCdn?: { mermaid_url?: string; mathjax_url?: string; mujoco_url?: string };
    // set by the script lib/shared/markdown/mermaid-loader.ts fetches. only what the Dojo calls
    mermaid?: {
      initialize(config: object): void;
      render(id: string, source: string): Promise<{ svg: string }>;
    };
    mojoLabGroup?(): void;
    mojoLabUngroup?(): void;
    mojoLabDrawPeek?(
      ctx: CanvasRenderingContext2D,
      spot: import("../lib/lab/nodes/peek").PeekSpot,
    ): void;
    // `fold` takes the place of the change before it in the undo history
    mojoLabRecordChange?(tabId: string, before: object | null, fold?: boolean): void;
    // the Add Node picker: what it lists and adds (lib/lab/canvas/picker.ts), and closing it
    labPicker(): object;
    labHover(): object;
    // a note's editor (lib/lab/nodes/note-editor.ts)
    labNoteEditor(): object;
    mojoLabCloseNote?(): boolean;
    mojoLabCommitNote?(): void;
    // the note open in it, and a note's words on the canvas
    mojoLabOpenNote?(): number | undefined;
    mojoLabNoteText?(id: number): string | undefined;
    mojoLabSetNoteText?(id: number, text: string): void;
    mojoLabNodeList?(): import("../lib/lab/canvas/picker").LabPickerNode[];
    mojoLabAddNode?(
      type: string,
      settings: Record<string, string>,
      place: import("../lib/lab/canvas/picker").LabPickerPlace,
    ): void;
    mojoLabClosePicker?(): boolean;
    // gives up what is half done on the canvas, saying whether there was anything
    mojoLabCancel?(): boolean;
    // the open trial's values for Variable nodes, and the dialog that picks one (lib/lab/nodes/variables.ts)
    mojoLabVariables?: Map<string, import("../lib/lab/nodes/variables").LabVariable> | null;
    mojoLabShowVariables?(values: Map<string, import("../lib/lab/nodes/variables").LabVariable> | null): void;
    mojoLabSelectNodeVariable?(nodeId: number, name: string): void;
    labVariablePicker(): object;
    mojoLabCloseVariables?(): boolean;
    // the saved labs sidebar (lib/lab/library/list.ts)
    labList(): object;
    // the lineage dialog (lib/lab/library/lineage.ts)
    labLineage(): object;
    mojoLabCloseLineage?(): boolean;
    mojoLabArrange?(): void;
    mojoLabSnapToGrid?(): void;
    mojoLabFitView?(): void;
    mojoLabSerialize?(): object | null;
    // Generic async confirm dialog (replaces native confirm())
    mojoConfirm?(opts: {
      title: string;
      message: string;
      confirmLabel?: string;
      cancelLabel?: string;
      variant?: "danger" | "warning" | "info";
    }): Promise<boolean>;
    // Generic async text-input dialog (replaces native prompt()) - resolves to
    // the trimmed input string, or null if cancelled / left blank.
    mojoPrompt?(opts: {
      title: string;
      message?: string;
      confirmLabel?: string;
      cancelLabel?: string;
      variant?: "danger" | "warning" | "info";
      placeholder?: string;
      value?: string;
    }): Promise<string | null>;
    // Baseline bridge: the editor never caches its own copy of "what does
    // clean look like" - it always reads/writes the active tab's LabTab.savedState
    // (the single source of truth, owned by trial-viewer.ts) through these.
    mojoLabGetBaseline?(): string | null;
    mojoLabSetBaseline?(state: string | null): void;
    // Returns the canvas's current pan/zoom so it can be cached per tab
    mojoLabGetViewport?(): { scale: number; offset: [number, number] } | null;
    mojoLabOnDirtyChange?: ((dirty: boolean) => void) | null;
  }
}

// Alpine magic properties injected at runtime into component `this`
export interface AlpineMagics {
  $el: HTMLElement;
  $nextTick(callback?: () => void): Promise<void>;
  $watch<T>(
    expr: string,
    callback: (value: T, oldValue: T) => void,
  ): () => void;
  $refs: Readonly<Record<string, HTMLElement | undefined>>;
}
