// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the page and its pickers talk to the Lab through `window.mojoLab*`, which installing sets to drive this editor

// loaded with the editor, so that a page which never opens the Lab does not fetch it
import "../../../styles/lab-editor.css";
import type { DojoStore } from "../../../models";
import type { LabPickerNode } from "../canvas/picker";
import { catalogOf, kindOf, type NodeSpec } from "./catalog";
import { createEditor, type EditorHost, type LabEditor } from "./editor";
import { LAB_GOALS, LAYOUT, place, strays, takeBack } from "./goals";
import type { LabGraphJson } from "./graph";
import { bindEditor, type LabBindings, type PageHooks } from "./interact";
import type { LabContext } from "./status";

const toast = (message: string, kind: "info" | "error") => (Alpine.store("dojo") as DojoStore).toast(message, kind);

const labPath = (name: string) => name.split("/").map(encodeURIComponent).join("/");

async function fetchLab(name: string): Promise<LabGraphJson> {
  const response = await fetch(`/mosaic/api/lab/${labPath(name)}`);
  if (!response.ok) throw new Error(`Lab "${name}" not found`);
  return (await response.json()) as LabGraphJson;
}

const host: EditorHost = {
  baseline: () => window.mojoLabGetBaseline?.() ?? null,
  setBaseline: (state) => window.mojoLabSetBaseline?.(state),
  dirtyChanged: (dirty) => window.mojoLabOnDirtyChange?.(dirty),
  stepped: () => window.mojoLabOnStep?.(),
  drawPlot: (...args) => window.mojoLabDrawInspector?.(...args),
  toast,
  fetchLab,
};

// what the page has said of the trial and the saved labs, held for an editor not mounted yet
let context: Partial<LabContext> = {};

// the selection as a saved lab of its own
async function saveExtracted(editor: LabEditor, ids: number[]): Promise<void> {
  const chosen = new Set(ids);
  const name = await window.mojoPrompt?.({
    title: "Extract selection as new Lab",
    message: "New lab name (or folder/name):",
    placeholder: "name or folder/name",
    confirmLabel: "Create",
  });
  const graph = name ? editor.extract(chosen) : null;
  if (!name || !graph) return;
  if (editor.context().schemas.some((s) => s.name === name)) {
    const replace = await window.mojoConfirm?.({
      title: "Overwrite lab",
      message: `"${name}" already exists. Replace it with the selected nodes?`,
      confirmLabel: "Overwrite",
      cancelLabel: "Cancel",
      variant: "warning",
    });
    if (!replace) return;
  }
  try {
    const response = await fetch(`/mosaic/api/lab/${labPath(name)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(graph),
    });
    if (!response.ok) throw new Error(response.statusText);
    document.dispatchEvent(new CustomEvent("mojo:lab-refresh"));
  } catch (error) {
    toast(`Save failed: ${String(error)}`, "error");
  }
}

// what the Add Node picker lists
export function pickerNodes(specs: readonly NodeSpec[]): LabPickerNode[] {
  return specs
    .filter((spec) => spec.offered)
    .map((spec) => {
      // template nodes are described by their `desc`, as they were
      const template = spec.type.startsWith("Template/");
      return {
        type: spec.type,
        title: spec.title,
        desc: template ? spec.description : undefined,
        info: template ? undefined : spec,
      };
    });
}

export function install(specs: readonly NodeSpec[]): void {
  const catalog = catalogOf(specs);
  let editor: LabEditor | null = null;
  let bindings: LabBindings | null = null;
  let tab: string | null = null;
  // what was asked of a tab's history before there was an editor to hold it
  let waiting: ((editor: LabEditor) => void)[] = [];
  const later = (change: (editor: LabEditor) => void) => {
    if (editor) change(editor);
    else waiting.push(change);
  };

  const page: PageHooks = {
    prompt: (title, message, value) => window.mojoPrompt?.({ title, message, value }) ?? Promise.resolve(null),
    extract: (ids) => void saveExtracted(editor!, ids),
    drawPeek: (ctx, canvas) => window.mojoLabDrawPeek?.(ctx, canvas),
  };

  // `root` is the template's canvas element, kept for as long as the page is
  function mount(root: HTMLElement): LabEditor {
    if (editor && editor.view.root === root && root.isConnected) return editor;
    bindings?.destroy();
    editor?.destroy();

    editor = createEditor(root, catalog, host);
    editor.setContext(context);
    bindings = bindEditor(editor, page);
    editor.showTab(tab);
    for (const change of waiting) change(editor);
    waiting = [];
    // colors are CSS, but a plot is drawn with the ones showing when it was drawn
    const mounted = editor;
    new MutationObserver(() => mounted.view.drawPlots()).observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["class"],
    });
    new ResizeObserver(() => {
      mounted.view.drawPlots();
      mounted.view.redrawMap();
    }).observe(root);
    return editor;
  }

  window.mojoLabSetActiveHistoryTab = (next: string | null) => {
    tab = next || null;
    editor?.showTab(tab);
  };
  window.mojoLabShownTab = () => editor?.shownTab() ?? null;
  window.mojoLabInit = (canvas, columns, saved, viewport) => {
    const made = mount(canvas);
    made.setContext({ columns });
    made.load(saved, viewport);
    // a saved lab's row keeps the focus it was opened with, for F2 and Delete
    if (!document.activeElement?.closest("[data-lab-row]")) made.view.root.focus();
  };
  window.mojoLabSetContext = (columns, schemas, currentName, descriptions, enums) => {
    context = {
      columns: columns ?? [],
      schemas: schemas ?? [],
      currentName: currentName || "",
      descriptions: descriptions ?? {},
      enums: enums ?? {},
      variables: context.variables,
    };
    editor?.setContext(context);
  };
  window.mojoLabIsCyclicInput = (column) => !!editor?.isCyclicInput(column);
  window.mojoLabArrangeNew = (made) => {
    if (!made?.arrange || !editor) return;
    delete made.arrange;
    editor.arrangeNew();
  };

  window.mojoLabSerialize = () => editor?.serialize() ?? null;
  window.mojoLabGetViewport = () => editor?.transform() ?? null;
  window.mojoLabHasUnsavedChanges = () => !!editor?.hasUnsavedChanges();
  window.mojoLabRebaseline = () => editor?.rebaseline();
  window.mojoLabFlushSnapshot = () => editor?.flush();
  window.mojoLabRecordChange = (id, before, fold = false) =>
    later((made) => made.recordOutside(id, before, fold));
  window.mojoLabDiscardHistory = (id) => later((made) => made.discardTab(id));
  window.mojoLabMapHistories = (rename) => later((made) => made.mapHistories(rename));
  window.mojoLabUndo = () => editor?.undo();
  window.mojoLabRedo = () => editor?.redo();
  window.mojoLabUndoAt = () => editor?.undoAt() ?? null;
  window.mojoLabRedoAt = () => editor?.redoAt() ?? null;

  window.mojoLabNodeList = () => pickerNodes(specs);
  window.mojoLabAddNode = (type, settings, place) => void editor?.addNodeOfType(type, settings, place);
  window.mojoLabCancel = () => !!bindings?.cancel();
  window.mojoLabOpenPicker = (event, link) => bindings?.openPicker(event ?? null, link);
  window.mojoLabFitView = () => editor?.fitView();
  window.mojoLabArrange = () => editor?.arrange();
  window.mojoLabSnapToGrid = () => editor?.snapToGrid();
  window.mojoLabGroup = () => editor?.group();
  window.mojoLabUngroup = () => editor?.ungroup();
  window.mojoLabToggleBypass = () => editor?.bypass();

  // the quick tour's: whether the canvas has what a step asks for, and building it
  window.mojoLabGoalMet = (goal) => !!editor && !!LAB_GOALS[goal]?.met(editor.graph());
  // the canvas is framed for the whole of the tour's lab as its first node goes in, and then left as it is
  const change = (apply: (graph: LabGraphJson) => void): void => {
    const before = editor?.graph().nodes.length;
    editor?.edit(apply);
    const first = before === 0 || (before === 1 && editor?.graph().nodes.length === 1);
    if (first) editor?.fitView([LAYOUT], 1);
  };
  window.mojoLabMakeGoal = (goal) => change((graph) => LAB_GOALS[goal]?.make(graph, catalog));
  window.mojoLabGoalWrong = (goal) => {
    const wanted = LAB_GOALS[goal];
    if (!editor || !wanted) return "";
    let said = "";
    // the graph is only changed, and a step of undo only made, with something to take back
    if (strays(editor.graph(), wanted).length) change((graph) => (said = takeBack(graph, catalog, wanted)));
    return said || (wanted.wrong?.(editor.graph(), catalog) ?? "");
  };
  window.mojoLabGoalReached = (goal) => {
    const reached = LAB_GOALS[goal];
    if (reached?.adds || reached?.copies) change((graph) => place(graph, reached));
  };

  window.mojoLabMarkProblems = (problems) =>
    editor?.markProblems(problems.flatMap((p) => (p.node === null ? [] : [{ node: p.node }])));
  window.mojoLabNodeTitle = (id) => editor?.nodeTitle(id) ?? "";
  window.mojoLabRevealNode = (id) => editor?.reveal(id);
  window.mojoLabHighlightNode = (id) => editor?.highlight(id);
  window.mojoLabCanvasNodes = () => editor?.canvasNodes() ?? [];
  window.mojoLabNoteText = (id) => editor?.noteText(id);
  window.mojoLabSetNoteText = (id, text) => editor?.setNoteText(id, text);
  window.mojoLabShowInspections = (inspections) => editor?.showInspections(inspections);
  window.mojoLabSetInspecting = (loading) => editor?.setInspecting(loading);
  window.mojoLabInspectorLook = (id) => editor?.inspectorLook(id) as ReturnType<NonNullable<Window["mojoLabInspectorLook"]>>;
  window.mojoLabSetInspectorLook = (id, look) => editor?.setInspectorLook(id, look);
  window.mojoLabShowVariables = (values) => {
    window.mojoLabVariables = values;
    context = { ...context, variables: values ?? undefined };
    editor?.setContext(context);
  };

  // what the pickers chose for a node
  const choose = (id: number, setting: string, value: string, kinds?: string[]) => {
    const node = editor?.graph().nodes.find((n) => n.id === id);
    if (node && (!kinds || kinds.includes(kindOf(node.type)))) editor!.setProperty(id, setting, value);
  };
  window.mojoLabSelectNodeColumn = (id, column) => choose(id, "column", column);
  window.mojoLabSelectNodeQuat = (id, base) => choose(id, "quat_col", base);
  window.mojoLabSelectNodeOrigin = (id, base) => choose(id, "origin_col", base);
  window.mojoLabSelectNodeVariable = (id, name) => choose(id, "name", name, ["variable"]);
  window.mojoLabSelectNodeTemplate = (id, name) => choose(id, "name", name, ["template_ref"]);
}
