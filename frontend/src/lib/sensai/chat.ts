// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// sensai chat logic, moved out of sensai.ts so it can be tested without an
// alpine component: reading the server's event stream, what a reply says, the
// request a message sends, the saved history and its export, and the sizing
// rules for the composer and the message bubbles.

import type { ColumnManifest } from "../../models";
import type { VersusState } from "../plot/config/profile";
import type { LabMove, LabUpdate, OpenLab } from "./lab";
import type { PageControl, TourStep } from "./tour-controls";
import { loadFlag, saveFlag } from "../shared/stored-flag";
import {
  loadTabsFromStorage,
  newTabId,
  persistTabsToStorage,
} from "../shared/widgets/tab-session";

// one tool call made while a message was answered, as the server records it:
// `agent` is "chat" for a hand-off to a specialist and the specialist's route
// ("plot_config", "job_status", ...) for its own calls. `args` is JSON and
// `result` the tool's text, each already cut to a length worth keeping
export type SensAIToolStatus = "running" | "ok" | "rejected" | "failed";

export interface SensAIToolCall {
  id: number;
  name: string;
  agent: string;
  args: string;
  status: SensAIToolStatus;
  result?: string | null;
}

export interface SensAIMessage {
  role: "user" | "assistant";
  content: string;
  error?: boolean;
  // the error is the message running out of model requests, which Continue goes on from
  limit?: boolean;
  plot_config_update?: object | null;
  routed_to?: string;
  // the model that wrote an assistant reply, when the server said which
  model?: string;
  // the tool calls made to get to this reply, in the order they started
  tool_calls?: SensAIToolCall[];
  // the user stopped SensAI before it was done with this reply
  stopped?: boolean;
  // Tutorial Mode's steps
  tour?: SensAITour;
  // the Signal Lab lab this reply built or changed
  lab_update?: LabUpdate;
  // the moves of saved labs it offers
  lab_moves?: LabMove[];
  ts: number;
}

export interface SensAITour {
  steps: TourStep[];
}

// one entry of the conversation a request carries: a message, or the summary of
// earlier ones the server made when the conversation filled the context window
export interface ContextEntry {
  role: "user" | "assistant" | "summary";
  content: string;
  // on the answer that carries them, the provider's count of the context up to it, which
  // includes what goes with every request (the instructions and the tool definitions):
  // the server measures the context from it, so it goes back as it came
  input_tokens?: number;
  output_tokens?: number;
  // on the latest question only, the instructions that count was made with, so the
  // server's estimate swaps them for the next set and does not add both
  instructions?: string;
}

// how full the context window is with a chat's conversation, as the server measured
// it; `estimated` when the window is a guess, for a model whose window is not known
export interface ContextUsage {
  fraction: number;
  estimated: boolean;
}

export interface SensAIResultPayload {
  message?: string;
  // on an error: the message ran out of model requests
  limit?: boolean;
  plot_config_update?: object | null;
  routed_to?: string;
  model?: string | null;
  detail?: string;
  label?: string;
  tool_calls?: SensAIToolCall[];
  // the controls to point out, empty when the reply has no tour
  tour?: TourStep[];
  // versus mode as SensAI left it, when the message changed it
  versus_update?: VersusState | null;
  // the lab SensAI built or changed, when it did
  lab_update?: LabUpdate | null;
  // moves of saved labs it offers, for the user to make
  lab_moves?: LabMove[];
  // the conversation to go on from, with any summary made on the way (read through
  // parseContext), and how full the context window is with it (parseContextUsage)
  conversation?: unknown;
  context?: unknown;
  compacted?: boolean;
}

// a `tool_start` event carries the whole call, and a `tool_end` event carries
// the call's id with how it went, so each is a part of a SensAIToolCall
export type SensAIEventPayload = SensAIResultPayload &
  Partial<SensAIToolCall> & { delta?: string };

// the one chat history there was before tabs, read once to become the first tab
export const STORAGE_KEY = "sensai-messages";
export const TABS_KEY = "sensai-tabs";
export const ACTIVE_TAB_KEY = "sensai-active-tab";
export const PINNED_KEY = "sensai-pinned";
export const OPEN_KEY = "sensai-open";

// how many chats can be open at once, so the saved history stays a size the
// browser's storage can hold
export const MAX_TABS = 8;

// what the Continue button sends after a message ran out of model requests. the next
// message has a request budget of its own and the lab and plot as they were left
export const CONTINUE_MESSAGE = "Continue where you left off.";

// a tab's title is the start of its first message, cut to this many characters.
// the tab shows only the first few (the strip cuts the rest off), so the title
// has to hold more than that for the tooltip to be able to show the whole name
const TITLE_LENGTH = 80;

// one chat: its own messages, so each carries its own context to the model
export interface SensAITab {
  id: string;
  title: string;
  messages: SensAIMessage[];
  // what was typed in this chat's box and not sent, kept while another chat is open
  draft?: string;
  // a reply arrived in this chat while another one was open
  unread?: boolean;
  // false once the user renamed it, so a first message no longer retitles it
  autoTitled?: boolean;
  // the workdir of the job its latest question was asked about
  job?: string;
  // how far this chat's list was scrolled when it was last in view, so it comes back
  // to the same place
  scrollTop?: number;
  // the conversation the server sent back with the last reply, summaries included,
  // which the next message carries in place of this chat's own messages. a chat that
  // never had one sends its messages
  context?: ContextEntry[];
  // how full the context window is with `context`
  contextUsage?: ContextUsage;
}

// how long the list is held at the place a chat is put back to. what is in a chat
// (code editors, which correct their estimate of their own height a frame after they
// are made, and math, which is typeset once KaTeX has loaded) goes on taking its
// final height after the chat is shown, and each change above that place moves what it
// points at
export const SCROLL_HOLD_MS = 1500;
// the longest a page load keeps the messages unseen while their code blocks, math and diagrams are built
export const LOAD_CAP_MS = 3000;
// the longest a smooth scroll to a chat's place takes before the list is treated as having arrived
export const GLIDE_CAP_MS = 1000;

// where to put a chat's list when it comes back into view: where it was left, or the
// top for a chat that was never scrolled or whose saved value is not a usable number
export function rememberedScroll(tab: { scrollTop?: unknown } | undefined): number {
  const value = tab?.scrollTop;
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : 0;
}

// how many earlier messages a request carries along as context
const HISTORY_LENGTH = 20;

export interface SseEvent {
  type: string;
  payload: SensAIEventPayload;
}

// reads a server-sent event stream a chunk of text at a time. `event: name`
// sets the type of the `data: {json}` lines that follow, up to the next blank
// line; a data line with no valid JSON is skipped. Lines may be split across
// chunks, so `feed` only handles the complete ones and `end` handles what is
// left when the stream closes.
export function createSseParser(): {
  feed(chunk: string): SseEvent[];
  end(): SseEvent[];
} {
  let buffer = "";
  let eventType = "";

  const handleLine = (line: string, out: SseEvent[]): void => {
    const trimmed = line.trimEnd();
    if (trimmed.startsWith("event: ")) {
      eventType = trimmed.slice(7);
    } else if (trimmed.startsWith("data: ")) {
      try {
        out.push({
          type: eventType,
          payload: JSON.parse(trimmed.slice(6)) as SensAIEventPayload,
        });
      } catch {
        /* ignore malformed SSE lines */
      }
    } else if (trimmed === "") {
      eventType = "";
    }
  };

  return {
    feed(chunk) {
      const out: SseEvent[] = [];
      buffer += chunk;
      let newline: number;
      while ((newline = buffer.indexOf("\n")) !== -1) {
        handleLine(buffer.slice(0, newline), out);
        buffer = buffer.slice(newline + 1);
      }
      return out;
    },
    end() {
      const out: SseEvent[] = [];
      // flush any remaining content in the buffer
      if (buffer) handleLine(buffer, out);
      return out;
    },
  };
}

// the calls so far with one server event applied: `tool_start` adds the call
// (a repeat of an id already there is ignored) and `tool_end` settles the call
// with that id. an event that does not make sense (a start with no name, an end
// for a call that was never started) changes nothing
export function applyToolEvent(
  calls: SensAIToolCall[],
  type: string,
  payload: SensAIEventPayload,
): SensAIToolCall[] {
  if (type === "tool_start") {
    if (
      typeof payload.id !== "number" ||
      typeof payload.name !== "string" ||
      calls.some((c) => c.id === payload.id)
    ) {
      return calls;
    }
    return [
      ...calls,
      {
        id: payload.id,
        name: payload.name,
        agent: payload.agent ?? "chat",
        args: payload.args ?? "",
        status: "running",
      },
    ];
  }
  if (type === "tool_end") {
    return calls.map((c) =>
      c.id === payload.id
        ? {
            ...c,
            status: payload.status ?? "ok",
            result: payload.result ?? null,
          }
        : c,
    );
  }
  return calls;
}

// the calls to keep with a reply: the server's complete list when the reply
// carried one, else the ones that streamed in while it ran
export function finalToolCalls(
  fromServer: SensAIToolCall[] | undefined,
  streamed: SensAIToolCall[],
): SensAIToolCall[] {
  return Array.isArray(fromServer) ? fromServer : streamed;
}

// the plot SensAI changed, as the window event that hands it to the trial viewer carries
// it: `fold` is true for every step of a message after its first, so the undo history
// takes the whole message back as one step
export interface PlotUpdateDetail {
  config: object;
  fold: boolean;
}

// one step of a message's edits, as the server sends it: the lab or the plot as it then stood
export type EditStep = { kind: "lab"; update: LabUpdate } | { kind: "plot"; config: object };

// how long each step of a message's edits is shown before the next, so a fast model's
// steps still read as work being done. the last ones are shown at once when the message ends
export const STEP_REVEAL_MS = 400;

// the reply of a message the user stopped: whatever had been written and the calls made
// by then, with the ones that had not returned marked as failed. `kept` says edits it
// had already made stay in the plot or lab
export function stoppedReply(
  written: string,
  calls: SensAIToolCall[],
  ts: number,
  kept = false,
): SensAIMessage {
  const settled = calls.map((c) => (c.status === "running" ? { ...c, status: "failed" as const } : c));
  const note = kept ? "What it had changed so far was kept." : "";
  return {
    role: "assistant",
    content: [written || "Stopped before there was an answer.", note].filter(Boolean).join("\n\n"),
    stopped: true,
    ...(settled.length > 0 ? { tool_calls: settled } : {}),
    ts,
  };
}

// the line that opens or closes a reply's list of calls: how many there were,
// and how many did not go through
export function toolCallsTitle(calls: SensAIToolCall[] | undefined): string {
  const list = calls ?? [];
  const parts = [`${list.length} tool call${list.length === 1 ? "" : "s"}`];
  const rejected = list.filter((c) => c.status === "rejected").length;
  const failed = list.filter((c) => c.status === "failed").length;
  if (rejected > 0) parts.push(`${rejected} rejected`);
  if (failed > 0) parts.push(`${failed} failed`);
  return parts.join(", ");
}

// the color of the dot before a call: it pulses while the call runs, and a call
// that was turned away or never returned stands out from the ones that went through
export function toolDotClass(status: string): string {
  switch (status) {
    case "ok":
      return "bg-success-500";
    case "rejected":
      return "bg-warning-500";
    case "failed":
      return "bg-danger-500";
    default:
      return "bg-accent-500 animate-pulse";
  }
}

// a JSON object or list, or null for any other text, such as arguments that were cut short
function parseStructure(text: string): object | null {
  try {
    const parsed: unknown = JSON.parse(text);
    return typeof parsed === "object" ? parsed : null;
  } catch {
    return null;
  }
}

export interface ToolArgument {
  name: string;
  value: string;
}

// whether a request or result box holds JSON, which is colored and folded as such
export function isStructured(text: string): boolean {
  return parseStructure(text) !== null;
}

// what a call's request box holds: its arguments as indented JSON, or as they are when they cannot be read (cut
// short, for one). empty when there are none
export function toolRequestText(args: string): string {
  const parsed = parseStructure(args);
  if (!parsed) return args;
  return Object.keys(parsed).length > 0 ? JSON.stringify(parsed, null, 2) : "";
}

// a call's arguments one by one, a string as it is and anything else as indented JSON. ones that cannot be read as an
// object are a single entry with no name, and no arguments are no entries
export function toolArguments(args: string): ToolArgument[] {
  const parsed = parseStructure(args);
  if (!parsed || Array.isArray(parsed)) return args ? [{ name: "", value: args }] : [];
  return Object.entries(parsed).map(([name, value]) => ({
    name,
    value: typeof value === "string" ? value : JSON.stringify(value, null, 2),
  }));
}

// the request on one line, for a call's closed row
export function toolPreview(args: string): string {
  return toolArguments(args)
    .map(({ name, value }) => (name ? `${name}: ${value}` : value))
    .join(", ")
    .replace(/\s+/g, " ");
}

// what a call's result box holds: structured results indented, text as it is, and why there is none
export function toolResultText(call: SensAIToolCall): string {
  if (!call.result) return call.status === "running" ? "Waiting for it to return." : "It never returned.";
  const parsed = parseStructure(call.result);
  return parsed ? JSON.stringify(parsed, null, 2) : call.result;
}

// the heading of a call's result box
export function toolResultLabel(status: string): string {
  switch (status) {
    case "ok":
      return "Result";
    case "rejected":
      return "Rejected";
    case "failed":
      return "Failed";
    default:
      return "Running";
  }
}

// what the assistant's reply says: the final message if it sent one, else
// whatever had streamed in by then
export function resultContent(
  message: unknown,
  streamingContent: string,
): string {
  return typeof message === "string"
    ? message || streamingContent || "(no response)"
    : streamingContent || "(no response)";
}

// the tooltip on a message's header row: which model wrote a reply, when the
// server said (not for an older saved message, an error, an undo, or a reply
// the server wrote itself), then what a click does if the message can collapse.
// both are on the row's own button, not on the name inside it, so the model
// does not depend on the browser giving a name inside a button a tooltip that
// beats the button's
export function headerTooltip(
  model: string | null | undefined,
  single: boolean,
  open: boolean,
): string {
  const lines: string[] = [];
  if (model) lines.push(`Response from ${model}`);
  if (!single) lines.push(open ? "Collapse" : "Expand");
  return lines.join("\n");
}

// how many characters of the backlog to reveal on each tick: a few at a
// time, growing with the backlog (a thirtieth of it per tick) so a large
// burst still drains in a second or two
export function revealStep(queueLength: number): number {
  return Math.max(1, Math.ceil(queueLength / 30));
}

// the earlier messages a request carries as context: the last twenty before
// the message just sent, role and text only
export function chatHistory(
  messages: SensAIMessage[],
): Array<{ role: SensAIMessage["role"]; content: string }> {
  return messages
    .slice(0, -1) // exclude the just-pushed user message
    .slice(-HISTORY_LENGTH)
    .map((m) => ({ role: m.role, content: m.content }));
}

// a window at least this wide has room for the sidebar beside the page, with the table of contents' on the other side.
// a narrower one has it open over the page
export const DOCK_QUERY = "(min-width: 80rem)";

// a window at least this wide is not a phone's or a tablet's, so the sidebar starts open and pinned in it
export const DEFAULT_OPEN_QUERY = "(min-width: 64rem)";

// which Dojo page an address is, by the keys the server knows (utils/sensai/pages.py), or null for any other
export function dojoPage(pathname: string): string | null {
  const [section, rest] = pathname.split("/").filter(Boolean);
  if (section === "monitor") return "monitor";
  if (section === "morph") return "morph";
  if (section === "mosaic") return rest === undefined ? "mosaic" : "trial_viewer";
  return null;
}

// the saved labs' signals are not sent: the server adds them from the labs it reads, so a message does not grow with every lab
const isRecorded = (column: string): boolean => !column.startsWith("Lab/");

export function chatRequestBody(
  message: string,
  messages: SensAIMessage[],
  currentPlotConfigJson: string | null,
  manifest: ColumnManifest | null,
  versus: VersusState | null = null,
  context: ContextEntry[] | undefined = undefined,
  trialNum: number | null = null,
  page: string | null = null,
  controls: PageControl[] = [],
  lab: OpenLab | null = null,
  otherPlots: object[] = [],
  diagrams = false,
): object {
  return {
    message,
    // the Signal Lab's open tab, so the agent can change the lab in it
    lab,
    // the other plot tabs, so a lab can be built from a signal and filters plotted there
    other_plots: otherPlots,
    message_history: context ?? chatHistory(messages),
    // the open trial's signals, so the agent can check the names it uses (empty
    // away from a trial, where there is nothing to check them against)
    all_columns: (manifest?.all ?? []).filter(isRecorded),
    rotatable_vectors: manifest?.rotatable_vectors ?? [],
    available_quats: manifest?.available_quats ?? [],
    // what the signals are (description, quantity, unit), so the agent can find one by it
    column_metadata: Object.fromEntries(Object.entries(manifest?.column_metadata ?? {}).filter(([column]) => isRecorded(column))),
    current_plot_config_json: currentPlotConfigJson,
    // versus mode as the trial viewer has it, so the agent can change it (null
    // away from a trial, where there is nothing to change)
    versus,
    // which trial the user is looking at, so "this trial" means something
    trial_num: trialNum,
    // which page the message is sent from, so "this page" means something
    page,
    // what can be clicked there, which a Tutorial Mode tour is built from
    controls,
    // whether a mermaid block in a reply will be drawn, so the model is told of diagrams only then
    diagrams,
  };
}

const CONTEXT_ROLES = new Set(["user", "assistant", "summary"]);

function isCount(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value) && value >= 0;
}

// a conversation as the server sent it, or null when it is not one
export function parseContext(value: unknown): ContextEntry[] | null {
  if (!Array.isArray(value)) return null;
  const entries: ContextEntry[] = [];
  for (const item of value as unknown[]) {
    if (typeof item !== "object" || item === null) return null;
    const { role, content, input_tokens, output_tokens, instructions } = item as {
      role?: unknown;
      content?: unknown;
      input_tokens?: unknown;
      output_tokens?: unknown;
      instructions?: unknown;
    };
    if (typeof role !== "string" || !CONTEXT_ROLES.has(role) || typeof content !== "string") return null;
    const entry: ContextEntry = { role: role as ContextEntry["role"], content };
    if (isCount(input_tokens)) entry.input_tokens = input_tokens;
    if (isCount(output_tokens)) entry.output_tokens = output_tokens;
    if (typeof instructions === "string") entry.instructions = instructions;
    entries.push(entry);
  }
  return entries;
}

// a reading of the context window as the server sent it, or null when it is not one
export function parseContextUsage(value: unknown): ContextUsage | null {
  if (typeof value !== "object" || value === null) return null;
  const { fraction, estimated } = value as { fraction?: unknown; estimated?: unknown };
  if (typeof fraction !== "number" || !Number.isFinite(fraction) || fraction < 0) return null;
  return { fraction, estimated: estimated === true };
}

// the conversation a chat goes on from after a reply: the server's when it sent one,
// else the one the chat had with this question and reply added (a reply the server
// wrote without a model run, such as a plot edit that was given up), or nothing for a
// chat that never had one, which goes on sending its messages
export function carriedContext(
  previous: ContextEntry[] | undefined,
  question: string,
  reply: string,
  sent: unknown,
): ContextEntry[] | undefined {
  const fromServer = parseContext(sent);
  if (fromServer) return fromServer;
  if (!previous) return undefined;
  return [...previous, { role: "user", content: question }, { role: "assistant", content: reply }];
}

// what a chat would send as its conversation with its next message, which is also
// what the Compact button asks the server to summarize
export function conversationOf(tab: Pick<SensAITab, "context" | "messages">): ContextEntry[] {
  return tab.context ?? tab.messages.slice(-HISTORY_LENGTH).map((m) => ({ role: m.role, content: m.content }));
}

// the latest question in a chat, which a reply answers
export function latestQuestion(messages: SensAIMessage[]): string {
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i]!;
    if (message.role === "user") return message.content;
  }
  return "";
}

// how full the context window is, as the chat shows it: a decimal below 10% so a short
// conversation does not read as nothing, whole percents above, and `~` before it when
// the window is a guess; nothing before SensAI has answered, when nothing was measured
export function contextLabel(usage: ContextUsage | undefined): string {
  if (!usage) return "";
  const percent = usage.fraction * 100;
  const shown = percent === 0 ? "0%" : percent < 10 ? `${percent.toFixed(1)}%` : `${Math.round(percent)}%`;
  return `Context ${usage.estimated ? "~" : ""}${shown}`;
}

// the saved chat history, with a timestamp filled in for any message that has
// none; null when nothing is saved or what is saved cannot be read
export function loadMessages(): SensAIMessage[] | null {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored) {
      const parsed = JSON.parse(stored) as SensAIMessage[];
      return parsed.map((m) => ({ ...m, ts: m.ts ?? Date.now() }));
    }
  } catch {
    /* ignore */
  }
  return null;
}

// "Chat N", one more than the largest number in use, so a new chat never takes
// the name of one that is open
export function defaultTabTitle(tabs: SensAITab[]): string {
  const used = tabs.map((t) => Number(/^Chat (\d+)$/.exec(t.title)?.[1] ?? 0));
  return `Chat ${Math.max(0, ...used) + 1}`;
}

export function blankTab(tabs: SensAITab[]): SensAITab {
  return {
    id: newTabId(),
    title: defaultTabTitle(tabs),
    messages: [],
    autoTitled: true,
  };
}

// the start of a message as a tab title: one line, cut with an ellipsis
export function titleFromMessage(message: string): string {
  const flat = message.replace(/\s+/g, " ").trim();
  return flat.length > TITLE_LENGTH
    ? `${flat.slice(0, TITLE_LENGTH - 1).trimEnd()}\u2026`
    : flat;
}

// the saved chats and which one was open, with a timestamp filled in for any
// message that has none. the history from before tabs becomes the first chat,
// and a first visit gets one empty chat, so there is always one to type in
export function loadSensAITabs(): { tabs: SensAITab[]; activeId: string } {
  const { tabs, activeId } = loadTabsFromStorage<SensAITab>(
    TABS_KEY,
    ACTIVE_TAB_KEY,
    () => {
      const tab = blankTab([]);
      tab.messages = loadMessages() ?? [];
      return { tabs: [tab], activeId: tab.id };
    },
  );
  return { tabs: normalizeTabs(tabs), activeId };
}

// saved chats with what an older or damaged save may lack filled in: a title, a list
// of messages, and a time on each message, with a conversation that cannot be read dropped
export function normalizeTabs(tabs: SensAITab[]): SensAITab[] {
  return tabs.map((t) => ({
    ...t,
    title: typeof t.title === "string" ? t.title : "Chat",
    messages: (Array.isArray(t.messages) ? t.messages : []).map((m) => ({
      ...m,
      ts: m.ts ?? Date.now(),
    })),
    // a damaged conversation is dropped, and the chat sends its messages again
    context: parseContext(t.context) ?? undefined,
    contextUsage: parseContextUsage(t.contextUsage) ?? undefined,
  }));
}

// the chats as the last browser tab to save them left them, or null when none are
// saved or they cannot be read. unlike `loadSensAITabs` it never makes up an empty
// chat, so a cleared or damaged save is not mistaken for the other tab's chats
export function readSavedTabs(): SensAITab[] | null {
  try {
    const raw = localStorage.getItem(TABS_KEY);
    if (!raw) return null;
    const tabs = JSON.parse(raw) as unknown;
    if (!Array.isArray(tabs)) return null;
    const usable = (tabs as SensAITab[]).filter(
      (t) => typeof t?.id === "string",
    );
    return usable.length > 0 ? normalizeTabs(usable) : null;
  } catch {
    return null;
  }
}

// the chats this browser tab should hold once another browser tab has saved its own: the
// saved list, in the saved order, with
// - a chat this tab has no copy of (the other tab started it) as it was saved
// - a chat this tab has (`current`) taking the saved title and messages, which are the
//   newest, but keeping what belongs to this tab alone: the text typed in it and not
//   sent, where its list was scrolled, and whether it is unread
// - a chat this tab is in the middle of (`inProgress`: its request is running or waiting)
//   left exactly as it is, the same object, since the reply being streamed into it
//   would otherwise land in a copy nobody shows. one the other tab closed stays too, at the end
// - a chat the other tab closed gone
// `changed` is false when that is the list this tab already has, object for object, so
// nothing has to be reassigned
export function mergeSavedTabs(
  current: SensAITab[],
  saved: SensAITab[],
  inProgress: (id: string) => boolean,
): { tabs: SensAITab[]; changed: boolean } {
  const mine = new Map(current.map((t) => [t.id, t]));
  const tabs: SensAITab[] = [];
  for (const theirs of saved) {
    const own = mine.get(theirs.id);
    if (!own) {
      tabs.push(theirs);
    } else if (inProgress(own.id)) {
      tabs.push(own);
    } else if (
      own.title === theirs.title &&
      own.autoTitled === theirs.autoTitled &&
      JSON.stringify(own.messages) === JSON.stringify(theirs.messages) &&
      JSON.stringify(own.context) === JSON.stringify(theirs.context) &&
      JSON.stringify(own.contextUsage) === JSON.stringify(theirs.contextUsage)
    ) {
      tabs.push(own);
    } else {
      // the conversation goes with the messages it was made from
      tabs.push({
        ...own,
        title: theirs.title,
        autoTitled: theirs.autoTitled,
        job: theirs.job,
        messages: theirs.messages,
        context: theirs.context,
        contextUsage: theirs.contextUsage,
      });
    }
  }
  for (const own of current) {
    if (inProgress(own.id) && !tabs.some((t) => t.id === own.id)) tabs.push(own);
  }
  const changed =
    tabs.length !== current.length || tabs.some((t, i) => t !== current[i]);
  return { tabs, changed };
}

// the old single history is dropped once the chats are saved, so it cannot
// come back as a second copy if the saved chats are ever lost
export function saveSensAITabs(tabs: SensAITab[], activeId: string): void {
  persistTabsToStorage(TABS_KEY, ACTIVE_TAB_KEY, tabs, activeId);
  try {
    if (localStorage.getItem(TABS_KEY) !== null) localStorage.removeItem(STORAGE_KEY);
  } catch {
    /* ignore */
  }
}

// whether the window was pinned open last time, so the choice survives going
// to another page; `fallback` when nothing is saved or storage cannot be read
export function loadPinned(fallback = false): boolean {
  return loadFlag(PINNED_KEY, fallback);
}

export function savePinned(pinned: boolean): void {
  saveFlag(PINNED_KEY, pinned);
}

// whether the window was open last time, so it is as it was left when a page is
// loaded or another page is opened; `fallback` when nothing is saved or storage
// cannot be read
export function loadOpen(fallback = false): boolean {
  return loadFlag(OPEN_KEY, fallback);
}

export function saveOpen(open: boolean): void {
  saveFlag(OPEN_KEY, open);
}

// the chat history file: the export time and each message with its time,
// sender, text and, when it has them, its error flag, route, model, plot
// update and tool calls
export function historyExport(messages: SensAIMessage[], now: Date): object {
  return {
    exported_at: now.toISOString(),
    messages: messages.map((m) => {
      const entry: Record<string, unknown> = {
        timestamp: new Date(m.ts).toISOString(),
        sender: m.role === "user" ? "user" : "sensai",
        message: m.content,
      };
      if (m.error) entry["error"] = true;
      if (m.stopped) entry["stopped"] = true;
      if (m.routed_to) entry["routed_to"] = m.routed_to;
      if (m.model) entry["model"] = m.model;
      if (m.plot_config_update !== undefined)
        entry["plot_config_update"] = m.plot_config_update;
      if (m.lab_update) entry["lab_update"] = m.lab_update;
      if (m.lab_moves?.length) entry["lab_moves"] = m.lab_moves;
      if (m.tool_calls?.length) entry["tool_calls"] = m.tool_calls;
      return entry;
    }),
  };
}

// every chat in one file: the export time and, for each chat, its title and
// its messages as historyExport writes them
export function tabsExport(tabs: SensAITab[], now: Date): object {
  return {
    exported_at: now.toISOString(),
    tabs: tabs.map((t) => ({
      title: t.title,
      messages: (historyExport(t.messages, now) as { messages: object[] }).messages,
    })),
  };
}

export function historyFileName(now: Date): string {
  return `sensai-chat-${now.toISOString().slice(0, 10)}.json`;
}

// the enabled flag in a "mojo-settings-saved" event, when it carries one
export function enabledFromSettings(detail: {
  sensai?: { enabled?: boolean };
} | null | undefined): boolean | undefined {
  const next = detail?.sensai?.enabled;
  return typeof next === "boolean" ? next : undefined;
}

// within thirty pixels of the end counts as scrolled to the bottom
export function isAtBottom(
  scrollHeight: number,
  scrollTop: number,
  clientHeight: number,
): boolean {
  return scrollHeight - scrollTop - clientHeight < 30;
}

// how far to scroll the message list so something's top edge is at the top of
// the list: its distance below the list's top edge, plus how far the list is
// already scrolled. the browser stops at the end of the list, so something with
// little below it ends up lower than the top
export function promptScrollTop(listTop: number, listScrollTop: number, promptTop: number): number {
  return Math.max(0, promptTop - listTop + listScrollTop);
}

// whether the list should go on keeping up with a running request after it was last at
// `lastTop` and is now as `list` says. its very end always counts, however it got there
// (contents that shrink put it there too), and so does scrolling down to near it. moving
// up and away from the end is the user going to read something, which ends it. contents
// that grow move nothing, so they change nothing
export function keepsFollowing(
  following: boolean,
  lastTop: number,
  list: { scrollHeight: number; scrollTop: number; clientHeight: number },
): boolean {
  if (list.scrollHeight - list.scrollTop - list.clientHeight <= 1) return true;
  if (list.scrollTop < lastTop) return false;
  if (list.scrollTop > lastTop && isAtBottom(list.scrollHeight, list.scrollTop, list.clientHeight)) return true;
  return following;
}

// whether the list has gone on past the start of the reply being written, which only the
// user can have done. a pixel is allowed for the browser rounding a position
export function isPastReplyStart(scrollTop: number, replyStart: number): boolean {
  return scrollTop > replyStart + 1;
}

// where a list that is keeping up goes: its end. while a reply is being written it stops
// where the start of the reply reaches the top (`replyStart`), so a long one is read from
// its start, unless the user has gone on past that
export function followTop(scrollTop: number, end: number, replyStart: number | null): number {
  if (replyStart === null || isPastReplyStart(scrollTop, replyStart)) return end;
  return Math.min(end, replyStart);
}

// a question and the answer to it. a chat is shown as one of these after another
// so that a question can stick to the top of the list while its own answer is
// read and be pushed off by the next question, which `position: sticky` does
// within the box that holds the question and its answer. `start` is the place
// of its first message in the chat, and `last` marks the final one, which also
// holds what is shown while a request runs
export interface Exchange {
  start: number;
  messages: SensAIMessage[];
  last: boolean;
}

// each message from the user begins an exchange. a reply with no question before
// it (a chat that begins with one) is an exchange of its own
export function groupExchanges(messages: SensAIMessage[]): Exchange[] {
  const groups: Exchange[] = [];
  messages.forEach((message, i) => {
    const current = groups[groups.length - 1];
    if (message.role === "user" || !current) {
      groups.push({ start: i, messages: [message], last: false });
    } else {
      current.messages.push(message);
    }
  });
  const final = groups[groups.length - 1];
  if (final) final.last = true;
  return groups;
}

// how long a bubble takes to open or close, as long as its transition (the
// class that sets it is `duration-300`), plus a little to be sure it is over
export const BUBBLE_MS = 300;
export const BUBBLE_SETTLE_MS = BUBBLE_MS + 50;

const COLLAPSED_HEIGHT = "3.5rem";
const FADE =
  "-webkit-mask-image: linear-gradient(to bottom, black 65%, transparent 100%); mask-image: linear-gradient(to bottom, black 65%, transparent 100%)";

// the style of a bubble that can open and close. a single line has none. closed
// it is a short, faded height; open it has no limit. while it is changing it is
// the height of the whole bubble, in pixels, on the open side too: a change to
// or from `none` cannot animate, and one to or from a huge height only seems to
// start moving at the very end, which is why opening used to look instant while
// closing took its time. `settled` is whether the change is over
export function bubbleStyle(state: {
  single: boolean;
  open: boolean;
  settled: boolean;
  fullHeight: number;
}): string {
  if (state.single) return "";
  if (!state.open) return `max-height: ${COLLAPSED_HEIGHT}; ${FADE}`;
  if (state.settled || state.fullHeight <= 0) return "max-height: none";
  return `max-height: ${state.fullHeight}px`;
}

// the height of a bubble's whole content, borders included, even while it is
// clipped to less
export function fullBubbleHeight(el: {
  scrollHeight: number;
  offsetHeight: number;
  clientHeight: number;
}): number {
  return el.scrollHeight + (el.offsetHeight - el.clientHeight);
}

// the composer grows with its text up to six lines, then scrolls
export function composerSize(
  scrollHeight: number,
  lineHeightText: string,
): { height: string; overflowY: "hidden" | "auto" } {
  const lineHeight = Number.parseInt(lineHeightText, 10) || 20;
  const maxHeight = lineHeight * 6;
  return scrollHeight > maxHeight
    ? { height: maxHeight + "px", overflowY: "auto" }
    : { height: scrollHeight + "px", overflowY: "hidden" };
}

// the position of the latest message the user sent, -1 if they have sent none
export function lastUserIndex(messages: SensAIMessage[]): number {
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i]!.role === "user") return i;
  }
  return -1;
}

// a message of two lines or fewer is shown whole; a longer assistant message
// starts open, and so does a longer user message when it is the latest one
// they sent (the one the reply is about), while earlier ones start collapsed
export function messageLayout(
  role: string,
  scrollHeight: number,
  lineHeightText: string,
  isLastUser = false,
): { single: boolean; open: boolean } {
  const lh = Number.parseFloat(lineHeightText) || 22;
  const single = scrollHeight <= Math.ceil(lh * 2.5);
  return { single, open: single || role !== "user" || isLastUser };
}
