// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the SensAI chats the Dojo keeps in the user's data folder (routers/sensai_chats.py). the server writes the
// messages as it answers them, so this only reads chats and says what the user did with one. they are the user's
// and not a job's, so any job can continue one

import type { LabUpdate } from "./lab";
import { parseContextUsage, withTimes, type ContextUsage, type SensAIMessage } from "./chat";

export const CHATS_URL = "/sensai/chats";

// the BroadcastChannel on which a browser tab says which chat it changed, for the others to read it again
export const CHANGES_CHANNEL = "sensai-chats";

export interface ChatSummary {
  id: string;
  title: string;
  // the workdir of the job its latest question was asked about
  job: string;
  // when it was last changed, in milliseconds since the epoch
  updated: number;
  messages: number;
}

// one page of the list of chats, and what to ask for the next with (null when there are no more)
export interface ChatPage {
  chats: ChatSummary[];
  older: string | null;
}

export interface SavedChat {
  title: string;
  autoTitled: boolean;
  // the messages that were asked for, not always the whole chat
  messages: SensAIMessage[];
  // whether the chat has messages from before these
  older: boolean;
  contextUsage: ContextUsage | undefined;
}

// which messages of a chat to read: those before a number, or every one from a number on. with neither, the latest
export interface MessageRange {
  before?: number | undefined;
  since?: number | undefined;
}

// a chat as read: "gone" when there is none, null when it could not be had
export type ChatRead = SavedChat | "gone" | null;

// what the browser did with a reply, which is only known once the reply is written
export interface ReplyMark {
  lab_update?: LabUpdate;
  moves_done?: number[];
}

// whether two readings of a chat show the same: times and key order differ between the page's copy and the server's
export function sameChat(a: Pick<SavedChat, "messages">, b: Pick<SavedChat, "messages">): boolean {
  const shown = (messages: SensAIMessage[]) =>
    JSON.stringify(
      messages.map((m) => [m.role, m.content, m.lab_update?.tab_id ?? null, (m.lab_moves ?? []).map((move) => !!move.done)]),
    );
  return shown(a.messages) === shown(b.messages);
}

export function chatFiles() {
  // one write at a time, so an older one cannot land after a newer one
  let writes: Promise<boolean> = Promise.resolve(true);

  const url = (id: string) => `${CHATS_URL}/${encodeURIComponent(id)}`;

  const write = (path: string, method: string, body?: object): Promise<boolean> => {
    const init: RequestInit = body
      ? { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
      : { method };
    writes = writes
      .then(() => fetch(path, init))
      .then((response) => response.ok)
      .catch(() => false);
    return writes;
  };

  return {
    async list(before: string | null = null): Promise<ChatPage | null> {
      try {
        const response = await fetch(before === null ? CHATS_URL : `${CHATS_URL}?before=${encodeURIComponent(before)}`);
        if (!response.ok) return null;
        return (await response.json()) as ChatPage;
      } catch {
        return null;
      }
    },

    async read(id: string, range: MessageRange = {}): Promise<ChatRead> {
      try {
        const query = new URLSearchParams(
          Object.entries(range).flatMap(([name, value]) => (value === undefined ? [] : [[name, String(value)]])),
        ).toString();
        const response = await fetch(query ? `${url(id)}?${query}` : url(id));
        if (response.status === 404) return "gone";
        if (!response.ok) return null;
        const saved = (await response.json()) as Partial<SavedChat>;
        return {
          title: saved.title ?? "Chat",
          autoTitled: saved.autoTitled !== false,
          messages: withTimes(saved.messages),
          older: saved.older === true,
          contextUsage: parseContextUsage(saved.contextUsage) ?? undefined,
        };
      } catch {
        return null;
      }
    },

    rename(id: string, title: string): Promise<boolean> {
      return write(url(id), "PATCH", { title });
    },

    mark(id: string, number: number, done: ReplyMark): Promise<boolean> {
      return write(`${url(id)}/marks`, "POST", { number, ...done });
    },

    remove(id: string): Promise<boolean> {
      return write(url(id), "DELETE");
    },
  };
}

export type ChatFiles = ReturnType<typeof chatFiles>;

// a job as the list of closed chats names it: the last folder of its path
export function jobName(workdir: string): string {
  return workdir.split(/[\\/]/).filter(Boolean).pop() ?? "";
}
