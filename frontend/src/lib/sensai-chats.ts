// the SensAI chats as files in the user's data folder (routers/sensai_chats.py). the browser's storage stays the
// working copy; this sends each change to the files and takes the chats back when a page loads. they are the user's
// and not a job's, so any job can continue one

import { MAX_TABS, blankTab, normalizeTabs, type SensAITab } from "./sensai";

export const CHATS_URL = "/sensai/chats";

export interface ChatSummary {
  id: string;
  title: string;
  open: boolean;
  // the workdir of the job its latest question was asked about
  job: string;
  // when it was last changed, in milliseconds since the epoch
  updated: number;
  messages: number;
}

// what of a chat is saved. the unsent text, the scroll place and the unread mark are one browser's own
export function chatRecord(tab: SensAITab, open: boolean) {
  return {
    title: tab.title,
    autoTitled: tab.autoTitled !== false,
    open,
    job: tab.job,
    messages: tab.messages,
    context: tab.context,
    contextUsage: tab.contextUsage,
  };
}

export function chatFiles() {
  // what each file holds, so that only a change is sent
  const sent = new Map<string, string>();
  // one write at a time, so an older one cannot land after a newer one
  let writes: Promise<void> = Promise.resolve();
  // nothing is written until the saved chats have been read, which would otherwise write over them
  let ready = false;

  const url = (id: string) => `${CHATS_URL}/${encodeURIComponent(id)}`;

  const write = (id: string, init: RequestInit): Promise<void> => {
    writes = writes
      .then(() => fetch(url(id), init))
      .then((response) => {
        if (!response.ok) throw new Error(`${response.status}`);
      })
      // tried again with the next change
      .catch(() => {
        sent.delete(id);
      });
    return writes;
  };

  const list = async (): Promise<ChatSummary[] | null> => {
    try {
      const response = await fetch(CHATS_URL);
      if (!response.ok) return null;
      return ((await response.json()) as { chats: ChatSummary[] }).chats;
    } catch {
      return null;
    }
  };

  const read = async (id: string): Promise<SensAITab | null> => {
    try {
      const response = await fetch(url(id));
      if (!response.ok) return null;
      const { open, ...saved } = (await response.json()) as Omit<SensAITab, "id"> & { open: boolean };
      const tab = normalizeTabs([{ ...saved, id }])[0]!;
      sent.set(id, JSON.stringify(chatRecord(tab, open)));
      return tab;
    } catch {
      return null;
    }
  };

  return {
    list,
    read,

    // the chats left open, and the ids of all the saved ones. null when they cannot be listed
    async start(): Promise<{ open: SensAITab[]; ids: Set<string> } | null> {
      const chats = await list();
      if (!chats) return null;
      const ids = new Set(chats.map((c) => c.id));
      const open: SensAITab[] = [];
      for (const chat of chats.filter((c) => c.open)) {
        const tab = await read(chat.id);
        // one that cannot be read is treated as not there, so a copy in the browser is kept
        if (tab) open.push(tab);
        else ids.delete(chat.id);
      }
      ready = true;
      return { open, ids };
    },

    // a chat nothing was said in is not worth a file
    save(tab: SensAITab, open = true): Promise<void> {
      if (!ready || tab.messages.length === 0) return writes;
      const body = JSON.stringify(chatRecord(tab, open));
      if (sent.get(tab.id) === body) return writes;
      sent.set(tab.id, body);
      return write(tab.id, { method: "PUT", headers: { "Content-Type": "application/json" }, body });
    },

    remove(id: string): Promise<void> {
      sent.delete(id);
      return write(id, { method: "DELETE" });
    },
  };
}

export type ChatFiles = ReturnType<typeof chatFiles>;

// whether the two hold the same chat. the record is compared part by part, since the server writes it in its own order
function sameRecord(a: SensAITab, b: SensAITab): boolean {
  const one = chatRecord(a, true);
  const other = chatRecord(b, true);
  return (
    one.title === other.title &&
    one.autoTitled === other.autoTitled &&
    (one.job ?? "") === (other.job ?? "") &&
    JSON.stringify([one.messages, one.context, one.contextUsage]) ===
      JSON.stringify([other.messages, other.context, other.contextUsage])
  );
}

// the chats to show once the saved ones are read: the browser's (`local`) in their order, brought up to date from the
// files, then the ones only the files have, oldest first. one whose file is closed goes, and one with no file stays,
// since it may not have been saved yet. a browser with nothing but an empty chat takes the saved ones in its place. a
// chat its file does not change is the same object, so that the page does not draw its messages again
export function restoreTabs(
  local: SensAITab[],
  open: SensAITab[],
  ids: Set<string>,
  inProgress: (id: string) => boolean,
): SensAITab[] {
  const fresh = local.length === 1 && local[0]!.messages.length === 0 && !local[0]!.draft;
  const stored = new Map(open.map((t) => [t.id, t]));
  const kept = (fresh && open.length > 0 ? [] : local).flatMap((own) => {
    if (inProgress(own.id)) return [own];
    const theirs = stored.get(own.id);
    if (!theirs) return ids.has(own.id) ? [] : [own];
    if (sameRecord(own, theirs)) return [own];
    const { title, autoTitled, job, messages, context, contextUsage } = theirs;
    return [{ ...own, title, autoTitled, job, messages, context, contextUsage }];
  });
  const have = new Set(kept.map((t) => t.id));
  const added = open.filter((t) => !have.has(t.id)).sort((a, b) => (a.messages[0]?.ts ?? 0) - (b.messages[0]?.ts ?? 0));
  const tabs = [...kept, ...added].slice(-MAX_TABS);
  return tabs.length > 0 ? tabs : [blankTab([])];
}

// a job as the list of closed chats names it: the last folder of its path
export function jobName(workdir: string): string {
  return workdir.split(/[\\/]/).filter(Boolean).pop() ?? "";
}
