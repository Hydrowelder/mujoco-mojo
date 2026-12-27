// a Signal Lab note's words, rendered as SensAI's replies are

import { renderMarkdown } from "./markdown";
import { hydrateMarkdown } from "./markdown-view";
import { headingName } from "./table-columns";

// a note's words into `body`, as the canvas and the editor's preview both show them
export function renderNote(body: HTMLElement, text: string): void {
  body.innerHTML = renderMarkdown(text, { breaks: true });
  // whatever draws the note watches its size, so nothing has to be told of what grows later
  hydrateMarkdown(body, () => {}, headingName);
}
