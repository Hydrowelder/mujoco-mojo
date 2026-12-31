// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// copying a lab as Python (dojo/lab_script.py): what the request is and what the toolbar says about it

export const NEEDS_NAME_TIP = "Save the lab with a name first, since its signals are named after it";

export const COPY_TIP = "Copy the lab as Python that adds its signals to a trial's data";

// the request for the script of the lab named `name`; the body is the graph on the canvas
export function labScriptUrl(name: string): string {
  return `/mosaic/api/lab-script?name=${encodeURIComponent(name)}`;
}

// what the button's tooltip says: why it is off, or what it does
export function copyScriptTip(name: string): string {
  return name.trim() ? COPY_TIP : NEEDS_NAME_TIP;
}

// the reason a refusal gives, as the server's detail, else its status text
export function refusalMessage(body: unknown, statusText: string): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  return typeof detail === "string" && detail ? detail : statusText;
}
