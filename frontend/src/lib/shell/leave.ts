// going to another page from a script. it is announced first, so that a quick tour can ask before it is left
// (lib/sensai/tour.ts, which catches a press on a link itself)

export const LEAVING_EVENT = "mojo:leaving";

export function goTo(url: string): void {
  // cancelled by whoever takes the leaving over
  if (window.dispatchEvent(new CustomEvent(LEAVING_EVENT, { detail: url, cancelable: true }))) window.location.href = url;
}
