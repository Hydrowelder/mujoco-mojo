// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the table of contents' own width, which lib/shell/sidebar-width.ts keeps for any docked sidebar

import {
  KEY_STEP,
  TOC_WIDTH,
  applyWidth as apply,
  clampWidth as clamp,
  loadWidth as load,
  saveWidth as save,
  widthAfterDrag as afterDrag,
} from "./sidebar-width";

export { KEY_STEP };

export const WIDTH_KEY = TOC_WIDTH.key;
export const WIDTH_VARIABLE = TOC_WIDTH.variable;
export const MIN_WIDTH = TOC_WIDTH.min;
export const MAX_WIDTH = TOC_WIDTH.max;

export const clampWidth = (px: number, viewport: number): number => clamp(TOC_WIDTH, px, viewport);

export const widthAfterDrag = (startWidth: number, startX: number, x: number, viewport: number): number =>
  afterDrag(TOC_WIDTH, startWidth, startX, x, viewport);

export const loadWidth = (): number | null => load(TOC_WIDTH);

export const saveWidth = (px: number | null): void => save(TOC_WIDTH, px);

export const applyWidth = (px: number | null): void => apply(TOC_WIDTH, px);
