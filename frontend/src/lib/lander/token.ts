// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// the theme's colors, each looked up once: themeColor() reads a pixel back every call, too slow for every frame

import { themeColor } from "../shell/theme-colors";

const found = new Map<string, string>();

export function token(name: string): string {
  // by the page's classes too, which are what switch its theme
  const key = `${document.documentElement.className} ${name}`;
  let color = found.get(key);
  if (color === undefined) found.set(key, (color = themeColor(name)));
  return color;
}
