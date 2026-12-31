// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// where a library the Dojo does not ship is fetched from: the `dojo.cdn` setting base.html hands over, else the pinned
// address. the docs site's copy of GRAVITY has no settings

import { CDN } from "../../generated/cdn.generated";

export type CdnName = keyof typeof CDN;

export function cdnAddress(name: CdnName): string {
  return window.__mojoCdn?.[`${name}_url`] ?? CDN[name].url;
}
