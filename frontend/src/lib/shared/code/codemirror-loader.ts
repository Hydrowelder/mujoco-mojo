// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// CodeMirror, fetched the first time an editor is shown and not with the page: it is one of the largest libraries the
// Dojo uses, and only a SensAI reply with code, the trial viewer's JSON editor and a signal's metadata viewer need it.
// a module that imports a value from ./codemirror directly puts it back into every page that loads that module

import { fetchedOnce } from "../loading/fetched-once";

export const loadCodeMirror = fetchedOnce(() => import("./codemirror"));
