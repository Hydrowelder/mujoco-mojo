// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// @vitest-environment happy-dom
import { describe, expect, it } from "vitest";

import { renderNote } from "./note-text";

const TABLE = "| a | b |\n| --- | --- |\n| 1 | 2 |\n";

describe("a note's words", () => {
  it("are rendered as a reply's markdown is, a line end kept and a table made the Dojo's", () => {
    const body = document.createElement("div");

    renderNote(body, `first\nsecond\n\n${TABLE}`);

    expect(body.querySelector("p br")).not.toBeNull();
    expect(body.querySelector(".data-table-frame > table.data-table .col-handle")).not.toBeNull();
  });
});
