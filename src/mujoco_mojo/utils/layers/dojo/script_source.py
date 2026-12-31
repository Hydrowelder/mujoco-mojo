# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Writing Python source for the scripts that the Dojo hands out: the Trendify script of a plot and the script of a Signal Lab."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

__all__ = ["LINE_WIDTH", "literal", "nest"]

# the longest line that is written on one line, which is where the formatter would break it
LINE_WIDTH = 88


def literal(value: Any) -> str:
    """`value` as Python source, with the double quotes the rest of Mojo's code is written in."""
    if isinstance(value, str):
        # math reads better raw, where a raw string can hold it
        if (
            "\\" in value
            and '"' not in value
            and value.isprintable()
            and not value.endswith("\\")
        ):
            return f'r"{value}"'
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, tuple):
        trailing = "," if len(value) == 1 else ""
        return f"({', '.join(literal(v) for v in value)}{trailing})"
    if isinstance(value, list):
        return f"[{', '.join(literal(v) for v in value)}]"
    if isinstance(value, dict):
        return (
            "{"
            + ", ".join(f"{literal(k)}: {literal(v)}" for k, v in value.items())
            + "}"
        )
    return repr(value)


def nest(
    name: str, args: Sequence[str], indent: int, prefix: str = "", suffix: str = ","
) -> str:
    """`name(args)` on one line when it fits at `indent` after `prefix`, else with one argument to a line."""
    flat = f"{name}({', '.join(args)})"
    if (
        "\n" not in flat
        and indent + len(prefix) + len(flat) + len(suffix) <= LINE_WIDTH
    ):
        return flat
    pad = " " * (indent + 4)
    inner = "".join(f"{pad}{arg},\n" for arg in args)
    return f"{name}(\n{inner}{' ' * indent})"
