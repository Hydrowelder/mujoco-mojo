# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Reading `--arg` and `--kwarg` values typed as text, shared by the command line and Reloaded's arguments pane."""

import ast
from collections.abc import Iterable
from typing import Any, Literal

__all__ = [
    "ValueKind",
    "ValueToken",
    "smart_parse",
    "split_keyword",
    "type_name",
    "value_tokens",
]

type ValueKind = Literal["string", "number", "atom", "punct", "other"]
"""What a piece of a value is, for coloring it: a string, a number, `True`, `False` or `None`, a bracket, comma or colon, or anything without a literal form."""

type ValueToken = tuple[str, ValueKind]
"""A piece of a value's `repr` and what it is."""

_BOOL_STRINGS = {"true": True, "false": False}

TUPLE_ITEMS_NAMED = 4
"""The longest tuple whose type names each item, as `tuple[float, float, float]`. A longer one is written `tuple[float, ...]`."""


def smart_parse(value: str) -> Any:
    """Converts a typed value to the Python value it reads as (int, float, bool, list, ...), or keeps it as the string it is when it is not a literal. `true` and `false` are matched case-insensitively, so `false` is a bool and not a (truthy) string; Python's `True` and `False` work too, and a quoted value such as `'false'` stays a string."""
    lowered = value.strip().lower()
    if lowered in _BOOL_STRINGS:
        return _BOOL_STRINGS[lowered]
    try:
        return ast.literal_eval(value)
    # what `literal_eval` documents raising for malformed input, such as `{[1]: 2}`, which is a TypeError
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return value


def split_keyword(text: str) -> tuple[str, Any]:
    """The name and the parsed value of a keyword argument written `name=value`. Raises `ValueError` when there is no `=` or no name before it."""
    name, equals, value = text.partition("=")
    name = name.strip()
    if not equals or not name:
        raise ValueError(f"'{text}' is not a keyword argument. Write it as name=value.")
    return name, smart_parse(value.strip())


def type_name(value: object) -> str:
    """The type `value` was read as, written as a type hint that names what a container holds, such as `list[int | float]` or `dict[str, bool]`."""
    match value:
        case None:
            return "None"
        case list() | set() | frozenset():
            kind = type(value).__name__
            return f"{kind}[{_union(value)}]" if value else kind
        case dict():
            if not value:
                return "dict"
            return f"dict[{_union(value.keys())}, {_union(value.values())}]"
        case tuple():
            if not value:
                return "tuple[()]"
            if len(value) > TUPLE_ITEMS_NAMED:
                return f"tuple[{_union(value)}, ...]"
            return f"tuple[{', '.join(type_name(item) for item in value)}]"
        case _:
            return type(value).__name__


def value_tokens(value: object) -> list[ValueToken]:
    """`repr(value)` cut into pieces, each with the kind of value it writes, so `{'kp': [1, 2.5]}` is a string, numbers, and the punctuation between them. A value whose pieces would not join back into its `repr`, such as a list subclass with a `repr` of its own, is one piece of kind `other`."""
    tokens: list[ValueToken] = []
    _add_tokens(value, tokens, set())
    if "".join(text for text, _ in tokens) != repr(value):
        return [(repr(value), "other")]
    return tokens


def _add_tokens(value: object, tokens: list[ValueToken], open_ids: set[int]) -> None:
    """Appends the pieces of `value` to `tokens`. `open_ids` are the containers being written, so one that holds itself ends rather than recursing forever (its pieces then fail `value_tokens`'s check)."""
    if id(value) in open_ids:
        tokens.append(("...", "other"))
        return
    match value:
        case bool() | None:
            tokens.append((repr(value), "atom"))
        case int() | float() | complex():
            tokens.append((repr(value), "number"))
        case str() | bytes():
            tokens.append((repr(value), "string"))
        case list() | tuple() | set() | dict() if type(value) in (
            list,
            tuple,
            set,
            dict,
        ):
            open_ids.add(id(value))
            _add_container_tokens(value, tokens, open_ids)
            open_ids.discard(id(value))
        case _:
            tokens.append((repr(value), "other"))


def _add_container_tokens(
    value: list[Any] | tuple[Any, ...] | set[Any] | dict[Any, Any],
    tokens: list[ValueToken],
    open_ids: set[int],
) -> None:
    if isinstance(value, set) and not value:
        tokens.append(("set()", "punct"))
        return
    if isinstance(value, list):
        opening, closing = "[", "]"
    elif isinstance(value, tuple):
        opening, closing = "(", ")"
    else:
        opening, closing = "{", "}"
    tokens.append((opening, "punct"))
    if isinstance(value, dict):
        for index, (key, item) in enumerate(value.items()):
            if index:
                tokens.append((", ", "punct"))
            _add_tokens(key, tokens, open_ids)
            tokens.append((": ", "punct"))
            _add_tokens(item, tokens, open_ids)
    else:
        for index, item in enumerate(value):
            if index:
                tokens.append((", ", "punct"))
            _add_tokens(item, tokens, open_ids)
        # a tuple of one is written with a comma, as in (1,)
        if isinstance(value, tuple) and len(value) == 1:
            tokens.append((",", "punct"))
    tokens.append((closing, "punct"))


def _union(values: Iterable[object]) -> str:
    """The types of `values` joined with `|`, each once, in the order they first appear."""
    return " | ".join(dict.fromkeys(type_name(item) for item in values))
