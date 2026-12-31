# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""One line of math over named signals, for the Signal Lab's Expression node.

The text is parsed with `ast` and only the syntax handled here is walked, so none of it is ever run as Python: a lab can come from anyone.
"""

from __future__ import annotations

import ast
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl

from .calculus import values_of

__all__ = [
    "CONSTANTS",
    "INPUT_NAMES",
    "TIME_NAME",
    "ExpressionError",
    "check_labels",
    "evaluate",
    "input_slots",
    "names",
    "parse",
    "unknown_name",
]

INPUT_NAMES = tuple("abcdfghijklmnopqrsuvwxyz")
"""What a node's inputs are called, in order. `e` and `t` are taken."""

TIME_NAME = "t"
"""The trial's time."""

CONSTANTS = {"pi": np.pi, "e": np.e}

_MAX_LENGTH = 300
"""Longer text could nest deeper than the walk can follow."""


class ExpressionError(ValueError):
    """Why an expression cannot be worked out, in words for the person who wrote it."""


def _round(x: Any) -> Any:
    # halves go up, as in the number boxes
    return np.floor(x + 0.5)


def _largest(*values: Any) -> Any:
    return np.maximum.reduce(np.broadcast_arrays(*values))


def _smallest(*values: Any) -> Any:
    return np.minimum.reduce(np.broadcast_arrays(*values))


# each function with how many arguments it takes, None for any number from one
_FUNCTIONS: dict[str, tuple[Callable[..., Any], int | None]] = {
    "sin": (np.sin, 1),
    "cos": (np.cos, 1),
    "tan": (np.tan, 1),
    "asin": (np.arcsin, 1),
    "acos": (np.arccos, 1),
    "atan": (np.arctan, 1),
    "atan2": (np.arctan2, 2),
    "sqrt": (np.sqrt, 1),
    "cbrt": (np.cbrt, 1),
    "log": (np.log, 1),
    "log2": (np.log2, 1),
    "log10": (np.log10, 1),
    "exp": (np.exp, 1),
    "pow": (np.power, 2),
    "abs": (np.abs, 1),
    "floor": (np.floor, 1),
    "ceil": (np.ceil, 1),
    "round": (_round, 1),
    "sign": (np.sign, 1),
    "max": (_largest, None),
    "min": (_smallest, None),
}

_BINARY: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: np.divide,
    # the sign follows the dividend, as in the number boxes
    ast.Mod: np.fmod,
    ast.Pow: np.power,
}

_COMPARE: dict[type[ast.cmpop], Callable[[Any, Any], Any]] = {
    ast.Lt: np.less,
    ast.LtE: np.less_equal,
    ast.Gt: np.greater,
    ast.GtE: np.greater_equal,
    ast.Eq: np.equal,
    ast.NotEq: np.not_equal,
}


def _check(node: ast.expr) -> None:
    """Refuses any syntax the walk does not handle."""
    match node:
        case ast.Constant(value=int() | float() as value) if not isinstance(
            value, bool
        ):
            try:
                float(value)
            except OverflowError:
                raise ExpressionError("A number in it is too large.") from None
        case ast.Name():
            pass
        case ast.UnaryOp(op=ast.UAdd() | ast.USub(), operand=operand):
            _check(operand)
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
            _check(left)
            _check(right)
        case ast.Compare(left=left, ops=[op], comparators=[right]) if (
            type(op) in _COMPARE
        ):
            _check(left)
            _check(right)
        case ast.Compare(ops=[_, _, *_]):
            raise ExpressionError("Compare two things at a time.")
        case ast.Call(func=ast.Name(id=name), args=args, keywords=[]):
            if name not in _FUNCTIONS:
                raise ExpressionError(f'There is no function "{name}".')
            count = _FUNCTIONS[name][1]
            if (count is None and not args) or (
                count is not None and len(args) != count
            ):
                wanted = "at least 1" if count is None else str(count)
                raise ExpressionError(f"{name} takes {wanted} values, not {len(args)}.")
            for arg in args:
                _check(arg)
        case _:
            raise ExpressionError(
                "It can only use numbers, inputs, + - * / % ^, comparisons, parentheses and functions."
            )


def parse(text: str) -> ast.expr:
    """The syntax tree of an expression. `^` is a power, as `**` is."""
    text = text.strip()
    if not text:
        raise ExpressionError("It is empty.")
    if len(text) > _MAX_LENGTH:
        raise ExpressionError(f"It is longer than {_MAX_LENGTH} characters.")
    try:
        # python's `^` binds more loosely than `+`, so it is rewritten before parsing
        tree = ast.parse(text.replace("^", "**"), mode="eval").body
    except (SyntaxError, ValueError):
        raise ExpressionError(f'"{text}" could not be read.') from None
    _check(tree)
    return tree


def names(tree: ast.expr) -> set[str]:
    """The inputs, and time, that an expression reads."""
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name)
        and id(node) not in called
        and node.id not in CONSTANTS
    }


def _as_name(label: object) -> str:
    # the parser normalizes the names it reads this way, so the micro sign matches
    return unicodedata.normalize("NFKC", str(label or "").strip())


def input_slots(labels: Sequence[object]) -> dict[str, int]:
    """The slot behind each name an expression can call an input, given the label of each of the node's inputs, None for one that was never renamed.

    Every input has its letter. A renamed input has its label too, unless the label is `t`, `pi`, `e`, a letter inputs go by or the label of another input.

    Returns:
        The slots, by name.

    """
    slots = {letter: slot for slot, letter in enumerate(INPUT_NAMES[: len(labels)])}
    renamed = [_as_name(label) for label in labels[: len(INPUT_NAMES)]]
    counts = Counter(renamed)
    for slot, name in enumerate(renamed):
        if (
            name.isidentifier()
            and counts[name] == 1
            and name not in CONSTANTS
            and name != TIME_NAME
            and name not in INPUT_NAMES
        ):
            slots[name] = slot
    return slots


def check_labels(tree: ast.expr, labels: Sequence[object]) -> None:
    """Raises when the expression reads a name that an input is renamed to but does not go by, so it would mean something else."""
    slots = input_slots(labels)
    renamed = [_as_name(label) for label in labels]
    read = names(tree) | {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id in CONSTANTS
    }
    for name in sorted(read):
        for slot, label in enumerate(renamed):
            if label != name or slots.get(name) == slot:
                continue
            if name == TIME_NAME:
                why = "is the time"
            elif name in CONSTANTS:
                why = "is a number"
            elif name in INPUT_NAMES:
                why = "is the letter of another input"
            else:
                why = "another input is renamed to as well"
            raise ExpressionError(
                f'An input is renamed "{name}", which {why}. Give it another name.'
            )


def unknown_name(name: str) -> str:
    """What to say about a name that is no input."""
    return f'There is no "{name}". Inputs are named a, b, c, d, f and so on, or by the name you give one, and t is time.'


def _value(node: ast.expr, variables: Mapping[str, np.ndarray]) -> Any:
    match node:
        case ast.Constant(value=int() | float() as value):
            # a numpy float overflows to infinity, where a python int would grow without end
            return np.float64(value)
        case ast.Name(id=name):
            return CONSTANTS[name] if name in CONSTANTS else variables[name]
        case ast.UnaryOp(op=op, operand=operand):
            value = _value(operand, variables)
            return np.negative(value) if isinstance(op, ast.USub) else value
        case ast.BinOp(left=left, op=op, right=right):
            return _BINARY[type(op)](_value(left, variables), _value(right, variables))
        case ast.Compare(left=left, ops=[op], comparators=[right]):
            a, b = _value(left, variables), _value(right, variables)
            missing = np.isnan(a) | np.isnan(b)
            return np.where(missing, np.nan, _COMPARE[type(op)](a, b))
        case ast.Call(func=ast.Name(id=name), args=args):
            return _FUNCTIONS[name][0](*[_value(arg, variables) for arg in args])
    raise ExpressionError("It could not be worked out.")


def evaluate(
    tree: ast.expr, variables: Mapping[str, pl.Series], rows: int
) -> pl.Series:
    """The value of a parsed expression at each of `rows` samples.

    A sample is missing where any signal it reads is, or where the result is not a finite number. Every name it reads has to be in `variables`.

    Returns:
        The values.

    """
    read = {name: values_of(variables[name]) for name in names(tree)}
    with np.errstate(all="ignore"):
        result = np.broadcast_to(_value(tree, read), rows).astype(float)
    missing = ~np.isfinite(result)
    for values in read.values():
        missing |= np.isnan(values)
    return pl.Series(
        "expression", np.where(missing, np.nan, result), dtype=pl.Float64
    ).fill_nan(None)
