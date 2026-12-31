# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Arithmetic, comparison and statistics over whole signals, shared by the Signal Lab and the scripts written from its labs."""

from __future__ import annotations

import polars as pl

__all__ = ["ARITHMETIC", "COMPARISONS", "across", "arithmetic", "compare", "constant"]

COMPARISONS = ("gt", "gte", "lt", "lte", "eq", "neq")
"""The operators of `compare`."""

ARITHMETIC = ("add", "subtract", "multiply", "divide")
"""The operators of `arithmetic`."""


def constant(value: float, rows: int) -> pl.Series:
    """A signal that holds `value` at each of `rows` samples."""
    return pl.Series(name="const", values=[value] * rows, dtype=pl.Float64)


def compare(operator: str, a: pl.Series, b: pl.Series) -> pl.Series:
    """1 where `a` and `b` stand in the relation `operator` names, and 0 where they do not."""
    x, y = a.cast(pl.Float64), b.cast(pl.Float64)
    match operator:
        case "gt":
            held = x > y
        case "gte":
            held = x >= y
        case "lt":
            held = x < y
        case "lte":
            held = x <= y
        case "eq":
            held = x == y
        case "neq":
            held = x != y
        case _:
            raise ValueError(f'There is no comparison "{operator}".')
    return held.cast(pl.Float64)


def arithmetic(operator: str, a: pl.Series, b: pl.Series) -> pl.Series:
    """`a` and `b` added, subtracted, multiplied or divided, where a division by zero is a missing sample."""
    x, y = a.cast(pl.Float64), b.cast(pl.Float64)
    match operator:
        case "add":
            return x + y
        case "subtract":
            return x - y
        case "multiply":
            return x * y
        case "divide":
            both = pl.DataFrame({"_a": x, "_b": y})
            return both.select(
                pl.when(pl.col("_b") != 0)
                .then(pl.col("_a") / pl.col("_b"))
                .otherwise(None)
                .cast(pl.Float64)
            ).to_series()
        case _:
            raise ValueError(f'There is no arithmetic "{operator}".')


def across(statistic: str, signals: list[pl.Series]) -> pl.Series:
    """One statistic of several signals at each sample. A sample missing from any of them is missing from the result."""
    names = [f"_{i}" for i in range(len(signals))]
    frame = pl.DataFrame(
        [s.cast(pl.Float64).alias(n) for n, s in zip(names, signals, strict=True)]
    )
    values = pl.concat_list(names)
    match statistic:
        case "mean":
            result = values.list.mean()
        case "sum":
            result = values.list.sum()
        case "median":
            result = values.list.median()
        case "min":
            result = values.list.min()
        case "max":
            result = values.list.max()
        case "standard_deviation":
            result = values.list.std()
        case "norm":
            result = pl.sum_horizontal(pl.col(n).pow(2) for n in names).sqrt()
        case _:
            result = pl.col(names[0])
    missing = pl.any_horizontal(pl.col(n).is_null() for n in names)
    return frame.select(
        pl.when(missing).then(None).otherwise(result).alias("_s")
    ).to_series()
