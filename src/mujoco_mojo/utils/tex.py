# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The pieces of the formulas Mojo finds, written as TeX, which the Dojo typesets."""

from __future__ import annotations

from collections.abc import Sequence

__all__ = ["tex_name", "tex_number", "tex_sum"]

# what has a meaning of its own inside `\text`
_ESCAPES = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "$": r"\$",
        "&": r"\&",
        "#": r"\#",
        "%": r"\%",
        "_": r"\_",
        "^": r"\textasciicircum{}",
        "~": r"\textasciitilde{}",
    }
)


def tex_name(name: str) -> str:
    """A name, upright and as it is spelled."""
    return rf"\text{{{name.translate(_ESCAPES)}}}"


def tex_number(value: float) -> str:
    """A number to four significant figures, with a very large or small one as a power of ten."""
    written = f"{value:.4g}"
    if "e" not in written:
        return written
    digits, exponent = written.split("e")
    return rf"{digits} \times 10^{{{int(exponent)}}}"


def tex_sum(products: Sequence[tuple[float | None, str]]) -> list[str]:
    """A sum, as a piece of TeX for each of its products with the sign in front of it, so that a long one can be broken between them.

    Args:
        products: A coefficient, or `None` for none, and the TeX of what it multiplies, empty for a constant.

    Returns:
        The pieces.

    """
    pieces: list[str] = []
    for coefficient, body in products:
        negative = coefficient is not None and coefficient < 0
        factors = [] if coefficient is None else [tex_number(abs(coefficient))]
        if body:
            factors.append(body)
        written = r" \cdot ".join(factors)
        if pieces:
            # the empty group has the sign set as one between two things
            pieces.append(f"{{}} {'-' if negative else '+'} {written}")
        else:
            pieces.append(f"-{written}" if negative else written)
    return pieces
