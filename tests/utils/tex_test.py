# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for how formulas are written as TeX."""

import pytest

from mujoco_mojo.utils.tex import tex_name, tex_number, tex_sum


@pytest.mark.parametrize(
    ("name", "written"),
    [
        ("pz_stroke", r"\text{pz\_stroke}"),
        ("mock_beta[0]", r"\text{mock\_beta[0]}"),
        ("50%_load#2", r"\text{50\%\_load\#2}"),
        ("a{b}$c", r"\text{a\{b\}\$c}"),
        ("x^2~y", r"\text{x\textasciicircum{}2\textasciitilde{}y}"),
        ("back\\slash", r"\text{back\textbackslash{}slash}"),
    ],
)
def test_a_name_is_written_as_it_is_spelled(name: str, written: str) -> None:
    assert tex_name(name) == written


@pytest.mark.parametrize(
    ("value", "written"),
    [
        (1.0, "1"),
        (-0.123456, "-0.1235"),
        (1.5e-7, r"1.5 \times 10^{-7}"),
        (2e12, r"2 \times 10^{12}"),
    ],
)
def test_a_number_is_written_to_four_figures(value: float, written: str) -> None:
    assert tex_number(value) == written


def test_a_sum_is_a_piece_for_each_product_with_its_sign() -> None:
    pieces = tex_sum([(-2.0, ""), (0.5, "x"), (-3.0, "y"), (None, "z")])

    assert pieces == ["-2", r"{} + 0.5 \cdot x", r"{} - 3 \cdot y", "{} + z"]
