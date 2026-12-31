# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from mujoco_mojo.utils.arguments import (
    smart_parse,
    split_keyword,
    type_name,
    value_tokens,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "None"),
        (True, "bool"),
        (3, "int"),
        (1.5, "float"),
        (2j, "complex"),
        ("fast", "str"),
        (b"raw", "bytes"),
        ([], "list"),
        ([1, 2.5, 3], "list[int | float]"),
        ([[1], [2.0]], "list[list[int] | list[float]]"),
        ({}, "dict"),
        ({"gain": 1.5, "on": True}, "dict[str, float | bool]"),
        ((), "tuple[()]"),
        ((0.0, 0.0, 1.0), "tuple[float, float, float]"),
        (("a", 1), "tuple[str, int]"),
        (tuple(range(6)), "tuple[int, ...]"),
        ({1, 2}, "set[int]"),
        (set(), "set"),
    ],
)
def test_a_type_names_what_its_container_holds(value: object, expected: str) -> None:
    assert type_name(value) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("true", "bool"),
        ("'true'", "str"),
        ("None", "None"),
        # only Python's own spelling is None
        ("none", "str"),
        ("1e3", "float"),
        ("[1, 2.5]", "list[int | float]"),
        ("fast mode", "str"),
    ],
)
def test_the_type_is_the_one_the_text_is_read_as(text: str, expected: str) -> None:
    assert type_name(smart_parse(text)) == expected


def test_a_literal_python_cannot_build_stays_the_text_it_was() -> None:
    """`literal_eval` raises a TypeError for an unhashable key, which used to escape the parser."""
    assert smart_parse("{[1]: 2}") == "{[1]: 2}"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("mode='fast'", ("mode", "fast")),
        (" gain = 1.5 ", ("gain", 1.5)),
        ("expr=a=b", ("expr", "a=b")),
        ("empty=", ("empty", "")),
    ],
)
def test_a_keyword_is_split_at_its_first_equals_sign(
    text: str, expected: tuple[str, object]
) -> None:
    assert split_keyword(text) == expected


@pytest.mark.parametrize("text", ["mode", "=3", "  =3"])
def test_a_keyword_needs_a_name_and_an_equals_sign(text: str) -> None:
    with pytest.raises(ValueError, match="name=value"):
        split_keyword(text)


def test_each_piece_of_a_value_is_marked_with_the_kind_of_value_it_writes() -> None:
    assert value_tokens({"kp": [1, None], "on": (True,)}) == [
        ("{", "punct"),
        ("'kp'", "string"),
        (": ", "punct"),
        ("[", "punct"),
        ("1", "number"),
        (", ", "punct"),
        ("None", "atom"),
        ("]", "punct"),
        (", ", "punct"),
        ("'on'", "string"),
        (": ", "punct"),
        ("(", "punct"),
        ("True", "atom"),
        (",", "punct"),
        (")", "punct"),
        ("}", "punct"),
    ]


def _holds_itself() -> list[object]:
    looped: list[object] = [1]
    looped.append(looped)
    return looped


@pytest.mark.parametrize(
    "value",
    [
        1.5,
        "it's",
        b"raw",
        2j,
        (),
        (1,),
        set(),
        {1, 2},
        {},
        {(1, 2): [True, None]},
        [np.int64(3)],
        np.array([1, 2]),
        frozenset({1}),
        _holds_itself(),
    ],
)
def test_the_pieces_join_back_into_the_repr(value: object) -> None:
    assert "".join(text for text, _ in value_tokens(value)) == repr(value)


def test_a_value_with_no_literal_form_is_one_piece() -> None:
    assert value_tokens(np.array([1, 2])) == [("array([1, 2])", "other")]
    assert value_tokens(_holds_itself()) == [("[1, [...]]", "other")]
