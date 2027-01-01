# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from xml.etree.ElementTree import Element

import numpy as np
import pytest
from defusedxml.ElementTree import fromstring

import mujoco_mojo as mojo
from mujoco_mojo.utils.utils import get_checksum, get_local_ip, norm, to_pretty_xml


def test_pretty_xml_keeps_the_whitespace_of_an_attribute() -> None:
    """A tab, newline, or carriage return in an attribute reads back as itself, not as a space."""
    text = "one\ttwo\nthree\rfour"
    assert fromstring(to_pretty_xml(Element("text", data=text))).get("data") == text


@pytest.mark.parametrize("value", ["box", 0, "", []])
def test_required_returns_anything_but_none(value: object) -> None:
    """required() hands back the value it was given, falsy ones included."""
    assert mojo.required(value) is value


def test_required_raises_for_none() -> None:
    """required() raises for None."""
    with pytest.raises(ValueError, match="required value"):
        mojo.required(None)


def test_get_checksum_returns_md5_hex(tmp_path: Path) -> None:
    """get_checksum() returns a 32-char hex string for a known file."""
    f = tmp_path / "data.bin"
    f.write_bytes(b"hello world")
    result: str = get_checksum(f)
    assert len(result) == 32
    assert all(c in "0123456789abcdef" for c in result)


def test_get_checksum_is_deterministic(tmp_path: Path) -> None:
    """Calling get_checksum() twice on the same file returns identical hashes."""
    f = tmp_path / "data.bin"
    f.write_bytes(b"determinism check")
    first = get_checksum(f)
    assert get_checksum(f) == first


def test_get_checksum_differs_for_different_content(tmp_path: Path) -> None:
    """Files with different content produce different checksums."""
    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    a.write_bytes(b"aaa")
    b.write_bytes(b"bbb")
    assert get_checksum(a) != get_checksum(b)


def test_get_local_ip_returns_non_empty_string() -> None:
    """get_local_ip() returns a non-empty string (falls back to 127.0.0.1 on failure)."""
    ip: str = get_local_ip()
    assert isinstance(ip, str)
    assert len(ip) > 0


@pytest.mark.parametrize("size", [1, 2, 3, 6])
def test_norm_gives_the_value_numpy_does(size: int) -> None:
    """norm() is a faster stand-in for `np.linalg.norm` on a short vector, so it must agree to the last bit."""
    vector = np.random.default_rng(size).normal(size=size)
    assert norm(vector) == np.linalg.norm(vector)


def test_norm_is_a_python_float_of_a_slice() -> None:
    """A view of a longer array, such as the part of a velocity that is angular, works and gives a plain float."""
    velocity = np.array([3.0, 0.0, 0.0, 0.0, 4.0, 0.0])
    assert norm(velocity[3:6]) == 4.0
    assert type(norm(velocity[3:6])) is float
