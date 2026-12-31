# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from mujoco_mojo.utils.color import Color


def test_basic_color_constants() -> None:
    """Verify that fundamental colors convert to the correct normalized RGBA."""
    # Black: #000000 -> [0, 0, 0, 1]
    assert np.allclose(Color.BLACK.rgba, [0.0, 0.0, 0.0, 1.0])

    # White: #FFFFFF -> [1, 1, 1, 1]
    assert np.allclose(Color.WHITE.rgba, [1.0, 1.0, 1.0, 1.0])

    # Red 500: #EF4444
    # EF (239/255) ≈ 0.937, 44 (68/255) ≈ 0.266
    red_rgba = Color.RED_500.rgba
    assert red_rgba[0] > 0.9
    assert red_rgba[1] < 0.3
    assert red_rgba[3] == 1.0  # Default alpha


def test_hex_conversions() -> None:
    """Test the static hex utility methods."""
    # Test with and without '#'
    rgba1 = Color.hex_to_rgba("#FF0000")
    rgba2 = Color.hex_to_rgba("FF0000")
    assert np.array_equal(rgba1, rgba2)
    assert np.allclose(rgba1, [1.0, 0.0, 0.0, 1.0])

    # Test custom alpha
    rgba_alpha = Color.hex_to_rgba("00FF00", alpha=0.5)
    assert rgba_alpha[3] == 0.5

    # Test invalid hex
    with pytest.raises(ValueError, match="Invalid hex color"):
        Color.hex_to_rgba("ABC")


def test_rgba_to_hex_roundtrip() -> None:
    """Verify that converting to hex and back preserves the color."""
    original_hex = "#3b82f6"  # BLUE_500
    rgba = Color.hex_to_rgba(original_hex)

    # Alpha is discarded in hex_to_rgba, so we compare lowercase
    result_hex = Color.rgba_to_hex(rgba)
    assert result_hex.lower() == original_hex.lower()


def test_alpha_modifiers() -> None:
    """Test properties that modify transparency."""
    blue = Color.BLUE_500

    # Test with_alpha
    semi_transparent = blue.with_alpha(0.3)
    assert semi_transparent[3] == 0.3
    assert np.allclose(semi_transparent[:3], blue.rgb)

    # Test invisible
    ghost = blue.invisible
    assert ghost[3] == 0.0
    assert np.allclose(ghost[:3], blue.rgb)


def test_rgba255_conversions() -> None:
    """Test conversions between 0-255 and 0-1 ranges."""
    # [R255, G255, B255, Alpha1.0]
    color_255 = np.array([255.0, 127.5, 0.0, 1.0])

    # To normalized
    normalized = Color.rgba255_to_rgba(color_255)
    assert np.allclose(normalized, [1.0, 0.5, 0.0, 1.0])

    # Back to 255
    back_to_255 = Color.rgba_to_rgba255(normalized)
    assert np.allclose(back_to_255, color_255)


def test_random_rgba() -> None:
    """Ensure random colors are valid normalized RGBA vectors."""
    for _ in range(10):
        c = Color.random_rgba()
        assert isinstance(c, np.ndarray)
        assert len(c) == 4
        assert np.all((c >= 0) & (c <= 1))
        # Default random_rgba in your class appends 1 for alpha
        assert c[3] == 1.0


def test_rgb_property() -> None:
    """Verify the rgb property discards alpha."""
    rgba = Color.PURPLE_500.rgba
    rgb = Color.PURPLE_500.rgb

    assert len(rgb) == 3
    assert np.array_equal(rgb, rgba[:3])


def test_a_random_color_between_others_stays_on_their_ramp() -> None:
    picks = np.array(
        [
            Color.random_between("#000000", "#FFFFFF", seed=seed, alpha=0.5)
            for seed in range(200)
        ]
    )
    # black to white is gray all the way, and the picks spread over it
    assert np.array_equal(picks[:, 0], picks[:, 1])
    assert picks[:, 0].min() < 0.1
    assert picks[:, 0].max() > 0.9
    assert np.all(picks[:, 3] == 0.5)

    # through red, so a pick never has more blue or green than red
    for seed in range(50):
        r, g, b, _ = Color.random_between(
            Color.BLACK, Color.WHITE, mid="#FF0000", seed=seed
        )
        assert r >= g == b


def test_a_random_color_repeats_with_the_same_seed() -> None:
    """The value is written out, so a pick that changed between runs or processes would fail."""
    first = Color.random_between("#000000", "#FFFFFF", seed="ring_0")
    assert np.array_equal(
        first, Color.random_between("#000000", "#FFFFFF", seed="ring_0")
    )
    assert not np.array_equal(
        first, Color.random_between("#000000", "#FFFFFF", seed="ring_1")
    )
    assert first[0] == pytest.approx(0.7504260740919416)


def test_rgba_of_takes_a_name_or_a_hex_code() -> None:
    """A color setting holds either, and a hex code with no name was a `KeyError`."""
    assert np.array_equal(Color.rgba_of("PURPLE_500"), Color.PURPLE_500.rgba)
    assert np.array_equal(Color.rgba_of("#FF0000"), [1.0, 0.0, 0.0, 1.0])
