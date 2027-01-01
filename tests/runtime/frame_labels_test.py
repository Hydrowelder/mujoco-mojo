# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np
import pytest

from mujoco_mojo.runtime.frame_labels import (
    LabelAnchor,
    LabelConfig,
    LabelJustify,
    draw_labels,
)
from mujoco_mojo.utils.color import Color

BLUE = Color.BLUE_500.rgba
RED = Color.RED_500.rgba


def _rgb(color: np.ndarray) -> tuple[int, ...]:
    return tuple(round(float(c) * 255) for c in color[:3])


def _draw(
    *labels: LabelConfig,
    size: tuple[int, int] = (200, 120),
    fill: int = 0,
    locate: Callable[[Any], tuple[float, float] | None] = lambda target: None,
) -> np.ndarray:
    """Draws `labels` on a flat frame of `(width, height)`."""
    frame = np.full((size[1], size[0], 3), fill, dtype=np.uint8)
    return draw_labels(frame, labels, locate)


def _extent(
    frame: np.ndarray, color: np.ndarray | None = None
) -> tuple[int, int, int, int]:
    """The `(x0, y0, x1, y1)` around every pixel that is `color`, or that is not black, with the far edges exclusive."""
    mask = frame.any(axis=-1) if color is None else (frame == _rgb(color)).all(axis=-1)
    rows, cols = np.nonzero(mask)
    return int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1


class TestDrawing:
    def test_nothing_to_draw_returns_the_frame(self) -> None:
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        assert draw_labels(frame, [], lambda target: None) is frame
        assert draw_labels(frame, [{"text": ""}], lambda target: None) is frame

    @pytest.mark.parametrize("text", [" ", "\n"])
    def test_a_blank_label_without_padding_does_not_raise(self, text: str) -> None:
        _draw({"text": text, "padding": 0, "background_color": BLUE})

    def test_the_frame_passed_in_is_left_alone(self) -> None:
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        result = draw_labels(frame, [{"text": "A"}], lambda target: None)
        assert result.any()
        assert not frame.any()

    def test_opaque_background_overwrites_exactly(self) -> None:
        result = _draw({"text": "A", "background_color": BLUE})
        x0, y0, _, _ = _extent(result)
        assert tuple(result[y0, x0]) == _rgb(BLUE)

    @pytest.mark.parametrize("key", ["background_color", "border_color"])
    def test_translucent_box_colors_blend(self, key: str) -> None:
        label: Any = {
            "text": "A",
            "position": (10, 10),
            key: Color.BLACK.with_alpha(0.5),
        }
        result = _draw(label, fill=100)
        # the box starts a padding left of the text
        _, y0, _, _ = _extent(_draw({**label, "background_color": BLUE}))
        assert result[y0, 6, 0] == pytest.approx(50, abs=1)

    def test_text_color_alpha_is_honored(self) -> None:
        faint = _draw({"text": "HHH", "color": Color.WHITE.with_alpha(0.5)})
        assert faint.max() == pytest.approx(128, abs=2)
        assert _draw({"text": "HHH"}).max() == 255

    def test_no_background_leaves_surroundings_untouched(self) -> None:
        result = _draw({"text": "A", "position": (40, 40)}, fill=100)
        assert tuple(result[0, 0]) == (100, 100, 100)

    @pytest.mark.parametrize("position", [(500, 10), (-500, 10), (10, 500), (10, -500)])
    def test_a_label_off_the_frame_draws_nothing(
        self, position: tuple[int, int]
    ) -> None:
        result = _draw(
            {
                "text": "gone",
                "position": position,
                "background_color": BLUE,
                "border_color": RED,
                "stroke_color": RED,
            }
        )
        assert not result.any()

    def test_a_label_partly_off_the_frame_is_clipped(self) -> None:
        result = _draw(
            {"text": "clipped", "position": (-20, -8), "background_color": BLUE}
        )
        x0, y0, x1, y1 = _extent(result)
        assert (x0, y0) == (0, 0)
        assert x1 < 100
        assert y1 < 30

    def test_rounded_corners(self) -> None:
        result = _draw({"text": "label", "background_color": BLUE, "corner_radius": 8})
        x0, y0, x1, _ = _extent(result)
        assert not result[y0, x0].any()
        assert tuple(result[y0, (x0 + x1) // 2]) == _rgb(BLUE)

    def test_stroke_outlines_the_letters(self) -> None:
        result = _draw(
            {"text": "H", "font_size": 30, "stroke_color": RED, "stroke_width": 3}
        )
        assert (result == _rgb(RED)).all(axis=-1).any()
        assert (result == 255).all(axis=-1).any()

    @pytest.mark.parametrize("symbol", [*"θωμΔπ²≤→°±", "\N{MULTIPLICATION SIGN}"])
    def test_default_font_has_math_symbols(self, symbol: str) -> None:
        # a character no font has, which draws as the empty box
        missing = _draw({"text": "\U000f0000"})
        assert not np.array_equal(_draw({"text": symbol}), missing)

    def test_bold_is_heavier(self) -> None:
        plain = _draw({"text": "heavy"}).sum()
        assert _draw({"text": "heavy", "bold": True}).sum() > plain

    def test_monospace_boxes_depend_only_on_length(self) -> None:
        widths = [
            _extent(_draw({"text": text, "monospace": True, "background_color": BLUE}))[
                2
            ]
            for text in ("iiiiii", "mmmmmm")
        ]
        assert widths[0] == pytest.approx(widths[1], abs=1)

    def test_default_sizes_grow_with_a_tall_frame(self) -> None:
        heights = []
        for size in ((640, 480), (1280, 960)):
            _, y0, _, y1 = _extent(
                _draw({"text": "label", "background_color": BLUE}, size=size)
            )
            heights.append(y1 - y0)
        assert heights[1] == pytest.approx(2 * heights[0], abs=3)


class TestPlacement:
    @pytest.mark.parametrize(
        ("anchor", "across", "down"),
        [
            ("top_left", 0, 0),
            ("top", 1, 0),
            ("top_right", 2, 0),
            ("left", 0, 1),
            ("center", 1, 1),
            ("right", 2, 1),
            ("bottom_left", 0, 2),
            ("bottom", 1, 2),
            ("bottom_right", 2, 2),
        ],
    )
    def test_anchor_places_box(
        self, anchor: LabelAnchor, across: int, down: int
    ) -> None:
        result = _draw(
            {"text": "label", "position": anchor, "margin": 7, "background_color": BLUE}
        )
        x0, y0, x1, y1 = _extent(result)
        # each side is 0 at the near edge, 1 centered, 2 at the far edge
        for before, after, side in ((x0, 200 - x1, across), (y0, 120 - y1, down)):
            if side == 0:
                assert before == 7
            elif side == 1:
                assert abs(before - after) <= 1
            else:
                assert after == 7

    def test_unknown_anchor_raises(self) -> None:
        label: Any = {"text": "A", "position": "middle"}
        with pytest.raises(ValueError, match="Unknown label position"):
            _draw(label)

    def test_box_height_ignores_descenders(self) -> None:
        extents = [
            _extent(
                _draw(
                    {"text": text, "position": "bottom_left", "background_color": BLUE}
                )
            )
            for text in ("a", "g")
        ]
        assert extents[0][1::2] == extents[1][1::2]

    def test_justify_moves_the_short_line(self) -> None:
        def short_line_left(justify: LabelJustify) -> int:
            result = _draw({"text": "a much longer line\ni", "justify": justify})
            # rows below the first line hold only the short one
            return _extent(result[29:])[0]

        assert (
            short_line_left("left")
            < short_line_left("center")
            < short_line_left("right")
        )

    @pytest.mark.parametrize("anchor", ["top_left", "center", "bottom_right"])
    def test_labels_sharing_an_anchor_stack_in_list_order(
        self, anchor: LabelAnchor
    ) -> None:
        result = _draw(
            {"text": "first", "position": anchor, "background_color": RED},
            {"text": "second", "position": anchor, "background_color": BLUE},
        )
        assert _extent(result, RED)[3] < _extent(result, BLUE)[1]

    def test_a_bottom_stack_ends_at_the_margin(self) -> None:
        result = _draw(
            {"text": "first", "position": "bottom", "background_color": RED},
            {"text": "second", "position": "bottom", "background_color": BLUE},
        )
        assert _extent(result, BLUE)[3] == 120 - 10

    def test_pixel_positions_overlap_in_list_order(self) -> None:
        result = _draw(
            {"text": "A", "position": (10, 10), "background_color": RED},
            {"text": "A", "position": (10, 10), "background_color": BLUE},
        )
        assert not (result == _rgb(RED)).all(axis=-1).any()


LONG = "a label with far more words than one line of this frame can hold"


class TestWrapping:
    def test_a_named_label_wraps_inside_the_margins(self) -> None:
        x0, y0, x1, y1 = _extent(_draw({"text": LONG, "background_color": BLUE}))
        assert x0 == 10
        assert x1 <= 190 + 1
        assert y1 - y0 > 40

    @pytest.mark.parametrize("position", ["top_left", (5, 5)])
    def test_max_width_limits_the_box(self, position: Any) -> None:
        x0, _, x1, _ = _extent(
            _draw(
                {
                    "text": LONG,
                    "position": position,
                    "max_width": 90,
                    "background_color": BLUE,
                },
                size=(400, 300),
            )
        )
        assert x1 - x0 <= 90 + 1

    @pytest.mark.parametrize("label", [{"position": (5, 5)}, {"follow": np.zeros(3)}])
    def test_other_labels_are_not_wrapped_unasked(self, label: Any) -> None:
        result = _draw(
            {"text": LONG, "background_color": BLUE, **label},
            locate=lambda target: (0.0, 60.0),
        )
        _, y0, x1, y1 = _extent(result)
        assert x1 == 200
        assert y1 - y0 < 30

    def test_a_word_too_wide_is_cut(self) -> None:
        _, y0, x1, y1 = _extent(
            _draw({"text": "m" * 40, "max_width": 100, "background_color": BLUE})
        )
        assert x1 <= 10 + 100 + 1
        assert y1 - y0 > 40

    def test_a_line_that_fits_keeps_its_spaces(self) -> None:
        widths = [
            _extent(_draw({"text": text, "background_color": BLUE}))[2]
            for text in ("ab", "ab      ")
        ]
        assert widths[1] > widths[0] + 15

    def test_justify_stretches_wrapped_lines(self) -> None:
        def first_line_right(justify: LabelJustify) -> int:
            result = _draw(
                {
                    "text": "aa bb cc dddddddddddddd",
                    "max_width": 130,
                    "justify": justify,
                }
            )
            # rows above the second line hold only the first
            return _extent(result[:29])[2]

        assert first_line_right("justify") > first_line_right("left")


class TestEquations:
    def test_an_equation_is_not_drawn_as_written(self) -> None:
        equation = _extent(_draw({"text": r"$\theta$"}))
        written = _extent(_draw({"text": r"\$\theta\$"}))
        assert equation[2] < written[2]

    @pytest.mark.parametrize("text", ["costs $5 and $10", "a $ alone", "$ x $"])
    def test_prices_and_loose_dollar_signs_are_left_alone(self, text: str) -> None:
        np.testing.assert_array_equal(
            _draw({"text": text}), _draw({"text": text.replace("$", r"\$")})
        )

    def test_an_equation_sits_on_the_baseline(self) -> None:
        bottoms = [
            _extent(_draw({"text": text, "font_size": 40}))[3] for text in ("H", "$H$")
        ]
        assert bottoms[1] == pytest.approx(bottoms[0], abs=1)

    def test_a_tall_equation_grows_the_box_downward(self) -> None:
        plain, tall = (
            _extent(
                _draw({"text": text, "position": (10, 10), "background_color": BLUE})
            )
            for text in ("x", r"$\frac{a}{\frac{b}{c}}$")
        )
        assert tall[1] == plain[1]
        assert tall[3] > plain[3] + 5

    def test_equations_take_the_outline(self) -> None:
        result = _draw(
            {"text": "$H$", "font_size": 30, "stroke_color": RED, "stroke_width": 3}
        )
        assert (result == _rgb(RED)).all(axis=-1).any()

    def test_wrapping_never_splits_an_equation(self) -> None:
        whole = _extent(_draw({"text": "$a + b + c + d$"}))
        wrapped = _extent(_draw({"text": "$a + b + c + d$", "max_width": 20}))
        assert wrapped == whole

    def test_a_bad_equation_is_shown_as_written(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("WARNING"):
            result = _draw({"text": r"$\notacommand$"})
        np.testing.assert_array_equal(result, _draw({"text": r"\$\notacommand\$"}))
        assert any("cannot be read" in record.message for record in caplog.records)


class TestRotation:
    LABEL: ClassVar[LabelConfig] = {"text": "turned", "background_color": BLUE}

    def test_a_right_angle_turns_the_whole_label(self) -> None:
        label: LabelConfig = {**self.LABEL, "position": (60, 40)}
        upright = _draw(label)
        turned = _draw({**label, "rotation": 90})
        x0, y0, x1, y1 = _extent(upright)
        u0, v0, u1, v1 = _extent(turned)
        np.testing.assert_array_equal(
            turned[v0:v1, u0:u1], np.rot90(upright[y0:y1, x0:x1])
        )
        # it turns about the center of its box
        assert (u0 + u1) / 2 == pytest.approx((x0 + x1) / 2, abs=1)
        assert (v0 + v1) / 2 == pytest.approx((y0 + y1) / 2, abs=1)

    def test_a_full_turn_changes_nothing(self) -> None:
        np.testing.assert_array_equal(
            _draw({**self.LABEL, "rotation": 360}), _draw(self.LABEL)
        )

    @pytest.mark.parametrize("rotation", [30, 90, 180, -45])
    def test_an_anchor_keeps_the_margin(self, rotation: float) -> None:
        result = _draw({**self.LABEL, "position": "bottom_right", "rotation": rotation})
        _, _, x1, y1 = _extent(result)
        assert x1 == pytest.approx(200 - 10, abs=2)
        assert y1 == pytest.approx(120 - 10, abs=2)

    def test_a_vertical_label_wraps_to_the_frame_height(self) -> None:
        result = _draw({**self.LABEL, "text": "word " * 8, "rotation": 90})
        x0, y0, x1, y1 = _extent(result)
        assert (x0, y0) == (10, 10)
        assert y1 <= 120 - 10
        # wrapping made more than one line
        assert x1 - x0 > 30


class TestFollow:
    TARGET = (100.0, 60.0)

    def _follow(self, **label: Any) -> tuple[int, int, int, int]:
        result = _draw(
            {"text": "ab", "follow": np.zeros(3), "background_color": BLUE, **label},
            locate=lambda target: self.TARGET,
        )
        return _extent(result)

    def test_sits_above_the_target_by_default(self) -> None:
        x0, _, x1, y1 = self._follow()
        assert y1 == 60 - 10
        assert (x0 + x1) / 2 == pytest.approx(100, abs=1)

    @pytest.mark.parametrize(
        ("side", "edge", "expected"),
        [("bottom", 1, 70), ("left", 2, 90), ("right", 0, 110)],
    )
    def test_sits_on_the_side_asked_for(
        self, side: LabelAnchor, edge: int, expected: int
    ) -> None:
        assert self._follow(position=side)[edge] == expected

    def test_a_pixel_position_is_an_offset(self) -> None:
        moved = self._follow(position=(20, 15))
        fixed = _extent(
            _draw({"text": "ab", "position": (120, 75), "background_color": BLUE})
        )
        assert moved == fixed

    def test_a_hidden_target_leaves_the_label_out(self) -> None:
        result = _draw({"text": "ab", "follow": np.zeros(3)})
        assert not result.any()

    def test_labels_on_one_target_stack(self) -> None:
        result = _draw(
            {"text": "first", "follow": np.zeros(3), "background_color": RED},
            {"text": "second", "follow": np.zeros(3), "background_color": BLUE},
            locate=lambda target: self.TARGET,
        )
        assert _extent(result, RED)[3] < _extent(result, BLUE)[1]
        assert _extent(result, BLUE)[3] == 60 - 10


class TestLeader:
    LABEL: ClassVar[LabelConfig] = {
        "text": "ab",
        "follow": np.zeros(3),
        "margin": 30,
        "background_color": BLUE,
        "leader_color": RED,
        "leader_width": 3,
    }

    def _draw_at(self, target: tuple[float, float], **label: Any) -> np.ndarray:
        return _draw({**self.LABEL, **label}, locate=lambda _: target)

    def test_joins_the_target_to_the_box(self) -> None:
        result = self._draw_at((100, 100))
        _, y0, _, y1 = _extent(result, RED)
        assert y0 == _extent(result, BLUE)[3]
        assert y1 == pytest.approx(100, abs=2)

    @pytest.mark.parametrize("rotation", [0, 30, 90])
    def test_reaches_a_turned_box(self, rotation: float) -> None:
        result = self._draw_at((100, 100), rotation=rotation, position="left")
        rows, cols = np.nonzero((result == _rgb(RED)).all(axis=-1))
        blue_rows, blue_cols = np.nonzero((result == _rgb(BLUE)).all(axis=-1))
        gaps = np.hypot(rows[:, None] - blue_rows, cols[:, None] - blue_cols)
        # smoothed edges leave a pixel that is neither color
        assert gaps.min() <= 2

    def test_is_left_out_when_the_box_covers_the_target(self) -> None:
        result = self._draw_at((100, 60), position=(-5, -5))
        assert not (result == _rgb(RED)).all(axis=-1).any()

    def test_points_toward_a_target_far_off_the_frame(self) -> None:
        # the offset brings the label back to (10, 10) while its target is far away
        result = self._draw_at((1e6, 1e6), position=(-999_990, -999_990))
        assert _extent(result, RED)[2:] == pytest.approx((120, 120), abs=40)


class TestKeepInFrame:
    @pytest.mark.parametrize("target", [(2.0, 2.0), (500.0, 300.0), (-80.0, 60.0)])
    def test_the_whole_box_stays_on_the_frame(
        self, target: tuple[float, float]
    ) -> None:
        label: LabelConfig = {
            "text": "ab",
            "follow": np.zeros(3),
            "background_color": BLUE,
        }
        free = _draw(label, locate=lambda _: (100.0, 60.0))
        kept = _draw({**label, "keep_in_frame": True}, locate=lambda _: target)
        x0, y0, x1, y1 = _extent(free)
        u0, v0, u1, v1 = _extent(kept)
        assert (u1 - u0, v1 - v0) == (x1 - x0, y1 - y0)

    def test_a_stack_moves_together(self) -> None:
        label: LabelConfig = {"text": "ab", "follow": np.zeros(3)}
        result = _draw(
            {**label, "background_color": RED},
            {**label, "background_color": BLUE, "keep_in_frame": True},
            locate=lambda _: (100.0, 5.0),
        )
        assert _extent(result, RED)[1] == 0
        assert _extent(result, RED)[3] < _extent(result, BLUE)[1]

    def test_a_pixel_position_is_pulled_in(self) -> None:
        result = _draw(
            {
                "text": "ab",
                "position": (190, 115),
                "background_color": BLUE,
                "keep_in_frame": True,
            }
        )
        assert _extent(result)[2:] == (200, 120)


class TestOpacity:
    LABEL: ClassVar[LabelConfig] = {
        "text": "HHH",
        "background_color": BLUE,
        "stroke_color": Color.BLACK.rgba,
        "leader_color": RED,
        "follow": np.zeros(3),
        "margin": 30,
    }

    def _draw_with(self, opacity: float) -> np.ndarray:
        return _draw(
            {**self.LABEL, "opacity": opacity},
            fill=100,
            locate=lambda _: (100.0, 100.0),
        )

    def test_fades_the_finished_label_as_one(self) -> None:
        expected = 100 + (self._draw_with(1).astype(float) - 100) * 0.5
        np.testing.assert_allclose(self._draw_with(0.5), expected, atol=1)

    def test_zero_leaves_the_picture_alone(self) -> None:
        assert (self._draw_with(0) == 100).all()
