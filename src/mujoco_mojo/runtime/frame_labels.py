# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The text labels that a `VideoRecorder` burns into its frames."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

import numpy as np

from mujoco_mojo.typing import Vec3, Vec4
from mujoco_mojo.utils.color import Color
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.visualization import Traceable

if TYPE_CHECKING:
    import mujoco
    from PIL import ImageFont

logger = get_logger(__name__)

__all__ = [
    "LabelAnchor",
    "LabelConfig",
    "LabelJustify",
    "draw_labels",
    "project_to_pixel",
]

type LabelAnchor = Literal[
    "top_left",
    "top",
    "top_right",
    "left",
    "center",
    "right",
    "bottom_left",
    "bottom",
    "bottom_right",
]
"""A named spot to place a label at: in the frame, or around the target it follows. A single side, such as `"top"`, is centered along that side."""

type LabelJustify = Literal["left", "center", "right", "justify"]
"""How the lines of a multiline label line up with each other. `"justify"` stretches every line but the last to the width of the longest."""

_ANCHOR_FRACTIONS: dict[LabelAnchor, tuple[float, float]] = {
    "top_left": (0.0, 0.0),
    "top": (0.5, 0.0),
    "top_right": (1.0, 0.0),
    "left": (0.0, 0.5),
    "center": (0.5, 0.5),
    "right": (1.0, 0.5),
    "bottom_left": (0.0, 1.0),
    "bottom": (0.5, 1.0),
    "bottom_right": (1.0, 1.0),
}
"""How far across and down each `LabelAnchor` is."""

_REFERENCE_HEIGHT = 480
"""Frame height in pixels that the default label sizes suit. They grow in proportion on a taller frame."""

_STACK_GAP = 4
"""Gap between labels stacked at one position, in pixels at the reference height."""

_EQUATION = r"(?<!\\)\$(?!\s)(?:\\.|[^$\\])+?(?<![\s\\])\$(?!\d)"
"""Matches an equation. Its dollar signs hug what is between them and no digit follows, so that prices are left alone."""

_WORD = rf"(?:{_EQUATION}|[^ ])+ *| +"
"""Matches a word along with the spaces after it, keeping an equation whole."""


class LabelConfig(TypedDict):
    """Describes one frame label, returned fresh per-frame by `VideoRecorder.frame_label`. Sizes you give are used as they are, in pixels. The default sizes grow with a frame taller than 480 pixels."""

    text: str
    r"""The label text to burn into the frame. What sits between a pair of dollar signs is drawn as an equation in matplotlib's math text, e.g. `r"$\theta_1$"`. Write `\$` for a dollar sign that would otherwise start one."""

    position: NotRequired[LabelAnchor | tuple[int, int]]
    """Either a `LabelAnchor` such as `"bottom_right"`, or the pixel coordinate of the text's top-left. Labels sharing a `LabelAnchor` stack in the order of the list. With `follow`, a `LabelAnchor` is the side of the target the label sits on, and a pixel coordinate is an offset from the target. Defaults to `"top_left"`, or to `"top"` with `follow`."""

    follow: NotRequired[Traceable | Vec3]
    """A `Body`, `Site`, `Geom` or world point to pin the label to, so that it moves with it in the picture. The label draws over anything in front of the target, and is left out while the target is behind the camera."""

    leader_color: NotRequired[Vec3 | Vec4 | None]
    """Optional line from the `follow` target to the label's box, drawn under every label. Defaults to no line."""

    leader_width: NotRequired[int]
    """Width in pixels of the `leader_color` line. Defaults to `1`."""

    keep_in_frame: NotRequired[bool]
    """Whether to slide the label back inside the picture where it would be cut off, even if that covers its `follow` target. A stack moves up or down together. Defaults to `False`."""

    margin: NotRequired[int]
    """Gap in pixels between the label's box and the frame's edge, or the target with `follow`, when `position` is a `LabelAnchor`. A stack takes its first label's vertical margin. Defaults to `10`."""

    justify: NotRequired[LabelJustify]
    """How the lines of a multiline label line up. Defaults to the side a `LabelAnchor` is on (`"top_right"` gives `"right"`), or toward the target with `follow`, and to `"left"` for a pixel `position`."""

    rotation: NotRequired[float]
    """Degrees to turn the label counterclockwise, box and all, e.g. `90` to read from bottom to top. A `LabelAnchor` places the turned label by the upright rectangle around it. At a pixel `position` the label turns about the center of its box. Defaults to `0`."""

    color: NotRequired[Vec3 | Vec4]
    """Text color, normalized `[0, 1]` RGB(A) (e.g. `Color.WHITE.rgba`). Every label color is blended by its alpha. Defaults to opaque white."""

    opacity: NotRequired[float]
    """How solid the label is as a whole, leader line included, from `0` (unseen, but keeping its place in a stack) to `1`. Defaults to `1`."""

    max_width: NotRequired[int]
    """Widest the label's box may be, in pixels along its lines, with longer lines wrapped at their spaces. A `LabelAnchor` without `follow` defaults to what fits the frame less its margins, and other labels are not wrapped."""

    font_size: NotRequired[int]
    """Font size in pixels. Defaults to `14`."""

    bold: NotRequired[bool]
    """Whether to use the bold built-in font."""

    italic: NotRequired[bool]
    """Whether to use the slanted built-in font."""

    monospace: NotRequired[bool]
    """Whether to use the built-in font whose characters are all one width."""

    font_path: NotRequired[str | Path | None]
    """Path to a TrueType/OpenType font file, used in place of the built-in DejaVu fonts, so `bold`, `italic` and `monospace` have no effect with it."""

    line_spacing: NotRequired[int]
    """Extra pixels between the lines of a multiline label. Defaults to `4`."""

    stroke_color: NotRequired[Vec3 | Vec4 | None]
    """Optional outline around each letter, which keeps text readable without a box. Defaults to none."""

    stroke_width: NotRequired[int]
    """Width in pixels of the `stroke_color` outline. Defaults to `1`."""

    background_color: NotRequired[Vec3 | Vec4 | None]
    """Optional fill of the label's box. Defaults to no background."""

    border_color: NotRequired[Vec3 | Vec4 | None]
    """Optional outline of the label's box. Defaults to no border."""

    border_width: NotRequired[int]
    """Width in pixels of the `border_color` outline. Defaults to `1`."""

    corner_radius: NotRequired[int]
    """Radius in pixels of the box's corners. Defaults to `0`, which is square."""

    padding: NotRequired[int]
    """Padding in pixels between the text and the edge of the label's box. Defaults to `4`."""


@dataclass(frozen=True)
class _Equation:
    """An equation drawn on its own."""

    mask: np.ndarray
    """Coverage from `0` to `255`."""

    ascent: int
    """Rows of `mask` above the baseline."""


@dataclass
class _DrawnText:
    """A label's text drawn on its own. Coordinates are relative to where the text goes."""

    fill: np.ndarray
    """Coverage of the letters."""

    outline: np.ndarray | None
    """Coverage of the letters and their outlines, when they have them."""

    corner: tuple[int, int]
    """Where the top-left of `fill` and `outline` goes."""

    bounds: tuple[int, int, int, int]
    """`(left, top, right, bottom)` that the text takes up."""


@dataclass
class _MeasuredLabel:
    """A label with its defaults resolved, and where its text goes once placed."""

    label: LabelConfig
    """The label as it was asked for."""

    text: _DrawnText
    """Its text, drawn."""

    margin: int
    """Pixels kept between the box and the frame's edge or the followed target."""

    border_width: int
    """Pixels of border around the box."""

    box: tuple[int, int, int, int]
    """`(left, top, width, height)` of the label's box before it is turned, relative to where its text goes."""

    rotation: float
    """Degrees the label is turned counterclockwise, from `0` up to `360`."""

    footprint: tuple[int, int, int, int]
    """`(left, top, width, height)` of the upright rectangle around the turned box, relative to where its text goes."""

    x: int = 0
    """Where the text goes across the frame, in pixels."""

    y: int = 0
    """Where the text goes down the frame, in pixels."""

    target: tuple[float, float] | None = None
    """The pixel the label follows, if it follows anything."""

    @property
    def opacity(self) -> float:
        """How solid the label is, from `0` to `1`."""
        return min(max(self.label.get("opacity", 1.0), 0.0), 1.0)


def _font_file(label: LabelConfig) -> str:
    """Path of the font a label asks for."""
    font_path = label.get("font_path")
    if font_path is not None:
        return str(font_path)

    # matplotlib ships DejaVu, which covers Greek letters and math symbols
    import matplotlib

    family = "DejaVuSansMono" if label.get("monospace") else "DejaVuSans"
    style = ("Bold" if label.get("bold") else "") + (
        "Oblique" if label.get("italic") else ""
    )
    name = f"{family}-{style}" if style else family
    return str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / f"{name}.ttf")


@lru_cache(maxsize=64)
def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    """Loads a font once, since labels ask for theirs on every frame."""
    from PIL import ImageFont

    return ImageFont.truetype(path, size)


@lru_cache(maxsize=256)
def _render_equation(source: str, size: int) -> _Equation | None:
    """Draws an equation with matplotlib, or returns `None` and warns when it cannot be read."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.mathtext import MathTextParser

    try:
        # at 72 dots per inch a point is a pixel
        parsed = MathTextParser("agg").parse(
            source,
            dpi=72,
            prop=FontProperties(size=size, math_fontfamily="dejavusans"),
        )
    except ValueError as error:
        logger.warning(
            f"Label equation {source} cannot be read, so it is shown as written: {error}"
        )
        return None
    # matplotlib leaves a row of padding under the image's stated ascent
    return _Equation(np.asarray(parsed.image), round(parsed.height - parsed.depth) - 1)


def _pieces(line: str, size: int) -> list[str | _Equation]:
    """Splits a line into its runs of plain text and its equations, in order."""
    pieces: list[str | _Equation] = []
    for index, part in enumerate(re.split(f"({_EQUATION})", line)):
        # splitting on a group puts what matched at the odd places
        equation = _render_equation(part, size) if index % 2 else None
        if equation is not None:
            pieces.append(equation)
        elif part:
            pieces.append(part.replace(r"\$", "$"))
    return pieces


def _advance(piece: str | _Equation, font: ImageFont.FreeTypeFont) -> float:
    """How far along its line a piece reaches."""
    if isinstance(piece, str):
        return font.getlength(piece)
    return float(piece.mask.shape[1])


def _line_width(line: str, font: ImageFont.FreeTypeFont) -> float:
    """Width of a line, with its equations drawn."""
    return sum(_advance(piece, font) for piece in _pieces(line, int(font.size)))


@lru_cache(maxsize=128)
def _wrap(
    text: str, font: ImageFont.FreeTypeFont, limit: float | None
) -> tuple[str, ...]:
    """Splits `text` into lines, breaking any wider than `limit` at its spaces. A word too wide by itself is cut, but one holding an equation never is."""
    lines: list[str] = []
    for paragraph in text.split("\n"):
        # a line that fits is kept as written, spaces and all
        if limit is None or _line_width(paragraph, font) <= limit:
            lines.append(paragraph)
            continue

        line = ""
        for word in re.findall(_WORD, paragraph):
            if line.strip() and _line_width((line + word).rstrip(), font) > limit:
                lines.append(line.rstrip())
                line = ""
            line += word
            while (
                len(line.rstrip()) > 1
                and not re.search(_EQUATION, line)
                and _line_width(line.rstrip(), font) > limit
            ):
                cut = 1
                while _line_width(line[: cut + 1], font) <= limit:
                    cut += 1
                lines.append(line[:cut])
                line = line[cut:]
        lines.append(line.rstrip())
    return tuple(lines)


def _stamp(canvas: np.ndarray, mask: np.ndarray, left: int, top: int) -> None:
    """Adds `mask` to `canvas` with its top-left at `(left, top)`, keeping the greater coverage."""
    region = canvas[top : top + mask.shape[0], left : left + mask.shape[1]]
    np.maximum(region, mask, out=region)


@lru_cache(maxsize=128)
def _draw_text(
    lines: tuple[str, ...],
    font: ImageFont.FreeTypeFont,
    justify: LabelJustify,
    line_spacing: int,
    stroke_width: int,
) -> _DrawnText:
    """Lays out `lines` piece by piece about their baselines, and draws them. Text that a video shows for many frames is drawn once, so what it returns is shared and must not be changed."""
    from PIL import Image, ImageDraw, ImageFilter

    size = int(font.size)
    font_ascent = font.getmetrics()[0]
    # line heights come from the font, so a box does not shift as its text gains or loses a descender
    _, reference_top, _, reference_bottom = font.getbbox("Ag", anchor="ls")
    cap_ascent, font_descent = int(-reference_top), int(reference_bottom)

    pieces = [_pieces(line, size) for line in lines]
    widths = [sum(_advance(piece, font) for piece in row) for row in pieces]
    widest = max(widths)
    ascents, descents = [], []
    for row in pieces:
        equations = [piece for piece in row if isinstance(piece, _Equation)]
        ascents.append(max([cap_ascent, *(e.ascent for e in equations)]))
        descents.append(
            max([font_descent, *(e.mask.shape[0] - e.ascent for e in equations)])
        )

    # a first line made taller by an equation grows downward, so the top stays put
    baseline = font_ascent + ascents[0] - cap_ascent
    spots: list[tuple[float, int, str | _Equation]] = []
    for index, (line, row) in enumerate(zip(lines, pieces, strict=True)):
        if index:
            baseline += (
                descents[index - 1] + line_spacing + 2 * stroke_width + ascents[index]
            )
        words, gap = [row], 0.0
        if justify == "justify" and index < len(lines) - 1:
            words = [_pieces(word, size) for word in re.findall(_WORD, line.rstrip())]
            if len(words) > 1:
                gap = (widest - _line_width(line.rstrip(), font)) / (len(words) - 1)
        x = (widest - widths[index]) * {"center": 0.5, "right": 1.0}.get(justify, 0.0)
        for word in words:
            for piece in word:
                spots.append((x, baseline, piece))
                x += _advance(piece, font)
            x += gap

    # room around the text for letters that lean or reach past their line
    slack = size + stroke_width
    canvas = (
        math.ceil(widest) + 2 * slack,
        baseline + descents[-1] + stroke_width + 2 * slack,
    )
    fill_image, outline_image = Image.new("L", canvas), Image.new("L", canvas)
    lefts: list[float] = []
    rights: list[float] = []
    for x, y, piece in spots:
        if isinstance(piece, str):
            at = (slack + x, slack + y)
            ImageDraw.Draw(fill_image).text(at, piece, font=font, fill=255, anchor="ls")
            if stroke_width:
                ImageDraw.Draw(outline_image).text(
                    at,
                    piece,
                    font=font,
                    fill=255,
                    anchor="ls",
                    stroke_width=stroke_width,
                    stroke_fill=255,
                )
            left, _, right, _ = font.getbbox(
                piece, anchor="ls", stroke_width=stroke_width
            )
        else:
            left, right = -stroke_width, piece.mask.shape[1] + stroke_width
        lefts.append(x + left)
        rights.append(x + right)

    fill, outline = np.array(fill_image), np.array(outline_image)
    for x, y, piece in spots:
        if isinstance(piece, _Equation):
            left, top = round(slack + x), slack + y - piece.ascent
            _stamp(fill, piece.mask, left, top)
            if stroke_width:
                grown = Image.fromarray(np.pad(piece.mask, stroke_width)).filter(
                    ImageFilter.MaxFilter(2 * stroke_width + 1)
                )
                _stamp(
                    outline, np.asarray(grown), left - stroke_width, top - stroke_width
                )

    return _DrawnText(
        fill=fill,
        outline=outline if stroke_width else None,
        corner=(-slack, -slack),
        bounds=(
            math.floor(min(lefts, default=0)),
            font_ascent - cap_ascent - stroke_width,
            math.ceil(max(rights, default=0)),
            baseline + descents[-1] + stroke_width,
        ),
    )


def _measure(
    label: LabelConfig, following: bool, frame_size: tuple[int, int], scale: float
) -> _MeasuredLabel:
    """Resolves a label's defaults, then wraps and draws its text to find the size of its box."""
    position = label.get("position", "top" if following else "top_left")
    fx = 0.0
    if isinstance(position, str):
        if position not in _ANCHOR_FRACTIONS:
            msg = f'Unknown label position "{position}". Use a pixel coordinate or one of: {", ".join(_ANCHOR_FRACTIONS)}.'
            logger.error(msg)
            raise ValueError(msg)
        fx = _ANCHOR_FRACTIONS[position][0]
        # a label beside its target lines up toward it, which mirrors lining up with a side of the frame
        if following:
            fx = 1 - fx
    justify = label.get("justify", ("left", "center", "right")[round(fx * 2)])

    padding = label.get("padding", round(4 * scale))
    line_spacing = label.get("line_spacing", round(4 * scale))
    stroke_width = 0
    if label.get("stroke_color") is not None:
        stroke_width = label.get("stroke_width", round(scale))
    font = _load_font(_font_file(label), label.get("font_size", round(14 * scale)))
    margin = label.get("margin", round(10 * scale))
    rotation = label.get("rotation", 0) % 360
    cos = abs(math.cos(math.radians(rotation)))
    sin = abs(math.sin(math.radians(rotation)))

    max_width = label.get("max_width")
    if max_width is None and isinstance(position, str) and not following:
        # the longest a line can be before its slant carries it past either pair of margins
        max_width = int(
            min(
                (extent - 2 * margin) / share
                for extent, share in zip(frame_size, (cos, sin), strict=True)
                if share > 1e-9
            )
        )
    limit = None if max_width is None else max_width - 2 * (padding + stroke_width)
    lines = _wrap(label["text"], font, limit)
    text = _draw_text(lines, font, justify, line_spacing, stroke_width)

    left, top, right, bottom = text.bounds
    # at least a pixel, since PIL refuses to draw an empty rectangle
    box = (
        left - padding,
        top - padding,
        max(right - left + 2 * padding, 1),
        max(bottom - top + 2 * padding, 1),
    )
    box_left, box_top, width, height = box
    # the allowance keeps rounding error at a right angle from adding a pixel
    turned_width = math.ceil(width * cos + height * sin - 1e-6)
    turned_height = math.ceil(width * sin + height * cos - 1e-6)
    return _MeasuredLabel(
        label=label,
        text=text,
        margin=margin,
        border_width=label.get("border_width", round(scale)),
        box=box,
        rotation=rotation,
        footprint=(
            box_left + (width - turned_width) // 2,
            box_top + (height - turned_height) // 2,
            turned_width,
            turned_height,
        ),
    )


def _inside(start: float, length: int, limit: int) -> float:
    """Moves a span of `length` as little as needed to lie between `0` and `limit`. One too long starts at `0`."""
    return max(min(start, limit - length), 0)


def _place_stack(
    stack: list[_MeasuredLabel],
    anchor: LabelAnchor,
    target: tuple[float, float] | None,
    frame_size: tuple[int, int],
    gap: int,
) -> None:
    """Places the labels sharing an anchor one under another, against the frame or beside `target`."""
    fx, fy = _ANCHOR_FRACTIONS[anchor]
    width, height = frame_size
    total = sum(item.footprint[3] for item in stack) + gap * (len(stack) - 1)
    margin = stack[0].margin
    if target is None:
        # the fraction slides the stack from one margin of the frame to the other
        y = margin + fy * (height - 2 * margin - total)
    else:
        y = target[1] - (1 - fy) * total + (2 * fy - 1) * margin
    # moving only the labels that ask would put them on top of the others
    if any(item.label.get("keep_in_frame") for item in stack):
        y = _inside(y, total, height)

    for item in stack:
        left, top, box_width, box_height = item.footprint
        if target is None:
            x = item.margin + fx * (width - 2 * item.margin - box_width)
        else:
            x = target[0] - (1 - fx) * box_width + (2 * fx - 1) * item.margin
        if item.label.get("keep_in_frame"):
            x = _inside(x, box_width, width)
        item.x, item.y = round(x) - left, round(y) - top
        y += box_height + gap


def _paint(
    frame: np.ndarray,
    mask: np.ndarray,
    corner: tuple[int, int],
    color: Vec3 | Vec4,
    opacity: float = 1.0,
) -> None:
    """Blends `color` into `frame` through `mask`, whose top-left goes at `corner`. Whatever falls outside the frame is dropped."""
    x, y = corner
    height, width = frame.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + mask.shape[1], width), min(y + mask.shape[0], height)
    if x0 >= x1 or y0 >= y1:
        return

    rgba = np.asarray(color, dtype=np.float32)
    alpha = float(np.clip(rgba[3], 0, 1)) if rgba.shape[0] == 4 else 1.0
    weight = mask[y0 - y : y1 - y, x0 - x : x1 - x, None] * np.float32(
        alpha * opacity / 255
    )
    region = frame[y0:y1, x0:x1].astype(np.float32)
    blended = region + (np.round(rgba[:3] * 255) - region) * weight
    frame[y0:y1, x0:x1] = np.round(blended).astype(np.uint8)


@lru_cache(maxsize=128)
def _box_mask(size: tuple[int, int], radius: int, border_width: int = 0) -> np.ndarray:
    """Coverage from `0` to `255` of a box's fill, or of its outline when `border_width` is given. A box of the same size comes up on every frame, so it is drawn once and what it returns is shared and must not be changed."""
    from PIL import Image, ImageDraw

    # rounded corners are drawn large and shrunk, since PIL does not smooth their edge
    factor = 4 if radius else 1
    width, height = size
    mask = Image.new("L", (width * factor, height * factor))
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, width * factor - 1, height * factor - 1),
        radius=min(radius, width // 2, height // 2) * factor,
        fill=None if border_width else 255,
        outline=255 if border_width else None,
        width=border_width * factor,
    )
    if factor > 1:
        mask = mask.resize(size, Image.Resampling.BOX)
    return np.asarray(mask)


def _turn(
    mask: np.ndarray, corner: tuple[int, int], item: _MeasuredLabel
) -> tuple[np.ndarray, tuple[int, int]]:
    """Turns one layer of a label about the center of its box, returning the new mask and corner. Corners are relative to where the text goes."""
    from PIL import Image

    left, top, width, height = item.box
    x, y = corner[0] - left, corner[1] - top
    # padding both sides alike puts the box's center at the canvas's, and the spare pixel smooths edges
    pad_x = max(-x, x + mask.shape[1] - width, 0) + 1
    pad_y = max(-y, y + mask.shape[0] - height, 0) + 1
    canvas = Image.new("L", (width + 2 * pad_x, height + 2 * pad_y))
    canvas.paste(Image.fromarray(mask), (x + pad_x, y + pad_y))
    turned = canvas.rotate(item.rotation, Image.Resampling.BICUBIC, expand=True)

    left, top, width, height = item.footprint
    return np.asarray(turned), (
        left - (turned.width - width) // 2,
        top - (turned.height - height) // 2,
    )


def _paint_label(frame: np.ndarray, item: _MeasuredLabel) -> None:
    """Draws a placed label into `frame`: its box, then border, letter outlines and letters."""
    label = item.label
    left, top, width, height = item.box
    radius = label.get("corner_radius", 0)
    layers: list[tuple[np.ndarray, tuple[int, int], Vec3 | Vec4]] = []

    def paint(mask: np.ndarray, corner: tuple[int, int], color: Vec3 | Vec4) -> None:
        if item.rotation:
            mask, corner = _turn(mask, corner, item)
        layers.append((mask, (item.x + corner[0], item.y + corner[1]), color))

    background = label.get("background_color")
    if background is not None:
        paint(_box_mask((width, height), radius), (left, top), background)

    border = label.get("border_color")
    if border is not None and item.border_width > 0:
        mask = _box_mask((width, height), radius, item.border_width)
        paint(mask, (left, top), border)

    text = item.text
    stroke = label.get("stroke_color")
    if stroke is not None and text.outline is not None:
        paint(text.outline, text.corner, stroke)

    paint(text.fill, text.corner, label.get("color", Color.WHITE.rgba))

    if item.opacity == 1:
        for mask, corner, color in layers:
            _paint(frame, mask, corner, color)
        return

    # fading the finished label keeps its lower layers from showing through its upper ones
    x0 = max(min(x for _, (x, _), _ in layers), 0)
    y0 = max(min(y for _, (_, y), _ in layers), 0)
    x1 = max(max(x + mask.shape[1] for mask, (x, _), _ in layers), 0)
    y1 = max(max(y + mask.shape[0] for mask, (_, y), _ in layers), 0)
    region = frame[y0:y1, x0:x1]
    solid = region.copy()
    for mask, (x, y), color in layers:
        _paint(solid, mask, (x - x0, y - y0), color)
    faded = region + (solid.astype(np.float32) - region) * np.float32(item.opacity)
    region[:] = np.round(faded).astype(np.uint8)


def _leader_end(item: _MeasuredLabel, target: tuple[float, float]) -> np.ndarray | None:
    """The point on a placed label's box nearest to `target`, or `None` when the box covers it."""
    left, top, width, height = item.footprint
    center = np.array((item.x + left + width / 2, item.y + top + height / 2))
    angle = math.radians(item.rotation)
    # turns a vector counterclockwise on a picture, where y points down
    turn = np.array(
        ((math.cos(angle), math.sin(angle)), (-math.sin(angle), math.cos(angle)))
    )
    # the inverse turn gives the target as the upright box sees it
    local = turn.T @ (np.asarray(target) - center)

    _, _, width, height = item.box
    radius = min(item.label.get("corner_radius", 0), width // 2, height // 2)
    half = np.array((width, height)) / 2 - radius
    inner = np.clip(local, -half, half)
    reach = float(np.linalg.norm(local - inner))
    if reach <= radius:
        return None
    return center + turn @ (inner + (local - inner) * radius / reach)


def _paint_leader(frame: np.ndarray, item: _MeasuredLabel) -> None:
    """Draws the line from a placed label to the target it follows, when it asks for one."""
    color = item.label.get("leader_color")
    scale = max(frame.shape[0] / _REFERENCE_HEIGHT, 1.0)
    width = item.label.get("leader_width", round(scale))
    if color is None or item.target is None or width <= 0:
        return
    end = _leader_end(item, item.target)
    if end is None:
        return

    start = np.asarray(item.target, dtype=float)
    # only the part on the frame is worked out, since a target can project very far off it
    size = (frame.shape[1], frame.shape[0])
    x0, y0 = np.clip(np.floor(np.minimum(start, end) - width), 0, size).astype(int)
    x1, y1 = np.clip(np.ceil(np.maximum(start, end) + width), 0, size).astype(int)
    rows, cols = np.ogrid[y0:y1, x0:x1]
    dx, dy = cols + 0.5 - start[0], rows + 0.5 - start[1]
    length = math.dist(start, end)
    ux, uy = (end - start) / length
    along = dx * ux + dy * uy
    near = along.clip(0)
    distance = np.hypot(dx - near * ux, dy - near * uy)
    # coverage falls off over a pixel to smooth the edges, and stops square at the box so none shows through it
    coverage = np.clip(width / 2 + 0.5 - distance, 0, 1) * np.clip(
        length + 0.5 - along, 0, 1
    )
    mask = np.round(coverage * 255).astype(np.uint8)
    _paint(frame, mask, (int(x0), int(y0)), color, item.opacity)


def draw_labels(
    frame: np.ndarray,
    labels: Sequence[LabelConfig],
    locate: Callable[[Traceable | Vec3], tuple[float, float] | None],
) -> np.ndarray:
    """Returns a copy of `frame` with `labels` drawn on it in order, or `frame` itself when there is nothing to draw.

    `locate` gives the pixel that a label's `follow` target is at, or `None` when it cannot be seen.
    """
    height, width = frame.shape[:2]
    scale = max(height / _REFERENCE_HEIGHT, 1.0)
    measured: list[_MeasuredLabel] = []
    stacks: dict[
        tuple[LabelAnchor, tuple[float, float] | None], list[_MeasuredLabel]
    ] = {}

    for label in labels:
        if not label.get("text"):
            continue
        follow = label.get("follow")
        target = None
        if follow is not None:
            target = locate(follow)
            if target is None:
                continue

        item = _measure(label, follow is not None, (width, height), scale)
        item.target = target
        measured.append(item)
        position = label.get("position", "top_left" if follow is None else "top")
        if isinstance(position, str):
            stacks.setdefault((position, target), []).append(item)
        else:
            origin_x, origin_y = target or (0, 0)
            item.x = round(origin_x + position[0])
            item.y = round(origin_y + position[1])
            if label.get("keep_in_frame"):
                left, top, box_width, box_height = item.footprint
                item.x = round(_inside(item.x + left, box_width, width)) - left
                item.y = round(_inside(item.y + top, box_height, height)) - top

    if not measured:
        return frame

    for (anchor, target), stack in stacks.items():
        _place_stack(stack, anchor, target, (width, height), round(_STACK_GAP * scale))

    frame = frame.copy()
    # leaders go down first, so that none crosses over a label
    for item in measured:
        _paint_leader(frame, item)
    for item in measured:
        _paint_label(frame, item)
    return frame


def project_to_pixel(
    cameras: Sequence[mujoco.MjvGLCamera], point: Vec3, width: int, height: int
) -> tuple[float, float] | None:
    """Returns the pixel that a world `point` lands on in a `width` by `height` render, or `None` when it is behind the camera. `cameras` is the `camera` pair of the rendered `MjvScene`."""
    first, second = cameras

    # a flat render looks from midway between the pair, which is meant for stereo
    def mean(name: str) -> np.ndarray:
        return (
            np.asarray(getattr(first, name), dtype=float)
            + np.asarray(getattr(second, name), dtype=float)
        ) / 2

    forward = mean("forward") / np.linalg.norm(mean("forward"))
    up = mean("up") / np.linalg.norm(mean("up"))
    offset = np.asarray(point, dtype=float) - mean("pos")
    depth = float(offset @ forward)
    near = float(mean("frustum_near"))
    if depth < near:
        return None

    across = float(offset @ np.cross(forward, up))
    above = float(offset @ up)
    if not first.orthographic:
        across *= near / depth
        above *= near / depth

    bottom, top = float(mean("frustum_bottom")), float(mean("frustum_top"))
    # despite its name `frustum_width` is half the width, and zero means the picture's shape sets it
    half_width = float(mean("frustum_width")) or (top - bottom) * width / height / 2
    left = float(mean("frustum_center")) - half_width
    return (
        (across - left) / (2 * half_width) * width,
        (top - above) / (top - bottom) * height,
    )
