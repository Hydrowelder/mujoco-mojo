# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Matrices with a cell for each input and output, drawn from shapes and text since Trendify has no matrix record."""

from __future__ import annotations

import textwrap
from collections.abc import Mapping

import numpy as np
import polars as pl
import trendify
from matplotlib.colors import to_rgb
from pydantic import BaseModel, ConfigDict

from mujoco_mojo.utils.job_table import JobTable
from mujoco_mojo.utils.post_processing.common import DRAWN, INK
from mujoco_mojo.utils.post_processing.output_statistics._drawing import (
    Look,
    add_text,
)

# a correlation has two directions. a matrix marks no nominal, so rose is free for the falling one, as in the Dojo
RISES = DRAWN
FALLS = trendify.Color.ROSE_500

NEUTRAL = "#efefef"
MUTED = "#8a8a8a"
SURFACE = "#ffffff"

# the matrix is drawn in inches, so its text fits whatever the number of rows and columns
CELL_WIDTH = 1.35
CELL_HEIGHT = 0.42
CHARACTER_WIDTH = 0.075
HEADER_CHARACTERS = 17
HEADER_LINE = 0.18


class Cell(BaseModel):
    """One cell of a matrix."""

    model_config = ConfigDict(frozen=True)

    size: float
    """What the inputs are ranked by."""

    text: str
    """What is written in the cell."""
    fill: str
    """The cell's color."""
    stands_out: bool
    """Whether the value is more than chance would give."""


def blend(color: str, depth: float) -> str:
    """The fill of a cell: gray at a depth of 0 and `color` at 1."""
    start = np.array(to_rgb(NEUTRAL))
    end = np.array(to_rgb(color))
    red, green, blue = np.rint(255 * (start + (end - start) * min(depth, 1.0)))
    return f"#{int(red):02x}{int(green):02x}{int(blue):02x}"


def _wrap_name(text: str, width: int) -> str:
    """`text` wrapped to `width`, breaking a long name after its underscores before breaking it anywhere else."""
    return textwrap.fill(text.replace("_", "_ "), width).replace("_ ", "_")


def add_correlation_matrix(
    records: trendify.RecordList,
    table: JobTable,
    correlations: pl.DataFrame,
    look: Look,
    *,
    note: str = "",
) -> None:
    """A cell for each input and output, colored and numbered with their rank correlation. The inputs with the strongest are at the top, and `note` follows the footnote."""
    cells: dict[tuple[str, str], Cell] = {}
    for pair in correlations.iter_rows(named=True):
        stands_out = abs(pair["r"]) >= pair["noise_floor"]
        color = RISES if pair["r"] >= 0 else FALLS
        cells[pair["input"], pair["output"]] = Cell(
            size=abs(pair["r"]),
            text=f"{pair['r']:+.2f}",
            fill=blend(color, abs(pair["r"])) if stands_out else NEUTRAL,
            stands_out=stands_out,
        )
    trials = correlations["trials"].max()
    add_grid(
        records,
        table,
        cells,
        look.tags("correlation", "matrix"),
        look,
        title="Rank correlation",
        footnote=f"Cyan: rises with the input. Rose: falls. Gray: no stronger than chance. Up to {trials} trials. {note}",
    )


def add_grid(
    records: trendify.RecordList,
    table: JobTable,
    cells: Mapping[tuple[str, str], Cell],
    tags: trendify.Tags,
    look: Look,
    *,
    title: str,
    footnote: str,
) -> None:
    """A matrix of `cells`, by input and output key. The inputs with the strongest are at the top."""
    outputs = [
        column
        for column in [*table.of_kind("metric"), *table.of_kind("requirement")]
        if any(output == column.key for _, output in cells)
    ]
    strongest: dict[str, float] = {}
    for (source, _), cell in cells.items():
        strongest[source] = max(strongest.get(source, 0.0), cell.size)
    sources = sorted(
        (c for c in table.of_kind("input") if c.key in strongest),
        key=lambda c: -strongest[c.key],
    )
    rows, cols = len(sources), len(outputs)
    headers = [_wrap_name(c.label, HEADER_CHARACTERS) for c in outputs]
    footnote = textwrap.fill(
        footnote.strip(), max(30, int(cols * CELL_WIDTH / CHARACTER_WIDTH))
    )

    # the room around the cells, in inches
    left = CHARACTER_WIDTH * max(len(c.label) for c in sources) + 0.25
    header = HEADER_LINE * max(h.count("\n") + 1 for h in headers)
    top = header + 0.4
    bottom = HEADER_LINE * (footnote.count("\n") + 1) + 0.12
    # one or two columns still need the width of the title and footnote
    span = max(cols, 3)

    for i, source in enumerate(sources):
        y = rows - 1 - i
        add_text(
            records,
            tags,
            0,
            y + 0.5,
            source.label,
            ha="right",
            va="center",
            offset=(-6, 0),
        )
        for j, output in enumerate(outputs):
            cell = cells.get((source.key, output.key))
            fill = NEUTRAL if cell is None else cell.fill
            trendify.Shape2D(
                tags=tags,
                shape=trendify.Rectangle(
                    x0=j + 0.015, x1=j + 0.985, y0=y + 0.03, y1=y + 0.97
                ),
                pen=trendify.Pen(color=fill, size=0),
                fill=trendify.FillStyle(color=fill),
            ).append_to_list(records)
            add_text(
                records,
                tags,
                j + 0.5,
                y + 0.5,
                "-" if cell is None else cell.text,
                va="center",
                # dark text reads on every color at any strength
                color=INK if cell is not None and cell.stands_out else MUTED,
            )
    for j, text in enumerate(headers):
        add_text(records, tags, j + 0.5, rows, text, offset=(0, 4))
    add_text(
        records,
        tags,
        cols / 2,
        rows + header / CELL_HEIGHT,
        title,
        offset=(0, 10),
        font_size=11,
    )
    add_text(
        records,
        tags,
        cols / 2,
        0,
        footnote,
        va="top",
        offset=(0, -6),
        color=MUTED,
        font_size=8,
    )
    trendify.Format2D(
        tags=tags,
        lim_x=(-left / CELL_WIDTH, span),
        lim_y=(-bottom / CELL_HEIGHT, rows + top / CELL_HEIGHT),
        legend=None,
        grid=trendify.Grid(),
        # every label is an annotation, so the axes and their numbers are drawn in the background's color
        text_color=SURFACE,
        axis_color=SURFACE,
        background_color=SURFACE,
        figure_width=left + CELL_WIDTH * span + 0.2,
        figure_height=top + CELL_HEIGHT * rows + bottom,
        renderer=look.renderer,
    ).append_to_list(records)
