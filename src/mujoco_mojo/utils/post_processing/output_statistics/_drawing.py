# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""How the statistics are tagged and drawn, and the records more than one kind of them adds."""

from __future__ import annotations

from typing import Literal

import numpy as np
import trendify
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from mujoco_mojo.utils.job_table import JobColumn
from mujoco_mojo.utils.post_processing.common import INK

SCORE_LABEL = "objective score"


class Look(BaseModel):
    """How the plots are drawn and tagged."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    renderer: trendify.Rastered | trendify.Vector
    """How the plots are rendered."""
    grid: trendify.Grid
    """The grid of the plots."""
    tag_prefixes: tuple[tuple[str | int, ...], ...]
    """What each plot's tags begin with."""

    def tags(self, *parts: str) -> trendify.Tags:
        """The tags of a record, one under each prefix."""
        return [(*prefix, *parts) for prefix in self.tag_prefixes]


def add_entry(
    records: trendify.RecordList,
    tags: trendify.Tags,
    row: str,
    col: str,
    value: float | str | bool,
    unit: str | None = None,
) -> None:
    """One cell of a table."""
    trendify.TableEntry(
        tags=tags, row=row, col=col, value=value, unit=unit
    ).append_to_list(records)


def add_line(
    records: trendify.RecordList,
    tags: trendify.Tags,
    value: float,
    orientation: trendify.LineOrientation,
    label: str,
    color: str,
    linestyle: str,
    *,
    size: float = 1.5,
) -> None:
    """A line across a plot at `value`."""
    trendify.AxLine(
        tags=tags,
        value=value,
        orientation=orientation,
        pen=trendify.Pen(
            label=label, color=color, size=size, linestyle=linestyle, zorder=5
        ),
    ).append_to_list(records)


def add_points(
    records: trendify.RecordList,
    tags: trendify.Tags,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    color: str,
    symbol: str,
    label: str | None,
    *,
    size: float = 20,
    zorder: float = 3,
) -> None:
    """A marker at each point, and nothing when there are none."""
    if x.size == 0:
        return
    trendify.Scatter2D(
        tags=tags,
        x=x,
        y=y,
        marker=trendify.Marker(
            label=label, color=color, symbol=symbol, size=size, zorder=zorder
        ),
    ).append_to_list(records)


def add_text(
    records: trendify.RecordList,
    tags: trendify.Tags,
    x: float,
    y: float,
    text: str,
    *,
    ha: Literal["left", "center", "right"] = "center",
    va: Literal["bottom", "center", "top"] = "bottom",
    offset: tuple[float, float] = (0, 0),
    color: str = INK,
    font_size: float = 9,
) -> None:
    """Text at a point of a plot."""
    trendify.Annotation2D(
        tags=tags,
        x=x,
        y=y,
        text=text,
        ha=ha,
        va=va,
        offset=offset,
        color=color,
        font_size=font_size,
    ).append_to_list(records)


def limits_of(column: JobColumn) -> list[float]:
    """The limits a metric has."""
    return [limit for limit in (column.lower, column.upper) if limit is not None]


def as_percent(share: float) -> str:
    """A share of trials as a percentage, such as `99.73%`."""
    return f"{share * 100:g}%"
