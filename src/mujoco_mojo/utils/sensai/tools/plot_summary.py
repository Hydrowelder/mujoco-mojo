# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""What the plots open in the trial viewer show, written for an agent that builds from them.

The lab agent cannot see the plot, so "the curve I plotted" or "that filtered signal" means nothing to it. This reads each plot's signals and the filters on them, which is what such a request points at.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from mujoco_mojo.utils.layers.dojo.plot_config import PlotConfig
from mujoco_mojo.utils.log import get_logger

__all__ = ["describe_plot", "describe_plots", "parse_plots"]

logger = get_logger(__name__)

# how many other plots are described, so a long session does not fill the prompt
MAX_OTHER_PLOTS = 8


def _filter_text(filter_: Any) -> str:
    """A filter as `low_pass(alpha=0.1)`, with only the settings that are not at their defaults."""
    kind = filter_.model_dump(mode="json")["type"]
    settings = filter_.model_dump(mode="json", exclude_defaults=True)
    settings.pop("type", None)
    inside = ", ".join(f"{key}={value}" for key, value in settings.items())
    return f"{kind}({inside})"


def _signal_line(name: str, filters: Sequence[Any]) -> str:
    if not filters:
        return f"- {name}"
    return f"- {name}, filtered by {' then '.join(_filter_text(f) for f in filters)}"


def describe_plot(config: PlotConfig) -> str:
    """One plot: its title, its x axis and each signal with the filters on it, in order."""
    title = f' "{config.title}"' if config.title else ""
    x_axis = f"x axis: {config.x_axis.col}"
    if config.x_axis.filters:
        x_axis += f", filtered by {' then '.join(_filter_text(f) for f in config.x_axis.filters)}"
    lines = [f"Plot{title}", x_axis]
    if not config.y_axes:
        lines.append("no signals plotted")
    lines.extend(
        _signal_line(name, axis.filters) for name, axis in config.y_axes.items()
    )
    return "\n".join(lines)


def describe_plots(current: PlotConfig | None, others: Sequence[PlotConfig]) -> str:
    """The plot showing now and the other open ones, or an empty string when there are none."""
    parts: list[str] = []
    if current is not None:
        parts.append("The plot showing now:\n" + describe_plot(current))
    shown = list(others)[:MAX_OTHER_PLOTS]
    if shown:
        parts.append(
            "The other open plots:\n" + "\n\n".join(describe_plot(p) for p in shown)
        )
    return "\n\n".join(parts)


def parse_plots(raw: Sequence[Any]) -> list[PlotConfig]:
    """The plot configs the browser sent, leaving out any that is not one: a plot the agent cannot read is no reason to fail the message."""
    plots: list[PlotConfig] = []
    for entry in raw:
        try:
            plots.append(PlotConfig.model_validate(entry))
        except Exception:
            logger.debug("Left out a plot that could not be read", exc_info=True)
    return plots
