# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Applying a small edit to the trial viewer's plot config, the way SensAI changes the plot.

The edit works as `model_patch` describes: only what changes is sent, and `null` never deletes anything. This module adds what is particular to a plot: a signal or column it names has to be in the trial, a new signal gets the next color of the palette, and a signal is removed with `remove_plot_signals`. A refused edit raises `PatchError` with a message the agent can act on, instead of landing in the plot.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from mujoco_mojo.utils.layers.dojo.plot_config import (
    PLOT_COLORS,
    PlotConfig,
    XAxisConfig,
    YAxisConfig,
)

from .model_patch import PatchError, check_keys, merge_patch, refuse_nulls, validate
from .plot_config_catalog import find_signals

__all__ = [
    "apply_plot_config_delta",
    "compact_plot_config",
    "remove_plot_signals",
]


def compact_plot_config(config: PlotConfig) -> dict[str, Any]:
    """The config without anything that has its default value, so a prompt carries only what has been set.

    Filters stay whole when there are any, since their `type` is a default value too and the filter would be unreadable without it. A signal always keeps its color, which has no default.

    Returns:
        The set values.

    """
    full = config.model_dump(mode="json")
    default = PlotConfig().model_dump(mode="json")
    compact: dict[str, Any] = {
        key: value
        for key, value in full.items()
        if key not in ("xAxis", "yAxes") and value != default[key]
    }
    x_axis = {
        key: value
        for key, value in full["xAxis"].items()
        if value != default["xAxis"][key]
    }
    if x_axis:
        compact["xAxis"] = x_axis
    signals: dict[str, Any] = {}
    for name, entry in full["yAxes"].items():
        base = YAxisConfig(color=entry["color"]).model_dump(mode="json")
        signals[name] = {
            key: value
            for key, value in entry.items()
            if key == "color" or value != base[key]
        }
    if signals:
        compact["yAxes"] = signals
    return compact


def _next_color(used: Collection[str], signals: int) -> str:
    """The first color of the plot's palette that no signal uses, in the palette's order, as the trial viewer picks one; once every color is used, the palette again from its start, by how many signals there are."""
    taken = {color.lower() for color in used}
    for color in PLOT_COLORS:
        if color not in taken:
            return color
    return PLOT_COLORS[signals % len(PLOT_COLORS)]


def _unknown_signal(name: str, columns: Collection[str], what: str) -> str:
    close = find_signals(columns, name, limit=8)
    hint = f" Closest signals: {', '.join(close)}." if close else ""
    return f'"{name}" is not {what}.{hint} Use find_signals to look a name up.'


def _normalize_patch(
    patch: Mapping[str, Any], config: PlotConfig, columns: Collection[str]
) -> dict[str, Any]:
    """The patch with its keys checked and spelled as aliases, and every signal and column it names checked against the trial."""
    out = check_keys(patch, PlotConfig, "The plot config")
    if "yAxes" in out and out["yAxes"] is None:
        raise PatchError(
            "yAxes cannot be null, which would stop plotting every signal. "
            "To stop plotting signals, call remove_signals with their names."
        )
    if "xAxis" in out and out["xAxis"] is None:
        raise PatchError(
            'xAxis cannot be null. To plot against time again, send {"xAxis": {"col": "time"}}.'
        )
    refuse_nulls(
        {k: v for k, v in out.items() if k not in ("xAxis", "yAxes")},
        PlotConfig,
        "A plot field",
    )

    x_axis = out.get("xAxis")
    if isinstance(x_axis, Mapping):
        out["xAxis"] = check_keys(x_axis, XAxisConfig, "xAxis")
        refuse_nulls(out["xAxis"], XAxisConfig, "An xAxis field")
        col = out["xAxis"].get("col")
        if col is not None and columns and col not in columns:
            raise PatchError(
                _unknown_signal(str(col), columns, "a column of this trial")
            )
    elif x_axis is not None:
        raise PatchError('xAxis must be an object such as {"col": "time"}.')

    if "yAxes" in out:
        signals = out["yAxes"]
        if not isinstance(signals, Mapping):
            raise PatchError(
                "yAxes must be an object keyed by signal name, such as"
                ' {"Bodies/box/xpos:x": {"color": "#ff0000"}}.'
            )
        plotted = config.y_axes
        normalized: dict[str, Any] = {}
        for name, entry in signals.items():
            if entry is None:
                raise PatchError(
                    f'yAxes["{name}"] cannot be null: null neither adds nor removes a signal. '
                    f'To add "{name}", send an object (an empty one uses the defaults): '
                    f'{{"yAxes": {{"{name}": {{}}}}}}. To stop plotting a signal, call remove_signals.'
                )
            if not isinstance(entry, Mapping):
                raise PatchError(
                    f'yAxes["{name}"] must be an object of the signal\'s fields, such as {{"color": "#ff0000"}}.'
                )
            if name not in plotted and columns and name not in columns:
                raise PatchError(
                    _unknown_signal(name, columns, "a signal of this trial")
                )
            fields = check_keys(entry, YAxisConfig, f'yAxes["{name}"]')
            refuse_nulls(fields, YAxisConfig, f'yAxes["{name}"] field')
            if name not in plotted and "color" not in fields:
                fields["color"] = _next_color(
                    [y.color for y in plotted.values()]
                    + [
                        str(entry["color"])
                        for entry in normalized.values()
                        if "color" in entry
                    ],
                    len(plotted) + sum(1 for n in normalized if n not in plotted),
                )
            normalized[name] = fields
        out["yAxes"] = normalized
    return out


def apply_plot_config_delta(
    config: PlotConfig, delta: Mapping[str, Any], columns: Collection[str] = ()
) -> PlotConfig:
    """The config with the edit `delta` applied. `config` itself is not changed.

    Args:
        config: The current plot config.
        delta: The edit, as a JSON Merge Patch in which `null` is never a removal. Keys may be written as field names or in camelCase.
        columns: The columns of the trial. When there are any, a signal or x-axis column the edit names has to be one of them; when there are none (nothing is known about the trial) names are not checked.

    Returns:
        The new config.

    Raises:
        PatchError: If a field does not exist, a signal is not in the trial, or the result is not a valid config. The message says what to fix.

    """
    normalized = _normalize_patch(delta, config, columns)
    merged = merge_patch(config.model_dump(mode="json"), normalized)
    try:
        return validate(PlotConfig, merged)
    except PatchError as exc:
        if "filters" not in str(exc):
            raise
        msg = f"{exc} Call describe_filters for a filter type's fields."
        raise PatchError(msg) from exc


def remove_plot_signals(config: PlotConfig, names: Collection[str]) -> PlotConfig:
    """The config without the signals named. `config` itself is not changed.

    Returns:
        The new config.

    Raises:
        PatchError: If no name is given, or a name is not plotted. The message lists what is plotted.

    """
    plotted = config.y_axes
    wanted = list(dict.fromkeys(names))
    if not wanted:
        raise PatchError("Name at least one signal to remove.")
    missing = [name for name in wanted if name not in plotted]
    if missing:
        raise PatchError(
            f"Not plotted, so there is nothing to remove: {', '.join(missing)}. "
            f"Plotted signals: {', '.join(plotted) or 'none'}."
        )
    data = config.model_dump(mode="json")
    for name in wanted:
        del data["yAxes"][name]
    return PlotConfig.model_validate(data)
