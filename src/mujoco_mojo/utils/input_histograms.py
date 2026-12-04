"""
A `trendify` record generator for a job's sampled inputs: a histogram of what every trial drew of each input, with the nominal marked and the ideal PDF or PMF drawn over the bars.

Trendify calls it once for each trial folder, `<workdir>/trials/<trial>`. Every trial adds its own draws to each input's histogram. The first trial also adds what a plot needs once, which is its format, the nominal line and the ideal curve. The curve is scaled to the number of draws and to the bin width, so it reads every trial's draws, and the other trials skip that work.
"""

from __future__ import annotations

import math
import re
import textwrap
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import stochas
import trendify
from matplotlib.colors import to_rgba
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from mujoco_mojo.utils.layers.dojo.trial_dists import (
    extract_sampled_labels,
    extract_sampled_values,
    read_distributions,
    read_named_values,
    sampled_values_in_dist_unit,
    split_nominal,
)
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.statusing import JOB_STATUS_FNAME, JobStatus, JobType

logger = get_logger(__name__)

__all__ = ["DEFAULT_COLORS", "InputColors", "generate_records", "is_first_trial"]

# enough points that a curve looks smooth across a histogram
CURVE_POINTS = 200

# where a categorical input's key is wrapped in its axis label
LABEL_WIDTH = 60

# how opaque the tint under the ideal PDF is, light enough that the bars keep their own color
PDF_TINT = 0.12

# a discrete input expected to reach more integers than this gets bars that hold several, since a bar for each would be too thin to see
MAX_INTEGER_BARS = 100

TRIAL_FOLDER = re.compile(r"trial_(\d+)$")

type Bins = int | tuple[int, ...]
"""A bin count, or the edges of the bins, which trendify takes as whole numbers."""


class InputColors(TypedDict):
    """The color of each thing drawn on an input's plot. Each is any color matplotlib takes: a name, a hex string, or a `trendify.Color`."""

    drawn: str
    """The histogram of what the trials drew."""

    nominal: str
    """The vertical line at the nominal."""

    ideal: str
    """The PDF or PMF of the distribution."""


DEFAULT_COLORS: InputColors = {
    "drawn": trendify.Color.CYAN_600,
    "nominal": trendify.Color.ROSE_500,
    "ideal": trendify.Color.VIOLET_600,
}


class _Look(BaseModel):
    """How the plots are drawn and tagged, the same for every input."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    colors: InputColors
    renderer: trendify.Rastered | trendify.Vector
    grid: trendify.Grid
    pdf_fill: trendify.FillStyle | None
    figure_size: tuple[float, float] | None
    tag_prefixes: tuple[tuple[str | int, ...], ...]


def as_tag_prefixes(
    tag_prefix: trendify.Tag | trendify.Tags,
) -> tuple[tuple[str | int, ...], ...]:
    """The prefixes a record generator's `tag_prefix` names. A tuple is one tag and a list is several, so each place the plots go is a tuple."""
    tags = tag_prefix if isinstance(tag_prefix, list) else [tag_prefix]
    return tuple(tag if isinstance(tag, tuple) else (tag,) for tag in tags)


def _pdf_fill(
    pdf_fill: trendify.FillStyle | bool, color: str
) -> trendify.FillStyle | None:
    """The style the area under the PDF is shaded with, where `True` is a tint of the curve's `color`."""
    if pdf_fill is True:
        red, green, blue, _ = to_rgba(color)
        return trendify.FillStyle(color=(red, green, blue, PDF_TINT))
    return pdf_fill or None


def is_first_trial(trial_dir: Path) -> bool:
    """Whether `trial_dir` is the trial that adds what a plot needs only once: the lowest numbered trial of its job, which is the nominal run, trial 0, unless the job left it out."""
    trial_dir = trial_dir.resolve()
    _, first = _plan(trial_dir.parent.parent, warn=False)
    return first is not None and _trial_number(trial_dir) == first


def generate_records(
    trial_dir: Path,
    *,
    bins: int | Mapping[str, int] | None = None,
    inputs: str | Collection[str] | None = None,
    categories: str | Collection[str] | None = None,
    colors: InputColors | None = None,
    renderer: trendify.Rastered | trendify.Vector | None = None,
    grid: trendify.Grid | None = None,
    pdf_fill: trendify.FillStyle | bool = True,
    figure_size: tuple[float, float] | None = None,
    tag_prefix: trendify.Tag | trendify.Tags = "inputs",
    warn: bool = True,
) -> trendify.RecordList:
    """
    Returns one trial's draws as histogram entries for each input. The job's first trial also returns each input's format, nominal line and ideal curve.

    Give trendify every trial of one job and no more, since the curve is scaled to all of the draws. Permutation inputs are left out.

    Args:
        trial_dir: A trial's folder, `<workdir>/trials/<trial>`.
        bins: A bin count for every input, or a mapping from an input's name to its count. `None` picks them from the job's trial count.
        inputs: Names of the inputs to plot. `None` plots every input, unless `categories` is given.
        categories: Categories of the inputs to plot. An input is plotted if it is in `inputs` or in one of these.
        colors: The color of the bars, the nominal line and the ideal curve. Copy `DEFAULT_COLORS` to change one.
        renderer: `trendify.Rastered()` for an image, the default, or `trendify.Vector()` for an SVG.
        grid: The grid of each plot. `None` is trendify's MATLAB theme, and `trendify.Grid()` has none.
        pdf_fill: Shading under the ideal PDF. `True` is a light tint of the ideal color, `False` is none, and a `trendify.FillStyle` styles it, such as with a `hatch`.
        figure_size: Width and height of each plot in inches.
        tag_prefix: What each plot's tag starts with, which sets its folder. A list writes every plot under each prefix.
        warn: Whether to log a warning for anything that looks wrong.

    Returns:
        The records, tagged `(*tag_prefix, <category>, <name>)`.

    """
    _check_bins(bins)
    names, kinds = _as_names(inputs), _as_names(categories)

    records: trendify.RecordList = []
    trial_dir = trial_dir.resolve()
    job_dir = trial_dir.parent.parent
    dists = read_distributions(job_dir)
    if not dists:
        # an optimization need not draw anything, since its design variables are not distributions
        status = read_job_status(job_dir, warn=False)
        if warn and (status is None or status.job_type != JobType.OPTIMIZE):
            logger.warning(
                f"No input distributions in {job_dir}, so no histograms. This reads one trial's folder, `<workdir>/trials/<trial>`, and the distributions in the workdir above it"
            )
        return records

    look = _Look(
        colors=colors if colors is not None else DEFAULT_COLORS,
        renderer=renderer if renderer is not None else trendify.Rastered(),
        grid=grid
        if grid is not None
        else trendify.Grid.from_theme(trendify.GridTheme.MATLAB),
        pdf_fill=_pdf_fill(pdf_fill, (colors or DEFAULT_COLORS)["ideal"]),
        figure_size=figure_size,
        tag_prefixes=as_tag_prefixes(tag_prefix),
    )
    n_trial, first = _plan(job_dir, warn=warn)
    plotted: list[stochas.AnyDist] = [
        dist
        for dist in dists.values()
        if not isinstance(dist, stochas.PermutationDistribution)
        and _selected(dist, names, kinds)
    ]
    edges = {dist.name: _bins_for(dist, n_trial, bins) for dist in plotted}

    own = read_named_values(trial_dir)
    for dist in plotted:
        _add_entries(records, dist, own, edges[dist.name], look)

    if _trial_number(trial_dir) == first:
        if warn:
            _warn_unmatched(dists, names, kinds)
            _warn_wide(plotted, n_trial, bins)
        draws = _read_draws(job_dir)
        for dist in plotted:
            _add_plot_records(records, dist, draws, edges[dist.name], look, warn=warn)
    return records


def read_job_status(job_dir: Path, *, warn: bool = True) -> JobStatus | None:
    """The job's `job_status.json`, or `None` when the workdir has none or it cannot be read. Only a file that is there and cannot be read is warned about, since a job without one is not wrong."""
    path = job_dir / JOB_STATUS_FNAME
    if not path.exists():
        return None
    try:
        return JobStatus.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        if warn:
            logger.warning(
                f"Could not read {path} ({exc}), so the trials are counted from their folders"
            )
        return None


def rice_bins(n_trials: int) -> int:
    """Rice's rule, twice the cube root of the trial count. It needs no data, so every trial and every continuous input of a job gets the same bins, and it grows slowly enough for a Monte Carlo of thousands of trials."""
    # the rounding keeps float noise on a perfect cube (`cbrt(27)` is a hair over 3) from adding a bin
    return max(1, math.ceil(round(2 * math.cbrt(n_trials), 9)))


def _check_bins(bins: int | Mapping[str, int] | None) -> None:
    if bins is None:
        return
    counts = list(bins.values()) if isinstance(bins, Mapping) else [bins]
    if any(count < 1 for count in counts):
        msg = f"bins must be at least 1, got {bins}"
        logger.error(msg)
        raise ValueError(msg)


def _as_names(names: str | Collection[str] | None) -> frozenset[str] | None:
    """The names to select, with a lone name taken as one name and not as its letters."""
    if names is None:
        return None
    return frozenset([names] if isinstance(names, str) else names)


def _selected(
    dist: stochas.AnyDist, names: frozenset[str] | None, kinds: frozenset[str] | None
) -> bool:
    if names is None and kinds is None:
        return True
    return (names is not None and dist.name in names) or (
        kinds is not None and dist.category in kinds
    )


def _warn_unmatched(
    dists: stochas.DistributionDict,
    names: frozenset[str] | None,
    kinds: frozenset[str] | None,
) -> None:
    """Says which names and categories asked for match no input, since a misspelling would otherwise plot nothing, quietly."""
    known = {dist.name for dist in dists.values()}
    for name in sorted((names or frozenset()) - known):
        logger.warning(f"No input is named {name}")
    present = {dist.category for dist in dists.values()}
    for kind in sorted((kinds or frozenset()) - present):
        logger.warning(f"No input is in the category {kind}")


def _trial_number(folder: Path) -> int | None:
    """The number in a trial folder's name, `None` for a folder that is not a trial's."""
    found = TRIAL_FOLDER.search(folder.name)
    return int(found[1]) if found else None


def _plan(job_dir: Path, *, warn: bool) -> tuple[int, int | None]:
    """How many trials the job has and the number of its first. From `job_status.json`, so a trial need not look at the others, else from the trial folders."""
    status = read_job_status(job_dir, warn=warn)
    if status is not None:
        return status.n_trial, min(status.trial_nums, default=None)
    numbers = sorted(
        n
        for folder in (job_dir / "trials").glob("trial_*")
        if (n := _trial_number(folder)) is not None
    )
    return len(numbers), numbers[0] if numbers else None


def _read_draws(job_dir: Path) -> list[dict[str, Any]]:
    """What each trial saved, in trial order. A trial that saved nothing is an empty dict."""
    folders = sorted((job_dir / "trials").glob("trial_*"))
    return [read_named_values(folder) for folder in folders if folder.is_dir()]


def _bins_for(
    dist: stochas.AnyDist, n_trial: int, bins: int | Mapping[str, int] | None
) -> Bins:
    """The bins of one input: a bar for each choice of a categorical one, else what was asked for it, else the default."""
    if isinstance(dist, stochas.CategoricalDistribution):
        return tuple(range(len(dist.choices) + 1))
    asked = _asked(dist, bins)
    return asked if asked is not None else _default_bins(dist, n_trial)


def _asked(dist: stochas.AnyDist, bins: int | Mapping[str, int] | None) -> int | None:
    """The bin count given for one input, `None` when it was left to the default."""
    asked: int | None = bins.get(dist.name) if isinstance(bins, Mapping) else bins
    return asked


def _expected_range(
    dist: stochas.DiscreteDistribution[Any], n_trial: int
) -> tuple[int, int]:
    """The least and the most integer a draw is expected to reach."""
    # a draw past either end would be left out of the histogram, so the ends are taken far enough out that one is unlikely
    tail = 0.01 / max(n_trial, 1)
    return (
        math.floor(float(dist.ppf(tail))),
        math.ceil(float(dist.ppf(1 - tail))),
    )


def _default_bins(dist: stochas.AnyDist, n_trial: int) -> Bins:
    """From the trial count alone, since every trial has to give the same bins before any can see the others' draws. A discrete input gets the edges of a bar for each integer from the least to the most its draws are expected to reach, which a count of bins could not give: the range the draws turn out to span is not known yet, and bars that do not line up with the integers have gaps and double bars. Past `MAX_INTEGER_BARS` integers it gets the count of a continuous input, and each bar holds several."""
    if isinstance(dist, stochas.DiscreteDistribution):
        low, high = _expected_range(dist, n_trial)
        if high - low + 1 <= MAX_INTEGER_BARS:
            return tuple(range(low, high + 2))
    return rice_bins(n_trial)


def _warn_wide(
    plotted: list[stochas.AnyDist], n_trial: int, bins: int | Mapping[str, int] | None
) -> None:
    """Says which discrete inputs reach too many integers for a bar each, since their bars hold several. An input given its bins is left out, as its bars were chosen."""
    for dist in plotted:
        if (
            not isinstance(dist, stochas.DiscreteDistribution)
            or isinstance(dist, stochas.CategoricalDistribution)
            or _asked(dist, bins) is not None
        ):
            continue
        low, high = _expected_range(dist, n_trial)
        if high - low + 1 > MAX_INTEGER_BARS:
            logger.warning(
                f"{dist.name} is expected to reach {high - low + 1} integers, more than the {MAX_INTEGER_BARS} that get a bar each, so each of its bars holds several. Give `bins` for it to choose the count, or `warn=False` to stop this message"
            )


def _tags(dist: stochas.AnyDist, look: _Look) -> trendify.Tags:
    return [(*prefix, dist.category, dist.name) for prefix in look.tag_prefixes]


def _drawn_values(
    dist: stochas.AnyDist, draws: list[dict[str, Any]]
) -> NDArray[np.float64]:
    """Every number the trials drew for `dist`, in the unit it was declared in. For a categorical input it is the position of each choice drawn, since a choice is not a number."""
    if isinstance(dist, stochas.CategoricalDistribution):
        position = {str(choice): i for i, choice in enumerate(dist.choices)}
        labels = _drawn_labels(dist, draws)
        return np.array([position[x] for x in labels if x in position], dtype=float)
    found = (sampled_values_in_dist_unit(named, dist) for named in draws)
    return np.array([v for values in found if values for v in values], dtype=float)


def _drawn_labels(
    dist: stochas.CategoricalDistribution[Any], draws: list[dict[str, Any]]
) -> list[str]:
    """Every choice the trials drew for `dist`, as the text its choices are keyed by in the saved distributions. A choice that is a number was saved as one."""
    labels: list[str] = []
    for named in draws:
        found = extract_sampled_labels(named, dist.name)
        if found is None:
            numbers = extract_sampled_values(named, dist.name)
            found = [f"{number:g}" for number in numbers] if numbers else []
        labels.extend(found)
    return labels


def _add_entries(
    records: trendify.RecordList,
    dist: stochas.AnyDist,
    named: dict[str, Any],
    bins: Bins,
    look: _Look,
) -> None:
    """Adds this trial's draws of one input to its histogram."""
    # every trial's style has to be equal, or the entries are binned as separate histograms
    style = trendify.HistogramStyle(
        label="drawn", bins=bins, color=look.colors["drawn"]
    )
    for value in _drawn_values(dist, [named]):
        trendify.HistogramEntry(
            tags=_tags(dist, look), value=float(value), style=style
        ).append_to_list(records)


def _add_plot_records(
    records: trendify.RecordList,
    dist: stochas.AnyDist,
    draws: list[dict[str, Any]],
    bins: Bins,
    look: _Look,
    *,
    warn: bool,
) -> None:
    """Adds the plot's format, the nominal line and the ideal curve for one input. Adds nothing when no trial drew a number for it."""
    values = _drawn_values(dist, draws)
    if values.size == 0:
        if warn:
            logger.warning(f"No trial drew a number for {dist.name}, so no histogram")
        return

    tags = _tags(dist, look)
    edges = (
        np.histogram_bin_edges(values, bins=bins)
        if isinstance(bins, int)
        else np.asarray(bins, dtype=float)
    )
    fmt = trendify.Format2D(
        tags=tags,
        title_ax=dist.display_name or dist.name,
        label_x=_axis_label(dist),
        label_y="Count",
        grid=look.grid,
        renderer=look.renderer,
    )
    if look.figure_size is not None:
        fmt.figure_width, fmt.figure_height = look.figure_size
    fmt.append_to_list(records)

    nominal = _nominal(dist)
    if nominal is not None:
        trendify.AxLine(
            tags=tags,
            value=nominal,
            orientation=trendify.LineOrientation.VERTICAL,
            pen=trendify.Pen(
                label="nominal",
                color=look.colors["nominal"],
                size=2,
                linestyle="--",
                zorder=5,
            ),
        ).append_to_list(records)

    ideal = look.colors["ideal"]
    if isinstance(dist, stochas.CategoricalDistribution):
        choices = np.arange(len(dist.choices), dtype=float)
        mass = np.asarray(dist.probabilities, dtype=float)
        _add_pmf(records, tags, choices, mass, values.size, edges, ideal)
    elif isinstance(dist, stochas.DiscreteDistribution):
        integers = np.arange(np.floor(edges[0]), np.ceil(edges[-1]) + 1)
        integers = integers[(integers >= edges[0]) & (integers <= edges[-1])]
        mass = np.asarray(dist.pmf(integers), dtype=float)
        _add_pmf(records, tags, integers, mass, values.size, edges, ideal)
    else:
        _add_pdf(records, tags, dist, values.size, edges, ideal, look.pdf_fill)


def _axis_label(dist: stochas.AnyDist) -> str:
    """The input's name and unit. For a categorical input, its name and which number is which choice, since the bars are numbered and trendify cannot name them."""
    name = dist.display_name or dist.name
    if isinstance(dist, stochas.CategoricalDistribution):
        # a non-breaking space keeps a number and its choice on one line when the key is wrapped
        key = ", ".join(
            f"{i}\u00a0=\u00a0{choice}" for i, choice in enumerate(dist.choices)
        )
        return textwrap.fill(f"{name} ({key})", width=LABEL_WIDTH)
    return f"{name} ({dist.unit})" if dist.unit is not None else name


def _nominal(dist: stochas.AnyDist) -> float | None:
    """Where the nominal line goes. For a categorical input that is the middle of the bar of the nominal choice."""
    if not dist.has_nominal:
        return None
    if isinstance(dist, stochas.CategoricalDistribution):
        choices = [str(choice) for choice in dist.choices]
        label = str(dist.nominal)
        return choices.index(label) + 0.5 if label in choices else None
    return split_nominal(dist.nominal)[0]


def _add_pdf(
    records: trendify.RecordList,
    tags: trendify.Tags,
    dist: stochas.ContinuousDistribution[Any],
    count: int,
    edges: NDArray[np.float64],
    color: str,
    fill: trendify.FillStyle | None,
) -> None:
    """Draws the PDF over the bars' range, scaled so its height is the count a bin would hold, and shades under it with `fill`."""
    # a density times a width is a probability, and times the draws is a count
    width = edges[1] - edges[0]
    x = np.linspace(edges[0], edges[-1], CURVE_POINTS)
    y = np.asarray(dist.pdf(x), dtype=float) * count * width
    finite = np.isfinite(y)
    trendify.Trace2D(
        tags=tags,
        x=x[finite],
        y=y[finite],
        pen=trendify.Pen(label="ideal PDF", color=color, size=2, zorder=10),
        fill=fill,
    ).append_to_list(records)


def _add_pmf(
    records: trendify.RecordList,
    tags: trendify.Tags,
    integers: NDArray[np.float64],
    mass: NDArray[np.float64],
    count: int,
    edges: NDArray[np.float64],
    color: str,
) -> None:
    """Draws the PMF as one marker at the middle of each bar, at the count that bin would hold. `mass` is the probability of each of `integers`, which a bar may hold several of."""
    # a value on an edge falls in the bin above it, except the last edge, which closes the last bin
    bin_of = np.minimum(
        np.searchsorted(edges, integers, side="right") - 1, len(edges) - 2
    )
    expected = np.zeros(len(edges) - 1)
    np.add.at(expected, bin_of, mass)

    trendify.Scatter2D(
        tags=tags,
        x=(edges[:-1] + edges[1:]) / 2,
        y=expected * count,
        marker=trendify.Marker(
            label="ideal PMF", color=color, symbol="o", size=40, zorder=10
        ),
    ).append_to_list(records)
