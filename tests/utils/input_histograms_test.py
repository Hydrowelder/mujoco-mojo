# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import trendify

from mujoco_mojo.stochas import (
    AnyDist,
    CategoricalDistribution,
    DistName,
    DiscreteUniformDistribution,
    DistributionDict,
    NormalDistribution,
    PermutationDistribution,
    PoissonDistribution,
    TriangularDistribution,
    UniformDistribution,
    UnitSystem,
)
from mujoco_mojo.utils.defaults import (
    NAMED_VALUES_FNAME,
    STOCHAS_DIR_NAME,
    STOCHAS_DISTS_FNAME,
)
from mujoco_mojo.utils.post_processing.common import (
    is_first_trial,
    read_job_status,
    rice_bins,
)
from mujoco_mojo.utils.post_processing.input_histograms import (
    DEFAULT_COLORS,
    InputColors,
    generate_records,
)
from mujoco_mojo.utils.statusing import (
    JOB_STATUS_FNAME,
    ExecutionMode,
    JobStatus,
    JobType,
)

# a draw is a value, or a value and the unit it was stored in
type Draw = float | str | tuple[float, str]
UNIFORM_TAGS: trendify.Tags = [("inputs", "uncategorized", "drift")]


def uniform(name: str = "drift") -> UniformDistribution:
    return UniformDistribution(
        name=DistName(name), nominal=0.5, low=0.0, high=1.0, category="uncategorized"
    )


def trial_folder(workdir: Path, number: int) -> Path:
    return workdir / "trials" / f"trial_{number:03d}"


def write_job(
    workdir: Path,
    dists: list[AnyDist],
    trials: list[dict[str, Draw]],
    first: int = 0,
) -> Path:
    """A workdir as a job leaves it: the distributions in `stochas/`, and each trial's draws in its own folder, numbered from `first`."""
    table = DistributionDict()
    for dist in dists:
        table.update(dist)
    (workdir / STOCHAS_DIR_NAME).mkdir(parents=True)
    (workdir / STOCHAS_DIR_NAME / STOCHAS_DISTS_FNAME).write_text(
        table.model_dump_json()
    )
    for offset, draws in enumerate(trials):
        folder = trial_folder(workdir, first + offset)
        folder.mkdir(parents=True)
        named: dict[str, Any] = {}
        for name, draw in draws.items():
            value, unit = draw if isinstance(draw, tuple) else (draw, None)
            named[name] = {"stored_value": [value]}
            if unit is not None:
                named[name]["unit"] = {"name": unit}
        (folder / NAMED_VALUES_FNAME).write_text(json.dumps(named))
    return workdir


def uniform_job(workdir: Path, values: list[float], first: int = 0) -> Path:
    return write_job(workdir, [uniform()], [{"drift": v} for v in values], first=first)


def write_status(
    workdir: Path, trial_nums: list[int], job_type: JobType = JobType.MONTE_CARLO
) -> None:
    """A `job_status.json` for a job with these trials."""
    JobStatus(
        job_type=job_type,
        execution_mode=ExecutionMode.LOCAL,
        workdir=workdir,
        n_proc=1,
        padding_style="03d",
        seed=0,
        generator=("generate", None, None),
        runtime=("runtime", None, None),
        objective=("objective", None, None),
        trial_nums=trial_nums,
    ).dump_to_path(workdir / JOB_STATUS_FNAME)


def generate_all(workdir: Path, **kwargs: Any) -> trendify.RecordList:
    """What trendify does: the generator on each trial folder, in order."""
    records: trendify.RecordList = []
    for folder in sorted((workdir / "trials").glob("trial_*")):
        records.extend(generate_records(folder, **kwargs))
    return records


def of_type[R: trendify.Record](records: trendify.RecordList, kind: type[R]) -> list[R]:
    return [r for r in records if isinstance(r, kind)]


def bins_of(records: trendify.RecordList) -> set[Any]:
    return {e.style.bins for e in of_type(records, trendify.HistogramEntry)}


def tables_of(records: trendify.RecordList) -> dict[str, dict[tuple[Any, Any], Any]]:
    """The cells of each table of inputs, by its name and then by row and column."""
    tables: dict[str, dict[tuple[Any, Any], Any]] = {}
    for entry in of_type(records, trendify.TableEntry):
        (tag,) = entry.tags
        assert isinstance(tag, tuple)
        tables.setdefault(str(tag[-1]), {})[entry.row, entry.col] = entry.value
    return tables


class TestTheTableOfInputs:
    def test_each_trial_adds_its_row_and_the_nominal_is_by_itself(
        self, tmp_path: Path
    ) -> None:
        records = generate_all(uniform_job(tmp_path, [0.5, 0.1, 0.9]))

        assert tables_of(records) == {
            "nominal": {("0", "drift"): 0.5},
            "trials": {("1", "drift"): 0.1, ("2", "drift"): 0.9},
        }
        assert {e.tags[0] for e in of_type(records, trendify.TableEntry)} == {
            ("inputs", "tables", "nominal"),
            ("inputs", "tables", "trials"),
        }

    def test_an_optimization_has_no_nominal_to_set_apart(self, tmp_path: Path) -> None:
        workdir = uniform_job(tmp_path, [0.5, 0.1])
        write_status(workdir, [0, 1], job_type=JobType.OPTIMIZE)

        records = generate_all(workdir)

        assert tables_of(records) == {
            "trials": {("0", "drift"): 0.5, ("1", "drift"): 0.1}
        }

    def test_a_cell_is_in_the_unit_the_distribution_was_declared_in(
        self, tmp_path: Path
    ) -> None:
        dist = NormalDistribution(
            name=DistName("leg"),
            nominal=10.0,
            mu=10.0,
            sigma=0.5,
            unit=UnitSystem.si().inch,
            display_name="Leg length",
        )
        workdir = write_job(tmp_path, [dist], [{"leg": (0.254, "m")}])

        (entry,) = of_type(generate_all(workdir), trendify.TableEntry)

        assert (entry.col, entry.unit) == ("Leg length (inch)", "inch")
        assert entry.value == pytest.approx(10.0)

    def test_a_categorical_cell_is_the_choice_drawn(self, tmp_path: Path) -> None:
        mode = CategoricalDistribution(
            name=DistName("mode"), choices={"slow": 0.5, "fast": 0.5}
        )
        workdir = write_job(tmp_path, [mode], [{"mode": "fast"}])

        assert tables_of(generate_all(workdir)) == {"nominal": {("0", "mode"): "fast"}}

    def test_only_the_inputs_asked_for_get_a_column(self, tmp_path: Path) -> None:
        workdir = write_job(
            tmp_path, [uniform("drift"), uniform("lag")], [{"drift": 0.2, "lag": 0.4}]
        )

        records = generate_all(workdir, inputs="lag")

        assert tables_of(records) == {"nominal": {("0", "lag"): 0.4}}


def test_a_continuous_input_gets_a_format_a_histogram_a_nominal_and_a_pdf(
    tmp_path: Path,
) -> None:
    values = [i / 10 for i in range(11)]
    records = generate_all(uniform_job(tmp_path, values))

    (fmt,) = of_type(records, trendify.Format2D)
    assert fmt.tags == UNIFORM_TAGS
    assert fmt.label_x == "drift"
    assert fmt.label_y == "Count"

    entries = of_type(records, trendify.HistogramEntry)
    assert [e.value for e in entries] == pytest.approx(values)
    assert all(e.tags == UNIFORM_TAGS for e in entries)

    (nominal,) = of_type(records, trendify.AxLine)
    assert nominal.value == 0.5
    assert nominal.orientation == trendify.LineOrientation.VERTICAL
    assert nominal.pen.label == "nominal"

    (curve,) = of_type(records, trendify.Trace2D)
    assert curve.pen.label == "ideal PDF"
    assert curve.x[0] == pytest.approx(0.0)
    assert curve.x[-1] == pytest.approx(1.0)
    assert not of_type(records, trendify.Scatter2D)


class TestTheFirstTrial:
    """A plot needs its format, its nominal and its curve once. Trendify keeps every `AxLine` and `Trace2D` it is given, so only one trial adds them."""

    def test_a_later_trial_adds_only_its_own_draw(self, tmp_path: Path) -> None:
        workdir = uniform_job(tmp_path, [0.1, 0.4, 0.9])

        records = generate_records(trial_folder(workdir, 1))

        (entry,) = of_type(records, trendify.HistogramEntry)
        assert entry.value == pytest.approx(0.4)
        assert len(of_type(records, trendify.TableEntry)) == 1
        assert len(records) == 2

    def test_the_first_trial_adds_the_rest_and_its_own_draw(
        self, tmp_path: Path
    ) -> None:
        workdir = uniform_job(tmp_path, [0.1, 0.4, 0.9])

        records = generate_records(trial_folder(workdir, 0))

        assert len(of_type(records, trendify.HistogramEntry)) == 1
        assert len(of_type(records, trendify.Format2D)) == 1
        assert len(of_type(records, trendify.AxLine)) == 1
        assert len(of_type(records, trendify.Trace2D)) == 1

    def test_the_curve_counts_the_draws_of_every_trial(self, tmp_path: Path) -> None:
        values = [0.0, 0.1, 0.4, 0.5, 0.7, 0.8, 1.0]
        workdir = uniform_job(tmp_path, values)

        (curve,) = of_type(
            generate_records(trial_folder(workdir, 0), bins=4), trendify.Trace2D
        )

        assert curve.y == pytest.approx(len(values) * 0.25)

    def test_it_is_the_lowest_trial_number_in_the_job_status(
        self, tmp_path: Path
    ) -> None:
        workdir = uniform_job(tmp_path, [0.1, 0.4, 0.9], first=3)
        write_status(workdir, [3, 4, 5])

        assert of_type(generate_records(trial_folder(workdir, 3)), trendify.Format2D)
        assert not of_type(
            generate_records(trial_folder(workdir, 4)), trendify.Format2D
        )

    def test_without_a_job_status_it_is_the_first_trial_folder(
        self, tmp_path: Path
    ) -> None:
        workdir = uniform_job(tmp_path, [0.1, 0.4, 0.9], first=3)

        assert of_type(generate_records(trial_folder(workdir, 3)), trendify.Format2D)
        assert not of_type(
            generate_records(trial_folder(workdir, 4)), trendify.Format2D
        )

    def test_a_trial_that_saved_nothing_adds_no_entries(self, tmp_path: Path) -> None:
        workdir = uniform_job(tmp_path, [0.2, 0.4])
        (workdir / "trials" / "trial_002").mkdir()

        records = generate_all(workdir)

        assert len(of_type(records, trendify.HistogramEntry)) == 2


@pytest.mark.parametrize(
    ("trials", "bins"), [(0, 1), (1, 2), (8, 4), (27, 6), (1000, 20)]
)
def test_rice_bins_grow_with_the_cube_root_of_the_trials(
    trials: int, bins: int
) -> None:
    assert rice_bins(trials) == bins


class TestTheBins:
    def test_they_follow_the_trial_count_in_the_job_status(
        self, tmp_path: Path
    ) -> None:
        """Thirty folders have draws but the job says it has eight trials: the count is the job's."""
        workdir = uniform_job(tmp_path, [i / 29 for i in range(30)])
        write_status(workdir, list(range(8)))

        assert bins_of(generate_all(workdir)) == {rice_bins(8)}

    def test_without_a_job_status_they_follow_the_trial_folders(
        self, tmp_path: Path
    ) -> None:
        workdir = uniform_job(tmp_path, [0.0, 0.1, 0.1, 0.2, 0.5, 0.5, 0.6, 0.9, 1.0])

        assert read_job_status(workdir) is None
        assert bins_of(generate_all(workdir)) == {rice_bins(9)}

    def test_a_job_status_that_cannot_be_read_is_not_used(self, tmp_path: Path) -> None:
        workdir = uniform_job(tmp_path, [0.0, 0.1, 0.1, 0.2, 0.5, 0.5, 0.6, 0.9, 1.0])
        (workdir / JOB_STATUS_FNAME).write_text("{ not a job")

        assert read_job_status(workdir) is None
        assert bins_of(generate_all(workdir)) == {rice_bins(9)}

    def test_every_trial_gets_the_same(self, tmp_path: Path) -> None:
        """Entries with different bins would be drawn as separate histograms."""
        workdir = uniform_job(tmp_path, [i / 20 for i in range(21)])

        assert len(bins_of(generate_all(workdir))) == 1

    def test_those_given_are_the_bins_drawn(self, tmp_path: Path) -> None:
        records = generate_all(uniform_job(tmp_path, [0.0, 0.3, 0.6, 1.0]), bins=7)

        assert bins_of(records) == {7}

    @pytest.mark.parametrize("bins", [0, -3])
    def test_fewer_than_one_is_refused(self, tmp_path: Path, bins: int) -> None:
        workdir = uniform_job(tmp_path, [0.2])

        with pytest.raises(ValueError, match="bins must be at least 1"):
            generate_records(trial_folder(workdir, 0), bins=bins)

    def test_a_discrete_input_gets_the_edges_of_a_bar_for_each_integer(
        self, tmp_path: Path
    ) -> None:
        """Seven trials of a Poisson with a mean of 2 are expected to reach from 0 to 7 (past the 99.8th percentile), and a bar spans from its integer to the next."""
        dist = PoissonDistribution(name=DistName("hits"), nominal=2, lam=2.0)
        workdir = write_job(
            tmp_path, [dist], [{"hits": v} for v in [0, 1, 1, 2, 2, 2, 3]]
        )

        assert bins_of(generate_all(workdir)) == {tuple(range(9))}

    def test_a_bar_for_each_integer_stops_at_a_hundred_of_them(
        self, tmp_path: Path
    ) -> None:
        def bins_for(high: int, folder: Path) -> set[Any]:
            dist = DiscreteUniformDistribution(
                name=DistName("n"), nominal=0, low=0, high=high
            )
            workdir = write_job(folder, [dist], [{"n": v} for v in (0, 1, 2)])
            return bins_of(generate_all(workdir))

        assert bins_for(99, tmp_path / "a") == {tuple(range(101))}
        assert bins_for(100, tmp_path / "b") == {rice_bins(3)}

    def test_a_wide_discrete_input_is_marked_by_a_bar_for_each_group_of_integers(
        self, tmp_path: Path
    ) -> None:
        dist = DiscreteUniformDistribution(
            name=DistName("n"), nominal=0, low=0, high=1_000_000
        )
        values = [10, 200_000, 500_000, 900_000]
        workdir = write_job(tmp_path, [dist], [{"n": v} for v in values])

        records = generate_all(workdir)

        (marks,) = of_type(records, trendify.Scatter2D)
        assert len(marks.x) == rice_bins(len(values))
        assert sum(marks.y) == pytest.approx(
            len(values) * (900_000 - 10) / 1_000_001, rel=1e-3
        )

    def test_a_wide_discrete_input_is_warned_about_once(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        dist = DiscreteUniformDistribution(
            name=DistName("n"), nominal=0, low=0, high=1_000
        )
        workdir = write_job(tmp_path, [dist], [{"n": v} for v in (0, 500, 900)])

        with caplog.at_level(logging.WARNING):
            generate_all(workdir)

        (said,) = [r.getMessage() for r in caplog.records]
        assert said.startswith("n is expected to reach 995 integers")

    def test_it_is_not_warned_about_when_asked_not_to_or_when_bins_are_given(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        dist = DiscreteUniformDistribution(
            name=DistName("n"), nominal=0, low=0, high=1_000
        )
        workdir = write_job(tmp_path, [dist], [{"n": v} for v in (0, 500, 900)])

        with caplog.at_level(logging.WARNING):
            generate_all(workdir, warn=False)
            generate_all(workdir, bins=5)
            generate_all(workdir, bins={"n": 5})

        assert not caplog.records

    def test_warn_false_quiets_the_other_warnings_too(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        workdir = two_inputs(tmp_path)
        (workdir / JOB_STATUS_FNAME).write_text("not json")

        with caplog.at_level(logging.WARNING):
            generate_all(workdir, inputs="mas", warn=False)
        assert not caplog.records

        with caplog.at_level(logging.WARNING):
            generate_all(workdir, inputs="mas")
        assert len(caplog.records) > 1


def test_the_curve_follows_the_density_of_the_distribution(tmp_path: Path) -> None:
    dist = NormalDistribution(
        name=DistName("mass"), nominal=10.0, mu=10.0, sigma=1.0, category="body"
    )
    values = [8.0, 9.0, 9.5, 10.0, 10.5, 11.0, 12.0]
    workdir = write_job(tmp_path, [dist], [{"mass": v} for v in values])

    records = generate_all(workdir, bins=4)

    (curve,) = of_type(records, trendify.Trace2D)
    # the data span 8 to 12 in 4 bins, so a bin is 1 wide
    expected = float(dist.pdf(10.0)) * len(values) * 1.0
    assert np.interp(10.0, curve.x, curve.y) == pytest.approx(expected, rel=1e-3)


def test_the_curve_runs_smoothly_out_to_the_ends(tmp_path: Path) -> None:
    dist = NormalDistribution(name=DistName("mass"), nominal=10.0, mu=10.0, sigma=1.0)
    values = [8.0, 9.0, 9.5, 10.0, 10.5, 11.0, 12.0]
    workdir = write_job(tmp_path, [dist], [{"mass": v} for v in values])

    (curve,) = of_type(generate_all(workdir, bins=4), trendify.Trace2D)

    # rising to the mean and falling after it, with no flat stretch at either end. the step across the mean itself is level
    steps = np.diff(np.asarray(curve.y))
    half = len(steps) // 2
    assert np.all(steps[:half] > 0)
    assert np.all(steps[half + 1 :] < 0)


def test_the_curve_keeps_the_sharp_peak_of_a_triangular_input(tmp_path: Path) -> None:
    dist = TriangularDistribution(
        name=DistName("size"), nominal=0.5, low=0.0, mode=0.5, high=1.0
    )
    values = [0.04, 0.2, 0.4, 0.5, 0.6, 0.8, 0.98]
    workdir = write_job(tmp_path, [dist], [{"size": v} for v in values])

    (curve,) = of_type(generate_all(workdir, bins=5), trendify.Trace2D)

    # both sides of the density are straight, so the curve bends only at the mode
    bends = np.abs(np.diff(np.asarray(curve.y), 2)) > 1e-9
    assert bends.sum() <= 2


def test_each_input_is_tagged_with_its_category_and_name(tmp_path: Path) -> None:
    dist = NormalDistribution(
        name=DistName("mass"), nominal=10.0, mu=10.0, sigma=1.0, category="body"
    )
    workdir = write_job(tmp_path, [dist, uniform()], [{"mass": 10.0, "drift": 0.5}])

    records = generate_all(workdir)

    assert {e.tags[0] for e in of_type(records, trendify.Format2D)} == {
        ("inputs", "body", "mass"),
        ("inputs", "uncategorized", "drift"),
    }


def test_a_discrete_input_gets_a_pmf_marker_on_each_bar(tmp_path: Path) -> None:
    dist = PoissonDistribution(name=DistName("hits"), nominal=2, lam=2.0)
    values = [0, 1, 1, 2, 2, 2, 3]
    workdir = write_job(tmp_path, [dist], [{"hits": v} for v in values])

    records = generate_all(workdir)

    # a bar for each integer from 0 to 7, so a marker in the middle of each, at the count that integer is expected to have. the last bar includes its upper edge, so a draw of 8 would be counted in it, and the marker allows for that
    mass = np.asarray(dist.pmf(np.arange(9)))
    expected = np.append(mass[:7], mass[7] + mass[8])
    (marks,) = of_type(records, trendify.Scatter2D)
    assert marks.marker is not None
    assert marks.marker.label == "ideal PMF"
    assert marks.x == pytest.approx(np.arange(8) + 0.5)
    assert marks.y == pytest.approx(len(values) * expected)
    assert not of_type(records, trendify.Trace2D)


def test_a_pmf_marker_adds_up_the_values_that_share_a_bar(tmp_path: Path) -> None:
    dist = PoissonDistribution(name=DistName("hits"), nominal=2, lam=2.0)
    values = [0, 1, 1, 2, 2, 2, 3]
    workdir = write_job(tmp_path, [dist], [{"hits": v} for v in values])

    records = generate_all(workdir, bins=2)

    # the edges are 0, 1.5 and 3: 0 and 1 are in the first bar, and 2 and 3 in the second, which includes its upper edge
    mass = np.asarray(dist.pmf(np.arange(4)))
    (marks,) = of_type(records, trendify.Scatter2D)
    assert marks.x == pytest.approx([0.75, 2.25])
    assert marks.y == pytest.approx(
        len(values) * np.array([mass[0] + mass[1], mass[2] + mass[3]])
    )


def test_an_input_no_trial_drew_is_left_out(tmp_path: Path) -> None:
    workdir = write_job(tmp_path, [uniform("drift"), uniform("lag")], [{"drift": 0.2}])

    records = generate_all(workdir)

    assert {e.tags[0] for e in of_type(records, trendify.Format2D)} == {UNIFORM_TAGS[0]}


def test_draws_are_binned_in_the_unit_the_distribution_was_declared_in(
    tmp_path: Path,
) -> None:
    """A draw is saved in the model's base unit (meters) while the distribution, its nominal and its curve are in inches."""
    us = UnitSystem.si()
    dist = NormalDistribution(
        name=DistName("leg"),
        nominal=10.0,
        mu=10.0,
        sigma=0.5,
        unit=us.inch,
        display_name="Leg length",
    )
    workdir = write_job(
        tmp_path, [dist], [{"leg": (0.254, "m")}, {"leg": (0.2667, "m")}]
    )

    records = generate_all(workdir)

    (fmt,) = of_type(records, trendify.Format2D)
    assert fmt.label_x == "Leg length (inch)"
    values = [e.value for e in of_type(records, trendify.HistogramEntry)]
    assert values == pytest.approx([10.0, 10.5])


def test_every_draw_is_the_same_value(tmp_path: Path) -> None:
    """A job run only at its nominal has no spread to bin."""
    records = generate_all(uniform_job(tmp_path, [0.5, 0.5, 0.5]))

    (curve,) = of_type(records, trendify.Trace2D)
    assert np.all(np.isfinite(curve.y))


def test_a_folder_with_no_distributions_above_it_gives_no_records(
    tmp_path: Path,
) -> None:
    """Such as the job's own folder, given where a trial's is meant."""
    workdir = uniform_job(tmp_path, [0.2, 0.4])
    (workdir / STOCHAS_DIR_NAME / STOCHAS_DISTS_FNAME).unlink()

    assert generate_all(workdir) == []
    assert generate_records(workdir) == []


@pytest.mark.parametrize(
    ("job_type", "warns"), [(JobType.OPTIMIZE, False), (JobType.MONTE_CARLO, True)]
)
def test_only_an_optimization_may_draw_nothing_without_a_warning(
    tmp_path: Path, job_type: JobType, warns: bool, caplog: pytest.LogCaptureFixture
) -> None:
    workdir = uniform_job(tmp_path, [0.2, 0.4])
    (workdir / STOCHAS_DIR_NAME / STOCHAS_DISTS_FNAME).unlink()
    write_status(workdir, [0, 1], job_type=job_type)

    assert generate_all(workdir) == []
    assert ("No input distributions" in caplog.text) is warns


class TestTheColors:
    def test_the_default_colors_are_used_when_none_are_given(
        self, tmp_path: Path
    ) -> None:
        records = generate_all(uniform_job(tmp_path, [0.2, 0.5, 0.8]))

        (entry, *_) = of_type(records, trendify.HistogramEntry)
        (nominal,) = of_type(records, trendify.AxLine)
        (curve,) = of_type(records, trendify.Trace2D)
        assert entry.style.color == DEFAULT_COLORS["drawn"]
        assert nominal.pen.color == DEFAULT_COLORS["nominal"]
        assert curve.pen.color == DEFAULT_COLORS["ideal"]

    def test_those_given_are_the_colors_drawn(self, tmp_path: Path) -> None:
        colors: InputColors = {"drawn": "black", "nominal": "#112233", "ideal": "green"}

        records = generate_all(uniform_job(tmp_path, [0.2, 0.5, 0.8]), colors=colors)

        (entry, *_) = of_type(records, trendify.HistogramEntry)
        (nominal,) = of_type(records, trendify.AxLine)
        (curve,) = of_type(records, trendify.Trace2D)
        assert entry.style.color == "black"
        assert nominal.pen.color == "#112233"
        assert curve.pen.color == "green"

    def test_the_ideal_color_is_the_color_of_the_pmf_markers_too(
        self, tmp_path: Path
    ) -> None:
        dist = PoissonDistribution(name=DistName("hits"), nominal=2, lam=2.0)
        workdir = write_job(tmp_path, [dist], [{"hits": v} for v in [0, 1, 2, 3]])
        colors: InputColors = {**DEFAULT_COLORS, "ideal": "green"}

        records = generate_all(workdir, colors=colors)

        (marks,) = of_type(records, trendify.Scatter2D)
        assert marks.marker is not None
        assert marks.marker.color == "green"


class TestTheRenderer:
    def test_a_plot_is_a_jpg_unless_told_otherwise(self, tmp_path: Path) -> None:
        records = generate_all(uniform_job(tmp_path, [0.2, 0.5, 0.8]))

        (fmt,) = of_type(records, trendify.Format2D)
        assert fmt.renderer == trendify.Rastered()
        assert fmt.renderer.filetype == ".jpg"

    def test_a_vector_renderer_gives_an_svg(self, tmp_path: Path) -> None:
        records = generate_all(
            uniform_job(tmp_path, [0.2, 0.5, 0.8]), renderer=trendify.Vector()
        )

        (fmt,) = of_type(records, trendify.Format2D)
        assert fmt.renderer == trendify.Vector()
        assert fmt.renderer.filetype == ".svg"

    def test_a_rastered_one_keeps_its_own_settings(self, tmp_path: Path) -> None:
        renderer = trendify.Rastered(filetype=".png", dpi=120)

        records = generate_all(
            uniform_job(tmp_path, [0.2, 0.5, 0.8]), renderer=renderer
        )

        (fmt,) = of_type(records, trendify.Format2D)
        assert fmt.renderer == renderer


def test_each_plot_has_the_matlab_grid(tmp_path: Path) -> None:
    records = generate_all(uniform_job(tmp_path, [0.2, 0.5, 0.8]))

    (fmt,) = of_type(records, trendify.Format2D)
    assert fmt.grid == trendify.Grid.from_theme(trendify.GridTheme.MATLAB)


def two_inputs(workdir: Path) -> Path:
    """Two inputs in different categories, each drawn by two trials."""
    mass = NormalDistribution(
        name=DistName("mass"), nominal=10.0, mu=10.0, sigma=1.0, category="body"
    )
    return write_job(
        workdir,
        [mass, uniform()],
        [{"mass": 9.5, "drift": 0.2}, {"mass": 10.5, "drift": 0.8}],
    )


def plot_tags(records: trendify.RecordList) -> set[trendify.Tag]:
    return {e.tags[0] for e in of_type(records, trendify.Format2D)}


class TestTheTrialThatAddsThingsOnce:
    @pytest.mark.parametrize(("numbers", "first"), [([0, 1, 2], 0), ([3, 4, 5], 3)])
    def test_it_is_the_lowest_numbered_of_the_job(
        self, tmp_path: Path, numbers: list[int], first: int
    ) -> None:
        """The nominal run, trial 0, unless the job left it out."""
        workdir = uniform_job(tmp_path, [0.1, 0.4, 0.9], first=numbers[0])
        write_status(workdir, numbers)

        added = [n for n in numbers if is_first_trial(trial_folder(workdir, n))]

        assert added == [first]

    def test_without_a_job_status_it_is_the_first_trial_folder(
        self, tmp_path: Path
    ) -> None:
        workdir = uniform_job(tmp_path, [0.1, 0.4], first=7)

        assert is_first_trial(trial_folder(workdir, 7))
        assert not is_first_trial(trial_folder(workdir, 8))


class TestSelectingInputs:
    def test_every_input_is_plotted_unless_some_are_chosen(
        self, tmp_path: Path
    ) -> None:
        records = generate_all(two_inputs(tmp_path))

        assert plot_tags(records) == {
            ("inputs", "body", "mass"),
            ("inputs", "uncategorized", "drift"),
        }

    def test_inputs_are_chosen_by_name(self, tmp_path: Path) -> None:
        records = generate_all(two_inputs(tmp_path), inputs=["mass"])

        assert plot_tags(records) == {("inputs", "body", "mass")}
        assert {e.tags[0] for e in of_type(records, trendify.HistogramEntry)} == {
            ("inputs", "body", "mass")
        }

    def test_a_lone_name_is_one_name_and_not_its_letters(self, tmp_path: Path) -> None:
        records = generate_all(two_inputs(tmp_path), inputs="mass")

        assert plot_tags(records) == {("inputs", "body", "mass")}

    def test_inputs_are_chosen_by_category(self, tmp_path: Path) -> None:
        records = generate_all(two_inputs(tmp_path), categories=["body"])

        assert plot_tags(records) == {("inputs", "body", "mass")}

    def test_a_name_and_a_category_each_add_their_inputs(self, tmp_path: Path) -> None:
        records = generate_all(
            two_inputs(tmp_path), inputs=["drift"], categories="body"
        )

        assert plot_tags(records) == {
            ("inputs", "body", "mass"),
            ("inputs", "uncategorized", "drift"),
        }

    def test_a_name_that_matches_nothing_is_said_once(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING):
            records = generate_all(
                two_inputs(tmp_path), inputs=["mass", "mas"], categories=["bodies"]
            )

        said = [r.getMessage() for r in caplog.records]
        assert said.count("No input is named mas") == 1
        assert said.count("No input is in the category bodies") == 1
        assert plot_tags(records) == {("inputs", "body", "mass")}


class TestBinsForEachInput:
    def test_a_mapping_sets_the_bins_of_the_inputs_in_it(self, tmp_path: Path) -> None:
        records = generate_all(two_inputs(tmp_path), bins={"drift": 3})

        by_tag = {
            e.tags[0]: e.style.bins for e in of_type(records, trendify.HistogramEntry)
        }
        assert by_tag["inputs", "uncategorized", "drift"] == 3
        # the other keeps the default, which is for the two trials the job has
        assert by_tag["inputs", "body", "mass"] == rice_bins(2)

    @pytest.mark.parametrize("bins", [{"drift": 0}, {"drift": 4, "mass": -1}])
    def test_a_mapping_with_fewer_than_one_is_refused(
        self, tmp_path: Path, bins: dict[str, int]
    ) -> None:
        workdir = two_inputs(tmp_path)

        with pytest.raises(ValueError, match="bins must be at least 1"):
            generate_records(trial_folder(workdir, 0), bins=bins)


MODE_CHOICES = {"slow": 0.2, "medium": 0.5, "fast": 0.3}
MODE_DRAWS = ["slow"] * 2 + ["medium"] * 5 + ["fast"] * 3


class TestCategoricalInputs:
    """A choice is not a number, so each is given its place among the choices, and each place a bar."""

    def job(self, workdir: Path) -> Path:
        mode = CategoricalDistribution(
            name=DistName("mode"), nominal="medium", choices=MODE_CHOICES
        )
        return write_job(workdir, [mode], [{"mode": draw} for draw in MODE_DRAWS])

    def test_each_draw_is_the_place_of_its_choice(self, tmp_path: Path) -> None:
        records = generate_all(self.job(tmp_path))

        entries = of_type(records, trendify.HistogramEntry)
        assert [e.value for e in entries] == [0.0] * 2 + [1.0] * 5 + [2.0] * 3
        assert {e.tags[0] for e in entries} == {("inputs", "uncategorized", "mode")}

    def test_there_is_a_bar_for_each_choice_whatever_bins_were_asked(
        self, tmp_path: Path
    ) -> None:
        records = generate_all(self.job(tmp_path), bins=9)

        assert bins_of(records) == {(0, 1, 2, 3)}

    def test_the_axis_label_says_which_number_is_which_choice(
        self, tmp_path: Path
    ) -> None:
        records = generate_all(self.job(tmp_path))

        (fmt,) = of_type(records, trendify.Format2D)
        assert fmt.label_x is not None
        assert (
            fmt.label_x.replace("\u00a0", " ")
            == "mode (0 = slow, 1 = medium, 2 = fast)"
        )
        assert fmt.title_ax == "mode"

    def test_a_long_key_is_wrapped_to_fit_the_figure(self, tmp_path: Path) -> None:
        choices = {f"material_{n}": 0.1 for n in range(10)}
        mode = CategoricalDistribution(name=DistName("mode"), choices=choices)
        workdir = write_job(tmp_path, [mode], [{"mode": "material_0"}])

        (fmt,) = of_type(generate_all(workdir), trendify.Format2D)

        assert fmt.label_x is not None
        assert "\n" in fmt.label_x
        assert all(len(line) <= 60 for line in fmt.label_x.splitlines())
        # a number is never parted from its choice by the wrap
        assert not any(line.endswith((" =", "=")) for line in fmt.label_x.splitlines())

    def test_the_nominal_is_in_the_middle_of_the_bar_of_its_choice(
        self, tmp_path: Path
    ) -> None:
        records = generate_all(self.job(tmp_path))

        (nominal,) = of_type(records, trendify.AxLine)
        assert nominal.value == 1.5

    def test_a_marker_in_the_middle_of_each_bar_is_the_count_its_choice_should_have(
        self, tmp_path: Path
    ) -> None:
        records = generate_all(self.job(tmp_path))

        (marks,) = of_type(records, trendify.Scatter2D)
        assert marks.marker is not None
        assert marks.marker.label == "ideal PMF"
        assert marks.x == pytest.approx([0.5, 1.5, 2.5])
        assert marks.y == pytest.approx(10 * np.array([0.2, 0.5, 0.3]))
        assert not of_type(records, trendify.Trace2D)

    def test_a_draw_that_is_no_choice_is_left_out(self, tmp_path: Path) -> None:
        mode = CategoricalDistribution(
            name=DistName("mode"), choices={"slow": 0.5, "fast": 0.5}
        )
        workdir = write_job(
            tmp_path, [mode], [{"mode": "slow"}, {"mode": "unheard of"}]
        )

        records = generate_all(workdir)

        assert [e.value for e in of_type(records, trendify.HistogramEntry)] == [0.0]
        (marks,) = of_type(records, trendify.Scatter2D)
        assert marks.y == pytest.approx([0.5, 0.5])

    def test_choices_that_are_numbers_are_found_by_their_text(
        self, tmp_path: Path
    ) -> None:
        """Saved as numbers, 1 and 2 are drawn as 1.0 and 2.0, and the choices are keyed `"1"` and `"2"`."""
        level = CategoricalDistribution[int](
            name=DistName("level"), nominal=2, choices={1: 0.5, 2: 0.5}
        )
        workdir = write_job(tmp_path, [level], [{"level": 1.0}, {"level": 2.0}])

        records = generate_all(workdir)

        assert [e.value for e in of_type(records, trendify.HistogramEntry)] == [
            0.0,
            1.0,
        ]
        (fmt,) = of_type(records, trendify.Format2D)
        assert fmt.label_x is not None
        assert fmt.label_x.replace("\u00a0", " ") == "level (0 = 1, 1 = 2)"

    def test_a_permutation_has_no_number_to_bin_and_is_left_out(
        self, tmp_path: Path
    ) -> None:
        order = PermutationDistribution[str](
            name=DistName("order"), items=["a", "b", "c"]
        )
        workdir = write_job(tmp_path, [order, uniform()], [{"drift": 0.4}])

        assert plot_tags(generate_all(workdir)) == {
            ("inputs", "uncategorized", "drift")
        }


class TestHowThePlotLooks:
    def test_the_tag_starts_with_the_prefix_given(self, tmp_path: Path) -> None:
        workdir = two_inputs(tmp_path)

        assert plot_tags(generate_all(workdir, tag_prefix="draws")) == {
            ("draws", "body", "mass"),
            ("draws", "uncategorized", "drift"),
        }
        assert plot_tags(generate_all(workdir, tag_prefix=("study", "inputs"))) == {
            ("study", "inputs", "body", "mass"),
            ("study", "inputs", "uncategorized", "drift"),
        }

    def test_a_number_is_a_prefix_and_a_list_is_several(self, tmp_path: Path) -> None:
        workdir = uniform_job(tmp_path, [0.2, 0.8])

        assert plot_tags(generate_all(workdir, tag_prefix=7)) == {
            (7, "uncategorized", "drift")
        }
        records = generate_all(workdir, tag_prefix=["a", ("b", "c")])
        (fmt,) = of_type(records, trendify.Format2D)
        assert fmt.tags == [
            ("a", "uncategorized", "drift"),
            ("b", "c", "uncategorized", "drift"),
        ]

    def test_the_entries_and_the_format_share_a_tag(self, tmp_path: Path) -> None:
        records = generate_all(two_inputs(tmp_path), tag_prefix="draws")

        assert {e.tags[0] for e in of_type(records, trendify.HistogramEntry)} == (
            plot_tags(records)
        )

    def test_the_area_under_the_pdf_is_lightly_tinted_with_its_color(
        self, tmp_path: Path
    ) -> None:
        colors: InputColors = {**DEFAULT_COLORS, "ideal": "#ff0000"}
        records = generate_all(uniform_job(tmp_path, [0.2, 0.8]), colors=colors)

        (curve,) = of_type(records, trendify.Trace2D)
        assert curve.fill is not None
        assert curve.fill.color == pytest.approx((1.0, 0.0, 0.0, 0.12))
        assert curve.fill_to == 0.0

    def test_the_shading_under_the_pdf_can_be_styled_or_left_off(
        self, tmp_path: Path
    ) -> None:
        hatched = trendify.FillStyle(color="none", hatch=trendify.HatchStyle.DIAGONAL)
        workdir = uniform_job(tmp_path, [0.2, 0.8])

        (styled,) = of_type(generate_all(workdir, pdf_fill=hatched), trendify.Trace2D)
        (bare,) = of_type(generate_all(workdir, pdf_fill=False), trendify.Trace2D)

        assert styled.fill == hatched
        assert bare.fill is None

    def test_a_grid_given_is_the_grid_drawn(self, tmp_path: Path) -> None:
        records = generate_all(uniform_job(tmp_path, [0.2, 0.8]), grid=trendify.Grid())

        (fmt,) = of_type(records, trendify.Format2D)
        assert fmt.grid == trendify.Grid()

    def test_a_figure_size_given_is_the_size_drawn(self, tmp_path: Path) -> None:
        records = generate_all(
            uniform_job(tmp_path, [0.2, 0.8]), figure_size=(10.0, 4.0)
        )

        (fmt,) = of_type(records, trendify.Format2D)
        assert (fmt.figure_width, fmt.figure_height) == (10.0, 4.0)

    def test_the_figure_keeps_trendifys_size_unless_told_otherwise(
        self, tmp_path: Path
    ) -> None:
        records = generate_all(uniform_job(tmp_path, [0.2, 0.8]))

        (fmt,) = of_type(records, trendify.Format2D)
        assert (fmt.figure_width, fmt.figure_height) == (
            trendify.Format2D(tags=["x"]).figure_width,
            trendify.Format2D(tags=["x"]).figure_height,
        )
