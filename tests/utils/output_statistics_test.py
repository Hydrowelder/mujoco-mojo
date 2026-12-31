# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the job table and the Trendify records of what a job measured."""

import math
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl

import numpy as np
import pytest
import trendify

from mujoco_mojo.stochas import (
    CategoricalDistribution,
    DistName,
    DistributionDict,
    NamedValue,
    NamedValueDict,
    NormalDistribution,
    PermutationDistribution,
    UnitDescriptor,
    ValueName,
)
from mujoco_mojo.utils import job_table
from mujoco_mojo.utils.defaults import (
    NAMED_VALUES_FNAME,
    STOCHAS_DIR_NAME,
    STOCHAS_DISTS_FNAME,
    STUDY_DB_FNAME,
)
from mujoco_mojo.utils.job_table import (
    TrialCache,
    noise_floor,
    pass_allowance,
    pass_bounds,
    read_job_table,
    trials_needed,
    trials_to_show,
)
from mujoco_mojo.utils.post_processing import common
from mujoco_mojo.utils.post_processing.input_histograms import DEFAULT_COLORS
from mujoco_mojo.utils.post_processing.output_statistics import generate_records
from mujoco_mojo.utils.statusing import (
    JOB_STATUS_FNAME,
    TRIAL_STATUS_FNAME,
    Completion,
    ExecutionMode,
    JobStatus,
    JobType,
    MetricResult,
    RequirementResult,
    TrialStatus,
)

TRIALS = 40
LIMIT = 20.0


@pytest.fixture(autouse=True)
def shipped_statistics(monkeypatch: pytest.MonkeyPatch) -> None:
    """The `[statistics]` settings as Mojo ships them, whatever the settings of the person running the tests."""
    for name, value in (
        ("PASS_PROBABILITY", "0"),
        ("CONFIDENCE", "0.95"),
        ("ALLOWED_FAILURES", "0"),
    ):
        monkeypatch.setenv(f"MUJOCO_MOJO_STATISTICS__{name}", value)


def normal(name: str) -> NormalDistribution:
    return NormalDistribution(name=DistName(name), nominal=0.0, mu=0.0, sigma=1.0)


def write_dists(workdir: Path, dists: Sequence[Any]) -> None:
    table = DistributionDict()
    for dist in dists:
        table.update(dist)
    (workdir / STOCHAS_DIR_NAME).mkdir(parents=True, exist_ok=True)
    (workdir / STOCHAS_DIR_NAME / STOCHAS_DISTS_FNAME).write_text(
        table.model_dump_json()
    )


def write_trial(
    workdir: Path,
    number: int,
    draws: dict[str, Any],
    completion: Completion = Completion.SUCCESS,
    metrics: Sequence[MetricResult] = (),
    requirements: dict[str, bool] | None = None,
) -> Path:
    folder = workdir / "trials" / f"trial_{number:03d}"
    folder.mkdir(parents=True)
    named = NamedValueDict[Any]()
    for name, value in draws.items():
        named.update(NamedValue[Any](name=ValueName(name), stored_value=value))
    (folder / NAMED_VALUES_FNAME).write_text(named.model_dump_json())
    status = TrialStatus(
        trial_num=number,
        completion=completion,
        metrics=list(metrics),
        requirements=[
            RequirementResult(name=name, passed=passed, message="")
            for name, passed in (requirements or {}).items()
        ],
    )
    (folder / TRIAL_STATUS_FNAME).write_text(status.model_dump_json())
    return folder


def height(
    value: float | None, unit: str = "inch", upper: float = LIMIT
) -> MetricResult:
    return MetricResult(
        name="height", value=value, unit=UnitDescriptor(name=unit), upper=upper
    )


@pytest.fixture
def job(tmp_path: Path) -> Path:
    """A job whose `height` rises with `drive` and does not depend on `idle`. Trial 0 is the nominal run, the last errored, and the one before it was terminated."""
    write_dists(tmp_path, [normal("drive"), normal("idle")])
    rng = np.random.default_rng(1)
    for number in range(TRIALS):
        drive = 0.0 if number == 0 else float(rng.normal())
        measured = 15.0 + 6.0 * drive
        completion = Completion.SUCCESS if measured <= LIMIT else Completion.FAILURE
        if number == TRIALS - 2:
            completion = Completion.TERMINATED
        errored = number == TRIALS - 1
        write_trial(
            tmp_path,
            number,
            {"drive": [drive], "idle": [float(rng.normal())]},
            completion=Completion.ERROR if errored else completion,
            metrics=[] if errored else [height(measured)],
            requirements={}
            if errored
            else {"height": measured <= LIMIT, "always": True},
        )
    return tmp_path


def trial_folder(workdir: Path, number: int) -> Path:
    return workdir / "trials" / f"trial_{number:03d}"


def of_type[T](records: trendify.RecordList, kind: type[T]) -> list[T]:
    return [record for record in records if isinstance(record, kind)]


def tags_of(records: trendify.RecordList) -> set[tuple[Any, ...]]:
    found: set[tuple[Any, ...]] = set()
    for record in records:
        tags: Any = getattr(record, "tags")
        found.update(tuple(tag) for tag in tags)
    return found


def test_the_table_has_a_row_for_each_trial_and_a_column_for_each_thing(
    job: Path,
) -> None:
    table = read_job_table(job)

    assert table.data.height == TRIALS
    assert [column.key for column in table.columns] == [
        "input:drive",
        "input:idle",
        "metric:height",
        "requirement:height",
        "requirement:always",
    ]
    [metric] = table.of_kind("metric")
    assert (metric.label, metric.unit, metric.upper) == ("height (inch)", "inch", LIMIT)
    assert table.data["metric:height"][TRIALS - 1] is None


def test_statistics_leave_out_the_nominal_errored_and_terminated_trials(
    job: Path,
) -> None:
    table = read_job_table(job)

    sampled = table.sampled()["trial"].to_list()
    assert 0 not in sampled
    assert sampled[-1] == TRIALS - 3
    assert table.sampled(include_terminated=True)["trial"].to_list()[-1] == TRIALS - 2


def test_correlations_find_the_input_that_moves_the_metric(job: Path) -> None:
    table = read_job_table(job)

    found = {
        (row["input"], row["output"]): row
        for row in table.correlations().iter_rows(named=True)
    }

    strong = found["input:drive", "metric:height"]
    assert strong["r"] == pytest.approx(1.0)
    assert strong["trials"] == TRIALS - 3
    assert abs(found["input:idle", "metric:height"]["r"]) < strong["noise_floor"]
    # a requirement counts a pass as 1, and keeps the terminated trial
    verdict = found["input:drive", "requirement:height"]
    assert verdict["r"] < -0.5
    assert verdict["trials"] == TRIALS - 2
    # a requirement that never changes has nothing to correlate
    assert not any(output == "requirement:always" for _, output in found)


def test_pass_rates_carry_a_lower_bound(job: Path) -> None:
    table = read_job_table(job)

    rates = {
        row["requirement"]: row for row in table.pass_rates().iter_rows(named=True)
    }

    always = rates["always"]
    assert (always["passed"], always["trials"]) == (TRIALS - 2, TRIALS - 2)
    assert always["lower_bound"] == pytest.approx(0.05 ** (1 / (TRIALS - 2)))
    assert 0 < rates["height"]["lower_bound"] < rates["height"]["pass_rate"] < 1

    counted = table.pass_rates(errors_fail=True).filter(requirement="always")
    # the errored trial is now a failure
    assert (counted["passed"][0], counted["trials"][0]) == (TRIALS - 2, TRIALS - 1)


@pytest.mark.parametrize(
    ("failures", "trials"), [(0, 299), (1, 473), (2, 628), (3, 773)]
)
def test_the_trials_it_takes_to_show_a_pass_probability(
    failures: int, trials: int
) -> None:
    assert trials_to_show(failures, 0.99, 0.95) == trials
    assert pass_bounds(trials - failures, trials, 0.95)[0] >= 0.99
    assert pass_bounds(trials - 1 - failures, trials - 1, 0.95)[0] < 0.99


@pytest.mark.parametrize(
    ("trials", "allowance"),
    [
        # too few to meet it, so it is said for the fewest that could
        (96, (299, 0)),
        (299, (299, 0)),
        (472, (472, 0)),
        (473, (473, 1)),
        (627, (627, 1)),
        (628, (628, 2)),
    ],
)
def test_the_failures_a_number_of_trials_allows(
    trials: int, allowance: tuple[int, int]
) -> None:
    assert pass_allowance(trials, 0.99, 0.95) == allowance


def multiplied_job(workdir: Path, trials: int = 60) -> Path:
    """A job whose `spin` is `a` times `b`, which neither moves by itself, beside an input `c` that does nothing."""
    write_dists(workdir, [normal("a"), normal("b"), normal("c")])
    rng = np.random.default_rng(5)
    for number in range(trials):
        a, b, c = (float(v) for v in rng.normal(size=3))
        spin = a * b + 0.05 * float(rng.normal())
        write_trial(
            workdir,
            number,
            {"a": [a], "b": [b], "c": [c]},
            metrics=[MetricResult(name="spin", value=spin)],
        )
    return workdir


def test_input_pairs_put_the_two_that_explain_a_metric_first(tmp_path: Path) -> None:
    pairs = read_job_table(multiplied_job(tmp_path)).input_pairs("metric:spin")

    first = pairs.row(0, named=True)
    assert {first["first"], first["second"]} == {"input:a", "input:b"}
    assert first["together"] > 0.95
    assert first["alone"] < 0.2
    assert first["trials"] == 59
    assert pairs.height == 3


def test_any_effect_finds_an_input_a_rank_correlation_misses(tmp_path: Path) -> None:
    table = read_job_table(multiplied_job(tmp_path, trials=150))

    effects = {row["input"]: row for row in table.any_effects().iter_rows(named=True)}
    correlations = {
        row["input"]: row for row in table.correlations().iter_rows(named=True)
    }
    for source in ("input:a", "input:b"):
        assert effects[source]["p_value"] < 0.001
        # a product of the two neither rises nor falls with either, beyond a stray few tenths
        assert abs(correlations[source]["r"]) < 0.3
    assert effects["input:c"]["p_value"] > 0.05


def ranked_job(workdir: Path, trials: int) -> Path:
    """A job whose `height` takes each whole number from 1 to `trials` once, with a nominal trial and an errored one beside them."""
    write_dists(workdir, [normal("drive")])
    for number in range(trials + 2):
        errored = number == trials + 1
        write_trial(
            workdir,
            number,
            {"drive": [float(number)]},
            completion=Completion.ERROR if errored else Completion.SUCCESS,
            metrics=[]
            if errored
            else [height(1000.0 if number == 0 else float(number), upper=500)],
        )
    return workdir


# the ranks are those of the binomial, checked against simulation
@pytest.mark.parametrize(
    ("trials", "coverage", "under", "over"),
    [(59, 0.95, 59, 1), (100, 0.9, 96, 5), (200, 0.95, 196, 5)],
)
def test_a_percentile_bound_is_the_measured_value_its_trials_justify(
    tmp_path: Path, trials: int, coverage: float, under: int, over: int
) -> None:
    table = read_job_table(ranked_job(tmp_path, trials))

    (bound,) = table.percentile_bounds(coverage).iter_rows(named=True)

    assert (bound["under"], bound["over"]) == (under, over)
    # neither the nominal trial's 1000 nor the errored trial is in it
    assert (bound["trials"], bound["left_out"]) == (trials, 1)


def test_too_few_trials_bound_nothing_and_say_how_many_would(tmp_path: Path) -> None:
    table = read_job_table(ranked_job(tmp_path, 58))

    (bound,) = table.percentile_bounds(0.95).iter_rows(named=True)

    assert (bound["under"], bound["over"], bound["needed"]) == (None, None, 59)
    assert trials_needed(0.99) == 299
    with pytest.raises(ValueError, match="between 0 and 1"):
        table.percentile_bounds(1.0)


def test_the_noise_floor_shrinks_with_more_trials() -> None:
    assert noise_floor(101) == pytest.approx(0.196, abs=1e-3)
    assert noise_floor(401) < noise_floor(101)
    assert noise_floor(1) == math.inf


def test_metrics_are_put_in_the_unit_of_the_first_trial(tmp_path: Path) -> None:
    write_trial(tmp_path, 0, {}, metrics=[height(12.0, "inch", upper=24.0)])
    write_trial(tmp_path, 1, {}, metrics=[height(1.0, "foot", upper=2.0)])
    write_trial(tmp_path, 2, {}, metrics=[height(1.0, "second", upper=2.0)])

    table = read_job_table(tmp_path)

    assert table.data["metric:height"].to_list() == [12.0, pytest.approx(12.0), None]
    [metric] = table.of_kind("metric")
    assert (metric.unit, metric.limits_vary) == ("inch", True)


def test_limits_that_differ_are_not_shared(tmp_path: Path) -> None:
    write_trial(tmp_path, 0, {}, metrics=[height(1.0, upper=2.0)])
    write_trial(tmp_path, 1, {}, metrics=[height(1.0, upper=3.0)])

    [metric] = read_job_table(tmp_path).of_kind("metric")

    assert (metric.upper, metric.limits_vary) == (None, True)


def test_each_number_of_a_draw_and_each_choice_gets_a_column(tmp_path: Path) -> None:
    write_dists(
        tmp_path,
        [
            normal("offset"),
            normal("history"),
            CategoricalDistribution(name=DistName("terrain"), choices={"flat": 1.0}),
            PermutationDistribution(name=DistName("order"), items=["a", "b"]),
        ],
    )
    write_trial(
        tmp_path,
        0,
        {
            "offset": [1.0, 2.0],
            "history": [0.0] * 100,
            "terrain": ["flat"],
            "order": ["b", "a"],
        },
    )

    table = read_job_table(tmp_path)

    assert [column.key for column in table.columns] == [
        "input:offset[0]",
        "input:offset[1]",
        "input:terrain",
    ]
    assert table.data["input:terrain"].to_list() == ["flat"]


def test_an_input_and_a_metric_of_one_name_get_different_labels(
    tmp_path: Path,
) -> None:
    write_dists(tmp_path, [normal("mass")])
    write_trial(
        tmp_path, 0, {"mass": [1.0]}, metrics=[MetricResult(name="mass", value=1.0)]
    )

    labels = [column.label for column in read_job_table(tmp_path).columns]

    assert labels == ["mass [input]", "mass [metric]"]


def test_only_the_first_trial_returns_the_jobs_statistics(job: Path) -> None:
    assert generate_records(trial_folder(job, 1)) == []

    records = generate_records(trial_folder(job, 0))

    assert tags_of(records) == {
        ("outputs", "tables", "trials"),
        ("outputs", "tables", "nominal"),
        ("outputs", "metrics", "pass_rates"),
        ("outputs", "metrics", "percentile_bounds"),
        ("outputs", "correlation", "table"),
        ("outputs", "correlation", "matrix"),
        ("outputs", "correlation", "any_effect", "table"),
        ("outputs", "correlation", "any_effect", "matrix"),
        # `drive` explains `height` by itself, so its pair with `idle` gets no map
        ("outputs", "correlation", "pairs", "height", "table"),
        ("outputs", "correlation", "rules", "table"),
        ("outputs", "correlation", "rules", "height"),
        ("outputs", "metrics", "height"),
        # the metric's own plot covers its requirement against the same input
        ("outputs", "correlation", "scatter", "height", "drive"),
    }
    marks = {s.marker.label for s in of_type(records, trendify.Scatter2D)}
    assert marks == {"passed", "failed", "nominal"}
    assert len(of_type(records, trendify.HistogramEntry)) == TRIALS - 3


def test_the_nominal_trial_is_shown_beside_the_statistics_and_not_in_them(
    job: Path,
) -> None:
    records = generate_records(trial_folder(job, 0))

    rows: dict[tuple[Any, ...], set[str]] = {}
    for entry in of_type(records, trendify.TableEntry):
        for tag in tags_of([entry]):
            rows.setdefault(tag, set()).add(str(entry.row))
    assert rows["outputs", "tables", "nominal"] == {"0"}
    assert "0" not in rows["outputs", "tables", "trials"]

    points = {s.marker.label: s for s in of_type(records, trendify.Scatter2D)}
    star = points["nominal"]
    assert (star.marker.symbol, list(star.x), list(star.y)) == ("*", [0.0], [15.0])
    assert len(points["passed"].x) + len(points["failed"].x) == TRIALS - 3


def test_a_requirement_without_a_metric_is_plotted_as_a_pass_rate(
    tmp_path: Path,
) -> None:
    write_dists(tmp_path, [normal("drive")])
    for number in range(TRIALS):
        drive = float(number)
        write_trial(
            tmp_path,
            number,
            {"drive": [drive]},
            requirements={"slow": drive < TRIALS / 2},
        )

    records = generate_records(trial_folder(tmp_path, 0))

    assert ("outputs", "correlation", "pass_rate", "slow", "drive") in tags_of(records)
    [trace] = of_type(records, trendify.Trace2D)
    assert (trace.y[0], trace.y[-1]) == (1.0, 0.0)


def test_names_narrow_what_is_reported(job: Path) -> None:
    records = generate_records(
        trial_folder(job, 0), inputs="idle", outputs=["height"], tag_prefix="mine"
    )

    tags = tags_of(records)
    assert ("mine", "metrics", "height") in tags
    assert not any("scatter" in tag for tag in tags)


@pytest.mark.parametrize(
    ("tag_prefix", "prefixes"),
    [
        (("campaign", "results"), [("campaign", "results")]),
        (["outputs", ("by_run", "a")], [("outputs",), ("by_run", "a")]),
    ],
)
def test_a_tuple_prefix_nests_and_a_list_writes_under_each(
    job: Path, tag_prefix: trendify.Tag | trendify.Tags, prefixes: list[tuple[str, ...]]
) -> None:
    records = generate_records(trial_folder(job, 0), tag_prefix=tag_prefix)

    tags = tags_of(records)
    for prefix in prefixes:
        assert (*prefix, "correlation", "matrix") in tags
        assert (*prefix, "metrics", "height") in tags
        assert (*prefix, "tables", "trials") in tags


def test_a_name_that_matches_nothing_is_warned_about(
    job: Path, caplog: pytest.LogCaptureFixture
) -> None:
    generate_records(trial_folder(job, 0), outputs="hieght")

    assert "No metric or requirement is named hieght" in caplog.text


def test_only_the_strongest_pairs_are_plotted(
    job: Path, caplog: pytest.LogCaptureFixture
) -> None:
    records = generate_records(trial_folder(job, 0), min_correlation=0.0, max_plots=1)

    plotted = [t for t in tags_of(records) if "scatter" in t or "pass_rate" in t]
    assert plotted == [("outputs", "correlation", "scatter", "height", "drive")]
    assert "only the strongest 1 are plotted" in caplog.text


def write_optimization_status(workdir: Path) -> None:
    JobStatus(
        workdir=workdir,
        job_type=JobType.OPTIMIZE,
        execution_mode=ExecutionMode.LOCAL,
        n_proc=1,
        padding_style="03d",
        seed=0,
        generator=("g", None, None),
        runtime=("r", None, None),
        objective=("o", None, None),
        trial_nums=list(range(TRIALS)),
    ).dump_to_path(workdir / JOB_STATUS_FNAME)


def write_study(workdir: Path, scores: Sequence[float], direction: str) -> None:
    """A study database as an optimization leaves it, with a score for each trial from 0."""
    optuna = pytest.importorskip("optuna")
    storage = optuna.storages.RDBStorage(f"sqlite:///{workdir / STUDY_DB_FNAME}")
    study = optuna.create_study(storage=storage, direction=direction)
    for score in scores:
        study.add_trial(optuna.trial.create_trial(value=score))
    storage.engine.dispose()


@pytest.mark.parametrize(
    ("direction", "best"),
    [("minimize", [5.0, 3.0, 3.0, 1.0]), ("maximize", [5.0, 5.0, 8.0, 8.0])],
)
def test_an_optimization_gets_its_score_and_correlations_and_no_pass_rates(
    job: Path, direction: str, best: list[float]
) -> None:
    write_optimization_status(job)
    # a pruned trial scores infinity, which is nothing to plot
    write_study(job, [5.0, 3.0, 8.0, 1.0, math.inf], direction)

    records = generate_records(trial_folder(job, 0))

    assert tags_of(records) == {
        ("outputs", "tables", "trials"),
        ("outputs", "objective"),
        ("outputs", "correlation", "table"),
        ("outputs", "correlation", "matrix"),
        ("outputs", "correlation", "any_effect", "table"),
        ("outputs", "correlation", "any_effect", "matrix"),
        ("outputs", "correlation", "pairs", "height", "table"),
        ("outputs", "correlation", "rules", "table"),
        ("outputs", "correlation", "rules", "height"),
        ("outputs", "correlation", "scatter", "height", "drive"),
    }
    (scores,) = [
        r
        for r in of_type(records, trendify.Scatter2D)
        if ("outputs", "objective") in tags_of([r])
    ]
    assert list(scores.x) == [0, 1, 2, 3]
    assert list(scores.y) == [5.0, 3.0, 8.0, 1.0]
    (line,) = [
        r
        for r in of_type(records, trendify.Trace2D)
        if ("outputs", "objective") in tags_of([r])
    ]
    assert list(line.y) == best
    entries = of_type(records, trendify.TableEntry)
    scored = {e.row: e.value for e in entries if e.col == "objective score"}
    # the nominal trial is one of the optimizer's, so it is in the table
    assert scored == {"0": 5.0, "1": 3.0, "2": 8.0, "3": 1.0}


def test_an_optimization_without_a_study_has_no_objective_plot(
    job: Path, caplog: pytest.LogCaptureFixture
) -> None:
    write_optimization_status(job)

    records = generate_records(trial_folder(job, 0))

    assert ("outputs", "objective") not in tags_of(records)
    assert ("outputs", "correlation", "matrix") in tags_of(records)
    notes = " ".join(a.text for a in of_type(records, trendify.Annotation2D))
    assert "Design variables are left out" in " ".join(notes.split())
    assert "no objective plot" in caplog.text
    assert not (job / STUDY_DB_FNAME).exists()


def test_an_optimizations_requirement_is_correlated_without_a_pass_rate_plot(
    tmp_path: Path,
) -> None:
    write_dists(tmp_path, [normal("drive")])
    for number in range(TRIALS):
        write_trial(
            tmp_path,
            number,
            {"drive": [float(number)]},
            requirements={"slow": number < TRIALS / 2},
        )
    write_optimization_status(tmp_path)

    records = generate_records(trial_folder(tmp_path, 0), warn=False)

    assert tags_of(records) == {
        ("outputs", "tables", "trials"),
        ("outputs", "correlation", "table"),
        ("outputs", "correlation", "matrix"),
        ("outputs", "correlation", "any_effect", "table"),
        ("outputs", "correlation", "any_effect", "matrix"),
    }


def test_a_job_that_measured_nothing_gets_nothing_quietly(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    write_dists(tmp_path, [normal("drive")])
    write_trial(tmp_path, 0, {"drive": [0.0]})

    assert generate_records(trial_folder(tmp_path, 0)) == []
    assert caplog.text == ""


def entries_of(
    records: trendify.RecordList, *tag: str
) -> dict[tuple[str, str], str | float]:
    """The cells of one table, by row and column."""
    return {
        (str(e.row), str(e.col)): e.value
        for e in of_type(records, trendify.TableEntry)
        if tag in tags_of([e])
    }


def test_a_best_value_in_the_middle_is_plotted_as_what_a_rank_correlation_misses(
    tmp_path: Path,
) -> None:
    write_dists(tmp_path, [normal("offset")])
    # offsets even about zero, so `dip` neither rises nor falls with them at all
    for number, offset in enumerate([0.0, *np.linspace(-1, 1, 60)]):
        write_trial(
            tmp_path,
            number,
            {"offset": [float(offset)]},
            metrics=[MetricResult(name="dip", value=float(offset) ** 2)],
        )

    tags = tags_of(generate_records(trial_folder(tmp_path, 0)))

    assert ("outputs", "correlation", "scatter", "dip", "offset") not in tags
    assert (
        "outputs",
        "correlation",
        "any_effect",
        "scatter",
        "dip",
        "offset",
    ) in tags


def test_two_inputs_that_only_matter_together_are_listed_and_mapped(
    tmp_path: Path,
) -> None:
    multiplied_job(tmp_path, trials=150)

    records = generate_records(trial_folder(tmp_path, 0))

    assert ("outputs", "correlation", "pairs", "spin", "trade_off") in tags_of(records)
    pairs = entries_of(records, "outputs", "correlation", "pairs", "spin", "table")
    assert float(pairs["a and b", "explained together"]) > 0.95
    mapped = [
        record
        for record in records
        if ("outputs", "correlation", "pairs", "spin", "trade_off") in tags_of([record])
    ]
    # a metric without limits gets lines through its middle, and its trials in thirds
    lines = of_type(mapped, trendify.Trace2D)
    assert {line.pen.linestyle for line in lines} == {":"}
    assert sum(len(s.x) for s in of_type(mapped, trendify.Scatter2D)) == 150


def test_each_outcomes_rule_is_tabled_and_plotted(job: Path) -> None:
    records = generate_records(trial_folder(job, 0))

    table = entries_of(records, "outputs", "correlation", "rules", "table")
    row = "height (inch)"
    # 15 plus six times `drive` stays at or under the limit of 20
    assert " + 6·(drive " in str(table[row, "formula"])
    assert table[row, "passes when"] == "drive ≤ 0.8333"
    assert str(table[row, "right"]).startswith("37 of 37")
    drawn = [
        record
        for record in records
        if ("outputs", "correlation", "rules", "height") in tags_of([record])
    ]
    assert sum(len(s.x) for s in of_type(drawn, trendify.Scatter2D)) == TRIALS - 3
    # the limit is drawn both across what was measured and what the rule says
    assert {line.orientation for line in of_type(drawn, trendify.AxLine)} == {
        trendify.LineOrientation.HORIZONTAL,
        trendify.LineOrientation.VERTICAL,
    }


def test_a_color_means_what_it_does_on_the_input_histograms(job: Path) -> None:
    records = generate_records(trial_folder(job, 0), coverage=0.5)

    assert DEFAULT_COLORS == {
        "drawn": common.DRAWN,
        "nominal": common.NOMINAL,
        "ideal": common.IDEAL,
    }
    (histogram,) = {e.style.color for e in of_type(records, trendify.HistogramEntry)}
    assert histogram == common.DRAWN
    marks = {
        s.marker.label: s.marker.color for s in of_type(records, trendify.Scatter2D)
    }
    assert marks == {
        "passed": common.DRAWN,
        "failed": common.LIMIT,
        "nominal": common.NOMINAL,
    }
    lines = {
        line.pen.label: line.pen.color
        for line in of_type(records, trendify.AxLine)
        if ("outputs", "metrics", "height") in tags_of([line])
    }
    assert lines == {
        "limit": common.LIMIT,
        "nominal": common.NOMINAL,
        "50% stay under": common.IDEAL,
        "50% stay over": common.IDEAL,
    }


def test_bounds_are_tabled_and_drawn_on_the_histogram(tmp_path: Path) -> None:
    ranked_job(tmp_path, 100)

    records = generate_records(trial_folder(tmp_path, 0), coverage=0.9)

    table = entries_of(records, "outputs", "metrics", "percentile_bounds")
    row = "height (inch)"
    assert table[row, "share of trials"] == "90%"
    assert table[row, "stays under (95% confidence)"] == "96"
    assert table[row, "stays over (95% confidence)"] == "5"
    assert table[row, "left out"] == "1"
    drawn = {
        line.pen.label: line.value
        for line in of_type(records, trendify.AxLine)
        if ("outputs", "metrics", "height") in tags_of([line])
    }
    assert (drawn["90% stay under"], drawn["90% stay over"]) == (96.0, 5.0)


def test_each_requirement_is_tabled_with_whether_it_is_met(job: Path) -> None:
    easy = entries_of(
        generate_records(trial_folder(job, 0), coverage=0.5, confidence=0.8),
        "outputs",
        "metrics",
        "pass_rates",
    )
    hard = entries_of(
        generate_records(trial_folder(job, 0), coverage=0.999, confidence=0.8),
        "outputs",
        "metrics",
        "pass_rates",
    )

    assert easy["always", "verdict at 50%"] == "met"
    assert easy["always", "to meet it"] == ""
    # none failed, so the bound is the confidence's root of the trials, rounded down
    least = float(easy["always", "at least (80% confidence)"])
    assert 0 <= 0.2 ** (1 / (TRIALS - 2)) - least < 1e-6
    assert hard["always", "verdict at 99.9%"] == "not met"
    # 0.999 to the 1609th is just under 0.2
    assert hard["always", "to meet it"] == f"{1609 - (TRIALS - 2)} more passes"
    assert hard["always", "errored, left out"] == 1
    # `height` fails far too often for more trials to help
    assert hard["height", "to meet it"] == "falls short"
    # with half the trials having to pass, most of them may fail, and 99.9% allows none of so few
    assert float(easy["always", "failures allowed"]) > 0
    assert hard["always", "passes needed"] == "1609 of 1609"


@pytest.mark.parametrize(("failures", "of_trials"), [(0, 299), (1, 473), (2, 628)])
def test_allowing_failures_takes_more_trials(
    job: Path, failures: int, of_trials: int
) -> None:
    table = read_job_table(job)

    rate = table.pass_rates(0.99, 0.95, allowed_failures=failures).row(
        by_predicate=pl.col("requirement") == "always", named=True
    )

    assert (rate["of_trials"], rate["allowed"]) == (of_trials, failures)
    # none has failed yet, so all that are allowed may be among those still to run
    assert (rate["more"], rate["more_failures"]) == (of_trials - (TRIALS - 2), failures)


def test_a_requirement_already_met_asks_for_nothing_more(job: Path) -> None:
    table = read_job_table(job)

    rate = table.pass_rates(0.5, 0.8, allowed_failures=100).row(
        by_predicate=pl.col("requirement") == "always", named=True
    )

    assert (rate["verdict"], rate["of_trials"]) == ("met", TRIALS - 2)


def test_a_bound_there_are_too_few_trials_for_says_so(tmp_path: Path) -> None:
    ranked_job(tmp_path, 40)

    records = generate_records(trial_folder(tmp_path, 0), coverage=0.99)

    table = entries_of(records, "outputs", "metrics", "percentile_bounds")
    assert table["height (inch)", "stays under (95% confidence)"] == "needs 299 trials"


def test_trendify_renders_a_map_of_two_inputs(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    multiplied_job(tmp_path, trials=150)
    records = generate_records(
        trial_folder(tmp_path, 0), renderer=trendify.Rastered(dpi=40)
    )
    out = tmp_path_factory.mktemp("rendered")
    with trendify.RecordStore.open(out / "records.db") as store:
        store.write_run(trial_folder(tmp_path, 0), records)
    trendify.render_assets(out / "records.db", out / "assets")

    outputs = out / "assets" / "outputs"
    assert (outputs / "correlation" / "pairs" / "spin" / "trade_off.jpg").is_file()
    assert (outputs / "correlation" / "any_effect" / "matrix.jpg").is_file()
    assert (outputs / "metrics" / "percentile_bounds_pivot.csv").is_file()


def test_trendify_renders_the_records(
    job: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """The records are ones Trendify accepts and can draw."""
    records = generate_records(trial_folder(job, 0), renderer=trendify.Rastered(dpi=40))
    out = tmp_path_factory.mktemp("rendered")
    with trendify.RecordStore.open(out / "records.db") as store:
        store.write_run(trial_folder(job, 0), records)
    trendify.render_assets(out / "records.db", out / "assets")

    assert (out / "assets" / "outputs" / "correlation" / "matrix.jpg").is_file()
    assert (out / "assets" / "outputs" / "correlation" / "table_pivot.csv").is_file()
    assert (out / "assets" / "outputs" / "tables" / "trials_stats.csv").is_file()


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The trial folders whose named values a job table read opens."""
    names: list[str] = []
    read = job_table.read_named_values

    def spy(trial_dir: Path) -> dict[str, Any]:
        names.append(trial_dir.name)
        return read(trial_dir)

    monkeypatch.setattr(job_table, "read_named_values", spy)
    return names


def redraw(folder: Path, name: str, value: float) -> None:
    """Rewrites what a trial drew, as a rerun of it would."""
    path = folder / NAMED_VALUES_FNAME
    before = path.stat()
    named = NamedValueDict[Any]()
    named.update(NamedValue[Any](name=ValueName(name), stored_value=[value]))
    path.write_text(named.model_dump_json())
    # the clock behind a file's time is coarse enough for two writes to share one
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000))


def test_a_later_read_only_opens_the_trials_that_are_new_or_changed(
    tmp_path: Path, opened: list[str]
) -> None:
    write_dists(tmp_path, [normal("a")])
    first = write_trial(tmp_path, 0, {"a": [1.0]})
    write_trial(tmp_path, 1, {"a": [2.0]})
    cache = TrialCache()
    read_job_table(tmp_path, cache)

    opened.clear()
    redraw(first, "a", 3.0)
    write_trial(tmp_path, 2, {"a": [4.0]})
    table = read_job_table(tmp_path, cache)

    assert sorted(opened) == ["trial_000", "trial_002"]
    assert table.data["input:a"].to_list() == [3.0, 2.0, 4.0]


def test_a_removed_trial_leaves_the_table(tmp_path: Path) -> None:
    write_dists(tmp_path, [normal("a")])
    first = write_trial(tmp_path, 0, {"a": [1.0]})
    write_trial(tmp_path, 1, {"a": [2.0]})
    cache = TrialCache()
    read_job_table(tmp_path, cache)

    shutil.rmtree(first)

    assert read_job_table(tmp_path, cache).data["input:a"].to_list() == [2.0]


def test_a_new_distribution_reads_every_trial_again(
    tmp_path: Path, opened: list[str]
) -> None:
    """Only the draws of the distributions are kept, so one added later was not."""
    write_dists(tmp_path, [normal("a")])
    write_trial(tmp_path, 0, {"a": [1.0], "b": [2.0]})
    cache = TrialCache()
    read_job_table(tmp_path, cache)

    opened.clear()
    write_dists(tmp_path, [normal("a"), normal("b")])
    table = read_job_table(tmp_path, cache)

    assert opened == ["trial_000"]
    assert table.data["input:b"].to_list() == [2.0]
