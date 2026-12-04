"""Tests for the job table and the Trendify records of what a job measured."""

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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
from mujoco_mojo.utils.defaults import (
    NAMED_VALUES_FNAME,
    STOCHAS_DIR_NAME,
    STOCHAS_DISTS_FNAME,
    STUDY_DB_FNAME,
)
from mujoco_mojo.utils.job_table import noise_floor, read_job_table
from mujoco_mojo.utils.output_statistics import generate_records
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
        ("outputs", "tables", "pass_rates"),
        ("outputs", "correlation", "table"),
        ("outputs", "correlation", "matrix"),
        ("outputs", "histograms", "height"),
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
    assert ("mine", "histograms", "height") in tags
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
        assert (*prefix, "histograms", "height") in tags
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
        ("outputs", "correlation", "scatter", "height", "drive"),
    }
    (scores,) = [
        r
        for r in of_type(records, trendify.Scatter2D)
        if ("outputs", "objective") in tags_of([r])
    ]
    assert list(scores.x) == [0, 1, 2, 3]
    assert list(scores.y) == [5.0, 3.0, 8.0, 1.0]
    (line,) = of_type(records, trendify.Trace2D)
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
    }


def test_a_job_that_measured_nothing_gets_nothing_quietly(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    write_dists(tmp_path, [normal("drive")])
    write_trial(tmp_path, 0, {"drive": [0.0]})

    assert generate_records(trial_folder(tmp_path, 0)) == []
    assert caplog.text == ""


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
