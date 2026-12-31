# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Mosaic's correlation endpoints."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mujoco_mojo.stochas import (
    DistName,
    DistributionDict,
    NamedValue,
    NamedValueDict,
    NormalDistribution,
    UnitDescriptor,
    ValueName,
)
from mujoco_mojo.utils.defaults import (
    NAMED_VALUES_FNAME,
    STOCHAS_DIR_NAME,
    STOCHAS_DISTS_FNAME,
)
from mujoco_mojo.utils.job_table import CheckSettings
from mujoco_mojo.utils.layers.dojo import shared
from mujoco_mojo.utils.layers.dojo.correlations import (
    group_ranking,
    requirements_report,
)
from mujoco_mojo.utils.layers.dojo.routers import mosaic
from mujoco_mojo.utils.statusing import (
    TRIAL_STATUS_FNAME,
    Completion,
    ExecutionMode,
    JobStatus,
    JobType,
    MetricResult,
    RequirementResult,
    TrialStatus,
)

pytestmark = pytest.mark.usefixtures("default_statistics")

TRIALS = 12


def make_job(
    workdir: Path, job_type: JobType = JobType.MONTE_CARLO, unit: str | None = None
) -> JobStatus:
    """A job whose `height` rises with `drive`, and fails its limit above 6."""
    dists = DistributionDict()
    dists.update(
        NormalDistribution(name=DistName("drive"), nominal=0.0, mu=0.0, sigma=1.0)
    )
    (workdir / STOCHAS_DIR_NAME).mkdir(parents=True)
    (workdir / STOCHAS_DIR_NAME / STOCHAS_DISTS_FNAME).write_text(
        dists.model_dump_json()
    )
    for number in range(TRIALS):
        folder = workdir / "trials" / f"trial_{number:02d}"
        folder.mkdir(parents=True)
        named = NamedValueDict[float]()
        named.update(NamedValue[float](name=ValueName("drive"), stored_value=number))
        (folder / NAMED_VALUES_FNAME).write_text(named.model_dump_json())
        passed = number <= 6
        (folder / TRIAL_STATUS_FNAME).write_text(
            TrialStatus(
                trial_num=number,
                completion=Completion.SUCCESS if passed else Completion.FAILURE,
                metrics=[
                    MetricResult(
                        name="height",
                        value=number,
                        upper=6,
                        unit=None if unit is None else UnitDescriptor(name=unit),
                    )
                ],
                requirements=[
                    RequirementResult(name="height", passed=passed, message="")
                ],
            ).model_dump_json()
        )
    return JobStatus(
        workdir=workdir,
        job_type=job_type,
        execution_mode=ExecutionMode.LOCAL,
        n_proc=1,
        padding_style="02d",
        seed=0,
        generator=("g", None, None),
        runtime=("r", None, None),
        objective=("o", None, None),
        trial_nums=list(range(TRIALS)),
    )


@pytest.fixture
def client() -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(mosaic.router, prefix="/mosaic")
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> JobStatus:
    job = make_job(tmp_path)
    monkeypatch.setattr(shared, "CURRENT_JOB", job)
    return job


def test_an_input_gives_its_distribution_and_each_trial_s_draw(
    client: TestClient, job: JobStatus
) -> None:
    found = client.get(
        "/mosaic/api/inputs/draws", params={"column": "input:drive"}
    ).json()

    assert found["column"]["key"] == "input:drive"
    assert found["distribution"]["chart_type"] == "continuous"
    assert len(found["distribution"]["pdf_x"]) == len(found["distribution"]["pdf_y"])
    assert found["distribution"]["sampled_values"] is None
    assert [d["value"] for d in found["draws"]] == [float(n) for n in range(TRIALS)]
    # only the nominal trial's value was chosen rather than drawn
    assert [d["trial"] for d in found["draws"] if d["nominal"]] == ["trial_00"]
    third = found["draws"][2]
    assert third["z_score"] == pytest.approx(2.0)
    assert third["percentile"] == pytest.approx(97.7)


def test_draws_are_of_inputs_only(client: TestClient, job: JobStatus) -> None:
    for column in ("metric:height", "input:missing"):
        response = client.get("/mosaic/api/inputs/draws", params={"column": column})
        assert response.status_code == 404


def test_the_matrix_correlates_each_input_with_each_output(
    client: TestClient, job: JobStatus
) -> None:
    report = client.get("/mosaic/api/correlations").json()

    assert report["reason"] == ""
    assert [c["key"] for c in report["inputs"]] == ["input:drive"]
    assert [c["key"] for c in report["outputs"]] == [
        "metric:height",
        "requirement:height",
    ]
    by_output = {pair["output"]: pair for pair in report["pairs"]}
    assert by_output["metric:height"]["r"] == pytest.approx(1.0)
    assert by_output["requirement:height"]["r"] < -0.5


def test_a_cell_gives_its_trials_their_verdicts_and_the_limit(
    client: TestClient, job: JobStatus
) -> None:
    points = client.get(
        "/mosaic/api/correlations/pair",
        params={"source": "input:drive", "output": "metric:height"},
    ).json()

    # the nominal trial is left out of the counted ones, as in the matrix, and given beside them
    assert points["trials"][0] == "trial_01"
    assert points["x"] == points["y"] == [float(n) for n in range(1, TRIALS)]
    assert points["passed"] == [n <= 6 for n in range(1, TRIALS)]
    assert points["nominal"] == {"trial": "trial_00", "x": 0, "y": 0, "passed": True}
    assert points["output"]["upper"] == 6


def test_a_requirement_cell_counts_a_pass_as_one(
    client: TestClient, job: JobStatus
) -> None:
    points = client.get(
        "/mosaic/api/correlations/pair",
        params={"source": "input:drive", "output": "requirement:height"},
    ).json()

    assert points["y"] == [1.0 if n <= 6 else 0.0 for n in range(1, TRIALS)]
    assert points["nominal"]["y"] == 1.0


@pytest.mark.parametrize(
    ("source", "output"),
    [
        ("input:nothing", "metric:height"),
        ("metric:height", "input:drive"),
        ("input:drive", "input:drive"),
    ],
)
def test_a_pair_that_is_not_an_input_and_an_output_is_not_found(
    client: TestClient, job: JobStatus, source: str, output: str
) -> None:
    response = client.get(
        "/mosaic/api/correlations/pair", params={"source": source, "output": output}
    )

    assert response.status_code == 404


def test_the_tiles_can_be_arranged_by_any_column_of_the_job(
    client: TestClient, job: JobStatus
) -> None:
    columns = client.get("/mosaic/api/trials/columns").json()

    assert [c["key"] for c in columns] == [
        "input:drive",
        "metric:height",
        "requirement:height",
    ]


@pytest.mark.parametrize(
    ("column", "first", "last"),
    [("metric:height", 0.0, 11.0), ("requirement:height", True, False)],
)
def test_a_column_gives_each_trial_its_value(
    client: TestClient, job: JobStatus, column: str, first: object, last: object
) -> None:
    values = client.get("/mosaic/api/trials/values", params={"column": column}).json()

    assert len(values) == TRIALS
    assert (values["trial_00"], values["trial_11"]) == (first, last)
    assert type(values["trial_00"]) is type(first)


def test_a_column_the_job_lacks_has_no_values(
    client: TestClient, job: JobStatus
) -> None:
    response = client.get("/mosaic/api/trials/values", params={"column": "metric:no"})

    assert response.status_code == 404


def test_an_optimization_correlates_its_draws_and_notes_what_it_leaves_out(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shared, "CURRENT_JOB", make_job(tmp_path, JobType.OPTIMIZE))

    report = client.get("/mosaic/api/correlations").json()

    assert report["reason"] == ""
    assert report["pairs"]
    assert "Design variables are left out" in report["note"]


def test_an_optimization_that_drew_nothing_says_so(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shared, "CURRENT_JOB", make_job(tmp_path, JobType.OPTIMIZE))
    (tmp_path / STOCHAS_DIR_NAME / STOCHAS_DISTS_FNAME).unlink()

    report = client.get("/mosaic/api/correlations").json()

    assert report["reason"].startswith("No input is drawn from a distribution")
    assert "Morph" in report["note"]
    assert report["pairs"] == []


PAIR = {"source": "input:drive", "output": "metric:height"}


def test_fits_are_of_the_counted_trials_and_say_where_they_reach_a_limit(
    client: TestClient, job: JobStatus
) -> None:
    report = client.get(
        "/mosaic/api/correlations/fits", params={**PAIR, "fit": ["linear"]}
    ).json()

    (fit,) = report["fits"]
    assert fit["r2"] == pytest.approx(1.0)
    # the nominal trial at 0 is not fitted over
    assert fit["x"][0] == pytest.approx(1.0)
    (crossing,) = fit["crossings"]
    assert (crossing["level"], crossing["x"]) == ("upper limit", [pytest.approx(6.0)])


def test_fits_are_made_in_the_unit_shown_through_a_point_in_the_recorded_one(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shared, "CURRENT_JOB", make_job(tmp_path, unit="m"))

    report = client.get(
        "/mosaic/api/correlations/fits",
        params={**PAIR, "fit": "linear", "unit": "mm", "through_x": 0, "through_y": 1},
    ).json()

    (fit,) = report["fits"]
    assert (fit["x"][0], fit["y"][0]) == (0, pytest.approx(1000.0))
    assert fit["free_r2"] == pytest.approx(1.0)
    assert fit["r2"] < fit["free_r2"]
    assert fit["crossings"][0]["y"] == pytest.approx(6000.0)


@pytest.mark.parametrize(
    ("params", "status"),
    [
        ({"output": "requirement:height"}, 400),
        ({"unit": "furlong"}, 400),
        ({"through_x": "1"}, 422),
        ({"through_x": "nan", "through_y": "1"}, 422),
        ({"output": "metric:nothing"}, 404),
        ({"fit": "spline"}, 422),
    ],
)
def test_fits_that_cannot_be_made_are_refused(
    client: TestClient, job: JobStatus, params: dict[str, str], status: int
) -> None:
    response = client.get("/mosaic/api/correlations/fits", params={**PAIR, **params})

    assert response.status_code == status


def paired_job(
    workdir: Path, job_type: JobType = JobType.MONTE_CARLO, trials: int = 70
) -> JobStatus:
    """A job whose `range` in meters is `a` plus twice `b`, with `c` doing nothing. It fails below 1."""
    names = ("a", "b", "c")
    dists = DistributionDict()
    for name in names:
        dists.update(
            NormalDistribution(name=DistName(name), nominal=0.0, mu=0.0, sigma=1.0)
        )
    (workdir / STOCHAS_DIR_NAME).mkdir(parents=True)
    (workdir / STOCHAS_DIR_NAME / STOCHAS_DISTS_FNAME).write_text(
        dists.model_dump_json()
    )
    rng = np.random.default_rng(6)
    for number in range(trials):
        draws = [0.0] * 3 if number == 0 else [float(v) for v in rng.normal(size=3)]
        measured = 1.0 + draws[0] + 2 * draws[1]
        folder = workdir / "trials" / f"trial_{number:02d}"
        folder.mkdir(parents=True)
        named = NamedValueDict[float]()
        for name, value in zip(names, draws):
            named.update(NamedValue[float](name=ValueName(name), stored_value=value))
        (folder / NAMED_VALUES_FNAME).write_text(named.model_dump_json())
        (folder / TRIAL_STATUS_FNAME).write_text(
            TrialStatus(
                trial_num=number,
                completion=Completion.SUCCESS if measured >= 1 else Completion.FAILURE,
                metrics=[
                    MetricResult(
                        name="range",
                        value=measured,
                        lower=1,
                        unit=UnitDescriptor(name="m"),
                    )
                ],
                requirements=[
                    RequirementResult(name="range", passed=measured >= 1, message="")
                ],
            ).model_dump_json()
        )
    return JobStatus(
        workdir=workdir,
        job_type=job_type,
        execution_mode=ExecutionMode.LOCAL,
        n_proc=1,
        padding_style="02d",
        seed=0,
        generator=("g", None, None),
        runtime=("r", None, None),
        objective=("o", None, None),
        trial_nums=list(range(trials)),
    )


@pytest.fixture
def paired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> JobStatus:
    job = paired_job(tmp_path)
    monkeypatch.setattr(shared, "CURRENT_JOB", job)
    return job


TRADE_OFF = {"first": "input:a", "second": "input:b", "output": "metric:range"}


def test_any_effect_says_which_cells_stand_out(
    client: TestClient, paired: JobStatus
) -> None:
    report = client.get("/mosaic/api/correlations/any-effect").json()

    assert report["reason"] == ""
    standouts = {
        pair["input"]
        for pair in report["pairs"]
        if pair["output"] == "metric:range" and pair["stands_out"]
    }
    assert standouts == {"input:a", "input:b"}


def test_any_effect_needs_enough_trials(client: TestClient, job: JobStatus) -> None:
    report = client.get("/mosaic/api/correlations/any-effect").json()

    assert report["pairs"] == []
    assert "at least 20" in report["reason"]


def test_pairs_are_ranked_by_what_they_explain_of_a_metric(
    client: TestClient, paired: JobStatus
) -> None:
    ranking = client.get("/mosaic/api/pairs", params={"output": "metric:range"}).json()

    first = ranking["groups"][0]
    # the one that explains more by itself is listed first
    assert [column["name"] for column in first["inputs"]] == ["b", "a"]
    alone, together = first["shares"]
    assert together == pytest.approx(1.0)
    assert alone < 0.9
    assert first["beyond_chance"]
    assert ranking["searched"] == ranking["possible"] == 3
    assert not ranking["searching"]


def test_a_bigger_group_says_what_each_input_adds(
    client: TestClient, paired: JobStatus
) -> None:
    # six is more than the job has, so the group is of all three
    params: dict[str, str | int] = {"output": "metric:range", "size": 6}
    ranking = client.get("/mosaic/api/pairs", params=params).json()

    assert (ranking["size"], ranking["largest"], ranking["possible"]) == (3, 3, 1)
    [group] = ranking["groups"]
    assert [column["name"] for column in group["inputs"]] == ["b", "a", "c"]
    assert group["shares"][1:] == pytest.approx([1.0, 1.0])
    # `c` does nothing
    assert not group["beyond_chance"]


def test_a_search_goes_a_little_at_a_time_and_again_once_more_trials_finish(
    paired: JobStatus,
) -> None:
    ranking = group_ranking(paired, "metric:range", seconds=0)
    assert ranking is not None
    assert ranking.searching
    assert ranking.groups == []
    assert 0 < ranking.done < ranking.total

    while ranking.searching:
        ranking = group_ranking(paired, "metric:range", seconds=0)
        assert ranking is not None
    found = ranking.groups
    assert found

    paired.update_trial(
        TrialStatus(trial_num=1, completion=Completion.SUCCESS), save=False
    )
    again = group_ranking(paired, "metric:range", seconds=0)

    # the search starts over, with the last answer shown meanwhile
    assert again is not None
    assert again.searching
    assert again.groups == found


def test_a_rule_gives_the_formula_and_where_trials_pass_in_the_unit_shown(
    client: TestClient, paired: JobStatus
) -> None:
    report = client.get(
        "/mosaic/api/rules", params={"output": "metric:range", "unit": "mm"}
    ).json()

    rule = report["rule"]
    assert report["output"]["label"] == "range (mm)"
    assert rule["explained"] == pytest.approx(1.0)
    assert [effect["input"] for effect in rule["effects"]] == ["b", "a"]
    # `a` plus twice `b` has to reach 0, solved for the stronger `b`
    assert rule["pass_rule"]["condition"].startswith("b + 0.5·a ≥ ")
    assert rule["pass_rule"]["right"] == 69
    assert (
        len(report["trials"]) == len(rule["predicted"]) == len(report["passed"]) == 69
    )
    assert report["nominal"]["y"] == pytest.approx(1000.0)

    passing = client.get(
        "/mosaic/api/rules", params={"output": "requirement:range"}
    ).json()
    assert (
        passing["rule"]["pass_rule"]["right"] > passing["rule"]["pass_rule"]["guessing"]
    )


def test_an_outcome_no_input_explains_says_so(
    client: TestClient, job: JobStatus
) -> None:
    report = client.get("/mosaic/api/rules", params={"output": "metric:height"}).json()

    assert report["rule"] is None
    assert "fewer than 20 trials" in report["reason"]


def test_a_trade_off_draws_the_limit_and_the_value_asked_for(
    client: TestClient, paired: JobStatus
) -> None:
    found = client.get(
        "/mosaic/api/pairs/trade-off",
        params={**TRADE_OFF, "target": 2.0, "unit": "mm"},
    ).json()

    assert found["output"]["label"] == "range (mm)"
    assert found["output"]["lower"] == pytest.approx(1000.0)
    assert len(found["x"]) == len(found["value"]) == len(found["passed"]) == 69
    assert found["nominal_value"] == pytest.approx(1000.0)
    limit, target = found["surface"]["contours"]
    assert (limit["level"], limit["value"]) == ("lower limit", pytest.approx(1000.0))
    assert (target["level"], target["value"]) == ("target", pytest.approx(2000.0))
    # along the target's line, a plus twice b is 1
    for x, y in zip(target["x"], target["y"]):
        np.testing.assert_allclose(np.array(x) + 2 * np.array(y), 1.0, atol=1e-6)


@pytest.mark.parametrize(
    ("path", "params", "status"),
    [
        ("/rules", {"output": "input:a"}, 404),
        ("/rules", {"output": "metric:range", "unit": "furlong"}, 400),
        ("/pairs", {"output": "requirement:range"}, 404),
        ("/pairs/trade-off", {**TRADE_OFF, "second": "input:a"}, 404),
        ("/pairs/trade-off", {**TRADE_OFF, "output": "requirement:range"}, 404),
        ("/pairs/trade-off", {**TRADE_OFF, "unit": "furlong"}, 400),
        ("/pairs/trade-off", {**TRADE_OFF, "target": "inf"}, 422),
        ("/bounds", {"coverage": "1"}, 422),
        ("/bounds", {"confidence": "0"}, 422),
        ("/bounds/values", {"metric": "metric:range", "at": "inf"}, 422),
        ("/bounds/values", {"metric": "input:a"}, 404),
    ],
)
def test_statistics_that_cannot_be_made_are_refused(
    client: TestClient,
    paired: JobStatus,
    path: str,
    params: dict[str, str],
    status: int,
) -> None:
    assert client.get(f"/mosaic/api{path}", params=params).status_code == status


def test_bounds_default_to_the_highest_coverage_the_trials_allow(
    client: TestClient, paired: JobStatus
) -> None:
    report = client.get("/mosaic/api/bounds").json()

    assert (report["coverage"], report["needed"]) == (0.95, 59)
    (bound,) = report["metrics"]
    values = client.get(
        "/mosaic/api/bounds/values", params={"metric": "metric:range"}
    ).json()
    assert len(values["values"]) == bound["trials"] == 69
    assert bound["under"] == pytest.approx(max(values["values"]))
    assert bound["over"] == pytest.approx(min(values["values"]))

    asked = client.get("/mosaic/api/bounds", params={"coverage": 0.99}).json()
    assert (asked["needed"], asked["metrics"][0]["under"]) == (299, None)


def test_bounds_take_any_probability_and_confidence(
    client: TestClient, paired: JobStatus
) -> None:
    report = client.get(
        "/mosaic/api/bounds", params={"coverage": 0.93, "confidence": 0.8}
    ).json()

    # 0.93 to the 23rd is just under 0.2
    assert (report["coverage"], report["confidence"], report["needed"]) == (
        0.93,
        0.8,
        23,
    )
    (bound,) = report["metrics"]
    assert bound["under"] is not None


def test_a_requirement_says_how_it_was_checked_and_what_differs_between_trials(
    tmp_path: Path,
) -> None:
    job = make_job(tmp_path)
    for number in range(TRIALS):
        path = tmp_path / "trials" / f"trial_{number:02d}" / TRIAL_STATUS_FNAME
        status = TrialStatus.model_validate_json(path.read_text())
        checked = status.requirements[0].model_copy(
            update={"every": 10, "latch_on_fail": number == 3}
        )
        status = status.model_copy(update={"requirements": [checked]})
        path.write_text(status.model_dump_json())

    (rate,) = requirements_report(job).requirements

    assert rate.checks == CheckSettings(
        every=10,
        terminate_on_fail=False,
        terminate_on_pass=False,
        latch_on_fail=False,
        latch_on_pass=False,
        varies=["latch_on_fail"],
    )


@pytest.mark.parametrize(
    ("coverage", "verdict"), [(0.2, "met"), (0.5, "open"), (0.99, "missed")]
)
def test_a_requirement_is_judged_against_the_probability_asked(
    client: TestClient, paired: JobStatus, coverage: float, verdict: str
) -> None:
    # about half the trials pass
    report = client.get(
        "/mosaic/api/requirements", params={"coverage": coverage}
    ).json()

    (rate,) = report["requirements"]
    assert (rate["requirement"], rate["trials"]) == ("range", 69)
    assert rate["lower_bound"] < rate["pass_rate"] < rate["upper_bound"]
    assert rate["verdict"] == verdict
    assert (rate["more"] is not None) == (verdict == "open")
    assert report["trials"] == 69
    assert (report["of_trials"], report["allowed"]) == (
        rate["of_trials"],
        rate["allowed"],
    )
    # 99% takes 299 trials, more than there are
    assert rate["of_trials"] == (299 if coverage == 0.99 else 69)
    # met exactly when there are the trials and no more failed than are allowed
    assert (verdict == "met") == (
        rate["of_trials"] == 69 and 69 - rate["passed"] <= rate["allowed"]
    )


def test_failures_to_allow_set_the_trials_it_takes(
    client: TestClient, paired: JobStatus
) -> None:
    params = {"coverage": 0.99, "allowed_failures": 2}
    report = client.get("/mosaic/api/requirements", params=params).json()

    assert (report["allowed_failures"], report["needed"]) == (2, 628)
    assert (report["of_trials"], report["allowed"]) == (628, 2)


def test_requirements_default_to_the_probability_the_bounds_use(
    client: TestClient, paired: JobStatus
) -> None:
    report = client.get("/mosaic/api/requirements").json()
    bounds = client.get("/mosaic/api/bounds").json()

    assert (report["coverage"], report["needed"]) == (bounds["coverage"], 59)


def test_the_settings_give_the_probability_and_confidence_asked_of_a_job(
    client: TestClient, paired: JobStatus, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MUJOCO_MOJO_STATISTICS__PASS_PROBABILITY", "0.8")
    monkeypatch.setenv("MUJOCO_MOJO_STATISTICS__CONFIDENCE", "0.9")

    report = client.get("/mosaic/api/requirements").json()
    bounds = client.get("/mosaic/api/bounds").json()
    asked = client.get("/mosaic/api/requirements", params={"coverage": 0.5}).json()

    for found in (report, bounds):
        assert (found["coverage"], found["confidence"]) == (0.8, 0.9)
    # what is typed outranks the setting
    assert (asked["coverage"], asked["confidence"]) == (0.5, 0.9)


def test_errored_trials_can_be_counted_as_failures(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job(tmp_path)
    folder = tmp_path / "trials" / f"trial_{TRIALS}"
    folder.mkdir()
    (folder / TRIAL_STATUS_FNAME).write_text(
        TrialStatus(trial_num=TRIALS, completion=Completion.ERROR).model_dump_json()
    )
    monkeypatch.setattr(shared, "CURRENT_JOB", job)

    left = client.get("/mosaic/api/requirements").json()
    counted = client.get(
        "/mosaic/api/requirements", params={"errors_fail": True}
    ).json()

    assert left["errored"] == counted["errored"] == 1
    (before,), (after,) = left["requirements"], counted["requirements"]
    assert (after["passed"], after["trials"]) == (
        before["passed"],
        before["trials"] + 1,
    )


def test_a_value_asked_about_gets_its_probability(
    client: TestClient, paired: JobStatus
) -> None:
    found = client.get(
        "/mosaic/api/bounds/values",
        params={"metric": "metric:range", "at": 1.0, "confidence": 0.9},
    ).json()

    share = found["at_or_under"]
    assert found["at"] == 1.0
    assert share["count"] == sum(value <= 1.0 for value in found["values"])
    assert share["low"] < share["probability"] < share["high"]


def test_an_optimization_bounds_nothing(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shared, "CURRENT_JOB", paired_job(tmp_path, JobType.OPTIMIZE))

    report = client.get("/mosaic/api/bounds").json()

    assert report["metrics"] == []
    assert "optimizer" in report["reason"]


def test_no_job_says_so(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shared, "CURRENT_JOB", None)

    assert client.get("/mosaic/api/correlations").json()["reason"] == "No job loaded."
