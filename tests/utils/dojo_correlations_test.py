"""Tests for the Mosaic's correlation endpoints."""

from collections.abc import Iterator
from pathlib import Path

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
from mujoco_mojo.utils.layers.dojo import shared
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


def test_no_job_says_so(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shared, "CURRENT_JOB", None)

    assert client.get("/mosaic/api/correlations").json()["reason"] == "No job loaded."
