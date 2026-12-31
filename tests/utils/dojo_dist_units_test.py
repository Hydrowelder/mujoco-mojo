# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import stochas

from mujoco_mojo import MojoModel
from mujoco_mojo.stochas import DistName, NormalDistribution, UnitSystem
from mujoco_mojo.utils.layers.dojo import shared
from mujoco_mojo.utils.layers.dojo.routers.mosaic import get_trial_dists
from mujoco_mojo.utils.layers.dojo.trial_dists import (
    WITH_MU_AND_SIGMA,
    from_dimensionless_base,
    in_unit,
    sampled_values_in_dist_unit,
    sampled_values_of_trials,
    stored_unit,
    z_and_percentile,
)

INCH_IN_METERS = 0.0254
MU = 10.0
SIGMA = 0.5


def sampled_inch_model() -> tuple[MojoModel, float]:
    """An SI model with a distribution declared in inches and one draw from it, and that draw expressed in inches. Trial 0 draws the nominal, which would make the z-score zero whatever the scaling, so this uses a later trial."""
    model = MojoModel().with_seed(7).with_trial_num(2)
    model = model.with_unit_system(UnitSystem.si())
    assert model.us is not None
    dist = NormalDistribution(
        name=DistName("leg_len"),
        nominal=MU,
        mu=MU,
        sigma=SIGMA,
        unit=model.us.inch,
        category="geometry",
    )
    drawn = model.sample_dist(dist)
    in_inches = float(drawn.stored_value[0]) / INCH_IN_METERS
    assert in_inches != pytest.approx(MU)
    return model, in_inches


def test_a_draw_is_stored_in_the_base_unit_while_the_distribution_keeps_its_own() -> (
    None
):
    """The premise of the Dojo bug: the two sides really are in different units."""
    model, in_inches = sampled_inch_model()
    stored = json.loads(model.named.model_dump_json())["leg_len"]

    assert stored["unit"] == {"name": "m"}
    assert float(stored["stored_value"][0]) == pytest.approx(in_inches * INCH_IN_METERS)
    assert str(model.dists["leg_len"].unit) == "inch"


def test_the_draw_is_reported_in_the_unit_of_the_distribution() -> None:
    model, in_inches = sampled_inch_model()
    named_raw = json.loads(model.named.model_dump_json())

    values = sampled_values_in_dist_unit(named_raw, model.dists["leg_len"])

    assert values == pytest.approx([in_inches])
    # an inch draw from 10 +/- 0.5 inches lies near the mean, not 19 sigma below it
    assert values is not None
    z_score, percentile = z_and_percentile(model.dists["leg_len"], values[0])
    assert z_score == pytest.approx((in_inches - MU) / SIGMA, abs=1e-3)
    assert z_score is not None
    assert abs(z_score) < 5
    assert percentile is not None
    assert 0.0 < percentile < 100.0


def test_the_endpoint_reports_the_draw_and_its_z_score_in_the_declared_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, in_inches = sampled_inch_model()
    (tmp_path / "stochas").mkdir()
    (tmp_path / "stochas" / "dists.json").write_text(model.dists.model_dump_json())
    trial = tmp_path / "trials" / "trial_000"
    trial.mkdir(parents=True)
    (trial / "named_values.json").write_text(model.named.model_dump_json())
    monkeypatch.setattr(shared, "CURRENT_JOB", SimpleNamespace(workdir=tmp_path))

    (entry,) = asyncio.run(get_trial_dists("trial_000"))["entries"]

    assert entry["units"] == "inch"
    assert entry["nominal"] == MU
    assert entry["params"]["mu"] == MU
    assert entry["sampled_value"] == pytest.approx(in_inches)
    assert entry["sampled_values"] == pytest.approx([in_inches])
    assert entry["z_score"] == pytest.approx((in_inches - MU) / SIGMA, abs=1e-3)
    # read as meters, this draw would have been -19.5 sigma and flagged as an outlier
    assert abs(entry["z_score"]) < 5


@pytest.mark.parametrize(
    ("values", "from_unit", "to_unit", "expected"),
    [
        ([0.0254, 0.0508], "m", "inch", [1.0, 2.0]),
        ([1.0], "kg", "g", [1000.0]),
        ([100.0], "degC", "degF", [212.0]),
        ([], "m", "inch", []),
    ],
)
def test_values_are_converted_between_compatible_units(
    values: list[float], from_unit: str, to_unit: str, expected: list[float]
) -> None:
    assert in_unit(values, from_unit, to_unit) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("from_unit", "to_unit"),
    [
        ("m", "m"),
        (None, "inch"),
        ("m", None),
        ("", "inch"),
        ("m", "not_a_unit"),
        ("not_a_unit", "inch"),
        ("m", "kg"),
    ],
)
def test_values_are_left_alone_when_there_is_nothing_sensible_to_convert(
    from_unit: str | None, to_unit: str | None
) -> None:
    assert in_unit([1.5, 2.5], from_unit, to_unit) == [1.5, 2.5]


@pytest.mark.parametrize(
    ("named_raw", "expected"),
    [
        ({"x": {"unit": {"name": "m"}}}, "m"),
        ({"x": {"unit": "m"}}, "m"),
        ({"root": {"x": {"unit": {"name": "m"}}}}, "m"),
        ({"x": {"unit": None}}, None),
        ({"x": {}}, None),
        ({}, None),
    ],
)
def test_the_stored_unit_is_read_however_it_was_written(
    named_raw: dict[str, Any], expected: str | None
) -> None:
    assert stored_unit(named_raw, "x") == expected


def test_nothing_is_converted_without_a_declared_unit_or_a_recorded_one() -> None:
    plain = NormalDistribution(name=DistName("x"), nominal=0.0, mu=0.0, sigma=1.0)
    declared = NormalDistribution(name=DistName("x"), nominal=0.0, mu=0.0, sigma=1.0)
    declared.unit = UnitSystem.si().inch
    stored = {"x": {"stored_value": [0.0254], "unit": {"name": "m"}}}
    unrecorded = {"x": {"stored_value": [0.0254]}}

    assert sampled_values_in_dist_unit(stored, plain) == [0.0254]
    assert sampled_values_in_dist_unit(unrecorded, declared) == [0.0254]
    assert sampled_values_in_dist_unit(stored, declared) == pytest.approx([1.0])
    assert sampled_values_in_dist_unit({}, declared) is None


def test_a_draw_in_degrees_is_read_back_in_degrees() -> None:
    model = MojoModel().with_seed(7).with_trial_num(2)
    model = model.with_unit_system(UnitSystem.si())
    assert model.us is not None
    dist = NormalDistribution(
        name=DistName("angle"),
        nominal=0.0,
        mu=0.0,
        sigma=4.0,
        unit=model.us.degree,
        category="initial_condition",
    )
    sampled = float(model.sample_dist(dist).squeeze())
    named_raw = json.loads(model.named.model_dump_json())
    # sampling stored radians and named no unit for them, which is what the Dojo has to cope with
    assert stored_unit(named_raw, "angle") is None
    assert abs(sampled) < 0.5

    values = sampled_values_in_dist_unit(named_raw, model.dists["angle"])

    assert values == pytest.approx([math.degrees(sampled)])
    assert values is not None
    z_score, _ = z_and_percentile(model.dists["angle"], values[0])
    assert z_score == pytest.approx(values[0] / 4.0, abs=1e-3)


@pytest.mark.parametrize(
    "unit",
    [
        "degree",
        "percent",
        "degree/second",
        "degree/second**2",
        "radian/second",
        "rpm",
        "hertz",
        "newton*meter/degree",
        "newton*meter/radian",
        "inch/second",
    ],
)
def test_a_draw_is_read_back_in_the_unit_it_was_declared_in(unit: str) -> None:
    model = MojoModel().with_seed(7).with_trial_num(2)
    model = model.with_unit_system(UnitSystem.si())
    assert model.us is not None
    declared = getattr(model.us, unit)
    dist = NormalDistribution(
        name=DistName("x"),
        nominal=10.0,
        mu=10.0,
        sigma=1.0,
        unit=declared,
        category="c",
    )
    sampled = float(model.sample_dist(dist).squeeze())
    named_raw = json.loads(model.named.model_dump_json())

    values = sampled_values_in_dist_unit(named_raw, model.dists["x"])

    # sampling scaled the draw from the declared unit into the base one, so undoing the scale is what the draw was
    assert values == pytest.approx([sampled / float(declared)])
    assert values is not None
    assert abs(values[0] - 10.0) < 6.0

    # a dimensionless unit is saved with no unit at all, and so is an angle's, which the others cannot be
    recorded = stored_unit(named_raw, "x")
    if unit in {"degree", "percent"}:
        assert recorded is None


def test_only_a_dimensionless_unit_is_scaled_back_when_none_was_recorded() -> None:
    assert from_dimensionless_base([0.2, 0.5], "degree") == pytest.approx(
        [math.degrees(0.2), math.degrees(0.5)]
    )
    assert from_dimensionless_base([0.5], "percent") == pytest.approx([50.0])
    assert from_dimensionless_base([0.5], "inch") == [0.5]
    assert from_dimensionless_base([0.5], "not_a_unit") == [0.5]
    assert from_dimensionless_base([0.5], "dimensionless") == [0.5]


def _subclasses(
    cls: type[stochas.Distribution[Any]],
) -> list[type[stochas.Distribution[Any]]]:
    found: list[type[stochas.Distribution[Any]]] = []
    for sub in cls.__subclasses__():
        found.append(sub)
        found.extend(_subclasses(sub))
    return found


def test_the_z_score_is_given_for_exactly_the_distributions_with_a_mu_and_a_sigma() -> (
    None
):
    """`WITH_MU_AND_SIGMA` is a list of classes, so a distribution that gains both fields has to be added to it, and this is what says so."""
    with_both = {
        cls
        for cls in _subclasses(stochas.Distribution)
        if {"mu", "sigma"} <= set(cls.model_fields)
    }

    assert set(WITH_MU_AND_SIGMA) == with_both


def test_trials_stored_in_different_units_convert_as_each_would_alone() -> None:
    dist = NormalDistribution(
        name=DistName("a"),
        nominal=MU,
        mu=MU,
        sigma=SIGMA,
        unit=UnitSystem.si().inch,
    )
    named = [
        {"a": {"stored_value": [INCH_IN_METERS, 2 * INCH_IN_METERS], "unit": "m"}},
        {"a": {"stored_value": [3.0], "unit": "inch"}},
        {},
        {"root": {"a": {"stored_value": [4 * INCH_IN_METERS], "unit": {"name": "m"}}}},
    ]

    first, second, third, fourth = sampled_values_of_trials(named, dist)

    assert first == pytest.approx([1.0, 2.0])
    assert second == pytest.approx([3.0])
    assert third is None
    assert fourth == pytest.approx([4.0])
