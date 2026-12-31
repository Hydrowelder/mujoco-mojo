# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the conversions the Dojo shows metrics in other units with."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mujoco_mojo.stochas import ureg
from mujoco_mojo.utils.layers.dojo import unit_conversions as conversions_module
from mujoco_mojo.utils.layers.dojo.routers import mosaic
from mujoco_mojo.utils.layers.dojo.unit_conversions import unit_conversions


@pytest.mark.parametrize(
    "unit", ["inch", "deg/s", "rpm", "ms", "J", "kg", "slug", "percent", "m/s"]
)
def test_each_conversion_matches_pint(unit: str) -> None:
    found = unit_conversions(unit)

    assert found.dimension == str(ureg.parse_units(unit).dimensionality)
    assert found.conversions
    for conversion in found.conversions:
        assert 7.5 * conversion.scale + conversion.offset == pytest.approx(
            ureg.Quantity(7.5, unit).to(conversion.unit).magnitude
        )


def test_only_units_of_the_same_dimension_are_given() -> None:
    targets = {c.unit for c in unit_conversions("deg/s").conversions}

    assert "rad/s" in targets
    assert "m/s" not in targets
    # the unit list names `rev`, which Pint cannot read
    assert "rev" not in targets


@pytest.mark.parametrize(
    ("unit", "target"), [("J", "ft*pound_force"), ("W", "hp"), ("N", "pound_force")]
)
def test_a_dimension_pint_writes_in_another_order_still_matches(
    unit: str, target: str
) -> None:
    assert target in {c.unit for c in unit_conversions(unit).conversions}


def test_a_unit_with_an_offset_keeps_it(monkeypatch: pytest.MonkeyPatch) -> None:
    # the unit filter lists no temperatures, the one kind with an offset
    groups = [("Temperature", ["degF"])]
    monkeypatch.setattr(conversions_module, "UNIT_GROUPS", groups)
    unit_conversions.cache_clear()
    try:
        (found,) = unit_conversions("degC").conversions
    finally:
        unit_conversions.cache_clear()

    assert (found.scale, found.offset) == (pytest.approx(1.8), pytest.approx(32.0))


def test_a_unit_pint_cannot_read_has_no_conversions() -> None:
    found = unit_conversions("bananas")

    assert (found.dimension, found.conversions) == (None, [])


def test_the_endpoint_answers_for_each_unit_asked_about() -> None:
    app = FastAPI()
    app.include_router(mosaic.router, prefix="/mosaic")

    with TestClient(app) as client:
        found = client.get(
            "/mosaic/api/unit-conversions", params={"unit": ["ms", "bananas"]}
        ).json()

    assert found["bananas"] == {"dimension": None, "conversions": []}
    seconds = next(c for c in found["ms"]["conversions"] if c["unit"] == "s")
    assert (seconds["scale"], seconds["offset"]) == (pytest.approx(0.001), 0.0)
