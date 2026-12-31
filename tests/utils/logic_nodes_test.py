# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for trimming and logic: the shared functions, the Lab's nodes, their units and SensAI building them."""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from mujoco_mojo.utils.filters import TrimFilter
from mujoco_mojo.utils.filters.logic import (
    combine,
    edge,
    held,
    invert,
    latch,
    match,
    parse_cases,
    select,
    trim,
)
from mujoco_mojo.utils.layers.dojo import lab_run
from mujoco_mojo.utils.layers.dojo.lab_executor import LabExecutor
from mujoco_mojo.utils.layers.dojo.lab_graph import LabGraph
from mujoco_mojo.utils.layers.dojo.lab_units import derive
from mujoco_mojo.utils.sensai.tools import lab_graph_delta as engine
from mujoco_mojo.utils.signal_metadata import ColumnMetadata

TIME = pl.Series("time", [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
SIGNAL = pl.Series("x", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
FLAG = pl.Series("f", [0.0, 1.0, 1.0, None, 0.0, 1.0])


class TestFunctions:
    def test_trim_keeps_the_time_range(self) -> None:
        result = trim(SIGNAL, TIME, start=0.1, end=0.3)

        assert result.to_list() == [None, 2.0, 3.0, 4.0, None, None]

    def test_trim_keeps_where_the_condition_is_true(self) -> None:
        assert trim(SIGNAL, where=FLAG).to_list() == [None, 2.0, 3.0, None, None, 6.0]

    def test_trim_keeps_where_the_condition_equals_a_value(self) -> None:
        result = trim(SIGNAL, where=FLAG, equals=0.0)

        assert result.to_list() == [1.0, None, None, None, 5.0, None]

    @pytest.mark.parametrize(
        ("operator", "expected"),
        [
            ("and", [0.0, 0.0, 1.0, None]),
            ("or", [0.0, 1.0, 1.0, None]),
            ("xor", [0.0, 1.0, 0.0, None]),
        ],
    )
    def test_combine(self, operator: str, expected: list[float | None]) -> None:
        a = pl.Series([0.0, 1.0, 2.0, 1.0])
        b = pl.Series([0.0, 0.0, -1.0, None])

        assert combine(operator, [a, b]).to_list() == expected

    def test_xor_is_true_for_an_odd_count(self) -> None:
        ones = pl.Series([1.0])

        assert combine("xor", [ones, ones, ones]).to_list() == [1.0]

    def test_invert(self) -> None:
        assert invert(FLAG).to_list() == [1.0, 0.0, 0.0, None, 1.0, 0.0]

    def test_select_needs_only_the_chosen_sample(self) -> None:
        then = pl.Series([None, 2.0, 3.0, 4.0, 5.0, None])
        otherwise = pl.Series([10.0] * 6)

        result = select(FLAG, then, otherwise)

        assert result.to_list() == [10.0, 2.0, 3.0, None, 10.0, None]

    def test_match_takes_the_signal_of_the_case_the_selector_equals(self) -> None:
        other = pl.Series([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])

        result = match(FLAG, [0.0, 1.0], [SIGNAL, other])

        assert result.to_list() == [1.0, 20.0, 30.0, None, 5.0, 60.0]

    def test_match_gives_otherwise_where_no_case_matches(self) -> None:
        assert match(FLAG, [1.0, 2.0], [SIGNAL], 9.0).to_list() == [
            9.0,
            2.0,
            3.0,
            None,
            9.0,
            6.0,
        ]
        assert match(FLAG, [1.0], [SIGNAL]).to_list() == [
            None,
            2.0,
            3.0,
            None,
            None,
            6.0,
        ]

    def test_match_takes_the_first_of_two_equal_cases(self) -> None:
        other = pl.Series([10.0] * 6)

        assert match(FLAG, [1.0, 1.0], [SIGNAL, other]).to_list()[1] == 2.0

    def test_match_never_matches_a_signal_that_is_not_wired(self) -> None:
        other = pl.Series([10.0] * 6)

        result = match(FLAG, [0.0, 1.0], [None, other], -1.0)

        assert result.to_list() == [-1.0, 10.0, 10.0, None, -1.0, 10.0]

    def test_match_refuses_a_signal_with_no_case(self) -> None:
        with pytest.raises(ValueError, match="2 signals are wired for 1 cases"):
            match(FLAG, [1.0], [SIGNAL, SIGNAL])

    def test_the_cases_are_numbers_between_commas(self) -> None:
        assert parse_cases("0, 1.5,2 ,") == [0.0, 1.5, 2.0]
        with pytest.raises(ValueError, match="not a list of numbers"):
            parse_cases("0, one")
        with pytest.raises(ValueError, match="no cases"):
            parse_cases(" ,")

    def test_latch_stays_true_and_keeps_gaps(self) -> None:
        assert latch(FLAG).to_list() == [0.0, 1.0, 1.0, None, 1.0, 1.0]

    def test_held_counts_from_the_last_break(self) -> None:
        signal = pl.Series([1.0, 1.0, 1.0, 0.0, 1.0, 1.0])

        assert held(signal, TIME, 0.2).to_list() == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        assert held(signal, TIME, 0.1).to_list() == [0.0, 1.0, 1.0, 0.0, 0.0, 1.0]

    def test_edge_goes_by_the_last_sample_there_was(self) -> None:
        signal = pl.Series([1.0, 0.0, 1.0, None, 1.0, 0.0, None, 1.0])

        assert edge(signal).to_list() == [0.0, 0.0, 1.0, None, 0.0, 0.0, None, 1.0]


def test_the_plot_filter_drops_everything_without_its_condition() -> None:
    df = pl.DataFrame({"time": [0.0, 1.0], "x": [1.0, 2.0]})

    result = TrimFilter(where_col="gone").apply_with_context(df["x"], df)

    assert result is not None
    assert result.to_list() == [None, None]


def graph(
    node_type: str,
    columns: list[str | None],
    properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A lab with one node of `node_type`, a Signal In on each input that names a column, and an output named `out`."""
    target = len(columns) + 1
    nodes: list[dict[str, Any]] = [
        {"id": i, "type": "Signal/signal_in", "properties": {"column": column}}
        for i, column in enumerate(columns, start=1)
        if column
    ]
    links = [
        [i, i, 0, target, i - 1, "series"]
        for i, column in enumerate(columns, start=1)
        if column
    ]
    nodes.append(
        {
            "id": target,
            "type": node_type,
            "inputs": [{"link": i if c else None} for i, c in enumerate(columns, 1)],
            "properties": properties or {},
        }
    )
    nodes.append(
        {
            "id": target + 1,
            "type": "Signal/signal_out",
            "inputs": [{"link": 100}],
            "properties": {"label": "out"},
        }
    )
    links.append([100, target, 0, target + 1, 0, "series"])
    return {"nodes": nodes, "links": links}


FRAME = pl.DataFrame({"time": TIME, "x": SIGNAL, "f": FLAG, "y": SIGNAL * 10})


def run(lab: dict[str, Any]) -> tuple[list[float | None], LabExecutor]:
    executor = LabExecutor(lab)
    outputs = executor.execute(FRAME)
    assert executor.passed_through == {}
    values: list[float | None] = outputs["out"].to_list()
    return values, executor


class TestNodes:
    def test_trim_with_a_condition_and_bounds(self) -> None:
        values, executor = run(
            graph("Bounding/trim", ["x", "f"], {"start": 0.2, "end": "", "equals": ""})
        )

        assert values == [None, None, 3.0, None, None, 6.0]
        assert executor.trimmed_outputs == {"out"}

    def test_trim_without_a_condition(self) -> None:
        values, _ = run(graph("Bounding/trim", ["x", None], {"end": 0.1}))

        assert values == [1.0, 2.0, None, None, None, None]

    def test_select(self) -> None:
        values, _ = run(graph("Logic/select", ["f", "x", "y"]))

        assert values == [10.0, 2.0, 3.0, None, 50.0, 6.0]

    def test_match(self) -> None:
        values, _ = run(
            graph("Logic/match", ["f", "x", "y"], {"cases": "0, 1", "otherwise": 7})
        )

        assert values == [1.0, 20.0, 30.0, None, 5.0, 60.0]

    def test_match_with_cases_that_do_not_fit_is_passed_through_and_says_why(
        self,
    ) -> None:
        executor = LabExecutor(graph("Logic/match", ["f", "x", "y"], {"cases": "1"}))
        values = executor.execute(FRAME)["out"].to_list()

        assert values == SIGNAL.to_list()
        assert "2 signals are wired for 1 cases" in next(
            iter(executor.passed_through.values())
        )

    def test_match_skips_a_signal_left_unwired_between_two(self) -> None:
        values, _ = run(graph("Logic/match", ["f", None, "y"], {"cases": "0, 1"}))

        assert values == [None, 20.0, 30.0, None, None, 60.0]

    def test_logic_and_not(self) -> None:
        both, _ = run(graph("Logic/logic", ["f", "x"], {"operator": "and"}))
        opposite, _ = run(graph("Logic/not", ["f"]))

        assert both == [0.0, 1.0, 1.0, None, 0.0, 1.0]
        assert opposite == [1.0, 0.0, 0.0, None, 1.0, 0.0]

    def test_an_edge_is_a_pulse(self) -> None:
        values, executor = run(graph("Logic/timing", ["f"], {"mode": "edge"}))

        assert values == [0.0, 1.0, 0.0, None, 0.0, 1.0]
        assert executor.pulse_outputs == {"out"}

    def test_held_takes_its_seconds(self) -> None:
        values, executor = run(
            graph("Logic/timing", ["x"], {"mode": "held", "seconds": 0.2})
        )

        assert values == [0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        assert executor.pulse_outputs == set()

    def test_a_trimmed_output_is_not_said_to_be_missing_samples(self) -> None:
        series = pl.Series([None, 1.0, 2.0])

        assert lab_run.flaws(series, trimmed=True) == []
        assert lab_run.flaws(series) != []


def units_of(lab: dict[str, Any], metadata: dict[str, ColumnMetadata]) -> str | None:
    measures, _ = derive(LabGraph.model_validate(lab), metadata)
    out = max(node["id"] for node in lab["nodes"])
    measure = measures.get((out, 0))
    return None if measure is None else measure.text


METADATA = {
    "x": ColumnMetadata(unit="m"),
    "y": ColumnMetadata(unit="m"),
    "f": ColumnMetadata(unit="s"),
}


@pytest.mark.parametrize(
    ("node_type", "columns", "unit"),
    [
        ("Bounding/trim", ["x", "f"], "m"),
        # the condition's unit has no say
        ("Logic/select", ["f", "x", "y"], "m"),
        ("Logic/select", ["x", "x", "f"], None),
        # the selector's unit has no say either
        ("Logic/match", ["f", "x", "y"], "m"),
        ("Logic/match", ["x", "x", "f"], None),
        ("Logic/logic", ["x", "y"], "dimensionless"),
        ("Logic/not", ["x"], "dimensionless"),
        ("Logic/timing", ["x"], "dimensionless"),
    ],
)
def test_units(node_type: str, columns: list[str], unit: str | None) -> None:
    assert units_of(graph(node_type, list(columns)), METADATA) == unit


def test_sensai_can_add_and_wire_the_new_nodes() -> None:
    def node(name: str, operation: str, *inputs: str) -> engine.NewNode:
        return engine.NewNode(
            name=name, operation=operation, inputs=list(inputs), settings=None
        )

    draft = engine.add_nodes(
        engine.LabDraft(),
        [
            node("kept", "trim", "x", "f"),
            node("alone", "trim", "x"),
            node("any", "logic", "x", "f", "y"),
            node("opposite", "not", "any"),
            node("chosen", "select", "opposite", "kept", "alone"),
            node("first", "timing", "chosen"),
            node("out", "signal_out", "first"),
        ],
        ["time", "x", "y", "f"],
    )

    executor = LabExecutor(draft.graph.model_dump(mode="json"))
    assert "out" in executor.execute(FRAME)
    assert executor.passed_through == {}


def test_sensai_adds_a_match_with_its_cases() -> None:
    draft = engine.add_nodes(
        engine.LabDraft(),
        [
            engine.NewNode(
                name="chosen",
                operation="match",
                inputs=["f", "x", "y"],
                settings=["cases=0, 1", "otherwise=7"],
            ),
            engine.NewNode(
                name="out", operation="signal_out", inputs=["chosen"], settings=None
            ),
        ],
        ["time", "x", "y", "f"],
    )

    executor = LabExecutor(draft.graph.model_dump(mode="json"))
    assert executor.execute(FRAME)["out"].to_list() == [
        1.0,
        20.0,
        30.0,
        None,
        5.0,
        60.0,
    ]
    assert executor.passed_through == {}
