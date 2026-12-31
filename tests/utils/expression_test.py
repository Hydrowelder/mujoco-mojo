# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Signal Lab's Expression node and for bypassed nodes."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from mujoco_mojo.utils.filters import expression
from mujoco_mojo.utils.layers.dojo.lab_executor import LabExecutor
from mujoco_mojo.utils.layers.dojo.lab_graph import LabGraph, node_catalog
from mujoco_mojo.utils.layers.dojo.lab_problems import find_problems
from mujoco_mojo.utils.layers.dojo.lab_units import derive
from mujoco_mojo.utils.sensai.tools import lab_graph_delta as engine
from mujoco_mojo.utils.signal_metadata import ColumnMetadata

FRAME = pl.DataFrame(
    {"time": [0.0, 1.0, 2.0], "x": [3.0, None, 6.0], "y": [4.0, 1.0, 0.0]}
)


def work_out(text: str, **signals: list[float | None]) -> list[float | None]:
    variables = {name: pl.Series(values) for name, values in signals.items()}
    rows = max((len(values) for values in signals.values()), default=1)
    result: list[float | None] = expression.evaluate(
        expression.parse(text), variables, rows
    ).to_list()
    return result


class TestExpression:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("1 + 2 * 3", 7.0),
            ("2^3^2", 512.0),
            ("-2^2", -4.0),
            ("2 ** -1", 0.5),
            ("(1 + 2) * 3", 9.0),
            ("-7 % 3", -1.0),
            ("sqrt(16) + abs(-2)", 6.0),
            ("round(2.5) + round(-2.5)", 1.0),
            ("max(1, 5, 3) - min(4, 2)", 3.0),
            ("cos(pi)", -1.0),
            ("log(e)", 1.0),
            ("2 > 1", 1.0),
            ("2 <= 1", 0.0),
        ],
    )
    def test_values(self, text: str, expected: float) -> None:
        assert work_out(text) == [pytest.approx(expected)]

    def test_works_sample_by_sample(self) -> None:
        result = work_out("max(a, b)", a=[1.0, 5.0], b=[2.0, 3.0])

        assert result == [2.0, 5.0]

    def test_a_missing_sample_stays_missing(self) -> None:
        # max would otherwise hide which side was missing, and a comparison would give 0
        assert work_out("max(a, 0)", a=[None, 1.0]) == [None, 1.0]
        assert work_out("a > 0", a=[None, 1.0]) == [None, 1.0]
        assert work_out("a * 0 + b", a=[1.0, None], b=[2.0, 2.0]) == [2.0, None]

    def test_a_result_that_is_not_finite_is_missing(self) -> None:
        assert work_out("1 / a", a=[0.0, 2.0]) == [None, 0.5]
        assert work_out("sqrt(a)", a=[-1.0, 4.0]) == [None, 2.0]
        assert work_out("9^9^9") == [None]

    def test_names_leaves_out_functions_and_constants(self) -> None:
        tree = expression.parse("sin(2 * pi * t) + max(a, e)")

        assert expression.names(tree) == {"t", "a"}

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "a +",
            "a.real",
            "a[0]",
            "__import__('os')",
            "open(a)",
            "lambda: a",
            "'a'",
            "True",
            "a if b else c",
            "a and b",
            "1 < a < 2",
            "sin(a, b)",
            "max()",
            "max(x=a)",
            "1" * 400,
        ],
    )
    def test_refuses(self, text: str) -> None:
        with pytest.raises(expression.ExpressionError):
            expression.parse(text)


def lab(
    node_type: str,
    columns: list[str | None],
    properties: dict[str, Any] | None = None,
    flags: dict[str, Any] | None = None,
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
            "flags": flags or {},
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


def run(graph: dict[str, Any]) -> tuple[list[float | None], LabExecutor]:
    executor = LabExecutor(graph)
    values: list[float | None] = executor.execute(FRAME)["out"].to_list()
    return values, executor


class TestNode:
    def test_reads_its_inputs_by_name(self) -> None:
        graph = lab(
            "Arithmetic/expression",
            ["x", "y"],
            {"expression": "sqrt(a^2 + b^2)"},
        )

        values, executor = run(graph)

        assert values == [5.0, None, 6.0]
        assert executor.passed_through == {}

    def test_an_input_left_unwired_keeps_its_name_from_the_next(self) -> None:
        graph = lab("Arithmetic/expression", [None, "y"], {"expression": "b * 2"})

        assert run(graph)[0] == [8.0, 2.0, 0.0]

    def test_t_is_the_time_with_nothing_wired(self) -> None:
        graph = lab("Arithmetic/expression", [None, None], {"expression": "2 * t"})

        assert run(graph)[0] == [0.0, 2.0, 4.0]

    @pytest.mark.parametrize(
        ("text", "why"),
        [
            ("a +", "could not be read"),
            ("a + b", "It uses b, which is not wired."),
            ("a + speed", 'There is no "speed".'),
        ],
    )
    def test_a_bad_expression_passes_the_first_input_on(
        self, text: str, why: str
    ) -> None:
        values, executor = run(
            lab("Arithmetic/expression", ["y", None], {"expression": text})
        )

        assert values == [4.0, 1.0, 0.0]
        assert why in str(executor.passed_through)


def renamed(graph: dict[str, Any], *labels: str | None) -> dict[str, Any]:
    """The same lab with the inputs of its node renamed."""
    node = graph["nodes"][-2]
    for slot, label in zip(node["inputs"], labels):
        if label:
            slot["label"] = label
    return graph


class TestRenamedInputs:
    def test_goes_by_its_new_name_and_its_letter(self) -> None:
        graph = lab(
            "Arithmetic/expression", ["x", "y"], {"expression": "speed + b - a"}
        )

        values, executor = run(renamed(graph, "speed", None))

        assert values == [4.0, None, 0.0]
        assert executor.passed_through == {}

    def test_the_micro_sign_matches(self) -> None:
        graph = lab("Arithmetic/expression", ["y"], {"expression": "\u00b5 * 2"})

        assert run(renamed(graph, "\u00b5"))[0] == [8.0, 2.0, 0.0]

    @pytest.mark.parametrize(
        ("labels", "text", "why"),
        [
            (("e",), "e * 2", "is a number"),
            (("pi",), "pi * 2", "is a number"),
            (("t",), "t * 2", "is the time"),
            (("b",), "b * 2", "is the letter of another input"),
            (("d",), "d * 2", "is the letter of another input"),
            (("speed", "speed"), "speed * 2", "another input is renamed to as well"),
        ],
    )
    def test_a_name_that_would_mean_something_else_is_refused(
        self, labels: tuple[str, ...], text: str, why: str
    ) -> None:
        graph = lab("Arithmetic/expression", ["y", "x"], {"expression": text})

        values, executor = run(renamed(graph, *labels))

        assert values == [4.0, 1.0, 0.0]
        assert why in str(executor.passed_through)

    @pytest.mark.parametrize("label", ["e", "t", "two words"])
    def test_a_name_that_is_not_read_does_no_harm(self, label: str) -> None:
        graph = lab("Arithmetic/expression", ["y"], {"expression": "a * 2"})

        assert run(renamed(graph, label))[0] == [8.0, 2.0, 0.0]

    def test_keeps_its_unit(self) -> None:
        graph = lab("Arithmetic/expression", ["x", "y"], {"expression": "far / soon"})

        assert units_of(renamed(graph, "far", "soon")) == "m/s"

    def test_is_in_the_saved_lab_only_when_renamed(self) -> None:
        graph = lab("Arithmetic/expression", ["x", "y"], {"expression": "a"})
        dumped = LabGraph.model_validate(renamed(graph, "speed", None)).model_dump()

        inputs = dumped["nodes"][-2]["inputs"]

        assert inputs[0]["label"] == "speed"
        assert "label" not in inputs[1]

    def test_sensai_is_shown_the_name_and_may_use_it(self) -> None:
        graph = lab("Arithmetic/expression", ["x", "y"], {"expression": "a"})
        draft = engine.LabDraft(
            graph=LabGraph.model_validate(renamed(graph, "speed", None))
        )

        assert "speed=n1" in engine.describe_lab(draft)


METADATA = {
    "x": ColumnMetadata(unit="m"),
    "y": ColumnMetadata(unit="s"),
    "time": ColumnMetadata(unit="s"),
}


def units_of(graph: dict[str, Any]) -> str | None:
    measures, _ = derive(LabGraph.model_validate(graph), METADATA)
    out = max(node["id"] for node in graph["nodes"])
    measure = measures.get((out, 0))
    return None if measure is None else measure.text


@pytest.mark.parametrize(
    ("text", "columns", "unit"),
    [
        ("a + b", ["x", "x"], "m"),
        ("2 * a", ["x", "x"], "m"),
        ("a + 1", ["x", "x"], "m"),
        ("a / b", ["x", "y"], "m/s"),
        ("a / t", ["x", "x"], "m/s"),
        ("sqrt(a^2 + b^2)", ["x", "x"], "m"),
        ("abs(-a)", ["x", "x"], "m"),
        ("max(a, b)", ["x", "x"], "m"),
        ("a > b", ["x", "x"], "dimensionless"),
        ("sin(a)", ["x", "x"], "dimensionless"),
        ("a + b", ["x", "y"], None),
        ("a ^ b", ["x", "x"], None),
        ("a +", ["x", "x"], None),
    ],
)
def test_units(text: str, columns: list[str], unit: str | None) -> None:
    graph = lab("Arithmetic/expression", list(columns), {"expression": text})

    assert units_of(graph) == unit


def test_a_bypassed_node_hands_its_first_input_on() -> None:
    graph = lab("Arithmetic/add", ["x", "y"], flags={"bypass": True})

    values, executor = run(graph)

    assert values == [3.0, None, 6.0]
    assert executor.passed_through == {}
    assert units_of(graph) == "m"


def test_a_bypassed_trim_marks_no_gaps() -> None:
    graph = lab("Bounding/trim", ["y", None], {"end": 0.0}, {"bypass": True})

    values, executor = run(graph)

    assert values == [4.0, 1.0, 0.0]
    assert executor.trimmed_outputs == set()


def test_a_bypassed_node_only_needs_its_first_input() -> None:
    graph = lab("Arithmetic/add", ["x", None], flags={"bypass": True})

    problems = find_problems(LabGraph.model_validate(graph), None, Path, METADATA)

    assert problems == []


@pytest.mark.parametrize("node_type", ["Frequency/fft", "Logic/select"])
def test_some_nodes_cannot_be_bypassed(node_type: str) -> None:
    graph = LabGraph.model_validate(lab(node_type, ["x"], flags={"bypass": True}))
    listed = {entry["type"]: entry for entry in node_catalog()}

    assert not graph.nodes[1].bypassed
    assert not listed[node_type]["bypass"]
    assert listed["Arithmetic/expression"]["bypass"]


def add(name: str, operation: str, *inputs: str, **settings: str) -> engine.NewNode:
    return engine.NewNode(
        name=name,
        operation=operation,
        inputs=list(inputs),
        settings=[f"{key}={value}" for key, value in settings.items()],
    )


class TestSensAI:
    def test_builds_an_expression(self) -> None:
        draft = engine.add_nodes(
            engine.LabDraft(),
            [
                add("speed", "expression", "x", "y", expression="sqrt(a^2 + b^2) == 5"),
                add("out", "signal_out", "speed"),
            ],
            FRAME.columns,
        )

        executor = LabExecutor(draft.graph.model_dump(mode="json"))
        assert executor.execute(FRAME)["out"].to_list() == [1.0, None, 0.0]
        assert executor.passed_through == {}

    @pytest.mark.parametrize("text", ["a +", "a + c", "speed * 2"])
    def test_refuses_an_expression_that_would_not_run(self, text: str) -> None:
        with pytest.raises(engine.PatchError):
            engine.add_nodes(
                engine.LabDraft(),
                [add("bad", "expression", "x", "y", expression=text)],
                FRAME.columns,
            )

    def test_the_listing_says_what_is_bypassed(self) -> None:
        graph = lab("Arithmetic/add", ["x", "y"], flags={"bypass": True})
        draft = engine.LabDraft(graph=LabGraph.model_validate(graph))

        assert "[bypassed" in engine.describe_lab(draft)

    def test_t_needs_no_input(self) -> None:
        draft = engine.add_nodes(
            engine.LabDraft(),
            [add("wave", "expression", expression="sin(2 * pi * t)")],
            FRAME.columns,
        )

        assert draft.graph.nodes[-1].properties["expression"] == "sin(2 * pi * t)"


def test_time_is_in_radians_for_trig() -> None:
    graph = lab("Arithmetic/expression", [None, None], {"expression": "cos(pi * t)"})

    assert run(graph)[0] == pytest.approx([1.0, -1.0, math.cos(2 * math.pi)])
