# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the units SensAI works out for a lab's outputs (`sensai/tools/lab_units.py`)."""

import pytest

from mujoco_mojo.stochas import ureg
from mujoco_mojo.utils.layers.dojo.lab_graph import NODE_TYPES
from mujoco_mojo.utils.layers.dojo.lab_units import RULES
from mujoco_mojo.utils.sensai.tools import lab_graph_delta as engine
from mujoco_mojo.utils.sensai.tools import lab_units
from mujoco_mojo.utils.signal_metadata import ColumnMetadata

METADATA = {
    "pos:x": ColumnMetadata(unit="m"),
    "pos:y": ColumnMetadata(unit="m"),
    "gap": ColumnMetadata(unit="mm"),
    "spin": ColumnMetadata(unit="radian / second"),
    "force": ColumnMetadata(unit="N"),
    "reach": ColumnMetadata(dimension="[length]"),
    "bare": ColumnMetadata(description="Nothing known of its unit"),
    "time": ColumnMetadata(unit="s"),
}
COLUMNS = list(METADATA)


def node(
    name: str, operation: str, *inputs: str, settings: list[str] | None = None
) -> engine.NewNode:
    return engine.NewNode(
        name=name, operation=operation, inputs=list(inputs), settings=settings
    )


def lab(*nodes: engine.NewNode) -> engine.LabDraft:
    """A lab with those nodes and an output named `out` fed by the last one."""
    return engine.add_nodes(
        engine.LabDraft(),
        [*nodes, node("out", "signal_out", nodes[-1].name)],
        COLUMNS,
    )


def filled(*nodes: engine.NewNode) -> tuple[str, str]:
    """The unit and dimension the output of those nodes is given."""
    draft = lab(*nodes)
    lab_units.apply_units(engine.LabDraft().graph, draft.graph, METADATA)
    props = draft.graph.nodes[-1].properties
    return str(props.get("unit") or ""), str(props.get("dimension") or "")


def test_every_node_type_has_a_rule() -> None:
    assert set(RULES) == set(NODE_TYPES)


@pytest.mark.parametrize(
    "nodes, unit",
    [
        ([node("a", "low_pass", "pos:x")], "m"),
        ([node("a", "derivative", "pos:x")], "m/s"),
        ([node("a", "derivative", "pos:x"), node("b", "derivative", "a")], "m/s**2"),
        ([node("a", "integral", "spin")], "rad"),
        ([node("a", "add", "pos:x", "pos:y")], "m"),
        ([node("a", "subtract", "pos:x", "2.5")], "m"),
        ([node("a", "across_signals", "pos:x", "pos:y")], "m"),
        ([node("a", "multiply", "force", "pos:x")], "m*N"),
        ([node("a", "divide", "pos:x", "pos:y")], "dimensionless"),
        ([node("a", "power", "pos:x")], "m**2"),
        ([node("a", "normalize", "pos:x")], "dimensionless"),
        ([node("a", "compare", "pos:x", "pos:y")], "dimensionless"),
        ([node("a", "trig", "spin", settings=["func=degrees"])], "deg"),
        ([node("a", "scale", "pos:x", settings=["offset=1"])], "m"),
        ([node("a", "scale", "pos:x", settings=["factor=1000"])], ""),
        ([node("a", "multiply", "pos:x", "9.81")], ""),
        ([node("a", "low_pass", "bare")], ""),
    ],
)
def test_the_unit_follows_the_inputs(nodes: list[engine.NewNode], unit: str) -> None:
    worked_out, dimension = filled(*nodes)

    assert dimension == ""
    assert (ureg.parse_units(worked_out) if worked_out else None) == (
        ureg.parse_units(unit) if unit else None
    )


def test_a_signal_with_only_a_dimension_gives_one() -> None:
    assert filled(node("a", "derivative", "reach")) == ("", "[length] / [time]")


def test_inputs_that_do_not_agree_give_no_unit_and_are_reported() -> None:
    draft = lab(node("a", "add", "pos:x", "gap"))

    notes = lab_units.apply_units(engine.LabDraft().graph, draft.graph, METADATA)

    assert not draft.graph.nodes[-1].properties.get("unit")
    assert any("combines m with mm" in note for note in notes)


def test_a_worked_out_unit_follows_an_edit_of_the_chain() -> None:
    draft = lab(node("a", "low_pass", "pos:x"))
    lab_units.apply_units(engine.LabDraft().graph, draft.graph, METADATA)
    edited = engine.add_nodes(draft, [node("d", "derivative", "a")], COLUMNS)
    edited = engine.edit_node(edited, "out", ["d"], [], COLUMNS)

    notes = lab_units.apply_units(draft.graph, edited.graph, METADATA)

    out = next(n for n in edited.graph.nodes if n.kind == "signal_out")
    assert ureg.parse_units(out.properties["unit"]) == ureg.parse_units("m/s")
    assert notes == []


def test_a_stated_unit_is_kept_and_reported_when_it_does_not_match() -> None:
    draft = engine.add_nodes(
        engine.LabDraft(),
        [node("out", "signal_out", "pos:x", settings=["unit=m/s"])],
        COLUMNS,
    )

    notes = lab_units.apply_units(engine.LabDraft().graph, draft.graph, METADATA)

    assert draft.graph.nodes[-1].properties["unit"] == "m/s"
    assert any("says m/s, but its inputs give m" in note for note in notes)


def test_a_stated_unit_survives_an_edit_of_the_chain() -> None:
    draft = engine.add_nodes(
        engine.LabDraft(),
        [node("out", "signal_out", "pos:x", settings=["unit=ft"])],
        COLUMNS,
    )
    edited = engine.edit_node(draft, "out", ["pos:y"], [], COLUMNS)

    lab_units.apply_units(draft.graph, edited.graph, METADATA)

    out = next(n for n in edited.graph.nodes if n.kind == "signal_out")
    assert out.properties["unit"] == "ft"
