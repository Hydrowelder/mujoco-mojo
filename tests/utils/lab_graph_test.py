"""Tests for the Pydantic models of a Signal Lab graph (`dojo/lab_graph.py`), and that they describe the nodes `_signal_lab.html` registers."""

import math
import re
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from mujoco_mojo.utils.layers.dojo import lab_graph
from mujoco_mojo.utils.layers.dojo.lab_executor import LabExecutor
from mujoco_mojo.utils.layers.dojo.lab_graph import NODE_TYPES, LabGraph, node_catalog
from mujoco_mojo.utils.layers.dojo.routers import mosaic
from mujoco_mojo.utils.signal_metadata import ColumnMetadata

TEMPLATE = (
    Path(lab_graph.__file__).parent / "templates/partials/trial_viewer/_signal_lab.html"
).read_text(encoding="utf-8")

# nodes written out one by one, and the class or factory that defines each
_HAND_WRITTEN = {
    "signal_in": "SignalInNode",
    "signal_out": "SignalOutNode",
    "constant": "ConstantNode",
    "variable": "VariableNode",
    "rotation": "RotationNode",
    "translation": "TranslationNode",
    "compare": "CompareNode",
    "expression": "ExpressionNode",
    "across_signals": "AcrossSignalsNode",
    "derivative": "DerivativeNode",
    "integral": "IntegralNode",
    "fft": "FftNode",
    "inspector": "InspectorNode",
    "note": "NoteNode",
}


def graph() -> dict[str, Any]:
    """A lab as LiteGraph writes it: a signal, scaled, then named."""
    return {
        "last_node_id": 3,
        "last_link_id": 2,
        "nodes": [
            {
                "id": 1,
                "type": "Signal/signal_in",
                "pos": [60, 70],
                "size": {"0": 240, "1": 78},
                "flags": {},
                "mode": 0,
                "outputs": [
                    {
                        "name": "signal",
                        "type": "series",
                        "links": [1],
                        "slot_index": 0,
                    }
                ],
                "properties": {"column": "time"},
            },
            {
                "id": 2,
                "type": "Arithmetic/scale",
                "pos": [380, 70],
                "size": [200, 80],
                "inputs": [{"name": "signal", "type": "series", "link": 1}],
                "outputs": [{"name": "signal", "type": "series", "links": [2]}],
                "properties": {"factor": 100, "offset": 0},
                "widgets_values": [100, 0],
            },
            {
                "id": 3,
                "type": "Signal/signal_out",
                "pos": [660, 40],
                "size": [200, 175],
                "inputs": [{"name": "signal", "type": "series", "link": 2}],
                "properties": {"label": "t_cs", "unit": ""},
            },
        ],
        "links": [[1, 1, 0, 2, 0, "series"], [2, 2, 0, 3, 0, "series"]],
        "groups": [],
        "config": {},
        "extra": {},
        "version": 0.4,
    }


class TestLabGraph:
    def test_a_saved_lab_is_read_and_keeps_what_only_litegraph_uses(self) -> None:
        dumped = LabGraph.model_validate(graph()).model_dump(mode="json")

        assert dumped["version"] == 0.4
        assert dumped["nodes"][1]["widgets_values"] == [100, 0]
        assert dumped["links"][0] == [1, 1, 0, 2, 0, "series"]
        # a typed array comes back as a list
        assert dumped["nodes"][0]["size"] == [240, 78]

    @pytest.mark.parametrize(
        ("change", "why"),
        [
            ({"links": [[1, 1, 0, 9, 0, "series"]]}, "does not exist"),
            ({"links": [[1, 1, 3, 2, 0, "series"]]}, "leaves a slot"),
            ({"links": [[1, 1, 0, 2, 3, "series"]]}, "enters a slot"),
            ({"links": [[1, 1, 0]]}, "links"),
            ({"nodes": [{"type": "Signal/signal_in"}]}, "id"),
            ({"nodes": "none"}, "nodes"),
        ],
    )
    def test_a_malformed_graph_is_refused(
        self, change: dict[str, Any], why: str
    ) -> None:
        with pytest.raises(ValidationError, match=why):
            LabExecutor({**graph(), **change})

    def test_a_setting_an_older_lab_holds_does_not_stop_it_running(self) -> None:
        old = graph()
        old["nodes"][1]["properties"]["gone"] = "x"

        assert LabExecutor(old).output_labels == ["t_cs"]


class TestSavingALab:
    @pytest.fixture
    def client(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
        monkeypatch.setattr(mosaic, "LAB_DIR", tmp_path)
        app = FastAPI()
        app.include_router(mosaic.router, prefix="/mosaic")
        return TestClient(app)

    def test_a_lab_is_saved_as_it_was_sent(self, client: TestClient) -> None:
        assert client.post("/mosaic/api/lab/a", json=graph()).status_code == 200
        assert client.get("/mosaic/api/lab/a").json() == graph()

    def test_something_that_is_not_a_lab_is_refused(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        response = client.post("/mosaic/api/lab/a", json={"nodes": 3})

        assert response.status_code == 422
        assert not list(tmp_path.rglob("*.json"))

    def test_the_list_says_what_a_lab_is_built_from(self, client: TestClient) -> None:
        lab = graph()
        lab["nodes"] += [
            {
                "id": 90,
                "type": "Vector/rotation",
                "properties": {"quat_col": "Lab/a/q", "origin_col": ""},
            },
            {
                "id": 91,
                "type": "Template/template_ref",
                "properties": {"name": "smooth"},
            },
        ]
        client.post("/mosaic/api/lab/a", json=lab)

        [listed] = client.get("/mosaic/api/lab").json()

        assert listed["frame_columns"] == ["Lab/a/q"]
        assert listed["templates"] == ["smooth"]


def _one_node(kind: str, columns: list[str]) -> dict[str, Any]:
    """A lab with one node of `kind`, fed by `columns` and named `out`."""
    count = len(columns)
    node, out = count + 1, count + 2
    nodes: list[dict[str, Any]] = [
        {"id": i + 1, "type": "Signal/signal_in", "properties": {"column": column}}
        for i, column in enumerate(columns)
    ]
    nodes.append(
        {"id": node, "type": kind, "inputs": [{"link": i + 1} for i in range(count)]}
    )
    nodes.append(
        {
            "id": out,
            "type": "Signal/signal_out",
            "inputs": [{"link": node}],
            "properties": {"label": "out"},
        }
    )
    links = [[i + 1, i + 1, 0, node, i, "series"] for i in range(count)]
    return {"nodes": nodes, "links": [*links, [node, node, 0, out, 0, "series"]]}


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("Trigonometry/cos", [1.0, -1.0]),
        ("Comparison/gte", [0.0, 1.0]),
        ("Statistics/stat_max", [math.pi, math.pi]),
        ("Arithmetic/norm", [2.0, pytest.approx(math.hypot(math.pi, 2.0))]),
    ],
)
def test_an_older_labs_node_still_runs(kind: str, expected: list[float]) -> None:
    frame = pl.DataFrame({"a": [0.0, math.pi], "b": [2.0, 2.0]})
    inputs = ["a", "b"] if kind.startswith(("Comparison", "Arithmetic")) else ["a"]

    out = LabExecutor(_one_node(kind, inputs)).execute(frame)["out"]

    assert out.to_list() == expected


def test_a_sample_missing_from_one_signal_is_missing_across_them() -> None:
    frame = pl.DataFrame({"a": [1.0, None], "b": [3.0, 4.0]})

    out = LabExecutor(_one_node("Statistics/across_signals", ["a", "b"]))

    assert out.execute(frame)["out"].to_list() == [2.0, None]


def test_the_picker_is_told_of_every_node_and_its_choices() -> None:
    catalog = {node["type"]: node for node in node_catalog()}

    # the picker offers the template nodes itself
    assert set(catalog) == {
        node.key for node in NODE_TYPES.values() if not node.key.startswith("Template/")
    }
    across = catalog["Statistics/across_signals"]
    assert (across["required"], across["repeats"]) == (2, True)
    (statistic,) = across["settings"]
    assert statistic["default"] == "mean"
    assert "norm" in statistic["choices"]
    assert statistic["description"]


def test_every_choice_of_a_setting_says_what_it_does() -> None:
    chosen = {
        (node.name, field): node.choices(field)
        for node in NODE_TYPES.values()
        for field in node.fields
        if len(node.choices(field)) > 1
    }

    assert set(lab_graph.CHOICE_DOCS) == set(chosen)
    for (name, field), choices in chosen.items():
        assert set(lab_graph.CHOICE_DOCS[name, field]) == set(choices), (name, field)


def test_the_picker_is_given_the_docs_and_keywords() -> None:
    catalog = {node["type"]: node for node in node_catalog()}
    compare = catalog["Comparison/compare"]
    (operator,) = compare["settings"]

    assert operator["choice_docs"]["gt"] == "a is greater than b"
    assert "if" in catalog["Logic/select"]["keywords"]
    assert catalog["Signal/constant"]["keywords"] == []


def _body(name: str) -> str:
    """The function that defines a hand-written node, up to where its title is set."""
    start = TEMPLATE.index(f"function {name}()")
    return TEMPLATE[start : TEMPLATE.index(f"{name}.title", start)]


def _factory_params() -> dict[str, tuple[str, list[str]]]:
    """Each node made by `reg`: its category and the names of its parameters."""
    found: dict[str, tuple[str, list[str]]] = {
        name: (category, re.findall(r'name:\s*"(\w+)"', params))
        for name, params, category in re.findall(
            r'reg\("(\w+)",\s*"[^"]*",\s*\[(.*?)\],\s*C_\w+,\s*"(\w+)"\)',
            TEMPLATE,
            re.DOTALL,
        )
    }
    trig = TEMPLATE[TEMPLATE.index('[["sin", "Sin"]') :]
    trig = trig[: trig.index("].forEach")]
    for name in re.findall(r'\["(\w+)",', trig):
        found[name] = ("Trigonometry", [])
    return found


def _legacy() -> list[str]:
    """The types the template still registers for older labs, and offers to nobody."""
    block = re.search(r"const LEGACY_NODES = \[(.*?)\];", TEMPLATE, re.DOTALL)
    assert block
    found: list[str] = re.findall(r'"(\w+/\w+)"', block[1])
    return found


def _registered() -> set[str]:
    """Every LiteGraph type the template registers, template ports and references aside."""
    keys: set[str] = {
        key
        for key in re.findall(r'LiteGraph\.registerNodeType\("(\w+/\w+)"[,)]', TEMPLATE)
        if not key.startswith("Template/")
    }
    keys |= {f"{category}/{name}" for name, (category, _) in _factory_params().items()}
    keys |= {f"Comparison/{n}" for n in re.findall(r'makeCmp\("(\w+)"', TEMPLATE)}
    keys |= {f"Arithmetic/{n}" for n in re.findall(r'makeArith\("(\w+)"', TEMPLATE)}
    return keys


class TestTheNodesMatchTheTemplate:
    def test_every_offered_node_is_described_and_no_other(self) -> None:
        offered = _registered() - set(_legacy())

        assert offered == {
            node.key
            for node in NODE_TYPES.values()
            if not node.key.startswith("Template/")
        }

    def test_the_template_nodes_hold_what_their_models_say(self) -> None:
        template_types = {
            node.key for node in NODE_TYPES.values() if node.key.startswith("Template/")
        }
        assert template_types == set(re.findall(r'"(Template/\w+)"', TEMPLATE))
        # the ports, and the properties SensAI writes
        assert 'this.properties = { name: "", graph: null };' in TEMPLATE
        assert 'this.properties = { label: "" };' in TEMPLATE

    def test_every_node_of_an_older_lab_is_still_registered(self) -> None:
        assert set(_legacy()) <= _registered()

    def test_a_filter_node_has_the_settings_its_widgets_have(self) -> None:
        legacy = {key.split("/")[-1] for key in _legacy()}
        for name, (_, params) in _factory_params().items():
            if name not in legacy:
                assert list(NODE_TYPES[name].fields) == params, name

    @pytest.mark.parametrize("name", sorted(_HAND_WRITTEN))
    def test_a_hand_written_node_has_the_same_inputs_and_settings(
        self, name: str
    ) -> None:
        body = _body(_HAND_WRITTEN[name])
        properties = re.search(r"this\.properties = \{([^}]*)\}", body)
        fields = re.findall(r"(\w+):", properties[1]) if properties else []
        if name == "signal_out":
            # the metadata widgets are made from ColumnMetadata when the page renders
            fields += list(ColumnMetadata.model_fields)

        assert list(NODE_TYPES[name].fields) == fields
        assert list(NODE_TYPES[name].inputs) == re.findall(
            r'this\.addInput\("(\w+)"', body
        )

    def test_every_setting_is_documented_for_the_agent(self) -> None:
        for node in NODE_TYPES.values():
            assert node.description, node.name
            for field in node.fields:
                info = node.settings.model_fields[field]
                assert info.description, f"{node.name}.{field}"
