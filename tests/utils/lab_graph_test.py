# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Pydantic models of a Signal Lab graph (`dojo/lab_graph.py`), and the node catalogs made from them."""

import json
import math
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from mujoco_mojo.utils.layers.dojo import lab_graph, shared
from mujoco_mojo.utils.layers.dojo.lab_executor import LabExecutor
from mujoco_mojo.utils.layers.dojo.lab_graph import (
    LEGACY_NODE_TYPES,
    NODE_TYPES,
    LabGraph,
    editor_catalog,
    node_catalog,
)
from mujoco_mojo.utils.layers.dojo.routers import mosaic


def graph() -> dict[str, Any]:
    """A saved lab: a signal, scaled, then named."""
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
    def test_a_saved_lab_is_read_and_keeps_what_only_the_editor_uses(self) -> None:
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


class TestTheEditorCatalog:
    def test_the_copy_the_frontend_tests_use_is_current(self) -> None:
        generated = (
            shared.FRONTEND_DIR / "src/lib/generated/catalog.generated.ts"
        ).read_text(encoding="utf-8")
        body = generated.split("LAB_CATALOG: NodeSpec[] = ", 1)[1].rstrip().rstrip(";")

        # run `python scripts/gen_ts_models.py` when this fails
        assert json.loads(body) == json.loads(json.dumps(editor_catalog()))

    def test_it_draws_every_node_and_offers_only_the_current_ones(self) -> None:
        offered = {node["type"]: node["offered"] for node in editor_catalog()}

        assert offered == {
            **{node.key: True for node in NODE_TYPES.values()},
            **{node.key: False for node in LEGACY_NODE_TYPES.values()},
        }

    def test_a_setting_is_drawn_as_its_type_says(self) -> None:
        catalog = {node["type"]: node for node in editor_catalog()}
        out = {s["name"]: s for s in catalog["Signal/signal_out"]["settings"]}

        # a map is typed as text, whatever it holds
        assert out["enumeration_map"]["widget"] == "text"
        assert out["transform_type"]["widget"] == "choice"
        assert out["label"]["default"] == ""


class TestTheNodeModels:
    def test_every_setting_is_documented_for_the_agent(self) -> None:
        for node in NODE_TYPES.values():
            assert node.description, node.name
            for field in node.fields:
                info = node.settings.model_fields[field]
                assert info.description, f"{node.name}.{field}"
