# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for SensAI's Signal Lab agent and what `/sensai/chat` sends the browser of a lab, with a scripted model."""

import json
from collections.abc import AsyncIterator, Callable, Iterable
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import (
    AgentInfo,
    DeltaToolCall,
    DeltaToolCalls,
    FunctionModel,
)

from mujoco_mojo.settings import SensAISettings
from mujoco_mojo.utils.layers.dojo.routers import mosaic
from mujoco_mojo.utils.layers.dojo.routers import sensai as sensai_router
from mujoco_mojo.utils.sensai.agents import lab as lab_agent_module
from mujoco_mojo.utils.sensai.tools import lab_check

COLUMNS = ["time", "box/xpos:x", "box/xpos:y", "Lab/mine/out"]

Step = Callable[[list[ModelMessage]], ModelResponse]


def call(tool: str, **args: Any) -> Step:
    if tool.startswith("ask_"):
        args.setdefault("asks_how", False)
    return lambda _messages: ModelResponse(parts=[ToolCallPart(tool, args)])


def say(text: str) -> Step:
    return lambda _messages: ModelResponse(parts=[TextPart(text)])


class _Settings(BaseModel):
    sensai: SensAISettings = SensAISettings(enabled=True)


class Scripted:
    """One model for the chat agent and the lab agent, each following its own steps, which keeps what the lab agent was shown."""

    def __init__(self, chat: Iterable[Step], lab: Iterable[Step]) -> None:
        self.chat = iter(chat)
        self.lab = iter(lab)
        self.shown: list[str] = []
        self.returns: list[str] = []
        self.schemas: dict[str, Any] = {}

    def respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(t.name.startswith("ask_") for t in info.function_tools):
            return next(self.chat)(messages)
        self.schemas = {t.name: t.parameters_json_schema for t in info.function_tools}
        self.shown.append(info.instructions or "")
        last = messages[-1]
        if isinstance(last, ModelRequest):
            self.returns += [
                str(p.content) for p in last.parts if isinstance(p, ToolReturnPart)
            ]
        return next(self.lab)(messages)

    async def stream(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        for part in self.respond(messages, info).parts:
            if isinstance(part, TextPart):
                yield part.content
            elif isinstance(part, ToolCallPart):
                yield {
                    0: DeltaToolCall(
                        name=part.tool_name, json_args=json.dumps(part.args)
                    )
                }

    @property
    def model(self) -> FunctionModel:
        return FunctionModel(self.respond, stream_function=self.stream)


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(mosaic, "LAB_DIR", tmp_path)
    monkeypatch.setattr(sensai_router, "MujocoMojoSettings", _Settings)
    app = FastAPI()
    app.include_router(sensai_router.router, prefix="/sensai")
    return TestClient(app, client=("127.0.0.1", 50000))


def chat(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    lab_steps: Iterable[Step],
    lab: dict[str, Any] | None = None,
    message: str = "do it",
    extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Scripted]:
    script = Scripted([call("ask_lab_agent", request="do it"), say("Done.")], lab_steps)
    monkeypatch.setattr(sensai_router, "build_fallback_model", lambda: script.model)
    response = client.post(
        "/sensai/chat",
        json={
            "chat_id": "t1",
            "message": message,
            "all_columns": COLUMNS,
            "lab": lab,
            **(extra or {}),
        },
    )
    assert response.status_code == 200
    block = next(
        b for b in response.text.split("\r\n\r\n") if b.startswith("event: result")
    )
    return json.loads(block.split("data: ", 1)[1]), script


def node(name: str, operation: str, *inputs: str) -> dict[str, Any]:
    return {"name": name, "operation": operation, "inputs": list(inputs)}


BUILD = [
    call(
        "add_nodes",
        nodes=[
            node("vel", "derivative", "box/xpos:x"),
            node("box_speed", "signal_out", "vel"),
        ],
    ),
    say("Built it."),
]


def open_lab(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A tab holding the lab `BUILD` makes."""
    data, _ = chat(client, monkeypatch, BUILD)
    return {"tab_id": "t1", "name": "mine", "graph": data["lab_update"]["graph"]}


def test_a_lab_built_from_nothing_is_sent_as_a_new_tab_named_for_its_output(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, script = chat(client, monkeypatch, BUILD)

    update = data["lab_update"]
    assert update["tab_id"] is None
    assert update["name"] == "box_speed"
    assert [n["type"] for n in update["graph"]["nodes"]] == [
        "Signal/signal_in",
        "Signal/signal_in",
        "Calculus/derivative",
        "Signal/signal_out",
    ]
    assert data["routed_to"] == "lab"
    assert data["plot_config_update"] is None
    # the agent is shown the lab again after each change
    assert "The lab is empty." in script.shown[0]
    assert "n3 (vel) derivative(n1, n2)" in script.shown[1]


def test_a_new_lab_does_not_take_the_name_of_a_saved_one(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "box_speed.json").write_text("{}")

    data, _ = chat(client, monkeypatch, BUILD)

    assert data["lab_update"]["name"] == "box_speed_2"


def named_build(name: str) -> list[Step]:
    """`BUILD`, naming the lab in the call that builds it."""
    nodes = [
        node("vel", "derivative", "box/xpos:x"),
        node("box_speed", "signal_out", "vel"),
    ]
    return [call("add_nodes", nodes=nodes, lab_name=name), say("Built it.")]


@pytest.mark.parametrize(
    ("saved", "asked", "given", "taken"),
    [
        ([], "arm/tip speed", "arm/tip_speed", False),
        ([], "../box_2", "box_2", False),
        (["arm/tip"], "arm/tip", "arm/tip_2", True),
        (["arm/tip", "arm/tip_2"], "arm/tip", "arm/tip_3", True),
    ],
)
def test_a_new_lab_takes_the_name_the_model_gives_it(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    saved: list[str],
    asked: str,
    given: str,
    taken: bool,
) -> None:
    for name in saved:
        path = tmp_path / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")

    data, script = chat(client, monkeypatch, named_build(asked))

    assert data["lab_update"]["name"] == given
    assert f'It will be saved as "{given}"' in script.returns[0]
    assert ("The name asked for is taken." in script.returns[0]) is taken


def test_an_open_lab_that_was_never_saved_can_be_renamed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = open_lab(client, monkeypatch)

    data, _ = chat(
        client, monkeypatch, [call("name_lab", name="arm/mine"), say("Named.")], lab
    )

    update = data["lab_update"]
    assert (update["tab_id"], update["name"]) == ("t1", "arm/mine")


def test_a_saved_lab_keeps_its_name(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lab = open_lab(client, monkeypatch)
    (tmp_path / "mine.json").write_text(json.dumps(lab["graph"]))

    data, script = chat(
        client, monkeypatch, [call("name_lab", name="other"), say("No.")], lab
    )

    assert data["lab_update"] is None
    assert "It keeps its name" in script.returns[0]


def save_files(folder: Path, *names: str) -> None:
    for name in names:
        path = folder / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")


@pytest.mark.parametrize(
    ("asked", "into", "move"),
    [
        (
            "old/tip",
            "boxes model",
            {"source": "old/tip", "into": "boxes_model", "is_folder": False},
        ),
        # the last part of a name is enough when only one ends in it
        ("tip", "", {"source": "old/tip", "into": "", "is_folder": False}),
        ("old", "arm", {"source": "old", "into": "arm", "is_folder": True}),
    ],
)
def test_a_move_is_offered_to_the_user_and_nothing_moves(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    asked: str,
    into: str,
    move: dict[str, Any],
) -> None:
    save_files(tmp_path, "old/tip")

    data, script = chat(
        client,
        monkeypatch,
        [call("propose_move", labs=[asked], into=into), say("Press Move.")],
    )

    assert data["lab_moves"] == [move]
    assert data["lab_update"] is None
    assert "Nothing has moved yet" in script.returns[0]
    assert [p.name for p in tmp_path.rglob("*")] == ["old", "tip.json"]


@pytest.mark.parametrize(
    ("asked", "into", "reason"),
    [
        ("gone", "arm", 'There is no saved lab at "gone".'),
        ("tip", "arm", "Several are named"),
        ("old/tip", "old", "is already there"),
        ("old/tip", "new", "is already there"),
    ],
)
def test_a_move_that_cannot_be_made_is_refused(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    asked: str,
    into: str,
    reason: str,
) -> None:
    save_files(tmp_path, "old/tip", "new/tip")

    data, script = chat(
        client,
        monkeypatch,
        [call("propose_move", labs=[asked], into=into), say("I could not.")],
    )

    assert data["lab_moves"] == []
    assert reason in script.returns[0]


def test_the_model_is_shown_the_folders_and_names_of_the_saved_labs(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "arm").mkdir()
    (tmp_path / "arm" / "tip.json").write_text("{}")
    (tmp_path / "empty").mkdir()

    _, script = chat(client, monkeypatch, [say("Nothing to build.")])

    assert "Folders of saved labs: arm, empty" in script.shown[0]
    assert "Saved labs: arm/tip" in script.shown[0]


def test_the_open_lab_is_edited_in_its_own_tab(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = open_lab(client, monkeypatch)

    data, script = chat(
        client,
        monkeypatch,
        [
            call("add_nodes", nodes=[node("smooth", "low_pass", "n3")]),
            call("edit_nodes", edits=[{"node": "n4", "inputs": ["smooth"]}]),
            say("Smoothed."),
        ],
        lab,
    )

    update = data["lab_update"]
    assert (update["tab_id"], update["name"]) == ("t1", "mine")
    before = {n["id"]: n for n in lab["graph"]["nodes"]}
    after = {n["id"]: n for n in update["graph"]["nodes"]}
    assert after[1]["pos"] == before[1]["pos"]
    assert after[5]["type"] == "Smoothing/low_pass"
    assert 'The lab "mine" open in the Signal Lab:' in script.shown[0]


PLOT = {
    "title": "Speed check",
    "yAxes": {
        "box/xpos:x": {
            "color": "#00bc7d",
            "filters": [{"type": "low_pass", "alpha": 0.2}],
        }
    },
}
OTHER_PLOT = {
    "title": "Reference",
    "yAxes": {"box/xpos:y": {"color": "#ff0000", "filters": []}},
}


def test_the_agent_is_shown_the_plots_and_the_users_own_words(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, script = chat(
        client,
        monkeypatch,
        [say("Nothing to build.")],
        message="subtract the database curve I plotted from box speed",
        extra={
            "current_plot_config_json": json.dumps(PLOT),
            "other_plots": [OTHER_PLOT, {"yAxes": "not a plot"}],
        },
    )

    shown = script.shown[0]
    assert 'The plot showing now:\nPlot "Speed check"\nx axis: time' in shown
    assert "- box/xpos:x, filtered by low_pass(alpha=0.2)" in shown
    assert 'The other open plots:\nPlot "Reference"' in shown
    assert "- box/xpos:y" in shown
    assert "subtract the database curve I plotted from box speed" in shown


METADATA = {
    "box/xpos:x": {
        "description": "Position of the box along x",
        "unit": "meter",
        "quantity": "position",
    }
}


def test_the_agent_is_told_to_give_an_output_its_metadata(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, script = chat(client, monkeypatch, [say("Nothing to build.")])

    # in the prompt, with an example of it, and in the tool's own description of a node's settings
    assert "Give every signal_out a quantity word" in lab_agent_module._SYSTEM_PROMPT
    assert "Its unit is worked out for you" in lab_agent_module._SYSTEM_PROMPT
    assert '"description=Speed of box1' in lab_agent_module._SYSTEM_PROMPT
    assert "description=" in json.dumps(script.schemas["add_nodes"])


def test_the_lab_agent_is_told_to_document_what_it_builds() -> None:
    prompt = lab_agent_module._SYSTEM_PROMPT

    assert "Document every new lab and template you build" in prompt
    assert '"operation": "note"' in prompt
    assert "do not add one to a lab you are only editing" in prompt
    assert "- note(): Words for whoever reads the lab" in prompt


def test_the_units_of_the_signals_are_found_by_a_search_and_shown_on_the_lab(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, script = chat(
        client,
        monkeypatch,
        [
            call("find_signals", queries=["box xpos x"]),
            call("add_nodes", nodes=[node("vel", "derivative", "box/xpos:x")]),
            say("Built it."),
        ],
        extra={"column_metadata": METADATA},
    )

    assert "'unit': 'meter'" in script.returns[0]
    assert "'quantity': 'position'" in script.returns[0]
    assert (
        "signal_in column=box/xpos:x [unit=meter, quantity=position]"
        in (script.shown[2])
    )


def test_a_tool_result_shows_the_lab_as_it_now_is(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, script = chat(client, monkeypatch, BUILD)

    assert script.returns[0].startswith("Done. Added vel as n3, box_speed as n4.")
    assert "n3 (vel) derivative(n1, n2) @(" in script.returns[0]
    assert "reply now and call no more tools" in script.returns[0]


def test_a_node_the_lab_listed_as_n3_vel_can_be_named_that_way(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, _ = chat(
        client,
        monkeypatch,
        [
            call("add_nodes", nodes=[node("vel", "derivative", "box/xpos:x")]),
            call("remove_nodes", nodes=["n3 (vel)"]),
            say("Removed it."),
        ],
    )

    assert "Calculus/derivative" not in [
        n["type"] for n in data["lab_update"]["graph"]["nodes"]
    ]


def test_each_step_of_a_build_is_sent_as_it_is_made(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = Scripted(
        [call("ask_lab_agent", request="do it"), say("Done.")],
        [
            call("add_nodes", nodes=[node("a", "derivative", "box/xpos:x")]),
            call("add_nodes", nodes=[node("b", "derivative", "box/xpos:y")]),
            say("Built it."),
        ],
    )
    monkeypatch.setattr(sensai_router, "build_fallback_model", lambda: script.model)

    response = client.post(
        "/sensai/chat",
        json={"chat_id": "t1", "message": "do it", "all_columns": COLUMNS},
    )

    events = [
        (b.split("\r\n")[0].removeprefix("event: "), b)
        for b in response.text.split("\r\n\r\n")
        if b.startswith("event: ")
    ]
    names = [name for name, _ in events]
    steps = [
        json.loads(block.split("data: ", 1)[1])
        for name, block in events
        if name == "lab_update"
    ]
    final = json.loads(events[-1][1].split("data: ", 1)[1])["lab_update"]
    # one step for each call, the second holding the first's nodes and more
    first, second = (len(step["graph"]["nodes"]) for step in steps)
    assert first < second
    assert names.index("lab_update") < names.index("result")
    assert final == steps[-1]


def test_a_question_about_the_open_lab_sends_nothing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = open_lab(client, monkeypatch)

    data, _ = chat(client, monkeypatch, [say("It is a speed.")], lab)

    assert data["lab_update"] is None


def test_a_new_signal_leaves_the_open_lab_alone(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = open_lab(client, monkeypatch)

    data, _ = chat(client, monkeypatch, [call("start_new_lab"), *BUILD], lab)

    assert data["lab_update"]["tab_id"] is None


def test_an_open_lab_cannot_be_fed_its_own_output(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = open_lab(client, monkeypatch)

    data, script = chat(
        client,
        monkeypatch,
        [
            call("add_nodes", nodes=[node("q", "sign", "Lab/mine/out")]),
            say("I cannot."),
        ],
        lab,
    )

    assert data["lab_update"] is None
    assert "Lab/mine/out" in "".join(script.returns)


def test_a_model_that_keeps_being_refused_is_the_reply(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = call("add_nodes", nodes=[node("q", "spectrum", "time")])

    data, _ = chat(client, monkeypatch, [bad] * 4)

    assert data["message"].startswith(
        'The last change could not be applied: There is no operation "spectrum".'
    )
    assert data["routed_to"] == "lab"
    assert data["lab_update"] is None


def test_the_lab_agent_can_look_things_up(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, script = chat(
        client,
        monkeypatch,
        [
            call("find_signals", queries=["box xpos", "time"]),
            call("describe_operations", operation="low_pass"),
            say("Found."),
        ],
    )

    assert "box/xpos:x" in script.returns[0]
    assert "'time': ['time']" in script.returns[0]
    assert "alpha" in script.returns[1]


def trial_with_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An open trial that drew a mass."""
    telemetry = tmp_path / "telemetry.parquet"
    pl.DataFrame({"time": [0.0, 1.0], "box/xpos:x": [2.0, 3.0]}).write_parquet(
        telemetry
    )
    drawn = {"stored_value": [0.5], "unit": {"name": "kg"}, "comment": "Box mass."}
    (tmp_path / "named_values.json").write_text(json.dumps({"mass": drawn}))
    monkeypatch.setattr(lab_check, "trial_telemetry", lambda *_: telemetry)


def test_the_lab_agent_finds_a_value_and_builds_with_it(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    trial_with_values(tmp_path, monkeypatch)

    data, script = chat(
        client,
        monkeypatch,
        [
            call("find_variables", queries=["box mass"]),
            call(
                "add_nodes",
                nodes=[
                    node("weighted", "multiply", "box/xpos:x", "Named/mass"),
                    node("momentum", "signal_out", "weighted"),
                ],
            ),
            say("Built it."),
        ],
    )

    assert "1 named values and 0 metrics" in script.shown[0]
    assert "'name': 'Named/mass', 'value': '0.5', 'unit': 'kg'" in script.returns[0]
    assert "min 1, max 1.5" in script.returns[1]
    built = data["lab_update"]["graph"]["nodes"]
    assert [n["type"] for n in built].count("Signal/variable") == 1


def test_a_value_the_trial_lacks_is_refused_with_the_closest(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    trial_with_values(tmp_path, monkeypatch)
    retries: list[str] = []

    def read_refusal(messages: list[ModelMessage]) -> ModelResponse:
        retries.extend(
            str(part.content)
            for part in messages[-1].parts
            if isinstance(part, ToolReturnPart)
        )
        return ModelResponse(parts=[TextPart("No such value.")])

    data, _ = chat(
        client,
        monkeypatch,
        [
            call(
                "add_nodes",
                nodes=[
                    {
                        "name": "m",
                        "operation": "variable",
                        "inputs": [],
                        "settings": ["name=Named/mas"],
                    }
                ],
            ),
            read_refusal,
        ],
    )

    assert data["lab_update"] is None
    assert '"Named/mas" is not a value of this trial.' in retries[0]
    assert "Named/mass" in retries[0]


def loose_output() -> dict[str, Any]:
    """A saved lab whose only output has nothing wired into it."""
    node = {
        "id": 1,
        "type": "Signal/signal_out",
        "properties": {"label": "speed"},
        "inputs": [{"name": "signal", "link": None}],
    }
    return {"nodes": [node], "links": []}


def test_the_open_lab_is_inspected_on_the_open_trial_and_left_alone(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lab = open_lab(client, monkeypatch)
    telemetry = tmp_path / "telemetry.parquet"
    pl.DataFrame({"time": [0.0, 1.0], "box/xpos:x": [2.0, 2.0]}).write_parquet(
        telemetry
    )
    monkeypatch.setattr(lab_check, "trial_telemetry", lambda *_: telemetry)

    data, script = chat(
        client, monkeypatch, [call("inspect_lab"), say("It is flat.")], lab
    )

    assert data["lab_update"] is None
    assert "Checked on the open trial." in script.returns[0]
    assert '(signal_out "box_speed"): All zeros.' in script.returns[0]


def test_a_saved_lab_is_inspected_with_its_nodes(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "arm").mkdir()
    (tmp_path / "arm" / "speed.json").write_text(json.dumps(loose_output()))

    _, script = chat(
        client,
        monkeypatch,
        [call("inspect_lab", saved_labs=["arm/speed", "nope"]), say("Found.")],
    )

    result = script.returns[0]
    assert "No trial is open" in result
    assert 'Saved lab "arm/speed":\nn1 signal_out(-)' in result
    assert 'n1 (signal_out "speed"): Nothing is wired into it.' in result
    assert 'No saved lab is named "nope". The saved labs are: arm/speed.' in result


def test_every_saved_lab_is_inspected_at_once(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    open_lab(client, monkeypatch)
    lab = {"nodes": [], "links": []}
    (tmp_path / "broken.json").write_text("not json")
    (tmp_path / "empty.json").write_text(json.dumps(lab))
    (tmp_path / "speed.json").write_text(json.dumps(loose_output()))

    _, script = chat(
        client,
        monkeypatch,
        [call("inspect_lab", every_saved_lab=True), say("Found.")],
    )

    result = script.returns[0]
    assert 'Saved lab "broken":\n- It cannot be read: ' in result
    assert 'Saved lab "speed":\n- n1 (signal_out "speed")' in result
    assert 'Saved lab "empty":\n- It has no output yet.' in result


def test_a_refused_batch_adds_none_of_its_nodes(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, script = chat(
        client,
        monkeypatch,
        [
            call(
                "add_nodes",
                nodes=[
                    node("vel", "derivative", "box/xpos:x"),
                    node("q", "spectrum", "vel"),
                ],
            ),
            # `vel` is free again, or this would be refused too
            *BUILD,
        ],
    )

    assert 'That was for "q", so none of the 2 nodes were added.' in script.returns[0]
    assert len(data["lab_update"]["graph"]["nodes"]) == 4


def test_the_model_is_told_what_each_field_of_a_node_is(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, script = chat(client, monkeypatch, [say("ok")])

    for tool, model in (("add_nodes", "NewNode"), ("edit_nodes", "NodeEdit")):
        for field, schema in script.schemas[tool]["$defs"][model]["properties"].items():
            assert "such as" in schema.get("description", ""), (tool, field)


def test_units_are_worked_out_and_outputs_checked_on_the_open_trial(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    telemetry = tmp_path / "telemetry.parquet"
    pl.DataFrame(
        {"time": [0.0, 1.0, 2.0, 3.0], "box/xpos:x": [0.0, 1.0, 4.0, 9.0]}
    ).write_parquet(telemetry)
    monkeypatch.setattr(lab_check, "trial_telemetry", lambda *_: telemetry)

    data, script = chat(client, monkeypatch, BUILD, extra={"column_metadata": METADATA})

    out = data["lab_update"]["graph"]["nodes"][-1]
    assert out["properties"]["unit"] == "m/s"
    assert 'On the open trial:\n"box_speed": min' in script.returns[0]


def test_an_output_that_is_all_zeros_is_flagged_to_the_model(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    telemetry = tmp_path / "telemetry.parquet"
    pl.DataFrame({"time": [0.0, 1.0], "box/xpos:x": [2.0, 2.0]}).write_parquet(
        telemetry
    )
    monkeypatch.setattr(lab_check, "trial_telemetry", lambda *_: telemetry)

    _, script = chat(client, monkeypatch, BUILD)

    assert "WARNING: all zeros." in script.returns[0]


def test_the_lab_is_made_into_a_template_in_a_new_tab(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = open_lab(client, monkeypatch)

    data, script = chat(
        client, monkeypatch, [call("make_template"), say("Press Save.")], lab
    )

    update = data["lab_update"]
    assert (update["tab_id"], update["name"]) == (None, "box_speed")
    types = [n["type"] for n in update["graph"]["nodes"]]
    assert "Template/template_in" in types
    assert "Template/template_out" in types
    assert "press Save" in script.returns[0]


def test_a_template_takes_the_name_the_model_gives_it(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = open_lab(client, monkeypatch)

    data, _ = chat(
        client,
        monkeypatch,
        [call("make_template", lab_name="templates/speed"), say("Press Save.")],
        lab,
    )

    assert data["lab_update"]["name"] == "templates/speed"


def test_the_open_lab_is_copied_into_a_new_tab_as_it_is(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = open_lab(client, monkeypatch)

    data, script = chat(client, monkeypatch, [call("copy_lab"), say("Copied it.")], lab)

    update = data["lab_update"]
    assert (update["tab_id"], update["name"]) == (None, "mine_copy")
    assert update["graph"] == lab["graph"]
    assert 'Copied "mine" into a new tab.' in script.returns[0]


def test_a_saved_lab_is_copied_under_the_name_the_model_gives_it(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lab = open_lab(client, monkeypatch)
    (tmp_path / "arm").mkdir()
    (tmp_path / "arm" / "speed.json").write_text(json.dumps(lab["graph"]))

    data, _ = chat(
        client,
        monkeypatch,
        [
            call("copy_lab", source="arm/speed", lab_name="arm/speed_smoothed"),
            say("Copied it."),
        ],
    )

    assert data["lab_update"]["name"] == "arm/speed_smoothed"
    assert data["lab_update"]["graph"]["nodes"] == lab["graph"]["nodes"]


def test_a_copy_is_named_after_the_original_and_never_over_a_saved_lab(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lab = open_lab(client, monkeypatch)
    (tmp_path / "speed.json").write_text(json.dumps(lab["graph"]))
    (tmp_path / "speed_copy.json").write_text(json.dumps(lab["graph"]))

    data, _ = chat(
        client, monkeypatch, [call("copy_lab", source="speed"), say("Copied it.")]
    )

    assert data["lab_update"]["name"] == "speed_copy_2"


def test_a_lab_that_is_not_saved_cannot_be_copied(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "speed.json").write_text("{}")
    lab = open_lab(client, monkeypatch)

    data, script = chat(
        client,
        monkeypatch,
        [call("copy_lab", source="nope"), call("copy_lab"), say("Copied it.")],
        lab,
    )

    assert 'No saved lab is named "nope". The saved labs are:' in script.returns[0]
    assert data["lab_update"]["name"] == "mine_copy"


def test_a_saved_template_is_listed_to_the_model_and_used(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lab = open_lab(client, monkeypatch)
    made, _ = chat(
        client, monkeypatch, [call("make_template"), say("Press Save.")], lab
    )
    (tmp_path / "speed.json").write_text(json.dumps(made["lab_update"]["graph"]))

    data, script = chat(
        client,
        monkeypatch,
        [
            call(
                "add_nodes",
                nodes=[
                    {
                        "name": "s",
                        "operation": "template_ref",
                        "inputs": ["box/xpos:y"],
                        "settings": ["name=speed"],
                    },
                    node("y_speed", "signal_out", "s"),
                ],
            ),
            say("Used it."),
        ],
    )

    assert "- speed: inputs (xpos:x), outputs (box_speed)" in script.shown[0]
    types = [n["type"] for n in data["lab_update"]["graph"]["nodes"]]
    assert "Template/template_ref" in types


def test_a_graph_that_cannot_be_read_does_not_fail_the_message(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab = {"tab_id": "t1", "name": "bad", "graph": {"nodes": 4}}

    data, _ = chat(client, monkeypatch, BUILD, lab)

    assert data["lab_update"]["tab_id"] is None


def test_both_agents_are_given_the_open_note_with_its_line_breaks(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = "# About\n\n```mermaid\ngraph LR\n  a --> b\n```"
    note = {"id": 1, "type": "Display/note", "properties": {"text": text}}
    lab = {"tab_id": "t1", "name": "mine", "graph": {"nodes": [note]}, "note": 1}
    told: list[str] = []

    def look(messages: list[ModelMessage]) -> ModelResponse:
        last = messages[-1]
        assert isinstance(last, ModelRequest)
        told.append(last.instructions or "")
        return call("ask_lab_agent", request="proofread this note")(messages)

    script = Scripted([look, say("Done.")], [say("Fine.")])
    monkeypatch.setattr(sensai_router, "build_fallback_model", lambda: script.model)
    response = client.post(
        "/sensai/chat",
        json={
            "chat_id": "t1",
            "message": "proofread this",
            "all_columns": COLUMNS,
            "lab": lab,
        },
    )

    assert response.status_code == 200
    for instructions in (told[0], script.shown[0]):
        assert "note node n1 open in its editor" in instructions
        assert f"<note>\n{text}\n</note>" in instructions


@pytest.mark.parametrize("open_id", [None, 7])
def test_nothing_is_said_of_a_note_that_is_not_open_or_not_there(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, open_id: int | None
) -> None:
    note = {"id": 1, "type": "Display/note", "properties": {"text": "hello"}}
    lab = {"tab_id": "t1", "name": "mine", "graph": {"nodes": [note]}, "note": open_id}

    _, script = chat(client, monkeypatch, [say("Fine.")], lab)

    assert "open in its editor" not in script.shown[0]
