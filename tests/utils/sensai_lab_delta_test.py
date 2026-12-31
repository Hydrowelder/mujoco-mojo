# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for how SensAI builds and edits a lab (`sensai/tools/lab_graph_delta.py`)."""

import math
from collections.abc import Callable
from typing import Any

import polars as pl
import pytest

from mujoco_mojo.utils.layers.dojo.lab_executor import LabExecutor
from mujoco_mojo.utils.layers.dojo.lab_graph import LabLink
from mujoco_mojo.utils.sensai.tools.lab_graph_delta import (
    LabDraft,
    NewNode,
    add_node,
    add_nodes,
    describe_lab,
    describe_operations,
    edit_node,
    make_template,
    operation_list,
    remove_nodes,
)
from mujoco_mojo.utils.sensai.tools.model_patch import PatchError

COLUMNS = [
    "time",
    "a/xpos:x",
    "a/xpos:y",
    "a/xpos:z",
    "b/xpos:x",
    "b/xpos:y",
    "b/xpos:z",
    "a/xquat:x",
    "a/xquat:y",
    "a/xquat:z",
    "a/xquat:w",
]


def add(
    draft: LabDraft,
    name: str,
    operation: str,
    inputs: list[str],
    settings: list[str] | None = None,
) -> LabDraft:
    return add_node(draft, name, operation, inputs, settings or [], COLUMNS)


def speed() -> LabDraft:
    """The speed of `a`, smoothed."""
    draft = add(LabDraft(new=True), "vel", "derivative", ["a/xpos:x"])
    draft = add(draft, "smooth", "low_pass", ["vel"], ["alpha=0.5"])
    return add(draft, "speed", "signal_out", ["smooth"], ["unit=m/s"])


def run(draft: LabDraft) -> dict[str, list[float]]:
    frame = pl.DataFrame(
        {
            "time": [0.0, 0.5, 1.0],
            "a/xpos:x": [0.0, 1.0, 3.0],
            "a/xpos:y": [3.0, 3.0, 3.0],
            "a/xpos:z": [0.0, 0.0, 0.0],
        }
    )
    executor = LabExecutor(draft.graph.model_dump(mode="json"))
    return {k: v.to_list() for k, v in executor.execute(frame).items()}


def nodes(draft: LabDraft) -> dict[int, dict[str, object]]:
    return {n.id: n.model_dump(mode="json") for n in draft.graph.nodes}


class TestBuilding:
    def test_a_lab_built_a_node_at_a_time_runs(self) -> None:
        draft = add(LabDraft(new=True), "vel", "derivative", ["a/xpos:x"])
        draft = add(draft, "speed", "signal_out", ["vel"])

        # the derivative is with respect to time, which was wired for it
        assert run(draft) == {"speed": [2.0, 3.0, 4.0]}
        assert describe_lab(draft).splitlines() == [
            "n1 signal_in column=a/xpos:x @(40,40)",
            "n2 signal_in column=time @(40,158)",
            "n3 (vel) derivative(n1, n2) @(340,40)",
            "n4 (speed) signal_out(n3) label=speed @(600,40)",
        ]

    def test_a_signal_or_number_used_twice_is_read_by_one_node(self) -> None:
        draft = add(LabDraft(), "twice", "add", ["a/xpos:x", "a/xpos:x"])
        draft = add(draft, "more", "multiply", ["a/xpos:x", "3"])
        draft = add(draft, "again", "add", ["more", "3"])

        kinds = [n.kind for n in draft.graph.nodes]
        assert kinds.count("signal_in") == 1
        assert kinds.count("constant") == 1

    @pytest.mark.parametrize(
        ("statistic", "first"), [("norm", 3.0), ("mean", 1.0), ("max", 3.0)]
    )
    def test_across_signals_takes_as_many_inputs_as_it_is_given(
        self, statistic: str, first: float
    ) -> None:
        draft = add(
            LabDraft(),
            "r",
            "across_signals",
            ["a/xpos:x", "a/xpos:y", "a/xpos:z"],
            [f"statistic={statistic}"],
        )
        draft = add(draft, "r_out", "signal_out", ["r"])

        assert run(draft)["r_out"][0] == first

    def test_a_node_with_a_choice_runs_as_the_one_chosen(self) -> None:
        draft = add(LabDraft(), "c", "trig", ["a/xpos:x"], ["func=cos"])
        draft = add(draft, "g", "compare", ["a/xpos:x", "1"], ["operator=lte"])
        draft = add(draft, "m", "over_time", ["a/xpos:x"], ["statistic=max"])
        for name in ("c", "g", "m"):
            draft = add(draft, f"{name}_out", "signal_out", [name])

        out = run(draft)

        assert out["c_out"][0] == 1.0
        assert out["g_out"] == [1.0, 1.0, 0.0]
        assert out["m_out"] == [3.0, 3.0, 3.0]

    def test_a_new_node_is_put_clear_of_the_others(self) -> None:
        draft = speed()

        boxes = [(*n.pos, *n.size) for n in draft.graph.nodes]
        for i, (x, y, w, h) in enumerate(boxes):
            for ox, oy, ow, oh in boxes[i + 1 :]:
                assert x + w <= ox or ox + ow <= x or y + h <= oy or oy + oh <= y

    def test_the_draft_given_is_left_alone(self) -> None:
        draft = speed()
        before = draft.model_copy(deep=True)

        add(draft, "extra", "absolute_value", ["smooth"])
        edit_node(draft, "smooth", None, ["alpha=0.1"], COLUMNS)
        remove_nodes(draft, ["smooth"])

        assert draft == before


class TestEditing:
    def test_only_what_is_sent_changes(self) -> None:
        draft = add(LabDraft(), "w", "rolling_mean", ["a/xpos:x"], ["window=4"])
        draft = add(draft, "out", "signal_out", ["w"], ["quantity=length"])

        after = edit_node(draft, "n2", None, ["center=false"], COLUMNS)

        assert after.graph.nodes[1].properties == {"window": 4, "center": False}
        assert nodes(after)[1] == nodes(draft)[1]
        assert nodes(after)[3] == nodes(draft)[3]
        assert after.graph.links == draft.graph.links

    def test_new_inputs_replace_the_old_ones(self) -> None:
        draft = add(speed(), "size", "absolute_value", ["vel"])

        after = edit_node(draft, "smooth", ["size"], [], COLUMNS)

        assert describe_lab(after).splitlines()[3] == (
            "n4 (smooth) low_pass(n6) alpha=0.5 @(600,40)"
        )
        assert len(after.graph.links) == len(draft.graph.links)

    def test_where_each_node_sits_is_listed_so_above_and_before_can_be_told(
        self,
    ) -> None:
        draft = add(speed(), "size", "absolute_value", ["vel"])

        places = {
            line.split()[0]: line.rsplit("@", 1)[1]
            for line in describe_lab(draft).splitlines()
        }

        # the new node is placed beside the node that feeds it, below the one already there
        assert places["n6"] == "(600,120)"
        assert places["n4"] == "(600,40)"

    @pytest.mark.parametrize(
        "reference", ["n6", "size", "n6 (size)", "(size)", " n6 (size) "]
    )
    def test_a_node_is_found_by_the_way_the_lab_lists_it(self, reference: str) -> None:
        draft = add(speed(), "size", "absolute_value", ["vel"])

        after, _ = remove_nodes(draft, [reference])

        assert [n.id for n in after.graph.nodes if n.kind == "absolute_value"] == []

    def test_the_widgets_of_an_edited_node_are_left_to_its_properties(self) -> None:
        draft = speed()
        node = draft.graph.nodes[3]
        assert node.model_extra is not None
        node.model_extra["widgets_values"] = [0.5]

        after = edit_node(draft, "smooth", None, ["alpha=0.2"], COLUMNS)

        assert "widgets_values" not in nodes(after)[4]

    def test_removing_a_node_says_what_lost_an_input(self) -> None:
        after, cut = remove_nodes(speed(), ["smooth"])

        assert cut == ["n5 (speed)"]
        assert "signal_out(-)" in describe_lab(after)

    def test_a_template_node_can_be_wired_from_but_not_renamed(self) -> None:
        draft = LabDraft.model_validate(
            {
                "graph": {
                    "nodes": [
                        {
                            "id": 1,
                            "type": "Template/template_ref",
                            "outputs": [{"name": "out"}, {"name": "out2"}],
                            "properties": {"name": "scaled", "graph": {}},
                        }
                    ]
                }
            }
        )

        after = add(draft, "out", "signal_out", ["n1.1"])

        assert "signal_out(n1.1)" in describe_lab(after)
        assert (
            "n1 template_ref name=scaled [outputs n1.0=out, n1.1=out2]"
            in describe_lab(after)
        )
        with pytest.raises(PatchError, match="runs a saved template"):
            edit_node(after, "n1", None, ["name=x"], COLUMNS)

    def test_a_node_the_agent_does_not_know_can_only_be_changed_in_the_lab(
        self,
    ) -> None:
        draft = LabDraft.model_validate(
            {
                "graph": {
                    "nodes": [
                        {
                            "id": 1,
                            "type": "Statistics/stat_mean",
                            "outputs": [{"name": "signal"}],
                        }
                    ]
                }
            }
        )

        assert "n1 stat_mean [changed only in the Lab]" in describe_lab(draft)
        with pytest.raises(PatchError, match="only be changed in the Lab"):
            edit_node(draft, "n1", None, ["name=x"], COLUMNS)


REFUSED: list[tuple[str, Callable[[LabDraft], object], str]] = [
    ("operation", lambda d: add(d, "q", "spectrum", ["vel"]), "no operation"),
    ("signal", lambda d: add(d, "q", "sign", ["a/xpos:q"]), "Closest signals"),
    ("setting", lambda d: add(d, "q", "low_pass", ["vel"], ["aplha=1"]), "alpha"),
    ("value", lambda d: add(d, "q", "low_pass", ["vel"], ["alpha=5"]), "alpha"),
    ("null", lambda d: add(d, "q", "low_pass", ["vel"], ["alpha=null"]), "null"),
    ("shape", lambda d: add(d, "q", "low_pass", ["vel"], ["alpha"]), "name=value"),
    (
        "range",
        lambda d: add(d, "q", "clip", ["vel"], ["min=3", "max=1"]),
        "less than max",
    ),
    ("few", lambda d: add(d, "q", "add", ["vel"]), "takes 2 inputs"),
    ("many", lambda d: add(d, "q", "sign", ["vel", "vel"]), "takes 1 inputs"),
    (
        "mean_across",
        lambda d: add(d, "q", "over_time", ["a/xpos:x", "a/xpos:y"]),
        "use across_signals",
    ),
    (
        "choice",
        lambda d: add(d, "q", "trig", ["vel"], ["func=sec"]),
        "func",
    ),
    ("old_node", lambda d: add(d, "q", "stat_mean", ["vel"]), "no operation"),
    ("name", lambda d: add(d, "n9", "sign", ["vel"]), "cannot name"),
    ("taken", lambda d: add(d, "vel", "sign", ["smooth"]), "already called"),
    ("loop", lambda d: edit_node(d, "vel", ["smooth"], [], COLUMNS), "loop"),
    ("label", lambda d: add(d, "q", "signal_out", ["vel"], ["label=speed"]), "already"),
    ("slash", lambda d: add(d, "q", "signal_out", ["vel"], ["label=a/b"]), "label"),
    (
        "unit",
        lambda d: add(d, "q", "signal_out", ["vel"], ["unit=nope"]),
        "unit",
    ),
    ("from_output", lambda d: add(d, "q", "sign", ["speed"]), "no output"),
    ("missing", lambda d: edit_node(d, "n99", None, ["a=1"], COLUMNS), "no node"),
    ("nothing", lambda d: edit_node(d, "vel", None, [], COLUMNS), "inputs, settings"),
    ("remove", lambda d: remove_nodes(d, []), "at least one"),
    (
        "rotation_input",
        lambda d: add(d, "q", "rotation", ["vel"], ["quat_col=a/xquat"]),
        "fed by a signal itself",
    ),
    ("rotation_unset", lambda d: add(d, "q", "rotation", ["a/xpos:x"]), "quat_col or"),
    (
        "rotation_group",
        lambda d: add(d, "q", "rotation", ["a/xpos:x"], ["quat_col=b/xquat"]),
        "not a group",
    ),
    (
        "translation_unset",
        lambda d: add(d, "q", "translation", ["a/xpos:x"]),
        "needs origin_col",
    ),
]


@pytest.mark.parametrize(
    ("change", "why"),
    [(change, why) for _, change, why in REFUSED],
    ids=[name for name, _, _ in REFUSED],
)
def test_a_change_that_cannot_work_is_refused_with_why(
    change: Callable[[LabDraft], object], why: str
) -> None:
    with pytest.raises(PatchError, match=why):
        change(speed())


def test_no_signal_is_read_with_no_trial_open() -> None:
    with pytest.raises(PatchError, match="No trial is open"):
        add_node(LabDraft(), "q", "sign", ["a/xpos:x"], [], [])


def test_a_rotation_and_a_translation_of_a_signal_are_built() -> None:
    draft = add(LabDraft(), "local", "rotation", ["a/xpos:x"], ["quat_col=a/xquat"])
    draft = add(draft, "rel", "translation", ["b/xpos:x"], ["origin_col=a/xpos"])

    assert "rotation(n1) quat_col=a/xquat invert=True" in describe_lab(draft)
    assert "translation(n3) origin_col=a/xpos subtract=True" in describe_lab(draft)


def test_the_agent_is_told_each_operation_and_its_settings() -> None:
    assert "- low_pass(signal): " in operation_list()
    assert "Settings: alpha." in operation_list()
    assert "- alpha (default 0.1): Smoothing factor" in describe_operations("low_pass")
    assert '- label (default ""): The name of the new signal' in describe_operations(
        "signal_out"
    )
    assert describe_operations("sign").endswith("It has no settings.")
    assert "Settings: func=sin|cos|" in operation_list()
    assert "One of: gt (a is greater than b), gte (" in describe_operations("compare")
    assert "Also looked for as: if, else" in describe_operations("select")
    assert describe_operations("fft").startswith("fft: The amplitude and frequency")
    assert "- fft(signal): " in operation_list()
    assert "- inspector(signal, ...): " in operation_list()


def _built(*nodes: tuple[str, str, list[str]]) -> LabDraft:
    draft = LabDraft()
    for name, operation, inputs in nodes:
        draft = add(draft, name, operation, inputs)
    return draft


class TestTemplates:
    def smoothed(self) -> LabDraft:
        return _built(
            ("sum", "add", ["a/xpos:x", "a/xpos:y"]),
            ("out", "signal_out", ["sum"]),
        )

    def template(self) -> dict[str, Any]:
        return make_template(self.smoothed()).graph.model_dump(mode="json")

    def test_every_signal_and_output_becomes_a_port(self) -> None:
        draft = self.smoothed()

        made = make_template(draft)

        assert made.new
        kinds = {n.kind: n.properties for n in made.graph.nodes}
        assert "signal_in" not in kinds
        assert "signal_out" not in kinds
        assert [
            n.properties["label"] for n in made.graph.nodes if n.kind == "template_in"
        ] == ["xpos:x", "xpos:y"]
        assert kinds["template_out"] == {"label": "out"}
        # the lab it came from is left as it was
        assert any(n.kind == "signal_in" for n in draft.graph.nodes)

    def test_time_stays_a_signal(self) -> None:
        draft = _built(("d", "derivative", ["a/xpos:x"]), ("out", "signal_out", ["d"]))

        made = make_template(draft)

        assert [
            n.properties["column"] for n in made.graph.nodes if n.kind == "signal_in"
        ] == ["time"]

    def test_a_saved_template_runs_on_other_signals(self) -> None:
        used = add_nodes(
            LabDraft(),
            [
                NewNode(
                    name="t",
                    operation="template",
                    inputs=["a/xpos:y", "a/xpos:y"],
                    settings=["name=sum"],
                ),
                NewNode(name="doubled", operation="signal_out", inputs=["t"]),
            ],
            COLUMNS,
            {"sum": self.template()},
        )

        outputs = LabExecutor(used.graph.model_dump(mode="json")).execute(
            pl.DataFrame({"a/xpos:y": [1.0, 2.0], "time": [0.0, 1.0]})
        )

        assert outputs["doubled"].to_list() == [2.0, 4.0]
        node = next(n for n in used.graph.nodes if n.kind == "template_ref")
        assert [slot.name for slot in node.inputs] == ["xpos:x", "xpos:y"]
        assert [slot.name for slot in node.outputs] == ["out"]

    def test_a_template_takes_as_many_inputs_as_it_has_ports(self) -> None:
        with pytest.raises(PatchError, match=r"takes 2 inputs \(xpos:x, xpos:y\)"):
            add_nodes(
                LabDraft(),
                [
                    NewNode(
                        name="t",
                        operation="template_ref",
                        inputs=["a/xpos:x"],
                        settings=["name=sum"],
                    )
                ],
                COLUMNS,
                {"sum": self.template()},
            )

    def test_an_unknown_template_is_refused_with_the_saved_ones(self) -> None:
        with pytest.raises(PatchError, match="The saved templates are: sum"):
            add_nodes(
                LabDraft(),
                [
                    NewNode(
                        name="t",
                        operation="template_ref",
                        inputs=[],
                        settings=["name=nope"],
                    )
                ],
                COLUMNS,
                {"sum": self.template()},
            )

    def test_one_can_be_built_from_its_ports(self) -> None:
        draft = _built(
            ("a", "template_in", []),
            ("b", "low_pass", ["a"]),
            ("c", "template_out", ["b"]),
        )

        assert [
            n.properties["label"]
            for n in draft.graph.nodes
            if n.kind.startswith("template_")
        ] == ["a", "c"]

    @pytest.mark.parametrize(
        "nodes, reason",
        [
            ([("a", "low_pass", ["a/xpos:x"])], "needs an output"),
            (
                [("a", "template_in", []), ("c", "template_out", ["a"])],
                "already is a template",
            ),
        ],
    )
    def test_what_cannot_be_a_template(
        self, nodes: list[tuple[str, str, list[str]]], reason: str
    ) -> None:
        with pytest.raises(PatchError, match=reason):
            make_template(_built(*nodes))


class TestNotes:
    def test_a_note_is_added_with_its_text_and_changes_nothing(self) -> None:
        draft = speed()
        before = run(draft)

        draft = add(
            draft, "why", "note", [], ["text=Speed of a, smoothed.\nAsked for by Dana."]
        )

        note = draft.graph.nodes[-1]
        assert note.kind == "note"
        assert note.inputs == [] and note.outputs == []
        assert note.properties["text"] == "Speed of a, smoothed.\nAsked for by Dana."
        assert run(draft) == before
        # with its lines, since the agent writes a change to the text from what it reads here
        listing = describe_lab(draft)
        assert f"n{note.id} (why) note @(" in listing
        assert "\n<text>\nSpeed of a, smoothed.\nAsked for by Dana.\n</text>" in listing

    def test_the_note_the_agent_is_shown_can_be_added(self) -> None:
        text = "Speed of box1 along x. The derivative of its position, then smoothed with alpha 0.05 to hide the solver jitter."

        draft = add_nodes(
            LabDraft(new=True),
            [
                NewNode(name="vel", operation="derivative", inputs=["a/xpos:x"]),
                NewNode(
                    name="about", operation="note", inputs=[], settings=[f"text={text}"]
                ),
            ],
            COLUMNS,
        )

        assert draft.graph.nodes[-1].properties["text"] == text

    def test_a_note_takes_no_inputs_and_has_nothing_to_wire_from(self) -> None:
        with pytest.raises(PatchError, match="note takes 0 inputs"):
            add(LabDraft(new=True), "why", "note", ["a/xpos:x"])
        draft = add(LabDraft(new=True), "why", "note", [])
        with pytest.raises(PatchError, match="no output to wire from"):
            add(draft, "after", "low_pass", ["why"])

    def test_a_note_is_offered_with_the_words_people_look_for_it_by(self) -> None:
        assert "- note(): Words for whoever reads the lab" in operation_list()
        assert "Also looked for as: comment" in describe_operations("note")


class TestSpectrumAndInspector:
    def test_an_fft_has_both_outputs_named_and_either_can_be_wired(self) -> None:
        draft = add(LabDraft(new=True), "spec", "fft", ["a/xpos:x"], ["window=hann"])
        draft = add(draft, "amp", "signal_out", ["spec"])
        draft = add(draft, "freq", "signal_out", ["n2.1"])

        assert [o.name for o in draft.graph.nodes[1].outputs] == [
            "amplitude",
            "frequency",
        ]
        described = describe_lab(draft)
        assert "[outputs n2.0=amplitude, n2.1=frequency]" in described
        assert "signal_out(n2.1)" in described

    def test_the_fft_runs_and_the_frequency_output_is_the_spectrums(self) -> None:
        draft = add(LabDraft(new=True), "spec", "fft", ["a/xpos:x"])
        draft = add(draft, "amp", "signal_out", ["spec"])
        draft = add(draft, "freq", "signal_out", ["n2.1"])
        times = [i * 0.01 for i in range(64)]
        frame = pl.DataFrame(
            {
                "time": times,
                "a/xpos:x": [math.sin(2 * math.pi * 5 * t) for t in times],
            }
        )

        outputs = LabExecutor(draft.graph.model_dump(mode="json")).execute(frame)

        frequency = outputs["freq"].drop_nulls()
        amplitude = outputs["amp"].drop_nulls()
        assert len(frequency) == len(amplitude) > 1
        assert frequency[0] == 0
        assert frequency[int(amplitude.arg_max() or 0)] == pytest.approx(5, abs=1.6)

    def test_an_inspector_takes_signals_and_leaves_x_unwired(self) -> None:
        draft = add(LabDraft(new=True), "vel", "derivative", ["a/xpos:x"])
        draft = add(draft, "look", "inspector", ["vel", "a/xpos:y"], ["title=Speed"])

        node = draft.graph.nodes[-1]
        assert [slot.name for slot in node.inputs] == ["x", "signal", "x2"]
        assert node.inputs[0].link is None
        assert all(slot.link is not None for slot in node.inputs[1:])
        assert node.properties["title"] == "Speed"
        assert node.size[0] == 360
        assert node.outputs == []
        assert f"n{node.id} (look) inspector(n3, n4)" in describe_lab(draft)

    def test_an_inspector_is_listed_by_the_signals_it_takes(self) -> None:
        assert "- inspector(signal, ...)" in operation_list()
        assert "x," not in operation_list().split("- inspector(")[1].split(")")[0]

    def test_an_inspector_needs_a_signal_and_gives_nothing_to_wire_from(self) -> None:
        with pytest.raises(PatchError, match="inspector takes at least 1 inputs"):
            add(LabDraft(new=True), "look", "inspector", [])
        draft = add(LabDraft(new=True), "look", "inspector", ["a/xpos:x"])
        with pytest.raises(PatchError, match="no output to wire from"):
            add(draft, "after", "low_pass", ["look"])

    def test_changing_an_inspectors_signals_keeps_an_x_the_user_wired(self) -> None:
        draft = add(LabDraft(new=True), "look", "inspector", ["a/xpos:x"])
        graph = draft.graph
        user_x = add_node(draft, "t", "low_pass", ["a/xpos:y"], [], COLUMNS)
        # the user drags a wire from the filter to the Inspector's x in the Lab
        graph = user_x.graph
        look = next(n for n in graph.nodes if n.kind == "inspector")
        source = graph.nodes[-1]
        graph.last_link_id += 1
        link_id = graph.last_link_id
        source.outputs[0].links = [*(source.outputs[0].links or []), link_id]
        look.inputs[0].link = link_id
        graph.links = [
            *graph.links,
            LabLink((link_id, source.id, 0, look.id, 0, "series")),
        ]

        draft = edit_node(user_x, "look", ["a/xpos:z"], [], COLUMNS)

        look = next(n for n in draft.graph.nodes if n.kind == "inspector")
        assert look.inputs[0].link == link_id
        assert look.inputs[1].link not in (None, link_id)
        assert f"inspector(n{source.id}, " in describe_lab(draft)
