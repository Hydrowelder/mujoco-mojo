# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for finding a trial's signals by meaning (`sensai/tools/signal_search.py`), with a stand-in for the embedding model: nothing is downloaded."""

import asyncio
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest

from mujoco_mojo.settings import SensAISettings
from mujoco_mojo.typing import SearchModel
from mujoco_mojo.utils import index_progress
from mujoco_mojo.utils.sensai.agents.plot_config import find_signals
from mujoco_mojo.utils.sensai.tools import semantic_search, signal_search
from mujoco_mojo.utils.sensai.tools.signal_search import by_meaning, signal_piece
from mujoco_mojo.utils.signal_metadata import ColumnMetadata

MEANINGS = (("speed", "velocity", "fast"), ("torque", "moment"), ("angle", "rotation"))
"""Words the stand-in takes to mean the same. Anything else means nothing to it."""

COLUMNS = [
    "Bodies/box1/xvelp:x",
    "Bodies/box1/xpos:x",
    "Joints/hinge/qfrc",
    "Joints/hinge/qpos",
]

METADATA = {
    "Bodies/box1/xvelp:x": ColumnMetadata(
        description="Linear speed along x", unit="m/s", quantity="velocity"
    ),
    "Bodies/box1/xpos:x": ColumnMetadata(description="Position along x", unit="m"),
    "Joints/hinge/qfrc": ColumnMetadata(description="Moment at the joint"),
    "Joints/hinge/qpos": ColumnMetadata(description="Joint rotation"),
}


class Embedder:
    """Stands in for the model, keeping the texts it was asked to embed."""

    def __init__(self) -> None:
        self.documents: list[str] = []

    def __call__(self, texts: Sequence[str], kind: str = "document") -> np.ndarray:
        if kind == "document":
            self.documents.extend(texts)
        rows = []
        for text in texts:
            counts = [
                float(sum(text.lower().count(w) for w in words)) for words in MEANINGS
            ]
            # a query that means nothing to the model is far from every text, not equal to the ones that say nothing
            unknown = kind == "query" and not any(counts)
            rows.append([*counts, 0.1, 1.0 if unknown else 0.0])
            if unknown:
                rows[-1][3] = 0.0
        vectors = np.array(rows, dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture
def embedder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Embedder]:
    """Turns search of signals by meaning on, with the stand-in model."""
    embedder = Embedder()
    monkeypatch.setattr(semantic_search, "SEARCH_DIR", tmp_path / "search")
    monkeypatch.setattr(index_progress, "SEARCH_DIR", tmp_path / "search")
    monkeypatch.setattr(semantic_search, "load_embedder", lambda model: embedder)
    monkeypatch.setattr(semantic_search, "chosen_model", lambda: SearchModel.GRANITE)
    monkeypatch.setenv("MUJOCO_MOJO_SENSAI__SEARCH_SIGNALS", "true")
    monkeypatch.setenv("MUJOCO_MOJO_SENSAI__ENABLED", "true")
    semantic_search.forget()
    yield embedder
    semantic_search.forget()


def meant(query: str, columns: list[str] = COLUMNS, **kwargs: Any) -> list[str]:
    """What a search finds once the signals are embedded, which the first search only starts."""
    by_meaning(columns, METADATA, query, **kwargs)
    semantic_search.wait()
    return by_meaning(columns, METADATA, query, **kwargs)


def test_it_is_on_but_runs_only_once_a_search_model_is_chosen() -> None:
    assert SensAISettings().search_signals is True
    assert SensAISettings().search_model is SearchModel.NONE


class TestWhenItRuns:
    def test_the_flag_alone_is_not_enough(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MUJOCO_MOJO_SENSAI__SEARCH_SIGNALS", "true")

        assert signal_search.enabled() is False

    def test_a_model_alone_is_not_enough(
        self, embedder: Embedder, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MUJOCO_MOJO_SENSAI__SEARCH_SIGNALS", "false")

        assert signal_search.enabled() is False
        assert meant("speed") == []
        assert embedder.documents == []

    def test_sensai_has_to_be_on_too(
        self, embedder: Embedder, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MUJOCO_MOJO_SENSAI__ENABLED", "false")

        assert signal_search.enabled() is False
        assert meant("speed") == []
        assert embedder.documents == []

    def test_all_three_together_are(self, embedder: Embedder) -> None:
        assert signal_search.enabled() is True


class TestSearching:
    def test_a_signal_with_the_same_meaning_is_found(self, embedder: Embedder) -> None:
        assert meant("velocity") == ["Bodies/box1/xvelp:x"]
        assert meant("moment") == ["Joints/hinge/qfrc"]

    def test_the_description_counts(self, embedder: Embedder) -> None:
        assert meant("angle") == ["Joints/hinge/qpos"]

    def test_nothing_near_in_meaning_finds_nothing(self, embedder: Embedder) -> None:
        assert meant("database") == []

    def test_what_the_words_found_is_left_out(self, embedder: Embedder) -> None:
        assert meant("speed", exclude=["Bodies/box1/xvelp:x"]) == []

    def test_the_first_search_matches_words_while_signals_are_embedded(
        self, embedder: Embedder
    ) -> None:
        assert by_meaning(COLUMNS, METADATA, "velocity") == []

        semantic_search.wait()

        assert by_meaning(COLUMNS, METADATA, "velocity") == ["Bodies/box1/xvelp:x"]

    def test_it_does_nothing_with_no_signals(self, embedder: Embedder) -> None:
        assert by_meaning([], METADATA, "velocity") == []
        assert embedder.documents == []

    def test_a_model_that_fails_leaves_matching_words(
        self, embedder: Embedder, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken(model: SearchModel) -> semantic_search.Embed:
            raise OSError("no model")

        monkeypatch.setattr(semantic_search, "load_embedder", broken)

        assert meant("velocity") == []


class TestSwitchingTrials:
    def test_only_signals_not_seen_before_are_embedded(
        self, embedder: Embedder
    ) -> None:
        meant("velocity")
        embedded = len(embedder.documents)

        meant("velocity", [*COLUMNS, "Sensors/gyro"])

        assert len(embedder.documents) == embedded + 1

    def test_another_trial_with_the_same_signals_embeds_nothing(
        self, embedder: Embedder
    ) -> None:
        meant("velocity")
        embedded = len(embedder.documents)

        assert meant("torque", list(reversed(COLUMNS))) == ["Joints/hinge/qfrc"]
        assert len(embedder.documents) == embedded

    def test_a_changed_description_is_embedded_again(self, embedder: Embedder) -> None:
        meant("velocity")
        embedded = len(embedder.documents)
        metadata = {
            **METADATA,
            "Joints/hinge/qpos": ColumnMetadata(description="Torque at the joint"),
        }

        by_meaning(COLUMNS, metadata, "torque")
        semantic_search.wait()

        assert len(embedder.documents) == embedded + 1
        assert set(by_meaning(COLUMNS, metadata, "torque")) == {
            "Joints/hinge/qpos",
            "Joints/hinge/qfrc",
        }


class TestAPiece:
    def test_a_name_is_its_words(self) -> None:
        assert signal_piece("Bodies/box1/xvelp:x", None) == ("Bodies box1 xvelp x", "")
        assert signal_piece("Lab/Box_1_Speed/Box 1 Speed", None)[0] == (
            "Lab Box 1 Speed Box 1 Speed"
        )
        assert signal_piece("jointAngleRate", None)[0] == "joint Angle Rate"

    def test_the_metadata_is_the_text_under_it(self) -> None:
        meta = ColumnMetadata(
            description="Linear speed.",
            dimension="[length] / [time]",
            quantity="velocity",
        )

        assert signal_piece("a", meta) == (
            "a",
            "Linear speed. dimension length / time. quantity velocity",
        )

    def test_a_concrete_unit_is_in_the_text(self) -> None:
        meta = ColumnMetadata(description="Linear speed", unit="m / s")

        assert signal_piece("a", meta) == ("a", "Linear speed. unit m / s")

    def test_a_unit_is_preferred_to_a_dimension(self) -> None:
        meta = ColumnMetadata(unit="m/s", dimension="[length] / [time]")

        assert signal_piece("a", meta)[1] == "unit m/s"


class TestNamesTheModelCannotTellApart:
    COLUMNS: ClassVar[list[str]] = [
        "Bodies/box1/xvelp:x",
        "Bodies/box2/xvelp:x",
        "Lab/Box_1_Speed/Box 1 Speed",
        "Joints/hinge/qfrc",
    ]
    METADATA: ClassVar[dict[str, ColumnMetadata]] = {
        "Bodies/box1/xvelp:x": ColumnMetadata(description="Linear velocity of box1"),
        "Bodies/box2/xvelp:x": ColumnMetadata(description="Linear velocity of box2"),
        "Lab/Box_1_Speed/Box 1 Speed": ColumnMetadata(description="Speed of box 1"),
        "Joints/hinge/qfrc": ColumnMetadata(description="Moment at the joint"),
    }

    def meant(self, query: str, **kwargs: Any) -> list[str]:
        by_meaning(self.COLUMNS, self.METADATA, query)
        semantic_search.wait()
        return by_meaning(self.COLUMNS, self.METADATA, query, **kwargs)

    def test_a_word_that_names_a_signal_keeps_the_others_out(
        self, embedder: Embedder
    ) -> None:
        assert self.meant("box1 velocity") == ["Bodies/box1/xvelp:x"]
        assert self.meant("box2 velocity") == ["Bodies/box2/xvelp:x"]

    def test_so_leaving_out_what_the_words_found_leaves_nothing_of_the_other_box(
        self, embedder: Embedder
    ) -> None:
        assert self.meant("box1 velocity", exclude=["Bodies/box1/xvelp:x"]) == []

    def test_a_query_with_no_such_word_finds_all_that_are_near(
        self, embedder: Embedder
    ) -> None:
        assert set(self.meant("velocity")) == {
            "Bodies/box1/xvelp:x",
            "Bodies/box2/xvelp:x",
            "Lab/Box_1_Speed/Box 1 Speed",
        }

    def test_the_words_of_a_lab_signals_name_count_too(
        self, embedder: Embedder
    ) -> None:
        assert self.meant("box 1 speed") == ["Lab/Box_1_Speed/Box 1 Speed"]


class TestInTheTool:
    def ask(self, *queries: str) -> Any:
        ctx: Any = SimpleNamespace(
            deps=SimpleNamespace(
                column_manifest={"all": COLUMNS, "column_metadata": METADATA}
            )
        )
        return asyncio.run(find_signals(ctx, list(queries)))

    def test_a_signal_the_words_found_is_not_marked(self, embedder: Embedder) -> None:
        self.ask("xpos")
        semantic_search.wait()

        found = self.ask("rotation")["rotation"]

        assert [entry["name"] for entry in found] == ["Joints/hinge/qpos"]
        assert "match" not in found[0]

    def test_a_signal_found_only_by_meaning_is_marked(self, embedder: Embedder) -> None:
        self.ask("speed")
        semantic_search.wait()

        found = self.ask("fast")["fast"]

        assert found[0]["name"] == "Bodies/box1/xvelp:x"
        assert "RAG search" in found[0]["match"]

    def test_with_it_off_the_answer_is_as_it_was(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(semantic_search, "chosen_model", lambda: SearchModel.NONE)

        assert self.ask("xvelp")["xvelp"][0]["name"] == "Bodies/box1/xvelp:x"
        found = self.ask("Bodies/box1/xvelq:x")["Bodies/box1/xvelq:x"]

        assert found[0]["name"] == "Bodies/box1/xvelp:x"
        assert all("match" not in entry for entry in found)


class TestHowCloseIsClose:
    """The cutoff against the scores a real model gives: all in a narrow band, a single word lower than a phrase."""

    NAMES: ClassVar[list[str]] = [f"sig{n}" for n in range(11)]

    def found(
        self, monkeypatch: pytest.MonkeyPatch, best: float, middle: float
    ) -> list[str]:
        scores = [best] + [middle] * (len(self.NAMES) - 1)
        monkeypatch.setattr(signal_search, "enabled", lambda: True)
        monkeypatch.setattr(
            semantic_search, "similarities_in_memory", lambda pieces, query: scores
        )
        return by_meaning(self.NAMES, {}, "anything")

    def test_a_best_match_that_is_clearly_near_is_found(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert self.found(monkeypatch, best=0.83, middle=0.76) == ["sig0"]

    def test_a_lower_one_is_found_when_it_stands_out_from_the_rest(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert self.found(monkeypatch, best=0.81, middle=0.74) == ["sig0"]

    def test_a_lower_one_is_not_when_it_is_like_the_rest(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert self.found(monkeypatch, best=0.81, middle=0.775) == []

    def test_one_below_the_floor_is_never_found(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert self.found(monkeypatch, best=0.79, middle=0.60) == []
