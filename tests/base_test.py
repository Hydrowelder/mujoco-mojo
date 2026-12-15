import json
import threading
from pathlib import Path

from mujoco_mojo.base import MojoBaseModel


class Payload(MojoBaseModel):
    """What the tests write."""

    text: str


class TestDumpToPath:
    def test_replaces_the_file_and_leaves_no_temporary(self, tmp_path: Path) -> None:
        path = tmp_path / "payload.json"
        Payload(text="first").dump_to_path(path)
        Payload(text="second").dump_to_path(path)

        assert json.loads(path.read_text(encoding="utf-8")) == {"text": "second"}
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "payload.json",
            "payload.json.lock",
        ]

    def test_a_reader_never_sees_a_partial_file(self, tmp_path: Path) -> None:
        path = tmp_path / "payload.json"
        Payload(text="x").dump_to_path(path)
        done = threading.Event()
        seen: list[str] = []

        def read() -> None:
            while not done.is_set():
                seen.append(path.read_text(encoding="utf-8"))

        reader = threading.Thread(target=read)
        reader.start()
        try:
            for i in range(200):
                Payload(text="y" * (i * 500)).dump_to_path(path)
        finally:
            done.set()
            reader.join()

        assert seen
        for text in seen:
            Payload.model_validate_json(text)
