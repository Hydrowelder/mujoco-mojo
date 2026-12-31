# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The base model that Mojo's saved models build on, and the writing of files whole."""

import shutil
import tempfile
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock
from pydantic import BaseModel, ConfigDict

_REPLACE_ATTEMPTS = 20
_REPLACE_WAIT = 0.05


class MojoBaseModel(BaseModel):
    """Base model for all MuJoCo Mojo classes."""

    model_config = ConfigDict(use_attribute_docstrings=True)

    def dump_to_path(
        self, path: Path, indent: int | None = None, encoding: str = "utf-8"
    ) -> None:
        """Writes the model to a JSON file, replacing it whole under a file lock."""
        lock_path = path.with_suffix(path.suffix + ".lock")
        with FileLock(lock_path):
            # a reader that does not take the lock sees the old file or the new one, never a half written one
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(self.model_dump_json(indent=indent), encoding=encoding)
            _replace(temporary, path)


@contextmanager
def whole_file(path: Path) -> Generator[Path]:
    """Gives a draft to write in place of `path`, which is moved over it when the block ends, so a reader sees the old file or the new one, never a half written one. As when writing to `path` itself, a link is written through and a file that was there keeps its permissions."""
    target = path.resolve()
    # a folder of its own, so that writers need no lock and the draft keeps the name's suffix
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        draft = Path(scratch) / path.name
        yield draft
        if target.exists():
            shutil.copymode(target, draft)
        _replace(draft, target)


def _replace(source: Path, destination: Path) -> None:
    """Moves `source` over `destination` in one step, trying again briefly where Windows refuses while a reader has the destination open."""
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            source.replace(destination)
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(_REPLACE_WAIT)
        else:
            return
