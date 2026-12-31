# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Starting one of Mojo's own modules in a process that goes on by itself."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

__all__ = ["start_detached"]


def start_detached(
    args: list[str], log_file: Path, *, creationflags: int = 0
) -> subprocess.Popen[bytes]:
    """Runs `python -m` with `args` in a process of its own, which goes on if this one exits.

    Args:
        args: The module to run, and then its arguments.
        log_file: Takes what the process prints, replacing what was there.
        creationflags: More of Windows' process creation flags.

    Returns:
        The process.

    Raises:
        OSError: If the process cannot be started.

    """
    # -P keeps the folder this was started from off the import path, which -m would put first
    command = [sys.executable, "-P", "-m", *args]
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("wb") as log:
        # its own group, so that Ctrl+C in this terminal does not stop it
        if sys.platform == "win32":
            process = subprocess.Popen(  # noqa: S603, this program started again
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | creationflags,
            )
        else:
            process = subprocess.Popen(  # noqa: S603, this program started again
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    # collects it when it ends, however long this process lives on
    threading.Thread(target=process.wait, daemon=True).start()
    return process
