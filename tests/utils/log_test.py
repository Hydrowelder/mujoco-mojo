# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import logging
from pathlib import Path

from mujoco_mojo.utils.log import SharedRotatingFileHandler, get_trial_log_handler


def _log_one_line(handler: logging.FileHandler, message: str) -> None:
    root_logger = logging.getLogger()
    root_logger.addHandler(handler)
    try:
        root_logger.warning(message)
    finally:
        root_logger.removeHandler(handler)
        handler.close()


def test_get_trial_log_handler_defaults_to_append(tmp_path: Path) -> None:
    """The default mode preserves MojoRunner's existing append-on-rerun behavior."""
    log_file = tmp_path / "mojo.log"

    _log_one_line(get_trial_log_handler(log_file), "first")
    _log_one_line(get_trial_log_handler(log_file), "second")

    lines = log_file.read_text().splitlines()
    assert len(lines) == 2
    assert "first" in lines[0]
    assert "second" in lines[1]


def test_get_trial_log_handler_mode_w_overwrites(tmp_path: Path) -> None:
    """mode='w' truncates the file on each new handler, matching reloaded's rerun behavior."""
    log_file = tmp_path / "mojo.log"

    _log_one_line(get_trial_log_handler(log_file, mode="w"), "first")
    _log_one_line(get_trial_log_handler(log_file, mode="w"), "second")

    lines = log_file.read_text().splitlines()
    assert len(lines) == 1
    assert "second" in lines[0]
    assert "first" not in lines[0]


def _shared_logger(
    name: str, log_file: Path
) -> tuple[logging.Logger, SharedRotatingFileHandler]:
    """A logger of its own with a handler on `log_file`, standing in for one process."""
    logger = logging.Logger(name)
    handler = SharedRotatingFileHandler(log_file, maxBytes=2000, backupCount=5)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    return logger, handler


def test_shared_rotation_keeps_every_file_about_the_same_size(tmp_path: Path) -> None:
    """Two processes logging to one file rotated it twice over with the standard handler: the one that had not seen the rotation went on to rotate the new file, which was nearly empty, so the backups were uneven."""
    log_file = tmp_path / "mojo.log"
    first, first_handler = _shared_logger("first", log_file)
    second, second_handler = _shared_logger("second", log_file)

    for index in range(300):
        (first if index % 3 else second).warning("x" * 49)
    first_handler.close()
    second_handler.close()

    backups = sorted(tmp_path.glob("mojo.log.[0-9]"))
    assert len(backups) == 5
    assert all(1800 <= path.stat().st_size <= 2000 for path in backups)
    assert log_file.stat().st_size < 2000


def test_shared_rotation_loses_no_line(tmp_path: Path) -> None:
    log_file = tmp_path / "mojo.log"
    first, first_handler = _shared_logger("first", log_file)
    second, second_handler = _shared_logger("second", log_file)
    # a backup count too large for the run, so nothing is dropped off the end
    first_handler.backupCount = second_handler.backupCount = 100

    for index in range(120):
        (first if index % 2 else second).warning(f"line {index:03d} " + "x" * 40)
    first_handler.close()
    second_handler.close()

    lines = [
        line
        for path in (log_file, *tmp_path.glob("mojo.log.[0-9]*"))
        for line in path.read_text().splitlines()
    ]
    assert sorted(lines) == sorted(
        f"line {index:03d} " + "x" * 40 for index in range(120)
    )
