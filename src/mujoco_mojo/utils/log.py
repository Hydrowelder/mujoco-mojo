# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Logging to the terminal and to `mojo.log`."""

import json
import logging
import os
from functools import lru_cache
from logging.handlers import QueueHandler, RotatingFileHandler
from pathlib import Path
from typing import Any, TypedDict

from filelock import FileLock
from rich.console import Console
from rich.logging import RichHandler
from rich.theme import Theme

__all__ = ["get_logger", "get_trial_log_handler", "quiet_in_terminal", "setup_logger"]

mojo_theme = Theme(
    {
        "logging.level.debug": "bold dodger_blue1",
        "logging.level.info": "bold green",
        "logging.level.warning": "bold yellow",
        "logging.level.error": "bold red",
        "path": "dim white",
        "message": "white",
    }
)


class MojoLogExtra(TypedDict, total=False):
    file_only: bool
    """Keeps the record out of the terminal."""
    terminal_only: bool
    """Keeps the record out of the log file."""


_QUIET_IN_TERMINAL: set[str] = set()


def quiet_in_terminal(name: str) -> None:
    """Sends what the logger `name`, and every logger under it, logs below WARNING to the log file only, out of the terminal and Reloaded's log pane. Its warnings and errors still show.

    For loggers whose lines only help when looking into a problem afterwards, such as SensAI's tool calls and the HTTP requests to its models.
    """
    _QUIET_IN_TERMINAL.add(name)
    _is_quiet.cache_clear()


@lru_cache(maxsize=512)
def _is_quiet(name: str) -> bool:
    # cached, since a runtime can log on every step and this runs for each record
    return any(
        name == quiet or name.startswith(f"{quiet}.") for quiet in _QUIET_IN_TERMINAL
    )


class TerminalFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "file_only", False):
            return False
        return record.levelno >= logging.WARNING or not _is_quiet(record.name)


class FileFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # Block if 'terminal_only' is True
        return not getattr(record, "terminal_only", False)


class JsonLogFormatter(logging.Formatter):
    """Formats each record as a single line of JSON for easy machine parsing."""

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        if record.exc_info:
            message += "\n" + self.formatException(record.exc_info)
        if record.stack_info:
            message += "\n" + self.formatStack(record.stack_info)

        return json.dumps(
            {
                "timestamp": record.created * 1000,
                "level": record.levelname,
                "pathname": record.pathname,
                "lineno": record.lineno,
                "message": message,
            }
        )


def get_logger(name: str) -> logging.Logger:
    """A logger that stays silent until handlers are set up."""
    logger = logging.getLogger(name)

    if not logger.hasHandlers():
        logger.addHandler(logging.NullHandler())
    return logger


class SharedRotatingFileHandler(RotatingFileHandler):
    """A `RotatingFileHandler` that stays correct when several processes (the Dojo, the CLI, a runner) log to the same file, which the standard one does not: it judges the size by its own position in the file it opened, so after another process rotated it kept writing into the renamed file and then rotated the new, nearly empty, file as well, leaving one large current log and several tiny backups. This one sizes the file as it is on disk, reopens it when another process replaced it, and rotates under a lock after checking again whether someone else already did."""

    def __init__(
        self, filename: Path | str, maxBytes: int = 0, backupCount: int = 0
    ) -> None:
        super().__init__(filename, maxBytes=maxBytes, backupCount=backupCount)
        self._rotation_lock = FileLock(f"{self.baseFilename}.lock")

    def _replaced(self) -> bool:
        """Whether the file at the path is no longer the one this handler has open (another process rotated it)."""
        if self.stream is None:
            return False
        try:
            on_disk = os.stat(self.baseFilename)
        except OSError:
            return True
        opened = os.fstat(self.stream.fileno())
        return (on_disk.st_dev, on_disk.st_ino) != (opened.st_dev, opened.st_ino)

    def _reopen_if_replaced(self) -> None:
        """Opens the file at the path again when another process replaced it."""
        stream = self.stream
        if stream is not None and self._replaced():
            stream.close()
            self.stream = self._open()

    def _size_on_disk(self) -> int:
        """The file's size now, which includes what other processes have written."""
        try:
            return os.path.getsize(self.baseFilename)
        except OSError:
            return 0

    def shouldRollover(self, record: logging.LogRecord) -> bool:
        """Whether writing `record` takes the file at the path over `maxBytes`."""
        if self.maxBytes <= 0:
            return False
        if self.stream is None:
            self.stream = self._open()
        self._reopen_if_replaced()
        return self._size_on_disk() + len(f"{self.format(record)}\n") >= self.maxBytes

    def doRollover(self) -> None:
        """Renames the full file and its backups, unless another process just did."""
        with self._rotation_lock:
            if self.stream is not None:
                self._reopen_if_replaced()
            # whoever held the lock first has already made a fresh file, which must not be rotated again
            if self._size_on_disk() < self.maxBytes:
                if self.stream is None:
                    self.stream = self._open()
                return
            super().doRollover()


def setup_logger(
    level: int | str = logging.INFO,
    terminal: bool = True,
    log_file: Path | str | None = Path("mojo.log"),
    max_bytes: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5,
) -> logging.Logger:
    """Shortcut to a sensible MuJoCo Mojo logger using Rich for the terminal."""
    logger = logging.getLogger()
    logger.setLevel(level)

    # avoid double logging by preventing logs from being sent to the root logger
    logger.propagate = False

    if not terminal and log_file is None:
        return logger

    # clear existing handlers
    if logger.hasHandlers():
        logger.handlers.clear()

    # --- RICH HANDLER FOR TERMINAL ---
    if terminal:
        console = Console(theme=mojo_theme)
        rich_handler = RichHandler(
            console=console,
            show_time=True,
            log_time_format="[%Y-%m-%d %H:%M:%S]",
            show_path=True,
            enable_link_path=False,
            # highlighter=None,
            markup=True,  # allows color in the log message itself currently disabled in case an array is logged. Square brackets will break logging.
            rich_tracebacks=True,
        )
        rich_handler.addFilter(TerminalFilter())
        logger.addHandler(rich_handler)

    # --- PLAIN TEXT HANDLER ---
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)

        file_format = (
            "%(asctime)s [%(levelname)s] %(pathname)s:%(lineno)d - %(message)s"
        )
        file_handler = SharedRotatingFileHandler(
            log_file, maxBytes=max_bytes, backupCount=backup_count
        )
        file_handler.setFormatter(logging.Formatter(file_format))
        file_handler.addFilter(FileFilter())
        logger.addHandler(file_handler)

    return logger


def get_trial_log_handler(
    log_file: Path | str, level: int | None = None, mode: str = "a"
) -> logging.FileHandler:
    """Creates a file handler using the standard mojo log format for per-trial logging.

    The returned handler is not attached to any logger. Attach it to the root
    logger (and remove/close it afterwards) to capture logs for a single trial.

    Args:
        log_file: Path to the log file.
        level: Optional minimum level for this handler.
        mode: File open mode, passed straight to `logging.FileHandler`. Use "a" (default) to
            append across repeated writes to the same file, or "w" to truncate and overwrite.

    Returns:
        The handler.

    """
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    handler = logging.FileHandler(log_file, mode=mode)
    handler.setFormatter(JsonLogFormatter())
    handler.addFilter(FileFilter())
    if level is not None:
        handler.setLevel(level)
    return handler


def worker_init(queue: Any, level: int) -> None:
    """Initializes the worker process logger to match the parent's state.

    This is used for logging with multiprocessing.
    """
    root = logging.getLogger()

    # clear any default handlers spawned by the new process
    root.handlers.clear()

    # add the QueueHandler to ship logs back to the main process
    handler = QueueHandler(queue)
    root.addHandler(handler)

    # set log level
    root.setLevel(level)
