# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Keeps the terminal usable when Reloaded dies without a chance to clean up after itself, e.g. a crash in native code, and saves where a crash happened.

The terminal UI switches the terminal to its own screen, turns mouse reporting on, and reads keys raw. A process that is killed outright, or that exits from inside native code (a library that gives up with a plain `exit`), never switches any of that back. Nothing inside the dead process can fix that, and nothing outside it can do it quickly enough: a shell started from a script sees the script exit normally, so it keeps the terminal as it finds it, raw, and starts its line editor there. The line editor takes a terminal with echo off to mean that echo is wanted off, so it shows nothing that is typed, and it keeps that state for every later prompt. A helper process woken the instant Reloaded died still lost that race to the shell.

So the command runs Reloaded as a child process and waits for it. The parent is part of the job the shell is waiting for, so it can put the terminal right before the shell gets it back. The child tells the parent, through a pipe, when the terminal UI session starts and when it has finished cleaning up, which is how the parent knows whether the terminal needs putting right.

It also turns on Python's fault handler, so a crash writes the Python stack of every thread to a file, which is what is needed to find out where it happened.
"""

import faulthandler
import os
import signal
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

__all__ = [
    "RESET_TERMINAL",
    "SUPERVISED",
    "CrashGuard",
    "current_tty",
    "restore_terminal",
    "run_supervised",
]

RESET_TERMINAL = (
    "\x1b[?1049l"  # leave the alternate screen
    "\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1005l\x1b[?1006l\x1b[?1015l"  # mouse reporting off
    "\x1b[?1004l"  # focus reporting off
    "\x1b[?2004l"  # bracketed paste off
    "\x1b[?2026l"  # synchronized output off
    "\x1b[<9u"  # drop any keyboard protocol the UI asked for
    "\x1b[?1l\x1b>"  # plain cursor keys and keypad
    "\x1b[?7h"  # wrap long lines again
    "\x1b[?25h"  # show the cursor
    "\x1b[0m"  # plain colors
)
"""What to send a terminal to undo everything the terminal UI turns on."""

SUPERVISED = "MOJO_RELOADED_SUPERVISED"
"""Set in the environment of the process that does the work, so it does not supervise itself."""

PROGRESS_FD = "MOJO_RELOADED_PROGRESS_FD"
"""Set in the environment of the process that does the work, to the number of the pipe it reports its progress through."""

STARTED = b"S"
FINISHED = b"F"


_progress_fd: int | None = None


def _adopt_progress_pipe() -> None:
    """In the process that does the work: takes the pipe to the supervisor out of the environment, so processes started from here do not inherit the number and write to something else that reuses it."""
    global _progress_fd
    number = os.environ.pop(PROGRESS_FD, None)
    if number is None:
        return
    try:
        fd = int(number)
        os.set_inheritable(fd, False)
    except (ValueError, OSError):
        return
    _progress_fd = fd


def _report(progress: bytes) -> None:
    """Tells the supervisor, if there is one, how far the terminal UI session has got."""
    if _progress_fd is None:
        return
    try:
        os.write(_progress_fd, progress)
    except OSError:
        pass


def _read_progress(fd: int) -> bytes:
    """Everything the child reported, without waiting for more."""
    os.set_blocking(fd, False)
    data = b""
    while True:
        try:
            chunk = os.read(fd, 64)
        except OSError:
            break
        if not chunk:
            break
        data += chunk
    return data


def current_tty() -> str | None:
    """The path of the terminal Reloaded is running in, or `None` when there is no terminal to look after (output is piped, or this is not a Unix system)."""
    if os.name != "posix":
        return None
    try:
        return os.ttyname(sys.stdin.fileno())
    except (OSError, ValueError):
        return None


def restore_terminal(tty_path: str, saved: Any, message: str = "") -> None:
    """Puts the terminal at `tty_path` back the way it was: its input settings as `saved` (from `termios.tcgetattr`), and its screen modes reset. Prints `message` afterwards, if there is one."""
    import termios

    fd = os.open(tty_path, os.O_RDWR | os.O_NOCTTY)
    try:
        termios.tcsetattr(fd, termios.TCSANOW, saved)
        os.write(fd, (RESET_TERMINAL + message).encode())
    finally:
        os.close(fd)


def crash_message(crash_path: Path, status: int) -> str:
    """What to tell the user after Reloaded stopped without cleaning up, including where the stacks went if a crash left any. `status` is the child's, negative for a signal."""
    if status < 0:
        try:
            how = f"killed by {signal.Signals(-status).name}"
        except ValueError:
            how = f"killed by signal {-status}"
    else:
        how = f"exit status {status}"
    message = f"\r\nReloaded stopped without cleaning up after itself ({how}), so the terminal was reset.\r\n"
    try:
        if crash_path.stat().st_size > 0:
            message += f"Python's stack for every thread was saved to {crash_path}\r\n"
    except OSError:
        pass
    return message


def run_supervised(crash_path: Path) -> int | None:
    """Runs the command that is running now again, as a child process, and waits for it. If the child was killed, or stopped in the middle of the terminal UI session without finishing it, the terminal is put right first.

    Returns:
        The status to exit with, or `None` when that is not wanted, which means the caller should just carry on and do the work: this already is the child, or there is no terminal to look after.

    """
    if os.environ.get(SUPERVISED):
        _adopt_progress_pipe()
        return None
    tty_path = current_tty()
    if tty_path is None:
        return None
    import termios

    try:
        fd = os.open(tty_path, os.O_RDWR | os.O_NOCTTY)
        saved = termios.tcgetattr(fd)
        os.close(fd)
    except (OSError, termios.error):
        return None

    progress_in, progress_out = os.pipe()
    try:
        # the very command line, so the child is exactly what would have run
        child = subprocess.Popen(  # noqa: S603, this program started again
            sys.orig_argv,
            env={**os.environ, SUPERVISED: "1", PROGRESS_FD: str(progress_out)},
            pass_fds=(progress_out,),
        )
    except BaseException:
        os.close(progress_in)
        raise
    finally:
        os.close(progress_out)
    # a Ctrl+C reaches both, and what it means is for the child to decide. set after the child starts,
    # because an ignored signal stays ignored in a process that is started from this one
    previous = {signal.SIGINT: signal.signal(signal.SIGINT, signal.SIG_IGN)}
    for forwarded in (signal.SIGTERM, signal.SIGHUP):
        previous[forwarded] = signal.signal(
            forwarded, lambda number, frame: child.send_signal(number)
        )
    try:
        status = child.wait()
        progress = _read_progress(progress_in)
    finally:
        os.close(progress_in)
        for number, handler in previous.items():
            signal.signal(number, handler)

    unfinished = STARTED in progress and FINISHED not in progress
    if status < 0 or unfinished:
        try:
            restore_terminal(tty_path, saved, crash_message(crash_path, status))
        except OSError:
            # the terminal itself is gone, e.g. the window was closed, and there is nothing left to restore
            pass
    return 128 - status if status < 0 else status


@dataclass(eq=False)
class CrashGuard:
    """Around the terminal UI: saves the stack of every thread to `crash_path` if the process crashes. Leaves no file behind after a normal exit."""

    crash_path: Path
    """Where the stacks of a crash are written."""
    _file: IO[str] | None = field(default=None, init=False, repr=False)
    _faulthandler_was_on: bool = field(default=False, init=False, repr=False)

    def __enter__(self) -> "CrashGuard":
        """Starts writing the trace of a native crash to the file."""
        self._faulthandler_was_on = faulthandler.is_enabled()
        self.crash_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.crash_path.open("w")
        faulthandler.enable(self._file, all_threads=True)
        _report(STARTED)
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Restores the fault handler and removes an unused file."""
        # none of this may raise, or it would hide whatever is already being raised
        try:
            self._restore_faulthandler()
        finally:
            if self._file is not None:
                self._file.close()
                self._file = None
            try:
                if self.crash_path.stat().st_size == 0:
                    self.crash_path.unlink()
            except OSError:
                pass
            _report(FINISHED)

    def _restore_faulthandler(self) -> None:
        faulthandler.disable()
        # the original stderr, since `sys.stderr` may be a stand-in without a file behind it
        stderr = sys.__stderr__
        if self._faulthandler_was_on and stderr is not None:
            try:
                faulthandler.enable(stderr, all_threads=True)
            except (OSError, ValueError):
                pass
