# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Parses mujoco-mojo's `CHANGELOG.md` into structured version entries, for Dojo's "What's Changed" footer button and for `scripts/verify_changelog_by_tag.py`'s pre-push check - one parser, so the two can't drift apart.

Whether a newer release exists is asked of PyPI. The notes are the changelog that ships inside the package, so nothing else is fetched unless there is a newer release, and then only its changelog. `load_changelog` never raises over the network: it says in its `status` what it could not reach.
"""

from __future__ import annotations

import json
import re
import ssl
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from mujoco_mojo.meta import (
    CHANGELOG_CACHE_FILE,
    DOCS_SOURCE_DIR,
    LAST_SEEN_VERSION_FILE,
)
from mujoco_mojo.utils.log import get_logger

__all__ = [
    "BUNDLED_CHANGELOG_FILE",
    "CHANGELOG_CACHE_FILE",
    "LATEST_VERSION_URL",
    "RELEASE_CHANGELOG_URL",
    "ChangelogEntry",
    "ChangelogSection",
    "ChangelogStatus",
    "ChangelogUnavailable",
    "LoadedChangelog",
    "fetch_latest_version",
    "fetch_release_changelog",
    "load_changelog",
    "parse_changelog",
    "read_last_seen_version",
    "version_tuple",
    "write_last_seen_version",
]

logger = get_logger(__name__)

LATEST_VERSION_URL = "https://pypi.org/pypi/mujoco-mojo/json"
"""PyPI's record of the package. Its `info.version` is the newest release that can be installed (not a yanked one or a pre-release), so an update is only announced once it can be had."""
RELEASE_CHANGELOG_URL = (
    "https://cdn.jsdelivr.net/gh/Hydrowelder/mujoco-mojo@v{version}/CHANGELOG.md"
)
"""The changelog as of a release's tag, from jsDelivr's mirror of the repository. A tag's file never changes, so one copy of it is enough."""

BUNDLED_CHANGELOG_FILE = DOCS_SOURCE_DIR / "docs" / "changelog.md"
"""The changelog that ships inside the package, as of the installed version."""

_FETCH_TIMEOUT_SECONDS = 5.0
_CACHE_TTL_SECONDS = 30 * 60.0
"""How long PyPI's answer is reused - long enough that several tabs opened in one sitting don't each ask, short enough to notice a same-day release without restarting Dojo."""
_RETRY_AFTER_SECONDS = 5 * 60.0
"""How long a failed request is waited out before its URL is tried again, so a host that can't reach it doesn't spend the full timeout (and log a failure) on every page load."""

ChangelogStatus = Literal["current", "notes_unavailable", "unchecked"]
"""What `load_changelog` could reach: the entries go up to the newest release (`current`), there is a newer release whose notes could not be fetched (`notes_unavailable`), or PyPI could not be asked (`unchecked`)."""

_HEADING_RE = re.compile(
    r"^##\s+\[(?P<version>\d+\.\d+\.\d+)\]\s*-\s*(?P<date>\S+)",
    re.MULTILINE,
)
_CATEGORY_RE = re.compile(r"^###\s++(?P<title>.*\S)")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_VERSION_PREFIX_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)")


class ChangelogSection(BaseModel):
    """The changes under one `###` heading of a release, such as `Added` or `Fixed`."""

    title: str | None
    """The heading, or None for bullets that come before the first one."""
    bullets: list[str]
    """Each top-level `- ` bullet, its marker included, with any of its indented sub-bullets appended as-is - a small, self-contained (possibly nested) markdown list per entry."""


class ChangelogEntry(BaseModel):
    """One `## [X.Y.Z] - YYYY-MM-DD` release of the changelog, in the Keep a Changelog format."""

    version: str
    """The release's version."""
    date: str | None
    """The date of the release, or none for the unreleased section."""
    sections: list[ChangelogSection]
    """What changed, by category."""


def version_tuple(v: str) -> tuple[int, int, int]:
    """The leading `X.Y.Z` as an int triple, for `>` comparison. A dev-build suffix (e.g. `2.6.11.dev3+g1234abc`) is ignored past the prefix; a string with no such prefix degrades to `(0, 0, 0)` rather than raising, since this never needs to be exact, only ordered."""
    m = _VERSION_PREFIX_RE.match(v)
    if not m:
        return (0, 0, 0)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def parse_changelog(text: str) -> list[ChangelogEntry]:
    """Splits `text` into one `ChangelogEntry` per `## [X.Y.Z] - date` heading, newest first (the file's own order). `## [Unreleased]` has no version and is left out. A malformed date does not fail the entry - it becomes `date=None`, with the version and changes unaffected."""
    headings = list(_HEADING_RE.finditer(text))
    entries: list[ChangelogEntry] = []
    for i, m in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        raw_date = m.group("date").strip()
        entries.append(
            ChangelogEntry(
                version=m.group("version"),
                date=raw_date if _DATE_RE.match(raw_date) else None,
                sections=_parse_sections(text[m.end() : end]),
            )
        )
    return entries


def _parse_sections(body: str) -> list[ChangelogSection]:
    sections = [ChangelogSection(title=None, bullets=[])]
    for line in body.splitlines():
        bullets = sections[-1].bullets
        if heading := _CATEGORY_RE.match(line):
            sections.append(ChangelogSection(title=heading["title"], bullets=[]))
        elif line.startswith("- "):
            bullets.append(line)
        elif bullets and line[:1].isspace() and line.strip().startswith("-"):
            bullets[-1] += "\n" + line
        # blank lines, stray prose and link definitions are dropped
    return [s for s in sections if s.bullets]


def _read_url(url: str, context: ssl.SSLContext | None) -> str:
    # only https is ever opened, whatever the caller passes
    secure_url = f"https://{url.removeprefix('https://')}"
    with urllib.request.urlopen(
        urllib.request.Request(secure_url, headers={"User-Agent": "mujoco-mojo-dojo"}),
        timeout=_FETCH_TIMEOUT_SECONDS,
        context=context,
    ) as resp:
        if resp.status != 200:
            raise ValueError(f"Fetching {url} returned status {resp.status}")
        body: bytes = resp.read()
        return body.decode("utf-8")


def _certifi_context() -> ssl.SSLContext | None:
    """A context that trusts certifi's CA bundle, or `None` when certifi isn't installed (it is not a dependency of Mojo itself, only of the extras)."""
    try:
        import certifi
    except ImportError:
        return None
    return ssl.create_default_context(cafile=certifi.where())


def _fetch_remote_text(url: str) -> str:
    """Reads `url` with the interpreter's own trust store, and only if that can't verify the server's certificate, once more with certifi's. The system store goes first so a host behind a TLS-intercepting proxy, whose CA lives there, keeps working. `SSL_CERT_FILE` and `SSL_CERT_DIR` are honored by the default context already."""
    try:
        return _read_url(url, None)
    except urllib.error.URLError as exc:
        if not isinstance(exc.reason, ssl.SSLCertVerificationError):
            raise
        context = _certifi_context()
        if context is None:
            raise
        logger.info(
            "The interpreter's certificates did not verify %s, retrying with certifi's",
            url,
        )
        return _read_url(url, context)


def _describe(exc: BaseException) -> str:
    """One line for a log or an error message: a network error's reason (`certificate verify failed ...`) rather than urllib's wrapper around it."""
    if isinstance(exc, urllib.error.URLError) and not isinstance(
        exc, urllib.error.HTTPError
    ):
        return str(exc.reason)
    return str(exc) or type(exc).__name__


class ChangelogUnavailable(RuntimeError):
    """Raised without a network request while a recent failure of the same URL is still being waited out. The message is that failure's own."""


_latest: tuple[float, str] | None = None
_failures: dict[str, tuple[float, str]] = {}
_cache_lock = threading.Lock()


def _fetch_checked[T](
    url: str, check: Callable[[str], T], *, force_refresh: bool = False
) -> tuple[str, T]:
    """The text at `url` and what `check` makes of it. A failure of the request or of `check` is remembered, and for `_RETRY_AFTER_SECONDS` the next calls raise `ChangelogUnavailable` without touching the network, unless `force_refresh` is set."""
    failure = _failures.get(url)
    if (
        not force_refresh
        and failure is not None
        and time.monotonic() - failure[0] < _RETRY_AFTER_SECONDS
    ):
        raise ChangelogUnavailable(failure[1])
    try:
        text = _fetch_remote_text(url)
        result = check(text)
    except Exception as exc:
        _failures[url] = (time.monotonic(), _describe(exc))
        raise
    _failures.pop(url, None)
    return text, result


def _version_in(text: str) -> str:
    version = json.loads(text)["info"]["version"]
    if not isinstance(version, str) or not _VERSION_PREFIX_RE.match(version):
        raise ValueError(f"{LATEST_VERSION_URL} named no version")
    return version


def fetch_latest_version(*, force_refresh: bool = False) -> str:
    """The newest release on PyPI, reusing an answer for `_CACHE_TTL_SECONDS`.

    Synchronous by design, so it and everything it calls stay plain-function testable with no async test infra (this repo has none); call it from an async endpoint via `starlette.concurrency.run_in_threadpool`.

    Args:
        force_refresh: Ask PyPI even when a recent answer or failure is remembered.

    Returns:
        The version, such as `2.9.0`.

    Raises:
        ChangelogUnavailable: A recent failure is still being waited out.
        OSError: PyPI could not be reached, or answered with an error.
        ValueError: The page names no version, as a captive portal's would not.

    """
    global _latest
    with _cache_lock:
        if (
            not force_refresh
            and _latest is not None
            and time.monotonic() - _latest[0] < _CACHE_TTL_SECONDS
        ):
            return _latest[1]
        _, version = _fetch_checked(
            LATEST_VERSION_URL, _version_in, force_refresh=force_refresh
        )
        _latest = (time.monotonic(), version)
        return version


def fetch_release_changelog(version: str) -> list[ChangelogEntry]:
    """The entries of the changelog as of `version`'s tag, from `CHANGELOG_CACHE_FILE` when the saved copy already has that release, else from `RELEASE_CHANGELOG_URL`, saving it.

    Args:
        version: The release, as `fetch_latest_version` gives it.

    Returns:
        The entries, newest first.

    Raises:
        ChangelogUnavailable: A recent failure is still being waited out.
        OSError: The file could not be fetched.
        ValueError: The page has no entry for `version`.

    """

    def check(text: str) -> list[ChangelogEntry]:
        entries = parse_changelog(text)
        if not any(e.version == version for e in entries):
            raise ValueError(f"The changelog has no entry for {version}")
        return entries

    with _cache_lock:
        saved = _parse_file(CHANGELOG_CACHE_FILE)
        if any(e.version == version for e in saved):
            return saved
        text, entries = _fetch_checked(
            RELEASE_CHANGELOG_URL.format(version=version), check
        )
        _save_cache_text(text)
        return entries


def _save_cache_text(text: str) -> None:
    """Best effort: a read-only home just means no saved copy, never a failed request. Written to a sibling file and moved into place, so a second Dojo process never reads half a file."""
    tmp = CHANGELOG_CACHE_FILE.with_name(CHANGELOG_CACHE_FILE.name + ".tmp")
    try:
        CHANGELOG_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(CHANGELOG_CACHE_FILE)
    except OSError:
        logger.debug("Couldn't save the changelog copy", exc_info=True)


def _parse_file(path: Path) -> list[ChangelogEntry]:
    """The entries in `path`, or none if it's missing, unreadable or has no version headings."""
    try:
        return parse_changelog(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return []


class LoadedChangelog(BaseModel):
    """The changelog together with the newest release it knows of."""

    entries: list[ChangelogEntry]
    """The releases, newest first."""
    latest_version: str
    """The newest release, or the newest one the entries name when PyPI could not be asked."""
    status: ChangelogStatus
    """Whether this install is behind the newest release."""


def _newest(entries: list[ChangelogEntry]) -> tuple[int, int, int]:
    return version_tuple(entries[0].version) if entries else (0, 0, 0)


def _warn_failed(what: str, exc: Exception) -> None:
    """One warning line for a network failure, the traceback for anything else (a page with no version), and nothing for a failure still being waited out, which was already logged."""
    if isinstance(exc, ChangelogUnavailable):
        return
    if isinstance(exc, OSError):
        logger.warning("%s (%s)", what, _describe(exc))
    else:
        logger.warning(what, exc_info=exc)


def load_changelog() -> LoadedChangelog | None:
    """The changelog, newest entry first, and the newest release.

    The bundled changelog is enough when it already reaches PyPI's newest release, otherwise that release's own is fetched. When PyPI can't be asked, the newer of the saved copy and the bundled one is used.

    Returns:
        The changelog, or `None` only if PyPI can't be asked and neither has an entry.

    """
    bundled = _parse_file(BUNDLED_CHANGELOG_FILE)
    try:
        latest = fetch_latest_version()
    except Exception as exc:
        _warn_failed("Couldn't check PyPI for a newer release", exc)
        saved = _parse_file(CHANGELOG_CACHE_FILE)
        entries = saved if _newest(saved) > _newest(bundled) else bundled
        if not entries:
            return None
        return LoadedChangelog(
            entries=entries, latest_version=entries[0].version, status="unchecked"
        )

    if _newest(bundled) >= version_tuple(latest):
        return LoadedChangelog(entries=bundled, latest_version=latest, status="current")
    try:
        entries = fetch_release_changelog(latest)
    except Exception as exc:
        _warn_failed(f"Couldn't fetch the release notes of {latest}", exc)
        return LoadedChangelog(
            entries=bundled, latest_version=latest, status="notes_unavailable"
        )
    return LoadedChangelog(entries=entries, latest_version=latest, status="current")


def read_last_seen_version() -> str | None:
    """The version last written by `write_last_seen_version`, or `None` if the user has never acknowledged one (a first-ever launch of this feature, or a fresh `~/.mujoco-mojo`)."""
    try:
        text = LAST_SEEN_VERSION_FILE.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    return text or None


def write_last_seen_version(version: str) -> None:
    """Persists `version` as acknowledged, so it (and everything older) stops being flagged `is_new` and stops triggering the modal's auto-open, on this and every future launch, until a genuinely newer version appears."""
    LAST_SEEN_VERSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    LAST_SEEN_VERSION_FILE.write_text(version.strip() + "\n", encoding="utf-8")
