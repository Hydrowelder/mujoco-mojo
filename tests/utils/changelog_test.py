# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import ssl
import urllib.error
from pathlib import Path

import pytest

import mujoco_mojo.utils.changelog as changelog_module
from mujoco_mojo.utils.changelog import (
    LATEST_VERSION_URL,
    RELEASE_CHANGELOG_URL,
    ChangelogUnavailable,
    fetch_latest_version,
    load_changelog,
    parse_changelog,
    read_last_seen_version,
    version_tuple,
    write_last_seen_version,
)

BUNDLED_TEXT = "# Changelog\n\n## [8.0.0] - 2029-01-01\n\n- installed\n"
NEWER_TEXT = (
    "# Changelog\n\n## [9.0.0] - 2030-01-01\n\n- newer\n\n"
    "## [8.0.0] - 2029-01-01\n\n- installed\n"
)
NOTES_URL = RELEASE_CHANGELOG_URL.format(version="9.0.0")


def _pypi(version: str) -> str:
    return json.dumps({"info": {"version": version}})


@pytest.fixture(autouse=True)
def isolated_changelog_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A bundled changelog of its own, and the saved copy in a temp folder instead of the real home. Returns the saved copy's path."""
    bundled = tmp_path / "bundled.md"
    bundled.write_text(BUNDLED_TEXT, encoding="utf-8")
    cache_file = tmp_path / "changelog_cache.md"
    monkeypatch.setattr(changelog_module, "BUNDLED_CHANGELOG_FILE", bundled)
    monkeypatch.setattr(changelog_module, "CHANGELOG_CACHE_FILE", cache_file)
    return cache_file


def _serve(
    monkeypatch: pytest.MonkeyPatch, pages: dict[str, str | Exception]
) -> list[str]:
    """Answers each URL with its text or raises its exception, and returns the list of URLs asked for."""
    asked: list[str] = []

    def _fetch(url: str) -> str:
        asked.append(url)
        page = pages[url]
        if isinstance(page, Exception):
            raise page
        return page

    monkeypatch.setattr(changelog_module, "_fetch_remote_text", _fetch)
    return asked


def test_parse_changelog_extracts_version_date_and_categories() -> None:
    text = (
        "# Changelog\n\n## [Unreleased]\n\n### Added\n\n- Not out yet\n\n"
        "## [1.2.3] - 2026-01-05\n\n### Added\n\n- Did a thing\n- Did another thing\n\n"
        "### Fixed\n\n- Fixed a thing\n\n"
        "[1.2.3]: https://example.com/v1.2.3\n"
    )
    entries = parse_changelog(text)
    assert len(entries) == 1
    assert entries[0].version == "1.2.3"
    assert entries[0].date == "2026-01-05"
    assert [(s.title, s.bullets) for s in entries[0].sections] == [
        ("Added", ["- Did a thing", "- Did another thing"]),
        ("Fixed", ["- Fixed a thing"]),
    ]


def test_parse_changelog_handles_malformed_year_without_crashing() -> None:
    text = "## [2.6.10] - 20206-09-11\n\n- Some change\n"
    entries = parse_changelog(text)
    assert entries[0].version == "2.6.10"
    assert entries[0].date is None
    # bullets under no category are kept
    assert entries[0].sections[0].title is None
    assert entries[0].sections[0].bullets == ["- Some change"]


def test_parse_changelog_folds_nested_sub_bullets_into_parent() -> None:
    text = (
        "## [1.0.0] - 2026-01-01\n\n"
        "### Changed\n\n"
        "- Parent change\n"
        "    - Sub detail\n"
        "        - Sub-sub detail\n"
        "- Second top-level change\n"
    )
    bullets = parse_changelog(text)[0].sections[0].bullets
    assert len(bullets) == 2
    assert "Sub detail" in bullets[0]
    assert "Sub-sub detail" in bullets[0]
    assert bullets[1] == "- Second top-level change"


def test_parse_changelog_empty_text_returns_empty_list() -> None:
    assert parse_changelog("") == []


def test_parse_changelog_matches_real_repo_changelog() -> None:
    """Guards against format drift in the real file."""
    repo_changelog = Path(__file__).resolve().parents[2] / "CHANGELOG.md"
    text = repo_changelog.read_text(encoding="utf-8")
    entries = parse_changelog(text)
    assert len(entries) > 10
    assert all(e.date and e.sections for e in entries)
    # every release is in a category and has its link
    categories = {"Added", "Changed", "Deprecated", "Removed", "Fixed", "Security"}
    for entry in entries:
        assert {s.title for s in entry.sections} <= categories, entry.version
        assert f"\n[{entry.version}]: https://" in text, entry.version


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2.6.11", (2, 6, 11)),
        ("2.6.11.dev3+g1234abc", (2, 6, 11)),
        ("0.0.0-dev", (0, 0, 0)),
        ("not-a-version", (0, 0, 0)),
    ],
)
def test_version_tuple(raw: str, expected: tuple[int, int, int]) -> None:
    assert version_tuple(raw) == expected


def test_read_last_seen_version_missing_file_returns_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "mujoco_mojo.utils.changelog.LAST_SEEN_VERSION_FILE", tmp_path / "nope.txt"
    )
    assert read_last_seen_version() is None


def test_write_then_read_last_seen_version_roundtrips(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "nested" / "last_seen_changelog_version.txt"
    monkeypatch.setattr("mujoco_mojo.utils.changelog.LAST_SEEN_VERSION_FILE", path)
    write_last_seen_version("2.6.11")
    assert read_last_seen_version() == "2.6.11"
    # acknowledging a later version overwrites the earlier one, not append
    write_last_seen_version("2.6.12")
    assert read_last_seen_version() == "2.6.12"


def test_the_latest_version_is_asked_for_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _serve(monkeypatch, {LATEST_VERSION_URL: _pypi("9.0.0")})
    assert fetch_latest_version() == "9.0.0"
    assert fetch_latest_version() == "9.0.0"
    assert asked == [LATEST_VERSION_URL]
    fetch_latest_version(force_refresh=True)
    assert len(asked) == 2


def test_failed_fetch_is_waited_out_instead_of_retried_on_every_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _serve(
        monkeypatch,
        {LATEST_VERSION_URL: TimeoutError("simulated network failure")},
    )
    with pytest.raises(TimeoutError):
        fetch_latest_version()
    with pytest.raises(ChangelogUnavailable, match="simulated network failure"):
        fetch_latest_version()
    assert len(asked) == 1
    # an explicit refresh always goes to the network
    with pytest.raises(TimeoutError):
        fetch_latest_version(force_refresh=True)
    assert len(asked) == 2


def test_failed_fetch_is_retried_once_the_wait_is_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _serve(
        monkeypatch,
        {LATEST_VERSION_URL: TimeoutError("simulated network failure")},
    )
    with pytest.raises(TimeoutError):
        fetch_latest_version()
    monkeypatch.setattr(changelog_module, "_RETRY_AFTER_SECONDS", 0.0)
    with pytest.raises(TimeoutError):
        fetch_latest_version()
    assert len(asked) == 2


@pytest.mark.parametrize("latest", ["8.0.0", "7.9.0"])
def test_nothing_but_pypi_is_asked_when_the_bundled_notes_reach_the_latest_release(
    monkeypatch: pytest.MonkeyPatch, latest: str
) -> None:
    asked = _serve(monkeypatch, {LATEST_VERSION_URL: _pypi(latest)})
    loaded = load_changelog()
    assert loaded is not None
    assert (loaded.status, loaded.latest_version) == ("current", latest)
    assert [e.version for e in loaded.entries] == ["8.0.0"]
    assert asked == [LATEST_VERSION_URL]


def test_a_newer_releases_notes_are_fetched_once_and_saved(
    monkeypatch: pytest.MonkeyPatch, isolated_changelog_state: Path
) -> None:
    asked = _serve(
        monkeypatch, {LATEST_VERSION_URL: _pypi("9.0.0"), NOTES_URL: NEWER_TEXT}
    )
    for _ in range(2):
        loaded = load_changelog()
        assert loaded is not None
        assert loaded.status == "current"
        assert [e.version for e in loaded.entries] == ["9.0.0", "8.0.0"]
    assert asked == [LATEST_VERSION_URL, NOTES_URL]
    assert isolated_changelog_state.read_text(encoding="utf-8") == NEWER_TEXT


def test_the_notes_load_when_the_copy_cannot_be_saved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # a file where the folder should be, so the save fails
    blocker = tmp_path / "blocker"
    blocker.write_text("")
    monkeypatch.setattr(
        changelog_module, "CHANGELOG_CACHE_FILE", blocker / "changelog_cache.md"
    )
    _serve(monkeypatch, {LATEST_VERSION_URL: _pypi("9.0.0"), NOTES_URL: NEWER_TEXT})
    loaded = load_changelog()
    assert loaded is not None
    assert loaded.entries[0].version == "9.0.0"


@pytest.mark.parametrize(
    "notes",
    [TimeoutError("simulated network failure"), "<html>captive portal</html>"],
)
def test_the_newer_release_is_announced_when_its_notes_cannot_be_had(
    monkeypatch: pytest.MonkeyPatch,
    isolated_changelog_state: Path,
    notes: str | Exception,
) -> None:
    asked = _serve(monkeypatch, {LATEST_VERSION_URL: _pypi("9.0.0"), NOTES_URL: notes})
    for _ in range(2):
        loaded = load_changelog()
        assert loaded is not None
        assert (loaded.status, loaded.latest_version) == ("notes_unavailable", "9.0.0")
        assert [e.version for e in loaded.entries] == ["8.0.0"]
    assert asked == [LATEST_VERSION_URL, NOTES_URL]
    assert not isolated_changelog_state.exists()


@pytest.mark.parametrize(
    ("saved", "expected"),
    [(NEWER_TEXT, "9.0.0"), ("not a changelog", "8.0.0"), (None, "8.0.0")],
)
def test_without_pypi_the_newer_of_the_saved_and_bundled_copies_is_used(
    monkeypatch: pytest.MonkeyPatch,
    isolated_changelog_state: Path,
    saved: str | None,
    expected: str,
) -> None:
    if saved is not None:
        isolated_changelog_state.write_text(saved, encoding="utf-8")
    _serve(monkeypatch, {LATEST_VERSION_URL: TimeoutError("simulated")})
    loaded = load_changelog()
    assert loaded is not None
    assert (loaded.status, loaded.latest_version) == ("unchecked", expected)
    assert loaded.entries[0].version == expected


@pytest.mark.parametrize("page", ["<html>captive portal</html>", _pypi("")])
def test_a_page_that_names_no_version_is_a_failure(
    monkeypatch: pytest.MonkeyPatch, page: str
) -> None:
    _serve(monkeypatch, {LATEST_VERSION_URL: page})
    loaded = load_changelog()
    assert loaded is not None
    assert loaded.status == "unchecked"


def test_load_changelog_is_none_when_nothing_has_an_entry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        changelog_module, "BUNDLED_CHANGELOG_FILE", tmp_path / "missing.md"
    )
    _serve(monkeypatch, {LATEST_VERSION_URL: TimeoutError("simulated")})
    assert load_changelog() is None


def test_load_changelog_logs_a_network_failure_as_one_line_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    reason = ssl.SSLCertVerificationError("certificate verify failed")
    _serve(monkeypatch, {LATEST_VERSION_URL: urllib.error.URLError(reason)})
    with caplog.at_level(logging.DEBUG, logger=changelog_module.logger.name):
        load_changelog()
        load_changelog()
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert warnings[0].exc_info is None
    assert "certificate verify failed" in warnings[0].getMessage()


def test_load_changelog_keeps_the_traceback_for_a_parse_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _serve(monkeypatch, {LATEST_VERSION_URL: "no json"})
    with caplog.at_level(logging.DEBUG, logger=changelog_module.logger.name):
        load_changelog()
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert warnings[0].exc_info is not None


def _cert_error() -> urllib.error.URLError:
    return urllib.error.URLError(
        ssl.SSLCertVerificationError("certificate verify failed")
    )


def test_fetch_retries_with_certifi_when_the_certificate_does_not_verify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    certifi_context = ssl.create_default_context()
    contexts: list[ssl.SSLContext | None] = []

    def _read(url: str, context: ssl.SSLContext | None) -> str:
        contexts.append(context)
        if context is None:
            raise _cert_error()
        return NEWER_TEXT

    monkeypatch.setattr(changelog_module, "_read_url", _read)
    monkeypatch.setattr(changelog_module, "_certifi_context", lambda: certifi_context)
    assert changelog_module._fetch_remote_text(NOTES_URL) == NEWER_TEXT
    assert contexts == [None, certifi_context]


def test_fetch_raises_the_certificate_error_when_certifi_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _read(url: str, context: ssl.SSLContext | None) -> str:
        raise _cert_error()

    monkeypatch.setattr(changelog_module, "_read_url", _read)
    monkeypatch.setattr(changelog_module, "_certifi_context", lambda: None)
    with pytest.raises(urllib.error.URLError):
        changelog_module._fetch_remote_text(NOTES_URL)


def test_fetch_does_not_retry_other_network_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contexts: list[ssl.SSLContext | None] = []

    def _read(url: str, context: ssl.SSLContext | None) -> str:
        contexts.append(context)
        raise urllib.error.URLError(OSError("network is unreachable"))

    monkeypatch.setattr(changelog_module, "_read_url", _read)
    monkeypatch.setattr(
        changelog_module, "_certifi_context", lambda: ssl.create_default_context()
    )
    with pytest.raises(urllib.error.URLError):
        changelog_module._fetch_remote_text(NOTES_URL)
    assert contexts == [None]


def test_certifi_context_loads_the_certifi_bundle() -> None:
    pytest.importorskip("certifi")
    context = changelog_module._certifi_context()
    assert context is not None
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.cert_store_stats()["x509_ca"] > 0
