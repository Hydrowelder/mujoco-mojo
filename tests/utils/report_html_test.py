# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the runtime report as a styled page of its own (`render_report_html`)."""

import re

from mujoco_mojo.meta import DOJO_DIST_DIR
from mujoco_mojo.utils.report_html import render_report_html

REPORT = """# Simulation Campaign Report

> *Report generated at 2026-01-01 00:00:00 UTC*

> [!WARNING]
> **Job incomplete.** This report was written at 42.0% progress.

---

## Requirements

| Requirement   |   Passed | Pass Rate   |
|:--------------|---------:|:------------|
| ✅ goal       |        3 | 100.0%      |

## Failed Trials

**40** trials

<details>
<summary>Show the trials</summary>

`00`, `01`, `02`

</details>

<progress value="1" max="2" style="accent-color: #06b6d4;">50%</progress>
"""


def test_the_page_is_one_file_that_asks_for_nothing_else() -> None:
    page = render_report_html(REPORT)

    assert page.startswith("<!DOCTYPE html>")
    assert "<title>Simulation Campaign Report</title>" in page
    assert "<link" not in page
    assert not re.search(r"<script[^>]*\ssrc=", page)
    assert "url(http" not in page


def test_the_page_carries_the_dojos_stylesheet() -> None:
    page = render_report_html(REPORT)

    assert (DOJO_DIST_DIR / "report.css").read_text(encoding="utf-8") in page
    # and the script that draws the page as the Dojo does, inside it too
    script = (DOJO_DIST_DIR / "report.js").read_text(encoding="utf-8")
    assert f"<script>\n{script}\n</script>\n</body>" in page
    # the tokens the Dojo's pages are drawn with, and the font they use
    assert "--color-accent-500" in page
    assert "Roboto Variable" in page
    assert '<main class="report">' in page


def test_the_page_follows_the_systems_theme() -> None:
    page = render_report_html(REPORT)

    assert "prefers-color-scheme: dark" in page
    assert 'classList.toggle("dark"' in page


def test_a_github_alert_becomes_a_box_of_its_own() -> None:
    page = render_report_html(REPORT)

    assert '<div class="alert alert-warning">' in page
    assert (
        "<strong>Job incomplete.</strong> This report was written at 42.0% progress."
        in page
    )
    assert "[!WARNING]" not in page
    # a plain quote stays a quote
    assert "<blockquote>" in page


def test_a_table_sits_in_a_scrolling_box_and_keeps_its_alignment() -> None:
    page = render_report_html(REPORT)

    assert page.count('<div class="table-wrap card">') == 1
    assert '<th style="text-align:right">Passed</th>' in page
    assert '<td style="text-align:left">✅ goal</td>' in page


def test_the_reports_own_html_passes_through() -> None:
    page = render_report_html(REPORT)

    assert '<details class="card">' in page
    assert "<summary>Show the trials</summary>" in page
    assert '<progress value="1" max="2" style="accent-color: #06b6d4;">' in page
    assert "<code>00</code>, <code>01</code>" in page


def test_a_title_with_markup_is_escaped() -> None:
    page = render_report_html("# <b>Run</b> & more\n")

    assert "<title>&lt;b&gt;Run&lt;/b&gt; &amp; more</title>" in page


def test_a_report_with_no_heading_still_has_a_title() -> None:
    assert "<title>Report</title>" in render_report_html("just text\n")
