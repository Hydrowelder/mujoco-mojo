# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The templates' HTML comments are not sent with the Dojo's pages."""

from fastapi.testclient import TestClient

from mujoco_mojo.utils.layers.dojo import shared
from mujoco_mojo.utils.layers.dojo.main import dojo_app


def _render(source: str, **context: str) -> str:
    return shared.templates.env.from_string(source).render(**context)


def test_a_comment_is_left_out_and_its_lines_kept() -> None:
    assert _render("a\n<!-- one\ntwo -->\nb") == "a\n\n\nb"


def test_a_comment_opened_inside_a_jinja_comment_starts_nothing() -> None:
    assert _render("{# write <!-- to start one #}<p>kept</p><!-- gone -->") == (
        "<p>kept</p>"
    )


def test_what_is_filled_into_a_page_is_not_touched() -> None:
    assert _render("{{ text|safe }}", text="<!-- data -->") == "<!-- data -->"


def test_a_page_is_sent_without_comments() -> None:
    response = TestClient(dojo_app).get("/")

    assert response.status_code == 200
    assert "<!--" not in response.text
