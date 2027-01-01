# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""SensAI knows which Dojo page a message was sent from, so a question about "this page" can be answered."""

import pytest

from mujoco_mojo.meta import DOCS_SOURCE_DIR
from mujoco_mojo.utils.layers.dojo.routers import sensai as sensai_router
from mujoco_mojo.utils.sensai.agents import chat
from mujoco_mojo.utils.sensai.deps import SensAIDeps
from mujoco_mojo.utils.sensai.pages import DOJO_PAGES, page_note


def deps_on(page: str | None) -> SensAIDeps:
    return SensAIDeps(
        job_status=None,
        column_manifest={
            "all": [],
            "rotatable_vectors": [],
            "available_quats": [],
            "column_metadata": {},
        },
        current_plot_config=None,
        page=page,
    )


@pytest.mark.parametrize("key", sorted(DOJO_PAGES))
def test_every_guide_of_a_page_ships_with_the_docs(key: str) -> None:
    for guide in DOJO_PAGES[key].guides:
        assert (DOCS_SOURCE_DIR / "docs" / guide).is_file(), guide


@pytest.mark.parametrize("key", sorted(DOJO_PAGES))
def test_the_note_names_the_page_and_where_to_read_about_it(key: str) -> None:
    note = page_note(key)

    assert note is not None
    assert DOJO_PAGES[key].title in note
    assert DOJO_PAGES[key].guides[0] in note
    assert "docs agent" in note


@pytest.mark.parametrize("key", [None, "", "settings", "Monitor"])
def test_a_page_the_dojo_does_not_have_gets_no_note(key: str | None) -> None:
    assert page_note(key) is None


def test_the_dashboard_state_says_which_page_the_user_is_on() -> None:
    block = sensai_router._build_context_block(deps_on("trial_viewer"))

    assert "Dojo's Trial Viewer page" in block
    assert "user-guides/features/dojo/trial-details.md" in block


def test_a_message_that_did_not_say_has_no_page_line() -> None:
    assert "page" not in sensai_router._build_context_block(deps_on(None))


def test_the_chat_request_takes_a_page() -> None:
    plain = {"chat_id": "t1", "message": "hi"}
    body = sensai_router.ChatRequest.model_validate({**plain, "page": "mosaic"})

    assert body.page == "mosaic"
    assert sensai_router.ChatRequest.model_validate(plain).page is None


def test_the_chat_agent_is_told_to_ask_the_docs_about_the_page() -> None:
    assert "this page" in chat._DOCS_ROUTING
    assert "ask_docs_agent" in chat._DOCS_ROUTING
