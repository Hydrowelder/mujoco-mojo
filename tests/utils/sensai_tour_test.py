# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for `sensai/tools/tour.py`, which checks the tour a model asks for against the controls of the page."""

import pytest

from mujoco_mojo.utils.sensai.tools.tour import (
    MAX_STEPS,
    PageControl,
    TourStep,
    describe_controls,
    resolve_steps,
    with_settings,
)

CONTROLS = [
    PageControl(name="Manage Notes", area="Plot", shown=True),
    PageControl(name="Add", area="Notes"),
    PageControl(name="Edit", area="Notes"),
    PageControl(name="Edit", area="Shapes"),
    PageControl(name="Settings", area="Header", shown=True),
]


def test_a_control_is_listed_under_its_area_and_marked_when_it_cannot_be_seen() -> None:
    assert describe_controls(CONTROLS[:2]) == (
        "Plot > Manage Notes\nNotes > Add  (not showing yet)"
    )


def test_steps_name_controls_by_key_or_by_a_name_only_one_has() -> None:
    steps = resolve_steps(
        CONTROLS,
        ["plot > manage notes", "Add", "Notes > Edit  (not showing yet)"],
        ["Open.", " Add. ", "Edit."],
    )

    assert steps == [
        TourStep(name="Manage Notes", area="Plot", say="Open."),
        TourStep(name="Add", area="Notes", say="Add."),
        TourStep(name="Edit", area="Notes", say="Edit."),
    ]


def test_a_tour_can_start_with_a_control_the_page_knows_how_to_show() -> None:
    controls = [PageControl(name="Add", area="Notes", opener="Manage Notes")]

    assert resolve_steps(controls, ["Add"], ["Add."]) == [
        TourStep(name="Add", area="Notes", say="Add.")
    ]


def test_a_page_with_the_settings_button_lists_every_setting() -> None:
    gear = PageControl(name="Settings", area="Header", shown=True)

    controls = with_settings([gear])

    assert (
        "Settings > visualization.trace_line  (Trace Line Color, not showing yet)"
        in describe_controls(controls)
    )
    assert not any(c.name == "dojo.password" for c in controls)
    # a name the browser would cut short could not be found again
    assert max(len(c.name) for c in controls) <= 60
    assert with_settings([]) == []


def test_a_tour_to_a_setting_opens_its_section_first() -> None:
    controls = with_settings([PageControl(name="Settings", area="Header", shown=True)])

    steps = resolve_steps(
        controls, ["visualization.trace_line  (Trace Line Color)"], ["Pick a color."]
    )

    assert steps == [
        TourStep(
            name="Visualization",
            area="Settings",
            say="Open the Visualization section.",
        ),
        TourStep(name="visualization.trace_line", area="Settings", say="Pick a color."),
    ]


ALIKE = [
    PageControl(name="Trial", area="Failed Trials", shown=True, kind="trial"),
    PageControl(name="Delete", area="Lab", shown=True, kind="node"),
    PageControl(
        name="Reset", area="Plot", shown=True, kind="setting", ids=("grid", "hover")
    ),
    PageControl(name="Keep [all]", area="Plot", shown=True),
]


@pytest.mark.parametrize(
    ("written", "name", "item"),
    [
        ("Failed Trials > Trial [7]", "Trial", "7"),
        ("Failed Trials > Trial [trial_07]", "Trial", "7"),
        ("Lab > Delete [3]", "Delete", "n3"),
        ("Lab > Delete [n3]", "Delete", "n3"),
        ("Plot > Reset [hover]", "Reset", "hover"),
        ("Plot > Reset", "Reset", ""),
        ("Plot > Keep [all]", "Keep [all]", ""),
    ],
)
def test_a_step_says_which_of_several_controls_alike_is_meant(
    written: str, name: str, item: str
) -> None:
    step = resolve_steps(ALIKE, [written], ["Press it."])[0]

    assert (step.name, step.id) == (name, item)


def test_a_control_with_entries_takes_the_words_on_one() -> None:
    video = PageControl(name="Choose video", area="Animation", shown=True, entries=True)

    step = resolve_steps([video], ["Animation > Choose video [side.mp4]"], ["Pick."])[0]

    assert (step.name, step.id) == ("Choose video", "side.mp4")
    assert describe_controls([video]) == "Animation > Choose video  (has entries)"


def test_the_model_is_told_which_controls_take_an_id() -> None:
    listed = describe_controls(ALIKE).splitlines()

    assert listed[0] == (
        "Failed Trials > Trial  (one for each trial, add the trial's number in square brackets)"
    )
    assert listed[2].endswith("add the setting's name in square brackets: grid, hover)")
    assert listed[3] == "Plot > Keep [all]"


@pytest.mark.parametrize(
    ("written", "reason"),
    [
        ("Failed Trials > Trial", "add the trial's number"),
        ("Failed Trials > Trial [latest]", "add the trial's number"),
        ("Plot > Reset [color]", "write one of grid, hover"),
        ("Plot > Keep [all] [3]", "is a single control"),
    ],
)
def test_an_id_that_does_not_fit_is_refused(written: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        resolve_steps(ALIKE, [written], ["Press it."])


@pytest.mark.parametrize(
    ("names", "explanations", "reason"),
    [
        (["Settings"], [], "one explanation for each control"),
        ([], [], "between 1 and"),
        (["Settings"] * (MAX_STEPS + 1), ["x"] * (MAX_STEPS + 1), "between 1 and"),
        (["Manage Note"], ["x"], 'closest are "Plot > Manage Notes"'),
        (["Settings", "Edit"], ["x", "y"], '"Notes > Edit", "Shapes > Edit"'),
        (["Add"], ["x"], "not showing yet"),
    ],
)
def test_a_tour_that_cannot_be_played_is_refused_with_what_to_fix(
    names: list[str], explanations: list[str], reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        resolve_steps(CONTROLS, names, explanations)
