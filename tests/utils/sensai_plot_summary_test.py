# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for how the plots open in the trial viewer are described to the lab agent (`sensai/tools/plot_summary.py`)."""

from mujoco_mojo.utils.layers.dojo.plot_config import PlotConfig
from mujoco_mojo.utils.sensai.tools.plot_summary import (
    MAX_OTHER_PLOTS,
    describe_plot,
    describe_plots,
    parse_plots,
)


def plot(title: str = "", **signals: list[dict[str, object]]) -> PlotConfig:
    return PlotConfig.model_validate(
        {
            "title": title,
            "yAxes": {
                name: {"color": "#00bc7d", "filters": filters}
                for name, filters in signals.items()
            },
        }
    )


def test_a_signal_is_listed_with_its_filters_in_order_and_only_their_changed_settings() -> (
    None
):
    config = plot(
        "Speed",
        speed=[
            {"type": "low_pass", "alpha": 0.2},
            {"type": "derivative"},
        ],
        raw=[],
    )

    assert describe_plot(config).splitlines() == [
        'Plot "Speed"',
        "x axis: time",
        "- speed, filtered by low_pass(alpha=0.2) then derivative()",
        "- raw",
    ]


def test_the_x_axis_filters_are_listed_too() -> None:
    config = PlotConfig.model_validate(
        {"xAxis": {"col": "time", "filters": [{"type": "scale", "factor": 2}]}}
    )

    assert describe_plot(config).splitlines()[:2] == [
        "Plot",
        "x axis: time, filtered by scale(factor=2.0)",
    ]


def test_a_plot_with_no_signals_says_so() -> None:
    assert describe_plot(PlotConfig()).endswith("no signals plotted")


def test_the_plot_showing_is_told_apart_from_the_others() -> None:
    text = describe_plots(plot("Now", a=[]), [plot("Other", b=[])])

    assert text.startswith('The plot showing now:\nPlot "Now"')
    assert '\n\nThe other open plots:\nPlot "Other"' in text


def test_no_plots_is_no_text() -> None:
    assert describe_plots(None, []) == ""


def test_only_a_few_other_plots_are_described() -> None:
    others = [plot(f"p{i}", a=[]) for i in range(MAX_OTHER_PLOTS + 3)]

    text = describe_plots(None, others)

    assert text.count("Plot ") == MAX_OTHER_PLOTS


def test_something_that_is_not_a_plot_is_left_out() -> None:
    parsed = parse_plots([{"title": "Fine"}, {"yAxes": "nonsense"}, 5, None])

    assert [p.title for p in parsed] == ["Fine"]
