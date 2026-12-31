# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Python function `PlotConfig.to_trendify_script` writes, which draws a Dojo plot as Trendify records: what it is, that it runs on a telemetry frame, and that it gives the numbers the Dojo's data route does."""

import ast
import inspect
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args

import mujoco
import mujoco_mojo as mojo
import numpy as np
import polars as pl
import pytest
import trendify
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.mathtext import MathTextParser
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mujoco_mojo.mj_state import MjState
from mujoco_mojo.stochas import DistributionDict, NamedValueDict
from mujoco_mojo.utils.post_processing import TrialData
from mujoco_mojo.runtime.signal_manager import SignalManager
from mujoco_mojo.utils import filters as filters_module
from mujoco_mojo.utils.column import Column
from mujoco_mojo.utils.dataframe import MojoDataFrame
from mujoco_mojo.utils.defaults import TIME_COLUMN_NAME
from mujoco_mojo.utils.layers.dojo import shared
from mujoco_mojo.utils.layers.dojo.plot_config import (
    DashStyle,
    MarkerSymbol,
    PlotConfig,
)
from mujoco_mojo.utils.layers.dojo.routers import mosaic
from mujoco_mojo.utils.signal_metadata import ColumnMetadata, TransformType

COLUMN = Column(
    category="Custom",
    subgroups=("probe",),
    attr="reach",
    metadata=ColumnMetadata(unit="inch"),
)
SIGNAL = str(COLUMN)


def signal(**overrides: Any) -> dict[str, Any]:
    """One y-axis signal as the Dojo's page sends it."""
    return {
        "label": "",
        "color": "#0ea5e9",
        "width": 3,
        "opacity": 1,
        "filters": [],
        "dash": "solid",
        "marker": "none",
        **overrides,
    }


def plot(
    signals: dict[str, dict[str, Any]] | None = None, **overrides: Any
) -> PlotConfig:
    """A plot of `SIGNAL` against time unless other signals are given."""
    return PlotConfig.model_validate(
        {
            "xAxis": {"col": "time", "filters": []},
            "yAxes": {SIGNAL: signal()} if signals is None else signals,
            **overrides,
        }
    )


def snippet_function(
    config: PlotConfig,
) -> Callable[..., list[trendify.Record]]:
    """The function the snippet defines, from running it the way a `post_process.py` that pasted it would."""
    namespace: dict[str, Any] = {"mojo": mojo, "trendify": trendify}
    exec(compile(config.to_trendify_script(), "<snippet>", "exec"), namespace)
    (function,) = [v for k, v in namespace.items() if k.endswith("_records")]
    return function


def records_of(
    config: PlotConfig,
    df: pl.DataFrame,
    column_metadata: dict[str, ColumnMetadata] | None = None,
    *,
    once: bool = True,
) -> list[trendify.Record]:
    """What the snippet returns for `df`, with what a plot needs once unless told otherwise."""
    function = snippet_function(config)
    trial = TrialData(
        trial_num=0,
        trial_dir=Path("trial_0"),
        is_first=once,
        df=MojoDataFrame.from_pl(df),
        column_metadata=column_metadata or {},
        named_values=NamedValueDict[Any](),
        requirements=[],
        metrics=[],
        status=None,
        distributions=DistributionDict(),
        job=None,
    )
    return function(trial)


def marker_of(trace: trendify.Trace2D) -> trendify.Marker:
    assert trace.marker is not None
    return trace.marker


def traces(records: list[trendify.Record]) -> list[trendify.Trace2D]:
    return [r for r in records if isinstance(r, trendify.Trace2D)]


def format_of(records: list[trendify.Record]) -> trendify.Format2D:
    (fmt,) = [r for r in records if isinstance(r, trendify.Format2D)]
    return fmt


def reach_frame() -> pl.DataFrame:
    return pl.DataFrame({TIME_COLUMN_NAME: [0.0, 1.0, 2.0], SIGNAL: [1.0, 2.0, 4.0]})


class TestTheSnippet:
    def test_it_is_one_function_with_no_imports(self) -> None:
        source = plot(title="Box motion").to_trendify_script()

        body = ast.parse(source).body
        assert [type(node) for node in body] == [ast.FunctionDef]
        assert "import" not in source

    @pytest.mark.parametrize(
        ("title", "name"),
        [
            ("Box motion", "box_motion_records"),
            ("", "plot_records"),
            ("3D path", "plot_3d_path_records"),
        ],
    )
    def test_it_is_named_for_the_plot(self, title: str, name: str) -> None:
        source = plot(title=title).to_trendify_script()

        assert f"def {name}(" in source

    def test_many_can_be_pasted_into_one_file(self) -> None:
        sources = [plot(title=t).to_trendify_script() for t in ("First", "Second")]
        namespace: dict[str, Any] = {"mojo": mojo, "trendify": trendify}

        exec(compile("\n".join(sources), "<file>", "exec"), namespace)

        assert {"first_records", "second_records"} <= set(namespace)

    def test_a_title_cannot_break_out_of_its_docstring(self) -> None:
        title = 'He said """hi"""\nand \\ left'

        ast.parse(plot(title=title).to_trendify_script())

    def test_every_filter_it_names_is_reached_through_mojo(self) -> None:
        classes = get_args(get_args(filters_module.AnyFilter)[0])

        assert classes
        assert all(hasattr(mojo.utils.filters, c.__name__) for c in classes)

    def test_every_marker_and_dash_has_a_matplotlib_equivalent(self) -> None:
        for marker in MarkerSymbol:
            MarkerStyle(marker.matplotlib_symbol)
        for dash in DashStyle:
            Line2D([], [], linestyle=dash.matplotlib_linestyle)

    def test_a_marker_trendifys_viewer_knows_comes_back_as_the_dojos(self) -> None:
        """Trendify turns a matplotlib marker back into plotly's name for its viewer, which draws a circle for one it does not know."""
        known = {
            trendify.Marker(symbol=symbol).plotly_symbol for symbol in "o^v<>sp*h+xD"
        }

        for dojo in MarkerSymbol:
            if dojo.value in known:
                marker = trendify.Marker(symbol=dojo.matplotlib_symbol)
                assert marker.plotly_symbol == dojo.value


class TestItsParameters:
    @pytest.mark.parametrize(
        "overrides",
        [{}, {"displayUnitSystem": "si"}, {"refFrame": ["B/quat", "B/xpos"]}],
    )
    def test_every_plot_takes_the_trial_alone(self, overrides: dict[str, Any]) -> None:
        """Whatever the plot reads, so every function pasted into a file is called alike."""
        parameters = inspect.signature(snippet_function(plot(**overrides))).parameters

        assert list(parameters) == ["trial"]

    @pytest.mark.parametrize(
        ("overrides", "df_read", "metadata_read"),
        [
            ({}, True, False),
            ({"displayUnitSystem": "si"}, True, True),
            ({"yAxes": {}}, False, False),
        ],
    )
    def test_the_trial_is_unpacked_only_as_far_as_the_plot_reads_it(
        self, overrides: dict[str, Any], df_read: bool, metadata_read: bool
    ) -> None:
        source = plot(**overrides).to_trendify_script()

        assert ("df = trial.df" in source) is df_read
        assert ("column_metadata = trial.column_metadata" in source) is metadata_read
        assert "once" not in source


class TestTheRecords:
    def test_a_signal_is_a_trace_of_its_column_against_time(self) -> None:
        config = plot({SIGNAL: signal(label="Reach", width=2, opacity=0.5)})

        (trace,) = traces(records_of(config, reach_frame()))

        assert list(trace.x) == [0.0, 1.0, 2.0]
        assert list(trace.y) == [1.0, 2.0, 4.0]
        assert (trace.pen.label, trace.pen.color) == ("Reach", "#0ea5e9")
        assert (trace.pen.size, trace.pen.alpha) == (2, 0.5)

    def test_a_signal_with_no_label_is_named_by_its_column(self) -> None:
        (trace,) = traces(records_of(plot(), reach_frame()))

        assert trace.pen.label == SIGNAL

    @pytest.mark.parametrize(
        ("over", "equal"),
        [
            ({"equalAspect": True}, True),
            ({}, False),
            ({"equalAspect": True, "yScale": "log", "yLogBase": 10}, False),
            ({"equalAspect": True, "plotType": "polar"}, False),
        ],
        ids=["asked for", "not asked for", "scales differ", "polar"],
    )
    def test_equal_axes_follow_the_plot(
        self, over: dict[str, Any], equal: bool
    ) -> None:
        assert format_of(records_of(plot(**over), reach_frame())).equal_aspect is equal

    def test_the_axes_are_formatted_from_the_plot(self) -> None:
        config = plot(
            title="Reach",
            xAxisTitle="Time (s)",
            yAxisTitle="Reach",
            rangeX=[0, 5],
            rangeY=[None, 9],
            yScale="log",
            yLogBase=10,
        )

        fmt = format_of(records_of(config, reach_frame()))

        assert fmt.title_ax == "Reach"
        assert (fmt.label_x, fmt.label_y) == ("Time (s)", "Reach")
        assert (fmt.lim_x, fmt.lim_y) == ((0.0, 5.0), (None, 9.0))
        assert (fmt.scale_x, fmt.scale_y) == (
            trendify.AxisScale.LINEAR,
            trendify.AxisScale.LOG,
        )

    def test_math_in_a_title_is_a_raw_string_matplotlib_can_draw(self) -> None:
        # the way the page writes a unit it fills into a blank title
        label = r"Energy ($\mathrm{kg{\cdot}pound\_force{\cdot}m^{2}/s^{-2}}$)"
        config = plot(yAxisTitle=label)

        assert f'label_y=r"{label}"' in config.to_trendify_script()
        assert format_of(records_of(config, reach_frame())).label_y == label
        MathTextParser("path").parse(label)

    def test_the_grid_and_the_legend_follow_the_plot(self) -> None:
        shown = format_of(records_of(plot(grid="all"), reach_frame()))
        bare = format_of(
            records_of(plot(grid="none", legendPos="hidden"), reach_frame())
        )

        assert shown.grid is not None
        assert shown.grid.minor.show
        assert bare.grid is None
        assert bare.legend is not None
        assert not bare.legend.visible

    def test_the_x_axis_is_labeled_by_its_column_when_it_has_no_title(self) -> None:
        assert format_of(records_of(plot(), reach_frame())).label_x == TIME_COLUMN_NAME

    def test_a_filter_is_applied_and_a_switched_off_one_is_not(self) -> None:
        config = plot(
            {
                SIGNAL: signal(
                    filters=[
                        {"type": "scale", "factor": 10.0, "offset": 0.0},
                        {"type": "scale", "factor": 100.0, "enabled": False},
                    ]
                )
            }
        )

        (trace,) = traces(records_of(config, reach_frame()))

        assert list(trace.y) == [10.0, 20.0, 40.0]

    def test_the_x_axis_filters_apply_to_time_too(self) -> None:
        config = plot(
            xAxis={"col": "time", "filters": [{"type": "scale", "factor": 1000.0}]}
        )

        (trace,) = traces(records_of(config, reach_frame()))

        assert list(trace.x) == [0.0, 1000.0, 2000.0]

    def test_markers_follow_the_line_mode_and_the_signals_marker(self) -> None:
        both = traces(
            records_of(plot({SIGNAL: signal(marker="circle")}), reach_frame())
        )
        only = traces(
            records_of(
                plot({SIGNAL: signal(marker="square")}, lineMode="markers"),
                reach_frame(),
            )
        )
        plain = traces(records_of(plot(), reach_frame()))

        assert (both[0].pen.linestyle, marker_of(both[0]).symbol) == ("-", "o")
        assert (only[0].pen.linestyle, marker_of(only[0]).symbol) == (None, "s")
        assert plain[0].marker is None

    def test_a_signal_the_dojo_draws_nothing_for_is_left_out(self) -> None:
        config = plot({SIGNAL: signal(marker="none")}, lineMode="markers")

        assert not traces(records_of(config, reach_frame()))

    def test_lines_across_the_plot_are_two_wide_and_named_in_the_legend(self) -> None:
        config = plot(
            shapes=[
                {"type": "vline", "x0": 1.0, "color": "#ff0000", "label": "gate"},
                {"type": "hline", "y0": 3.0, "color": "#00ff00", "dash": "dash"},
            ]
        )

        vline, hline = [
            r
            for r in records_of(config, reach_frame())
            if isinstance(r, trendify.AxLine)
        ]

        assert (vline.orientation, vline.value) == (
            trendify.LineOrientation.VERTICAL,
            1.0,
        )
        assert (vline.pen.label, vline.pen.size) == ("gate", 2.0)
        assert (hline.orientation, hline.value) == (
            trendify.LineOrientation.HORIZONTAL,
            3.0,
        )
        assert hline.pen.linestyle == "--"

    def test_a_rectangle_is_tinted_behind_the_signals_with_its_label_in_its_corner(
        self,
    ) -> None:
        config = plot(
            shapes=[
                {
                    "type": "rect",
                    "x0": 0,
                    "x1": 1,
                    "y0": 2,
                    "y1": 3,
                    "color": "#0000ff",
                    "label": "window",
                }
            ]
        )

        records = records_of(config, reach_frame())

        (shape,) = [r for r in records if isinstance(r, trendify.Shape2D)]
        assert shape.shape == trendify.Rectangle(x0=0, x1=1, y0=2, y1=3)
        assert shape.fill is not None
        assert shape.fill.color == "#0000ff26"
        assert shape.pen.zorder < traces(records)[0].pen.zorder
        assert shape.pen.label is None
        (label,) = [r for r in records if isinstance(r, trendify.Annotation2D)]
        assert (label.x, label.y, label.text, label.ha) == (0, 3, "window", "left")

    def test_a_note_is_text_above_its_point_with_an_arrow(self) -> None:
        config = plot(annotations=[{"x": 1, "y": 2, "text": "peak<br/>value"}])

        (note,) = [
            r
            for r in records_of(config, reach_frame())
            if isinstance(r, trendify.Annotation2D)
        ]

        assert (note.x, note.y, note.text) == (1.0, 2.0, "peak\nvalue")
        assert note.arrow
        assert note.offset[1] > 0

    @pytest.mark.parametrize("interp", ["spline", "hv", "vh", "hvh", "vhv"])
    def test_a_signal_takes_the_plots_line_shape(self, interp: str) -> None:
        (trace,) = traces(records_of(plot(interp=interp), reach_frame()))

        assert trace.interp == trendify.InterpMode(interp)

    def test_straight_lines_say_nothing_about_their_shape(self) -> None:
        assert "interp=" not in plot().to_trendify_script()

    def test_a_polar_plot_reads_x_as_degrees_and_has_no_fixed_ranges(self) -> None:
        config = plot(plotType="polar", rangeX=[0, 90], yScale="log", yLogBase=2)

        fmt = format_of(records_of(config, reach_frame()))

        assert fmt.plot_type == trendify.PlotType.POLAR
        assert fmt.angle_unit == trendify.AngleUnit.DEGREES
        assert fmt.lim_x == (None, None)
        assert fmt.scale_y == trendify.AxisScale.LINEAR
        assert "not reproduced" not in config.to_trendify_script()

    def test_only_the_trial_that_adds_them_gives_the_format_lines_shapes_and_notes(
        self,
    ) -> None:
        """A job plots every trial, and a rectangle drawn by each of them would stack up solid."""
        config = plot(
            shapes=[
                {"type": "vline", "x0": 1.0, "color": "#ff0000"},
                {
                    "type": "rect",
                    "x0": 0,
                    "x1": 1,
                    "y0": 2,
                    "y1": 3,
                    "color": "#0000ff",
                },
            ],
            annotations=[{"x": 1, "y": 2, "text": "peak"}],
        )

        first = records_of(config, reach_frame())
        later = records_of(config, reach_frame(), once=False)

        assert {type(r) for r in first} == {
            trendify.Trace2D,
            trendify.Format2D,
            trendify.AxLine,
            trendify.Shape2D,
            trendify.Annotation2D,
        }
        assert [type(r) for r in later] == [trendify.Trace2D]

    def test_a_plot_with_no_signals_is_only_what_one_trial_adds(self) -> None:
        records = records_of(plot({}), reach_frame(), once=False)

        assert records == []

    def test_every_record_has_the_same_tag(self) -> None:
        records = records_of(plot(title="Reach"), reach_frame())

        assert {tuple(r.tags) for r in records} == {("reach",)}

    def test_what_trendify_cannot_draw_is_said_in_a_comment(self) -> None:
        source = plot(
            {"Lab/speed:out": signal()}, xScale="log", xLogBase=2
        ).to_trendify_script()

        assert "# not reproduced: the base 2 logarithm of the x-axis" in source
        assert "# not reproduced: `Lab/speed:out`" in source


def quarter_turn_frame() -> pl.DataFrame:
    """A body a quarter turn about z from the world, a velocity along the world's x, and a point one step from the body."""
    quarter = float(np.sin(np.pi / 4))
    return pl.DataFrame(
        {
            TIME_COLUMN_NAME: [0.0, 1.0],
            "B/quat:x": [0.0, 0.0],
            "B/quat:y": [0.0, 0.0],
            "B/quat:z": [quarter, quarter],
            "B/quat:w": [quarter, quarter],
            "B/xpos:x": [5.0, 5.0],
            "B/xpos:y": [2.0, 2.0],
            "B/xpos:z": [0.0, 0.0],
            "V/vel:x": [1.0, 1.0],
            "V/vel:y": [0.0, 0.0],
            "V/vel:z": [0.0, 0.0],
            "V/pos:x": [6.0, 6.0],
            "V/pos:y": [2.0, 2.0],
            "V/pos:z": [0.0, 0.0],
        }
    )


FRAME_METADATA = {
    "V/vel:x": ColumnMetadata(transform_type=TransformType.VECTOR),
    "V/vel:y": ColumnMetadata(transform_type=TransformType.VECTOR),
    "V/vel:z": ColumnMetadata(transform_type=TransformType.VECTOR),
    "V/pos:x": ColumnMetadata(transform_type=TransformType.POINT),
    "V/pos:y": ColumnMetadata(transform_type=TransformType.POINT),
    "V/pos:z": ColumnMetadata(transform_type=TransformType.POINT),
}

VELOCITY = {c: signal() for c in ("V/vel:x", "V/vel:y", "V/vel:z")}
POSITION = {c: signal() for c in ("V/pos:x", "V/pos:y", "V/pos:z")}


class TestAReferenceFrame:
    def test_a_vector_is_rotated_into_it_and_a_position_moved_to_its_origin(
        self,
    ) -> None:
        frame = ["B/quat", "B/xpos"]
        df = quarter_turn_frame()

        moved = traces(records_of(plot(POSITION, refFrame=frame), df, FRAME_METADATA))
        turned = traces(records_of(plot(VELOCITY, refFrame=frame), df, FRAME_METADATA))

        # the world's +x is the body's -y, and (6, 2) is one step from the body at (5, 2)
        assert [t.y[0] for t in turned] == pytest.approx([0.0, -1.0, 0.0])
        assert [t.y[0] for t in moved] == pytest.approx([0.0, -1.0, 0.0])

    def test_the_rotation_is_in_the_stack_once_whether_or_not_the_page_put_it_there(
        self,
    ) -> None:
        # a stack that already has the rotation, as the page sends it
        rotation = {
            "type": "rotation",
            "quatCol": "B/quat",
            "originCol": "B/xpos",
            "invert": True,
        }
        own = {c: signal(filters=[rotation]) for c in VELOCITY}
        df = quarter_turn_frame()

        given = traces(
            records_of(plot(own, refFrame=["B/quat", "B/xpos"]), df, FRAME_METADATA)
        )
        added = traces(
            records_of(
                plot(VELOCITY, refFrame=["B/quat", "B/xpos"]), df, FRAME_METADATA
            )
        )

        assert [list(t.y) for t in given] == [list(t.y) for t in added]

    def test_a_frame_with_only_a_quaternion_only_rotates(
        self,
    ) -> None:
        turned = traces(
            records_of(plot(POSITION, refFrame=["B/quat", None]), quarter_turn_frame())
        )

        # (6, 2) turned by the quarter turn about the world's origin
        assert [t.y[0] for t in turned] == pytest.approx([2.0, -6.0, 0.0])

    def test_the_frame_is_one_variable_shared_by_the_signals(self) -> None:
        source = plot(VELOCITY, refFrame=["B/quat", "B/xpos"]).to_trendify_script()

        assert source.count("RotationFilter(") == 1
        assert source.count("[frame]") == 3

    def test_a_rotation_the_page_already_put_in_each_stack_is_the_same_variable(
        self,
    ) -> None:
        rotation = {
            "type": "rotation",
            "quatCol": "B/quat",
            "originCol": "B/xpos",
            "invert": True,
        }
        own = {c: signal(filters=[rotation]) for c in VELOCITY}

        source = plot(own, refFrame=["B/quat", "B/xpos"]).to_trendify_script()

        assert source.count("RotationFilter(") == 1
        assert source.count("[frame]") == 3


class TestUnits:
    def test_the_display_unit_system_converts_the_values(self) -> None:
        df = reach_frame()
        meta = {SIGNAL: ColumnMetadata(unit="inch")}

        (trace,) = traces(records_of(plot(displayUnitSystem="si"), df, meta))

        assert list(trace.y) == pytest.approx([0.0254, 0.0508, 0.1016])


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """A client for the mosaic router, with a job whose one trial recorded `SIGNAL` at three times."""
    trial = tmp_path / "trials" / "trial_0"
    trial.mkdir(parents=True)
    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    state = MjState(model, mujoco.MjData(model))
    manager = SignalManager(export_path=trial / SignalManager.default_output_name())
    values = iter([1.0, 2.0, 4.0, 3.0])

    def sample(_: MjState) -> None:
        manager.post(next(values), COLUMN)

    manager.register_sampler(sample)
    for _ in range(4):
        manager.record(state)
    manager.close()

    monkeypatch.setattr(shared, "CURRENT_JOB", SimpleNamespace(workdir=tmp_path))
    lab = tmp_path / "lab"
    lab.mkdir()
    monkeypatch.setattr(mosaic, "_get_lab_dir", lambda: lab)
    app = FastAPI()
    app.include_router(mosaic.router, prefix="/mosaic")
    return TestClient(app)


def test_the_snippet_draws_the_numbers_the_dojo_shows(
    client: TestClient, tmp_path: Path
) -> None:
    """The same plot, a unit system and a stack of filters on a recorded trial, comes out the same from the Dojo's data route and from the snippet."""
    stack = [
        {"type": "scale", "factor": 3.0, "offset": 1.0},
        {"type": "low_pass", "alpha": 0.5},
    ]
    config = plot({SIGNAL: signal(filters=stack)}, displayUnitSystem="si")
    path = tmp_path / "trials" / "trial_0" / SignalManager.default_output_name()

    response = client.get(
        "/mosaic/trial_0/data",
        params={
            "cols": SIGNAL,
            "filters": json.dumps({SIGNAL: stack}),
            "display_unit_system": "si",
        },
    )
    assert response.status_code == 200, response.text
    shown = response.json()["data"][SIGNAL]

    df = MojoDataFrame.read_parquet(path)
    (trace,) = traces(records_of(config, df, MojoDataFrame.read_column_metadata(path)))

    assert list(trace.y) == pytest.approx(shown)


@pytest.fixture
def script_client() -> TestClient:
    app = FastAPI()
    app.include_router(mosaic.router, prefix="/mosaic")
    return TestClient(app)


class TestTheRoute:
    def test_it_returns_the_snippet_for_the_config_the_page_sends(
        self, script_client: TestClient
    ) -> None:
        config = plot(title="Reach")

        response = script_client.post(
            "/mosaic/api/plot-config/trendify-script",
            content=config.model_dump_json(),
            headers={"content-type": "application/json"},
        )

        assert response.status_code == 200
        assert response.json() == {"script": config.to_trendify_script()}

    def test_a_config_that_is_not_valid_is_refused(
        self, script_client: TestClient
    ) -> None:
        response = script_client.post(
            "/mosaic/api/plot-config/trendify-script", json={"grid": "sideways"}
        )

        assert response.status_code == 422

    def test_a_failure_is_the_detail_of_the_error(
        self, script_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(self: PlotConfig, labs: object = None) -> str:
            raise RuntimeError("no template")

        monkeypatch.setattr(PlotConfig, "to_trendify_script", fail)

        response = script_client.post(
            "/mosaic/api/plot-config/trendify-script",
            json=plot().model_dump(mode="json", by_alias=True),
        )

        assert response.status_code == 500
        assert response.json() == {"detail": "RuntimeError: no template"}
