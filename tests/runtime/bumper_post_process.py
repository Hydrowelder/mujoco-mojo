"""The records Trendify plots for the bumper job of `monte_carlo_bumper.py`. `bash bumper_post_process.sh` runs `generate_records` on each trial folder and renders the plots."""

from pathlib import Path

import trendify

import mujoco_mojo as mojo


def box_1_energy_records(
    df: mojo.utils.MojoDataFrame,
    column_metadata: dict[str, mojo.utils.ColumnMetadata],
    *,
    once: bool,
) -> trendify.RecordList:
    """Trendify records of the Dojo plot "Box 1 Energy". Its format, lines, shapes and notes come only with `once`, which one trial of a job passes."""
    tags = ["box_1_energy"]
    x = df["time"]
    frame = mojo.utils.filters.RotationFilter(origin_col="Bodies/box1/ang_mom")
    df = df.mojo.with_filter_map(
        {
            "Bodies/box1:ke_trans": [frame],
            "Bodies/box1:ke_rot": [frame],
        },
        column_metadata=column_metadata,
    )
    records: trendify.RecordList = [
        trendify.Trace2D(
            tags=tags,
            x=x.to_numpy(),
            y=df["Bodies/box1:ke_trans"].to_numpy(),
            pen=trendify.Pen(color="#00b8db", size=3.0, label="Bodies/box1:ke_trans"),
        ),
        trendify.Trace2D(
            tags=tags,
            x=x.to_numpy(),
            y=df["Bodies/box1:ke_rot"].to_numpy(),
            pen=trendify.Pen(color="#00bc7d", size=3.0, label="Bodies/box1:ke_rot"),
        ),
    ]
    if once:
        records += [
            trendify.Format2D(
                tags=tags,
                title_ax="Box 1 Energy",
                label_x="time",
                label_y="Energy Value",
                grid=trendify.Grid.from_theme(trendify.GridTheme.MATLAB),
                legend=trendify.Legend(
                    loc=trendify.LegendLocation.UPPER_CENTER,
                    bbox_to_anchor=(0.5, -0.15),
                    ncol=2,
                ),
            ),
            trendify.AxLine(
                tags=tags,
                value=1.276223278920515,
                orientation=trendify.LineOrientation.VERTICAL,
                pen=trendify.Pen(color="#fe9a00", size=2.0, label="vertical line"),
            ),
            trendify.AxLine(
                tags=tags,
                value=695.3969926384658,
                orientation=trendify.LineOrientation.HORIZONTAL,
                pen=trendify.Pen(
                    color="#ff2056",
                    size=2.0,
                    linestyle="--",
                    label="horizontal line",
                ),
            ),
            trendify.Shape2D(
                tags=tags,
                shape=trendify.Rectangle(
                    x0=0.9390673156177811,
                    x1=1.239526031214095,
                    y0=306.38354739481895,
                    y1=459.7173141331907,
                ),
                pen=trendify.Pen(
                    color="#8e51ff",
                    size=1.0,
                    linestyle="-.",
                    zorder=-0.5,
                ),
                fill=trendify.FillStyle(color="#8e51ff26"),
            ),
            trendify.Annotation2D(
                tags=tags,
                x=0.9390673156177811,
                y=459.7173141331907,
                text="rectangle",
                color="#8e51ff",
                font_size=8,
                ha="left",
            ),
            trendify.Annotation2D(
                tags=tags,
                x=0.6859661552121233,
                y=672.1653013037195,
                text="+Z Spring LOC",
                offset=(0, 18),
                arrow=True,
                background_color="white",
            ),
            trendify.Annotation2D(
                tags=tags,
                x=0.8640013262173208,
                y=816.6442835917725,
                text="-Z Spring LOC",
                offset=(0, 18),
                arrow=True,
                background_color="white",
            ),
        ]
    return records


def generate_records(trial_dir: Path) -> trendify.RecordList:
    """Returns one trial's records: its draw of each input, the job's output statistics from the first trial, and its Box 1 energy."""
    records: trendify.RecordList = []
    records.extend(
        mojo.utils.post_processing.input_histograms.generate_records(trial_dir)
    )
    records.extend(
        mojo.utils.post_processing.output_statistics.generate_records(
            trial_dir, renderer=trendify.Vector()
        )
    )

    # a trial that failed before its runtime saved no telemetry
    telemetry = trial_dir / "telemetry.parquet"
    if telemetry.exists():
        records.extend(
            box_1_energy_records(
                mojo.utils.MojoDataFrame.read_parquet(telemetry),
                mojo.utils.MojoDataFrame.read_column_metadata(telemetry),
                once=mojo.utils.post_processing.common.is_first_trial(trial_dir),
            )
        )
    return records
