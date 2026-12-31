# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Type-checked source for the code in the "Copying a lab as a script" section of `docs/user-guides/features/dojo/signal-lab.md`.

The function is what the Lab's **Copy script** button writes for a lab named `box1-speed` that low-passes the x position of `box1` at 8 Hz and differentiates it, with the speed's unit set on its Signal Out. The rest runs it on a made-up trial, as a `post_process.py` would on a trial's telemetry.
"""

from __future__ import annotations

import numpy as np
import polars as pl

import mujoco_mojo as mojo


# --8<-- [start:function]
def box1_speed_signals(
    df: mojo.utils.MojoDataFrame,
    column_metadata: dict[str, mojo.utils.ColumnMetadata],
) -> tuple[mojo.utils.MojoDataFrame, dict[str, mojo.utils.ColumnMetadata]]:
    """The signals of the Signal Lab `box1-speed`, added to `df` as `Lab/box1-speed/<label>`."""
    signal_in_1 = df["Bodies/box1/xpos:x"].cast(float)
    frequency_filter_2 = mojo.utils.filters.FrequencyFilter(cutoff=8.0).filtered(
        signal_in_1, df
    )
    derivative_3 = mojo.utils.filters.calculus.derivative(
        frequency_filter_2,
        time=df["time"],
    )
    df = df.with_columns(
        derivative_3.alias("Lab/box1-speed/speed"),
    )
    column_metadata = {
        **column_metadata,
        "Lab/box1-speed/speed": mojo.utils.ColumnMetadata.validated(
            {"unit": "meter / second", "quantity": "speed"},
        ),
    }
    return df, column_metadata


# --8<-- [end:function]


def use() -> None:
    """Applies the exported Signal Lab script to a DataFrame."""
    time = np.arange(0, 2, 0.005)
    noisy = np.sin(2 * np.pi * time) + 0.05 * np.sin(2 * np.pi * 60 * time)
    df = mojo.utils.MojoDataFrame.from_pl(
        pl.DataFrame({"time": time, "Bodies/box1/xpos:x": noisy})
    )

    # --8<-- [start:use]
    column_metadata: dict[str, mojo.utils.ColumnMetadata] = {}
    df, column_metadata = box1_speed_signals(df, column_metadata)

    # the lab's output is a column like any other
    print(df["Lab/box1-speed/speed"].max())
    print(column_metadata["Lab/box1-speed/speed"].unit)
    # --8<-- [end:use]


if __name__ == "__main__":
    use()
