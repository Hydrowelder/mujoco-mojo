"""The records Trendify plots for a campaign. `bash scripts/post_process.sh` runs `generate_records` on each trial folder and renders the plots."""

from pathlib import Path
from typing import Any

import trendify
from pydantic import TypeAdapter

import mujoco_mojo as mojo


def trial_records(
    df: mojo.utils.MojoDataFrame,
    column_metadata: dict[str, mojo.utils.ColumnMetadata],
    named_values: mojo.stochas.NamedValueDict[Any],
    requirements: list[mojo.utils.statusing.RequirementResult],
    distributions: mojo.stochas.DistributionDict,
    *,
    once: bool,
) -> trendify.RecordList:
    """The plots of one trial. Paste what the Dojo's Export > Trendify Script copies into this file, and add its function to the list. `once` is True for one trial of the job, the nominal run, which adds each plot's format, lines, shapes and notes."""
    return [
        # *my_plot_records(df, column_metadata, once=once),
    ]


def generate_records(trial_dir: Path) -> trendify.RecordList:
    """Returns every record to plot for one trial: its draw of each input for the histograms and the table of inputs, from the first trial each input's nominal and ideal distribution and the job's output statistics, and the plots of `trial_records`."""
    records: trendify.RecordList = []
    records.extend(
        mojo.utils.post_processing.input_histograms.generate_records(trial_dir)
    )
    records.extend(
        mojo.utils.post_processing.output_statistics.generate_records(trial_dir)
    )

    # a trial that failed before its runtime saved no telemetry, so there is nothing more of it to plot
    telemetry = trial_dir / "telemetry.parquet"
    if not telemetry.exists():
        return records
    df = mojo.utils.MojoDataFrame.read_parquet(telemetry)
    column_metadata = mojo.utils.MojoDataFrame.read_column_metadata(telemetry)

    # what the trial drew of each input
    named_values = mojo.stochas.NamedValueDict[Any].model_validate_json(
        (trial_dir / "named_values.json").read_bytes()
    )

    # how each requirement came out, for a job that has any
    requirements: list[mojo.utils.statusing.RequirementResult] = []
    requirements_file = trial_dir / "requirements.json"
    if requirements_file.exists():
        requirements = TypeAdapter(
            list[mojo.utils.statusing.RequirementResult]
        ).validate_json(requirements_file.read_bytes())

    # what the inputs were drawn from, which the job saves once for all of its trials
    distributions = mojo.stochas.DistributionDict()
    distributions_file = trial_dir.parent.parent / "stochas" / "dists.json"
    if distributions_file.exists():
        distributions = mojo.stochas.DistributionDict.model_validate_json(
            distributions_file.read_bytes()
        )

    records.extend(
        trial_records(
            df,
            column_metadata,
            named_values,
            requirements,
            distributions,
            once=mojo.utils.post_processing.common.is_first_trial(trial_dir),
        )
    )
    return records
