"""The records Trendify plots for a campaign. `bash scripts/post_process.sh` runs `generate_records` on each trial folder and renders the plots."""

from pathlib import Path

import trendify

import mujoco_mojo as mojo


def trial_records(
    trial: mojo.utils.post_processing.TrialData,
) -> trendify.RecordList:
    """The plots of one trial. Give the first two their options to change what they plot. Paste what the Dojo's Export > Trendify Script copies into this file, and add its function to the list. A pasted plot function reads `trial.is_first` itself, True for one trial of the job, the nominal run, to add its format, lines, shapes and notes once. Besides `trial.df` and `trial.column_metadata` it holds `trial.named_values`, `trial.requirements`, `trial.metrics`, `trial.status` and `trial.distributions`."""
    return [
        *trial.input_histogram_records(),
        *trial.output_statistics_records(),
        # *my_plot_records(trial),
    ]


def generate_records(trial_dir: Path) -> trendify.RecordList:
    """Returns every record to plot for one trial."""
    try:
        trial = mojo.utils.post_processing.TrialData.read(trial_dir)
    except FileNotFoundError:
        # a trial that failed before its runtime saved telemetry has nothing of its own to plot, but its draws still count, and the job's statistics come from its first trial. Pass these the options given in `trial_records`.
        post_processing = mojo.utils.post_processing
        return [
            *post_processing.input_histograms.generate_records(trial_dir),
            *post_processing.output_statistics.generate_records(trial_dir),
        ]
    return trial_records(trial)
