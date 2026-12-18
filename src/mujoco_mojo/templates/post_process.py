"""The records Trendify plots for a campaign. `bash scripts/post_process.sh` runs `generate_records` on each trial folder and renders the plots."""

from pathlib import Path

import trendify

import mujoco_mojo as mojo


def generate_records(trial_dir: Path) -> trendify.RecordList:
    """Returns every record to plot for one trial."""
    trial = mojo.utils.post_processing.TrialData.read(trial_dir)
    return [
        *trial.input_histogram_records(),
        *trial.output_statistics_records(),
        # *my_plot_records(trial),
    ]
