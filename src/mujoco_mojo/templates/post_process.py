"""The records Trendify plots for a campaign. `bash post_process.sh` runs `generate_records` on each trial folder and renders the plots."""

from pathlib import Path

import trendify

from mujoco_mojo.utils.input_histograms import generate_records as input_records


def generate_records(trial_dir: Path) -> trendify.RecordList:
    """Returns every record to plot for one trial: its draw of each input for the histograms, and from the first trial, each input's nominal and ideal distribution. Add your own records to the list to plot anything else, such as what the trial's telemetry holds."""
    records: trendify.RecordList = []
    records.extend(input_records(trial_dir))
    return records
