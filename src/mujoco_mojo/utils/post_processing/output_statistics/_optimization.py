# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""What an optimization gets of its own: the table of its trials with their scores, and the plot of the objective."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import trendify
from pydantic import BaseModel, ConfigDict

from mujoco_mojo.utils.defaults import STUDY_DB_FNAME
from mujoco_mojo.utils.job_table import JobTable
from mujoco_mojo.utils.log import get_logger
from mujoco_mojo.utils.post_processing.common import DRAWN, IDEAL
from mujoco_mojo.utils.post_processing.output_statistics._drawing import (
    SCORE_LABEL,
    Look,
    add_points,
)
from mujoco_mojo.utils.post_processing.output_statistics._tables import (
    add_trial_table,
)

logger = get_logger(__name__)


class _Objective(BaseModel):
    """The scores of an optimization, as Optuna's study saved them."""

    model_config = ConfigDict(frozen=True)

    scores: dict[int, float]
    """By trial number, for each trial with a finite score."""

    maximize: bool


def _read_objective(job_dir: Path, *, warn: bool) -> _Objective | None:
    """The scores in the job's study database, or `None` when there is none to read."""
    database = job_dir / STUDY_DB_FNAME
    if not database.exists():
        if warn:
            logger.warning(
                f"No {database}, so no objective plot. An optimization writes it unless it runs without storage"
            )
        return None
    try:
        import optuna

        storage = optuna.storages.RDBStorage(f"sqlite:///{database}")
        try:
            # a job resumed under another study name holds both, and the last is the latest
            name = optuna.get_all_study_names(storage)[-1]
            study = optuna.load_study(study_name=name, storage=storage)
            maximize = study.direction == optuna.study.StudyDirection.MAXIMIZE
            trials = study.get_trials(deepcopy=False)
        finally:
            storage.engine.dispose()
    except Exception as e:
        if warn:
            logger.warning(f"Could not read {database}, so no objective plot: {e}")
        return None
    scores = {
        trial.number: value
        for trial in trials
        if (value := trial.value) is not None and math.isfinite(value)
    }
    return _Objective(scores=scores, maximize=maximize)


def optimization_records(
    job_dir: Path,
    table: JobTable,
    include_terminated: bool,
    look: Look,
    *,
    warn: bool,
) -> trendify.RecordList:
    """The table of an optimization's trials and the plot of its objective score."""
    objective = _read_objective(job_dir, warn=warn)
    records: trendify.RecordList = []
    add_trial_table(
        records,
        table,
        table.finished(include_terminated),
        look,
        scores=objective.scores if objective else {},
    )
    if objective and objective.scores:
        _add_objective_plot(records, objective, look)
    return records


def _add_objective_plot(
    records: trendify.RecordList, objective: _Objective, look: Look
) -> None:
    """Each trial's score against its number, and the best score so far as a step."""
    tags = look.tags("objective")
    numbers = np.array(sorted(objective.scores), dtype=np.float64)
    scores = np.array([objective.scores[n] for n in sorted(objective.scores)])
    accumulate = (np.maximum if objective.maximize else np.minimum).accumulate
    at = int(np.argmax(scores) if objective.maximize else np.argmin(scores))
    add_points(records, tags, numbers, scores, DRAWN, "o", "trials")
    trendify.Trace2D(
        tags=tags,
        x=numbers,
        y=accumulate(scores),
        interp=trendify.InterpMode.HV,
        pen=trendify.Pen(label="best so far", color=IDEAL, size=1.5, zorder=4),
    ).append_to_list(records)
    goal = "maximized" if objective.maximize else "minimized"
    trendify.Format2D(
        tags=tags,
        title_ax=f"objective score, {goal}\nbest {scores[at]:.6g} at trial {int(numbers[at])}",
        label_x="Trial",
        label_y=SCORE_LABEL,
        legend=trendify.Legend(),
        grid=look.grid,
        renderer=look.renderer,
    ).append_to_list(records)
