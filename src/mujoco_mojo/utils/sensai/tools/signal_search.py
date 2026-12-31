# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Finding a trial's signals by meaning, with the model that `sensai.search_model` names, when `sensai.search_signals` is on.

It only adds to the word search of `find_signals`: signals that name every word of a query come first and are never replaced, and these come after as close in meaning. Each signal is one piece, its name as words and the description, unit and quantity under it, and is embedded once and kept in memory (`similarities_in_memory`), so switching trials only embeds the signals the last one did not have. It is separate from the docs search on purpose: the docs hold nothing of the user's, and this sends the names and descriptions of their signals to the model, which for a provider leaves the machine.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Collection, Mapping

from mujoco_mojo.settings import MujocoMojoSettings
from mujoco_mojo.typing import SearchModel
from mujoco_mojo.utils.signal_metadata import ColumnMetadata

from . import semantic_search

__all__ = ["by_meaning", "enabled", "prepare", "signal_piece"]

# below this a signal is not near the query in meaning, so a query for something the trial
# does not have finds nothing and the agent can say so. Measured with Granite, which scores
# everything in a narrow band: what a trial had scored 0.80 to 0.92 and what it did not
# (`database`, `voltage`, `temperature`, `battery`) at most 0.80
MIN_SIMILARITY = 0.80

# a best match from here up is clearly near. One between the two counts only when it stands
# out from the rest of the trial's signals (below), since a single word such as `angular`
# scores lower than a phrase for what is plainly there (0.81, against 0.80 for `temperature`)
CLEAR_SIMILARITY = 0.82

# how far above the middle signal's score a best match under `CLEAR_SIMILARITY` has to be:
# `angular` was 0.066 above it and `temperature`, `database` and `voltage` 0.03 to 0.04
MIN_LEAD = 0.06

# only signals this close to the best are kept, so one that merely clears the minimum does not
# trail a clear best match
WINDOW = 0.04

# how many signals are added to the ones that match the words
MAX_BY_MEANING = 5

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_SEPARATORS = re.compile(r"[\s/:_.\-]+")


def enabled() -> bool:
    """Whether signals are searched by meaning: SensAI is on, a search model is chosen and `sensai.search_signals` is on."""
    sensai = MujocoMojoSettings().sensai
    return (
        sensai.enabled
        and sensai.search_signals
        and semantic_search.chosen_model() is not SearchModel.NONE
    )


def signal_piece(column: str, meta: ColumnMetadata | None) -> tuple[str, str]:
    """A signal as a heading and the text under it: its name as words, and what its metadata says."""
    heading = " ".join(w for w in _SEPARATORS.split(_CAMEL.sub(" ", column)) if w)
    facts: list[str] = []
    if meta is not None:
        if meta.description:
            facts.append(meta.description.strip().rstrip("."))
        if meta.unit:
            facts.append(f"unit {meta.unit}")
        elif meta.dimension:
            # a model reads `length / time` better than `[length] / [time]`
            facts.append(
                f"dimension {meta.dimension.replace('[', '').replace(']', '')}"
            )
        if meta.quantity:
            facts.append(f"quantity {meta.quantity}")
    return heading, ". ".join(facts)


def prepare(columns: Collection[str], metadata: Mapping[str, ColumnMetadata]) -> bool:
    """Starts embedding the signals that are not in memory yet, so a search of them does not have to wait, and says whether all are there already. It does nothing when the search is off."""
    if not columns or not enabled():
        return False
    return semantic_search.prepare_in_memory(
        [signal_piece(c, metadata.get(c)) for c in columns]
    )


def by_meaning(
    columns: Collection[str],
    metadata: Mapping[str, ColumnMetadata],
    query: str,
    exclude: Collection[str] = (),
    limit: int = MAX_BY_MEANING,
) -> list[str]:
    """Finds the signals nearest `query` in meaning that are not in `exclude`.

    The first search of a trial starts embedding its signals, so it finds nothing until they are done.

    Returns:
        Their names, nearest first, or none when the search is off, is not ready or finds nothing near.

    """
    if not columns or not enabled():
        return []
    names = list(columns)
    scores = semantic_search.similarities_in_memory(
        [signal_piece(c, metadata.get(c)) for c in names], query
    )
    if scores is None:
        return []
    ranked = sorted(zip(scores, names), key=lambda pair: -pair[0])
    best = ranked[0][0]
    if best < MIN_SIMILARITY:
        return []
    if best < CLEAR_SIMILARITY and best - statistics.median(scores) < MIN_LEAD:
        return []
    near = [
        name for score, name in ranked if score >= max(MIN_SIMILARITY, best - WINDOW)
    ]
    # the model cannot tell `box1` from `box2`, so a signal has to have as many of the
    # query's words that name some signal as any other near one. this is worked out
    # before `exclude`, which would otherwise leave the wrong boxes as the best
    named = {c: _name_words(c) for c in names}
    vocabulary = set().union(*named.values())
    required = {w for w in _query_words(query) if w in vocabulary}
    if required:
        kept = {name: len(required & named[name]) for name in near}
        most = max(kept.values())
        near = [name for name in near if kept[name] == most]
    skip = set(exclude)
    return [name for name in near if name not in skip][:limit]


def _name_words(column: str) -> set[str]:
    """The lowercase words of a signal's name."""
    return set(signal_piece(column, None)[0].lower().split())


def _query_words(query: str) -> set[str]:
    return {w for w in _SEPARATORS.split(query.lower()) if w}
