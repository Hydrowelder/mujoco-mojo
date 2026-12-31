# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Finding Signal Lab nodes by meaning, with the model that `sensai.search_model` names, for the Add Node picker.

It only adds to the picker's own search: nodes that match the words come first and are never replaced, and these come after as close in meaning. A node, and each choice of its first setting, is one piece: its name as words, then what it does, what else it is called, and what its settings are. They are embedded once and kept in memory (`similarities_in_memory`), as the signals are. Unlike the signals' search it needs no switch of its own, since the texts are Mojo's own and nothing of the user's reaches the model.
"""

from __future__ import annotations

import re
import statistics
from functools import cache

from mujoco_mojo.settings import MujocoMojoSettings
from mujoco_mojo.typing import SearchModel
from mujoco_mojo.utils.layers.dojo.lab_graph import node_catalog

from . import semantic_search

__all__ = ["by_meaning", "enabled", "node_pieces", "prepare"]

# below this a node is not near the query in meaning. These are the numbers of the signals' search,
# measured with Granite on a trial's signals, and have not been measured on the nodes
MIN_SIMILARITY = 0.80
CLEAR_SIMILARITY = 0.82
MIN_LEAD = 0.06

# only nodes this close to the best are kept, so one that merely clears the minimum does not trail a clear best match
WINDOW = 0.04

# how many nodes are found, which the picker cuts again to what it shows
MAX_BY_MEANING = 8

_SEPARATORS = re.compile(r"[\s/_]+")


def enabled() -> bool:
    """Whether nodes are searched by meaning: SensAI is on and a search model is chosen."""
    sensai = MujocoMojoSettings().sensai
    return sensai.enabled and semantic_search.chosen_model() is not SearchModel.NONE


def _words(text: str) -> str:
    return " ".join(w for w in _SEPARATORS.split(text) if w)


@cache
def node_pieces() -> dict[str, tuple[str, str]]:
    """Each node and each choice of its first setting as a heading and the text under it, by the key the picker lists it under: `Logic/select`, or `Logic/match:eq` for a choice."""
    pieces: dict[str, tuple[str, str]] = {}
    for node in node_catalog():
        kind = str(node["type"])
        name = _words(kind.split("/")[-1])
        facts = [str(node["description"]).strip()]
        if node["keywords"]:
            facts.append(f"Also called {', '.join(node['keywords'])}.")
        settings = node["settings"]
        facts.extend(f"{_words(s['name'])}: {s['description']}" for s in settings)
        pieces[kind] = (name, " ".join(facts))
        if settings and settings[0]["choices"]:
            first = settings[0]
            for choice in first["choices"]:
                doc = first["choice_docs"].get(choice, "")
                text = f"{doc}. " if doc else ""
                pieces[f"{kind}:{choice}"] = (
                    f"{name} {_words(choice)}",
                    f"{text}{node['description']}",
                )
    return pieces


def prepare() -> bool:
    """Starts embedding the nodes that are not in memory yet, so a search does not have to wait, and says whether all are there already. It does nothing when the search is off."""
    if not enabled():
        return False
    return semantic_search.prepare_in_memory(list(node_pieces().values()))


def by_meaning(query: str, limit: int = MAX_BY_MEANING) -> list[str]:
    """Finds the nodes nearest `query` in meaning.

    The first search starts embedding the nodes, so it finds nothing until they are done.

    Returns:
        Their keys, nearest first, or none when the search is off, is not ready or finds nothing near.

    """
    if not query.strip() or not enabled():
        return []
    pieces = node_pieces()
    keys = list(pieces)
    scores = semantic_search.similarities_in_memory(list(pieces.values()), query)
    if scores is None:
        return []
    ranked = sorted(zip(scores, keys), key=lambda pair: -pair[0])
    best = ranked[0][0]
    if best < MIN_SIMILARITY:
        return []
    if best < CLEAR_SIMILARITY and best - statistics.median(scores) < MIN_LEAD:
        return []
    near = [key for score, key in ranked if score >= max(MIN_SIMILARITY, best - WINDOW)]
    return near[:limit]
