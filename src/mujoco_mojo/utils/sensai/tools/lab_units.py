# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The units SensAI writes into a lab's Signal Outs, so the model does not do the arithmetic.

They are worked out by `dojo/lab_units.py`, which the Signal Lab's problems list uses too.
"""

from __future__ import annotations

from collections.abc import Mapping

from mujoco_mojo.utils.layers.dojo.lab_graph import LabGraph
from mujoco_mojo.utils.layers.dojo.lab_units import agrees, current_unit, derive, fed
from mujoco_mojo.utils.signal_metadata import ColumnMetadata

__all__ = ["apply_units"]


def apply_units(
    before: LabGraph, after: LabGraph, metadata: Mapping[str, ColumnMetadata]
) -> list[str]:
    """Writes the worked-out units into the Signal Outs of `after`.

    A Signal Out with no unit or dimension is filled. One that held what was worked out from `before`, and was not set again since, follows the graph. Anything else was stated, by the model or the user, and is kept, with a note when it does not match.

    Returns:
        What the model should be told.

    """
    measures, warnings = derive(after, metadata)
    notes = [warning.text for warning in warnings]
    earlier, _ = derive(before, metadata)
    for node in after.nodes:
        if node.kind != "signal_out":
            continue
        derived = fed(after, node, measures)
        label = node.properties.get("label") or f"n{node.id}"
        current = current_unit(node)
        old = before.node(node.id)
        untouched = old is not None and current_unit(old) == current
        if old is not None and untouched and any(current):
            was = fed(before, old, earlier)
            followed = was is not None and agrees(current, was)
        else:
            followed = False

        if not any(current) or followed:
            node.properties["unit"] = "" if derived is None else derived.unit_text or ""
            node.properties["dimension"] = (
                str(derived.dimensionality)
                if derived is not None and derived.unit is None
                else ""
            )
            # the browser restores its widgets from the properties when these are gone
            if node.model_extra is not None and current_unit(node) != current:
                node.model_extra.pop("widgets_values", None)
        elif derived is not None and not agrees(current, derived):
            notes.append(
                f'The output "{label}" says {current[0] or current[1]}, but its inputs give {derived.text}. Keep it only if the user asked for that.'
            )
    return notes
