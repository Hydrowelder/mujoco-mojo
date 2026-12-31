# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""Applying a small edit to any Pydantic model, the way SensAI changes the plot and a lab's nodes.

The agent never retypes a whole object. It sends only what changes, in the shape of a JSON Merge Patch (RFC 7386): an object merges into the model key by key, and anything else, a value or a list, replaces what was there. One difference from the RFC: `null` never deletes anything. Models write `null` for "nothing here", so reading it as a removal wiped what was meant to stay. `null` is only accepted as a value, for the fields that allow it (an automatic range, say). The result is validated, so a field the model does not have or a value out of range is refused with a message the agent can act on.
"""

from __future__ import annotations

import difflib
import json
from collections.abc import Collection, Mapping
from typing import Any, get_args

from pydantic import BaseModel, ValidationError
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

__all__ = [
    "PatchError",
    "apply_patch",
    "check_keys",
    "merge_patch",
    "patch_data",
    "refuse_nulls",
    "validate",
]

_MAX_ERRORS_SHOWN = 5


class PatchError(ValueError):
    """An edit that cannot be applied, worded for the agent that wrote it so it can correct itself."""


def _spelled(model: type[BaseModel], name: str, info: FieldInfo, by_alias: bool) -> str:
    return info.alias or name if by_alias else name


def check_keys(
    patch: Mapping[str, Any],
    model: type[BaseModel],
    where: str,
    *,
    by_alias: bool = True,
    fields: Collection[str] | None = None,
) -> dict[str, Any]:
    """The patch with every key written one way (its alias, or its field name without `by_alias`), or an error naming the fields that exist for any key that is not one. `fields` limits which of the model's fields may be named."""
    accepted: dict[str, str] = {}
    for name, info in model.model_fields.items():
        if fields is not None and name not in fields:
            continue
        spelled = _spelled(model, name, info, by_alias)
        accepted[name] = spelled
        accepted[info.alias or name] = spelled
    names = sorted(set(accepted.values()))
    normalized: dict[str, Any] = {}
    for key, value in patch.items():
        spelled = accepted.get(key)
        if spelled is None:
            if not names:
                msg = f'{where} has no field "{key}": there is nothing to set on it.'
                raise PatchError(msg)
            close = difflib.get_close_matches(key, names, n=3, cutoff=0.5)
            hint = f" Did you mean: {', '.join(close)}?" if close else ""
            msg = f'{where} has no field "{key}".{hint} Its fields are: {", ".join(names)}.'
            raise PatchError(msg)
        normalized[spelled] = value
    return normalized


def _accepts_none(info: FieldInfo) -> bool:
    """Whether `null` is a real value for the field (an automatic range, no log base) and not just an absence."""
    return type(None) in get_args(info.annotation)


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return getattr(value, "value", value)


def refuse_nulls(
    patch: Mapping[str, Any],
    model: type[BaseModel],
    where: str,
    *,
    by_alias: bool = True,
) -> None:
    """Refuses a `null` for a field that needs a value, since a model writes `null` for "nothing here" and that must never reset what the user set. `patch` has its keys as `check_keys` returns them."""
    for key, value in patch.items():
        if value is not None:
            continue
        info = next(
            i
            for n, i in model.model_fields.items()
            if _spelled(model, n, i, by_alias) == key
        )
        if _accepts_none(info):
            continue
        default = info.get_default(call_default_factory=True)
        instead = (
            "Send a value for it."
            if default is PydanticUndefined
            else f"Send its value, which is {json.dumps(_jsonable(default))} by default."
        )
        raise PatchError(
            f"{where} cannot be null: null does not leave a field alone or reset it. "
            f"Leave out any field you are not changing. {instead}"
        )


def merge_patch(target: Any, patch: Any) -> Any:
    """`target` with `patch` merged in as a JSON Merge Patch, except that a `null` is a value and deletes nothing; neither argument is changed."""
    if not isinstance(patch, Mapping):
        return patch
    result: dict[str, Any] = dict(target) if isinstance(target, Mapping) else {}
    for key, value in patch.items():
        result[key] = merge_patch(result.get(key), value)
    return result


def validate[M: BaseModel](model: type[M], data: Any, *, hint: str = "") -> M:
    """`data` as a `model`, or a `PatchError` listing what is wrong with it, followed by `hint`."""
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        lines = [
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            if error["loc"]
            else error["msg"]
            for error in exc.errors()
        ]
        shown = lines[:_MAX_ERRORS_SHOWN]
        more = (
            f" (and {len(lines) - len(shown)} more)" if len(lines) > len(shown) else ""
        )
        msg = "That edit is not valid: " + "; ".join(shown) + more + "." + hint
        raise PatchError(msg) from exc


def apply_patch[M: BaseModel](
    current: M,
    patch: Mapping[str, Any],
    where: str,
    *,
    by_alias: bool = True,
    fields: Collection[str] | None = None,
) -> M:
    """`current` with the edit `patch` applied. `current` itself is not changed.

    Args:
        current: The model as it is.
        patch: Only the fields that change. Keys may be field names or aliases.
        where: What is being edited, for the message of a refusal.
        by_alias: Whether the model is written with its aliases or its field names.
        fields: The fields that may be edited, or None for all of them.

    Returns:
        The edited model.

    Raises:
        PatchError: If a field does not exist, a needed value is null or the result is not valid.

    """
    return patch_data(
        type(current),
        current.model_dump(mode="json", by_alias=by_alias),
        patch,
        where,
        by_alias=by_alias,
        fields=fields,
    )


def patch_data[M: BaseModel](
    model: type[M],
    data: Mapping[str, Any],
    patch: Mapping[str, Any],
    where: str,
    *,
    by_alias: bool = True,
    fields: Collection[str] | None = None,
) -> M:
    """As `apply_patch`, for a model held as plain data, which need not be valid before the edit. `data` is keyed the way `by_alias` says."""
    normalized = check_keys(patch, model, where, by_alias=by_alias, fields=fields)
    refuse_nulls(normalized, model, f"A field of {where}", by_alias=by_alias)
    return validate(model, merge_patch(data, normalized))
