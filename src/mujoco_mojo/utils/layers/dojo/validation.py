# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""How the Dojo words a validation error for the user."""

from __future__ import annotations

from pydantic import ValidationError


def validation_summary(exc: ValidationError) -> str:
    """Each invalid field and what is wrong with it, without the input, error type and link pydantic adds."""
    return "; ".join(
        f"{'.'.join(map(str, e['loc']))}: {e['msg']}" if e["loc"] else e["msg"]
        for e in exc.errors()
    )
