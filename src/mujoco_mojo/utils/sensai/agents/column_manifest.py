# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""SensAI domain agent for signal columns - read-only, forced to answer with the current ColumnManifest."""

from __future__ import annotations

from pydantic_ai import Agent, RunContext

from mujoco_mojo.utils.dataframe import ColumnManifest
from mujoco_mojo.utils.log import get_logger

from ..deps import SensAIDeps

logger = get_logger(__name__)

_SYSTEM_PROMPT = """\
You are the column-manifest agent inside the MuJoCo Mojo Dojo dashboard.

Answer questions about which signal columns are available for plotting using your tools, \
then finish with the current column manifest.

The manifest is derived telemetry metadata - there is nothing to create, update, or delete \
here, only report on what's available.
"""


def return_column_manifest(ctx: RunContext[SensAIDeps]) -> ColumnManifest:
    """Call this once you've gathered whatever you need to answer the request, to finish with the current column manifest.

    It is handed over directly rather than asking you to reconstruct it, since re-typing every column name yourself risks dropping or inventing one.

    Returns:
        The current column manifest.

    """
    return ctx.deps.column_manifest


column_manifest_agent: Agent[SensAIDeps, ColumnManifest] = Agent(
    deps_type=SensAIDeps,
    output_type=return_column_manifest,
    system_prompt=_SYSTEM_PROMPT,
)


@column_manifest_agent.tool
async def get_available_signals(ctx: RunContext[SensAIDeps]) -> list[str]:
    """Returns the list of signal column names available in the current trial's telemetry data."""
    logger.info("SensAI get_available_signals")
    return ctx.deps.column_manifest["all"]


@column_manifest_agent.tool
async def get_rotatable_signals(ctx: RunContext[SensAIDeps]) -> list[str]:
    """Returns the list of signal column names which can be rotated by get_quat_signals."""
    logger.info("SensAI get_rotatable_signals")
    return ctx.deps.column_manifest["rotatable_vectors"]


@column_manifest_agent.tool
async def get_quat_signals(ctx: RunContext[SensAIDeps]) -> list[str]:
    """Returns the list of signal column names which can be used to rotate get_rotatable_signals."""
    logger.info("SensAI get_quat_signals")
    return ctx.deps.column_manifest["available_quats"]
