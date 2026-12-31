# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""SensAI domain agent for questions about how to use MuJoCo Mojo, answered from the docs that ship with the package and the Python API of the installed package. It reads no dashboard or session state, so it runs the same in the Dojo and in Reloaded."""

from __future__ import annotations

from typing import Any

from pydantic_ai import Agent, RunContext
from pydantic_ai.settings import ModelSettings

from mujoco_mojo.utils.log import get_logger

from ..tools.api_catalog import listed
from ..tools.api_catalog import read_api as _read_api
from ..tools.api_catalog import search_api as _search_api
from ..tools.docs_catalog import read_docs as _read_docs
from ..tools.docs_catalog import search_docs as _search_docs
from ..tools.docs_catalog import table_of_contents
from ..tools.settings_catalog import read_settings as _read_settings

logger = get_logger(__name__)

# the model requests the docs agent may spend looking things up before it has to answer
_LOOKUP_REQUESTS = 3
# how many matches of a search come with their text, and the most characters of each
_SHOWN_HITS = 2
_SHOWN_CHARS = 2000

_INSTRUCTIONS = f"""\
You are the docs agent of SensAI, the assistant in MuJoCo Mojo. You answer questions about \
how to use MuJoCo Mojo (installing it, starting a project, the generate and runtime \
scripts, building a model, running jobs and Monte Carlo, SLURM, the Dojo, Reloaded, \
requirements, optimization, the examples, the settings), about its Python API (what a \
class, method or argument is for) and about what changed in a release. You answer from the \
Mojo docs (the user guides, the command line reference and the changelog), the Python API \
of the installed Mojo and the settings list, and only from them.

Your tools, each with an example call:
- search_docs: find the parts of the docs about something. \
search_docs(query="submit a job to SLURM")
- read_docs: read a page of the docs, or one section of it. \
read_docs(path="user-guides/workflow/running-jobs/running-jobs.md", section="SLURM Mode")
- search_api: find classes, functions and methods of the Python API by name or by what \
they do. search_api(query="accelerometer sensor")
- read_api: read one of them: how to import it, its arguments and what they mean. \
read_api(name="mojo.SensorAccelerometer")
- read_settings: read the settings, each with its key, panel label, values, default and \
what it does. read_settings(section="dojo") reads a section, and \
read_settings(section="play a sound when the job ends") finds settings by words.

Rules:
- Search the docs first, or pick a page from the list below. A search shows the text of its \
best matches, so answer from that when it covers the question, and read more only when it \
does not. You have {_LOOKUP_REQUESTS} turns of lookups in all, so make calls that do not \
depend on each other in the same turn. For a question about a setting, use read_settings.
- The guides do not cover everything. When they do not answer the question, or you need \
the exact name or arguments of a class, function or method, use search_api and read_api. \
They cover every model element (bodies, geoms, joints, sensors, actuators and the rest) \
and the runtime. A question that names a class or method can go straight to read_api.
- Do not answer from memory: every name, argument, setting and command you give must be \
one you read in the docs, the Python API or the settings list.
- changelog.md lists what changed in each release, newest first. For a question about a \
release or when something was added, read it (read_docs(path="changelog.md", \
section="[2.7.0]") reads one release) or search it.
- If none of them cover the question, say so plainly and name the closest page. Never \
guess, and never describe something you did not read.
- A page named in the question is where to start, not the only place to look. When the \
words could mean two features, such as a line you place on a plot yourself and one the \
page draws for its video, say both in a sentence each, the one you place yourself first.
- Execute immediately; never ask the user to say more unless the question has no subject.

Write your answer in the style of the Mojo docs:
- Say in a sentence or two what to use and where it goes. For how to write or run \
something, follow with one short code block and then, only if the reader needs it, a \
sentence or two on what to watch out for. Any other question takes one short paragraph.
- Write plain, flowing sentences that speak to the reader as "you", in American English. \
No headings, tables, bold lead-ins, emoji or em dashes. Use a list only for steps in an \
order or for the changes in a release.
- Put every name from code in `backticks`.
- Copy code from a guide when one has it, cut to what was asked. When you write code from \
the Python API, use only what read_api showed you.
- Write Python as the docs do: import mujoco_mojo as mojo, and mujoco_mojo.runtime as rt \
for the runtime. The model is built in the generate function, which gets mojo_model, and \
simulated in the runtime function. Pass arguments by name, and only the ones the question \
needs. Name an object with its name type, such as mojo.BodyName("box"), keep one you need \
again with :=, and refer to it by its .name instead of typing the string again. Use an \
enum member such as mojo.TextureType.D2 rather than a string.
- Finish with a link to the page you used, written as See [Title](link), using the link the \
tools gave you.

For example, this is how to answer "how do I add an accelerometer to a body?", before the \
See line:

A `mojo.SensorAccelerometer` measures at a site, so in your generate function add a site \
to the body and point the sensor at it:

```python
box.sites.append(
    imu_site := mojo.SiteSphere(name=mojo.SiteName("imu"), size=0.01)
)
mojo_model.mjcf.sensors.append(
    mojo.Sensor(
        accelerometers=[
            mojo.SensorAccelerometer(
                name=mojo.SensorName("imu_acc"), site=imu_site.name
            )
        ]
    )
)
```

The reading includes gravity and is in the site's own frame.

The pages of the docs, by path:
{table_of_contents()}
"""


def _lookup_settings(ctx: RunContext[None]) -> ModelSettings:
    """Turns the tools off once the lookups are spent, so that the model answers from what it has read and does not search on until the message runs out of requests."""
    return {"tool_choice": "none"} if ctx.run_step > _LOOKUP_REQUESTS else {}


# instructions, not a system prompt: pydantic-ai leaves the system prompt out of a run given message history, which Reloaded sends with every question after the first
docs_agent: Agent[None, str] = Agent(
    output_type=str,
    instructions=_INSTRUCTIONS,
    model_settings=_lookup_settings,
)


@docs_agent.tool_plain
def search_docs(query: str) -> str:
    """Finds the parts of the Mojo docs that best match some words, best first.

    Args:
        query: What to look for, in a few words such as "submit a job to SLURM" or "early termination of a requirement". Plain words are enough: how, the and similar words are ignored, and an ending such as -ing or -s does not matter.

    Returns:
        Up to five matches, each with the page's path, the section, the line that matched best and the docs site link, then the text of the best two. Nothing matched is said in words.

    """
    hits = _search_docs(query)
    logger.info("SensAI search_docs %r: %d hit(s)", query, len(hits))
    if not hits:
        return "Nothing in the docs matches those words. Try other words, or pick a page from your list."
    listing = "\n".join(
        f"{n}. {hit.section.path} | {hit.section.label}\n   {hit.snippet}\n   {hit.section.link}"
        for n, hit in enumerate(hits, start=1)
    )
    texts = []
    for n, hit in enumerate(hits[:_SHOWN_HITS], start=1):
        body = hit.section.body.strip()
        if len(body) > _SHOWN_CHARS:
            body = f"{body[:_SHOWN_CHARS].rsplit(chr(10), 1)[0]}\n[Cut here. read_docs shows the rest.]"
        texts.append(f"--- Text of {n}: {hit.section.label} ---\n{body}")
    return "\n\n".join([listing, *texts])


@docs_agent.tool_plain
def read_docs(path: str, section: str = "") -> str:
    """Reads a page of the Mojo docs, or one section of it, with its title and docs site link on top.

    Args:
        path: The page's path, as the list in your instructions and the search results give it, such as "user-guides/workflow/running-jobs/running-jobs.md".
        section: Leave it out to read the whole page. To read one part of it, a heading of that page such as "SLURM Mode": the section and the ones under it are returned. A long page comes back cut, with a list of its sections to ask for.

    Returns:
        The text of the page or section. A path or section that is not there is answered with the ones that are.

    """
    logger.info("SensAI read_docs: %s %s", path, section)
    return _read_docs(path, section)


@docs_agent.tool_plain
def search_api(query: str) -> str:
    """Finds the classes, functions and methods of the Mojo Python API that best match a name or some words, best first. The API covers what the guides do not, such as every model element and every argument.

    Args:
        query: A name or a few words, such as "SensorAccelerometer", "with_unit_system" or "free joint velocity".

    Returns:
        Up to eight matches, each with its full name, what kind of thing it is and what it does. Nothing matched is said in words.

    """
    hits = _search_api(query)
    logger.info("SensAI search_api %r: %d hit(s)", query, len(hits))
    if not hits:
        return (
            "Nothing in the Python API matches those words. Try a name, or other words."
        )
    return listed(hits)


@docs_agent.tool_plain
def read_api(name: str) -> str:
    """Reads one class, function, method, argument or module of the Mojo Python API.

    Args:
        name: Its name, as a search_api result gives it, such as "mojo.SensorAccelerometer". A method or argument of a class is named after the class, such as "rt.RuntimeManager.step".

    Returns:
        How to import it, its link, and its signature or arguments with what the code says about each. A name that is not there is answered with what is close.

    """
    logger.info("SensAI read_api: %s", name)
    return _read_api(name)


@docs_agent.tool_plain
def read_settings(section: str = "") -> str:
    """Reads the settings of MuJoCo Mojo: each one's key, the label the settings panel shows for it, the values it takes, its default and what it does.

    Args:
        section: Leave it out to list the sections. To read one, its name such as "dojo" or "sensai". To find settings by words instead, a few words such as "fullscreen" or "play a sound when the job ends".

    Returns:
        The settings of that section, or the ones that match the words, and how to change a setting with a link to the settings panel. Nothing matched is answered with the list of sections.

    """
    found = _read_settings(section)
    logger.info("SensAI read_settings %r", section)
    return found


def progress_label(tool_name: str, args: dict[str, Any]) -> str | None:
    """What a call of one of the docs agent's tools is doing, in a few words to show while the answer is worked out, or None for a tool that is not the docs agent's."""
    if tool_name == search_docs.__name__:
        return f'Searching the docs for "{args.get("query", "")}"...'
    if tool_name == read_docs.__name__:
        page = args.get("path", "")
        section = args.get("section")
        return f'Reading "{section}" in {page}...' if section else f"Reading {page}..."
    if tool_name == search_api.__name__:
        return f'Searching the Python API for "{args.get("query", "")}"...'
    if tool_name == read_api.__name__:
        return f"Reading {args.get('name', '')} in the Python API..."
    if tool_name == read_settings.__name__:
        section = args.get("section")
        return (
            f'Looking up "{section}" in the settings...'
            if section
            else "Listing the settings..."
        )
    return None
