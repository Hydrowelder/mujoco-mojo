# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

"""The libraries the Dojo takes from a CDN and does not ship, each pinned to one version.

`scripts/gen_ts_models.py` writes them into the frontend, so run it and rebuild after a change here. A new version needs new hashes: `sha384-` and then `curl -sL <url> | openssl dgst -sha384 -binary | openssl base64 -A`.

"""

from pydantic import BaseModel, ConfigDict

__all__ = ["CDN_LIBRARIES", "MATHJAX", "MERMAID", "MUJOCO_WASM", "CdnLibrary"]


class CdnLibrary(BaseModel):
    """A library the Dojo takes from a CDN."""

    model_config = ConfigDict(frozen=True)

    title: str
    """What the library is called."""

    version: str
    """The one version the Dojo runs."""

    url: str
    """Where it is fetched from unless the `dojo.cdn` settings say otherwise: the file itself, or the folder of a library with several."""

    files: dict[str, str]
    """The SRI hash of each file by name, which keeps any other file from running."""


_MERMAID_VERSION = "12.4.1"
_MATHJAX_VERSION = "3.2.2"
_MUJOCO_VERSION = "4.2.0"

MERMAID = CdnLibrary(
    title="Mermaid",
    version=_MERMAID_VERSION,
    url=f"https://cdn.jsdelivr.net/npm/mermaid@{_MERMAID_VERSION}/dist/mermaid.min.js",
    files={
        "mermaid.min.js": "sha384-z0cuOi4jvuyyFKlaE/uufTDT1IuX+FasUgwIYWcQpTQbzihEruzZs4waB7YMxREO"
    },
)

# this build holds its own glyphs
MATHJAX = CdnLibrary(
    title="MathJax",
    version=_MATHJAX_VERSION,
    url=f"https://cdn.jsdelivr.net/npm/mathjax@{_MATHJAX_VERSION}/es5/tex-svg.js",
    files={
        "tex-svg.js": "sha384-KKWa9jJ1MZvssLeOoXG6FiOAZfAgmzsIIfw8BXwI9+kYm0lPCbC6yTQPBC00F1/L"
    },
)

MUJOCO_WASM = CdnLibrary(
    title="MuJoCo WASM",
    version=_MUJOCO_VERSION,
    url=f"https://cdn.jsdelivr.net/npm/@mujoco/mujoco@{_MUJOCO_VERSION}/",
    files={
        "mujoco.js": "sha384-aeQLup/Bq42086tcDbtGcXQrPzovT4QXNFIqmml5MmWx7Lbh54H/AWAFa9l5E4Jn",
        "mujoco.wasm": "sha384-b+aDe8u3tQ+ETwTJidjWl/BV9LuA7/JWUJ4hE3qX1FmthBzkoFw3GhujAm2ch4iV",
    },
)

CDN_LIBRARIES: dict[str, CdnLibrary] = {
    "mermaid": MERMAID,
    "mathjax": MATHJAX,
    "mujoco": MUJOCO_WASM,
}
"""Each library by the name the `dojo.cdn` settings and the frontend know it by."""
