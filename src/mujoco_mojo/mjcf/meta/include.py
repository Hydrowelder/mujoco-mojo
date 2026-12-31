# SPDX-FileCopyrightText: 2021 DeepMind Technologies Limited
# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: CC-BY-4.0

"""!!! failure "Not Implemented" The Include class is not implemented.

`Mujoco.from_xml` follows `<include>`, so there is nothing to build: in Python, a model is assembled with `Attach` or with Python itself.
"""

from __future__ import annotations

from mujoco_mojo.mjcf.dependency_path import DepPath
from mujoco_mojo.mjcf.xml_model import XMLModel
from mujoco_mojo.utils.log import get_logger

logger = get_logger(__name__)

__all__ = ["Include"]


class Include(XMLModel):
    """This element does not strictly belong to MJCF. Instead it is a meta-element, used to assemble multiple XML files in a single document object model (DOM) before parsing. The included file must be a valid XML file with a unique top-level element. This top-level element is removed by the parser, and the elements below it are inserted at the location of the include element. At least one element must be inserted as a result of this procedure. The include element can be used where ever an XML element is expected in the MJCF file. Nested includes are allowed, however a given XML file can be included at most once in the entire model. After all the included XML files have been assembled into a single DOM, it must correspond to a valid MJCF model. Other than that, it is up to the user to decide how to use includes and how to modularize large files if desired.

    !!! note "Prefer Attach to Include"
        While some use cases for include remain valid, it is recommended to use the attach element instead, where applicable.
    """

    tag = "include"

    attributes = ("file",)

    file: DepPath
    """The name of the XML file to be included. The file location is relative to the directory of the main MJCF file. If the file is not in the same directory, it should be prefixed with a relative path."""


# the class above is here for the reference to document, and cannot be imported
msg = "The Include class is not implemented. `Mujoco.from_xml` follows <include>, and in Python a model is assembled with Attach or with Python itself."
logger.error(msg)
raise NotImplementedError(msg)
