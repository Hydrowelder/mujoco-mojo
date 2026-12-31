# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0


def test_import() -> None:
    import mujoco_mojo as mojo

    mojo.__name__
