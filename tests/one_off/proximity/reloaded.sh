#!/bin/bash

# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

cd "$(dirname "${BASH_SOURCE[0]}")"

mujoco-mojo reloaded \
    -g simulation.generate \
    -r simulation.runtime \
    -ui opengl \
    -h 0.0.0.0 \
    -p 5001 \
    --record
