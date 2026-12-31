#!/bin/bash

# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

cd "$(dirname "${BASH_SOURCE[0]}")"

mujoco-mojo run monte-carlo \
    -g simulation.generate \
    -r simulation.runtime \
    -w ./results \
    -nt 100 \
    --no-resume \
    --clean-workdir \
    -np 4 \
    --seed 42
