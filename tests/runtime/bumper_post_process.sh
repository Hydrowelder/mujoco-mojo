#!/bin/bash

# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

cd "$(dirname "${BASH_SOURCE[0]}")"

# the workdir run_mojo.sh writes to, unless one is given: bash bumper_post_process.sh other-workdir
WORKDIR="${1:-mc_bumper_test}"

trendify run \
    --input-directories "$WORKDIR/trials/trial_*" \
    --record-generator bumper_post_process.py:generate_records \
    --n-procs 8 \
    --output-directory "$WORKDIR/trendify"
