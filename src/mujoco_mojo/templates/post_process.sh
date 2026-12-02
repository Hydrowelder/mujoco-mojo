#!/bin/bash
cd "$(dirname "${BASH_SOURCE[0]}")"

# the workdir run.sh writes to, unless one is given: bash post_process.sh other-workdir
WORKDIR="${1:-mojo-models}"

trendify run \
    --input-directories "$WORKDIR/trials/trial_*" \
    --record-generator post_process.py:generate_records \
    --n-procs 1 \
    --output-directory "$WORKDIR/trendify"
