#!/bin/bash
# run from the project folder, the one above this script's
cd "$(dirname "${BASH_SOURCE[0]}")/.."

mujoco-mojo reloaded \
    -g simulation.generate \
    -r simulation.runtime \
    --record
