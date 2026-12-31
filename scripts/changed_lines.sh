#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

# prints the lines this branch changes as JSON, {"path": [[first, last], ...]}, which the scans report on. that is
# everything since the branch left origin/master (or $SCAN_BASE), uncommitted and untracked files included
set -euo pipefail

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
against="${SCAN_BASE:-origin/master}"
base="$(git merge-base "$against" HEAD)" || {
    echo "cannot tell what changed since $against: fetch it, or name another branch in SCAN_BASE" >&2
    exit 2
}

{
    # the header of each file names it, and each hunk says which of its lines are new
    git -c core.quotePath=false diff --unified=0 --no-color --no-ext-diff --src-prefix=a/ --dst-prefix=b/ "$base" |
        awk '
            /^diff --git / { header = 1; path = "" }
            header && /^\+\+\+ b\// { path = substr($0, 7); sub(/\t$/, "", path) }
            /^@@ / {
                header = 0
                split($3, added, ",")
                first = substr(added[1], 2)
                count = (2 in added) ? added[2] : 1
                if (path != "" && count > 0) print path "\t" first "\t" first + count - 1
                delete added
            }'
    git -c core.quotePath=false ls-files --others --exclude-standard | awk '{ print $0 "\t1\t1000000000" }'
} | jq -Rn '[inputs | split("\t") | {path: .[0], range: [(.[1] | tonumber), (.[2] | tonumber)]}]
    | group_by(.path) | map({key: .[0].path, value: map(.range)}) | from_entries'
