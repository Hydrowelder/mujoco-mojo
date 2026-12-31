#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

# runs the queries of GitHub's CodeQL default setup on what a commit of the working tree would hold.
# usage: scripts/codeql.sh [--all] [python] [javascript] [actions] (all three when none is named)
# prints each result that touches a line this branch changes (scripts/changed_lines.sh), or every one with --all, and exits 1 when there is one. a language with no changed file is not scanned. a result is left out when the line above it is a comment holding `codeql[rule-id]` and why it is fine, which GitHub's default setup does not read: dismiss the alert there too
set -euo pipefail

if ! command -v codeql >/dev/null; then
    echo "codeql is not on PATH, get the bundle from https://github.com/github/codeql-action/releases" >&2
    exit 2
fi

all=false
if [ "${1:-}" = --all ]; then
    all=true
    shift
fi

languages=("$@")
if [ ${#languages[@]} -eq 0 ]; then
    languages=(python javascript actions)
fi

# the files CodeQL reads for each language
declare -A sources=(
    [python]='\.py$'
    [javascript]='\.(ts|tsx|js|mjs|cjs|html)$'
    [actions]='^\.github/.*\.ya?ml$'
)

repo="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

echo '{}' >"$work/changed.json"
if ! $all; then
    "$repo/scripts/changed_lines.sh" >"$work/changed.json"
fi

# committed and uncommitted files without the ignored ones, as a checkout would have them
mkdir "$work/src"
(cd "$repo" && git ls-files -co --exclude-standard -z | tar --null --ignore-failed-read -T - -cf -) | tar -xf - -C "$work/src"

found=0
for language in "${languages[@]}"; do
    if ! $all && ! jq -r 'keys[]' "$work/changed.json" | grep -E "${sources[$language]}" >/dev/null; then
        echo "$language: nothing changed" >&2
        continue
    fi
    echo "scanning $language..." >&2
    queries=("$language-code-scanning.qls")
    # reads the `codeql[...]` comments. there is none for workflow files
    if [ "$language" != actions ]; then
        queries+=("codeql/$language-queries:AlertSuppression.ql")
    fi
    codeql database create "$work/db-$language" --language="$language" --source-root="$work/src" --threads=0 >"$work/$language.log" 2>&1 || {
        tail -30 "$work/$language.log" >&2
        exit 2
    }
    codeql database analyze "$work/db-$language" "${queries[@]}" --format=sarif-latest --output="$work/$language.sarif" --threads=0 >>"$work/$language.log" 2>&1 || {
        tail -30 "$work/$language.log" >&2
        exit 2
    }
    # a result touches the change when any place it names does, so a new source that reaches an old sink counts
    results="$(jq -r --argjson all "$all" --slurpfile changed "$work/changed.json" '
        def touched:
            .physicalLocation as $at
            | ($at.region.startLine // 1) as $first
            | ($at.region.endLine // $first) as $last
            | any($changed[0][$at.artifactLocation.uri // ""] // [] | .[]; .[0] <= $last and .[1] >= $first);
        .runs[].results[]
        | select((.suppressions // []) | length == 0)
        | select($all or any(.locations[]?, .relatedLocations[]?, .codeFlows[]?.threadFlows[].locations[].location; touched))
        | .locations[0].physicalLocation as $at
        | "\($at.artifactLocation.uri):\($at.region.startLine) \(.ruleId) \(.message.text)"
    ' "$work/$language.sarif")"
    if [ -n "$results" ]; then
        echo "$results"
        found=1
    else
        echo "$language: no results" >&2
    fi
done

exit $found
