#!/usr/bin/env bash
# runs the queries of GitHub's CodeQL default setup on what a commit of the working tree would hold.
# usage: scripts/codeql.sh [python] [javascript] [actions] (all three when none is named)
# prints each result and exits 1 when there is one. a result is left out when the line above it is a comment holding `codeql[rule-id]` and why it is fine, which GitHub's default setup does not read: dismiss the alert there too
set -euo pipefail

if ! command -v codeql >/dev/null; then
    echo "codeql is not on PATH, get the bundle from https://github.com/github/codeql-action/releases" >&2
    exit 2
fi

languages=("$@")
if [ ${#languages[@]} -eq 0 ]; then
    languages=(python javascript actions)
fi

repo="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# committed and uncommitted files without the ignored ones, as a checkout would have them
mkdir "$work/src"
(cd "$repo" && git ls-files -co --exclude-standard -z | tar --null --ignore-failed-read -T - -cf -) | tar -xf - -C "$work/src"

found=0
for language in "${languages[@]}"; do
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
    results="$(jq -r '.runs[].results[] | select((.suppressions // []) | length == 0) | .locations[0].physicalLocation as $at | "\($at.artifactLocation.uri):\($at.region.startLine) \(.ruleId) \(.message.text)"' "$work/$language.sarif")"
    if [ -n "$results" ]; then
        echo "$results"
        found=1
    else
        echo "$language: no results" >&2
    fi
done

exit $found
