#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

# analyzes the working tree with a SonarQube Community Build on this machine, and exits 1 when an open issue or unreviewed security hotspot touches a line this branch changes (scripts/changed_lines.sh). nothing leaves the machine.
# usage: scripts/sonarqube.sh setup   once: starts the server, replaces the default password and makes a token
#        scripts/sonarqube.sh         report on the changed lines
#        scripts/sonarqube.sh --all   report on everything
# needs docker, curl, jq and openssl. the dashboard is at http://127.0.0.1:9000
# the server, its password and its token are the machine's, shared by every project that has this script and a sonar-project.properties
set -euo pipefail

container=sonarqube
url=http://127.0.0.1:9000
secrets="${XDG_CONFIG_HOME:-$HOME/.config}/sonarqube-local"
repo="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
project="$(sed -n 's/^sonar.projectKey=//p' "$repo/sonar-project.properties")"

start_server() {
    if ! docker container inspect "$container" >/dev/null 2>&1; then
        docker run -d --name "$container" --restart unless-stopped -p 127.0.0.1:9000:9000 \
            -v sonarqube-data:/opt/sonarqube/data \
            -v sonarqube-extensions:/opt/sonarqube/extensions \
            -v sonarqube-logs:/opt/sonarqube/logs \
            sonarqube:community >/dev/null
    fi
    docker start "$container" >/dev/null
    for _ in $(seq 90); do
        if [ "$(curl -s "$url/api/system/status" | jq -r .status 2>/dev/null)" = UP ]; then
            return
        fi
        sleep 4
    done
    echo "SonarQube did not come up, see: docker logs $container" >&2
    exit 2
}

# curl as the admin, with the password kept off the command line, where other users could see it
as_admin() {
    curl -sS --fail-with-body -K <(printf 'user = "admin:%s"\n' "$1") "${@:2}"
}

setup() {
    if [ -s "$secrets/token" ]; then
        echo "already set up, the admin password and the token are in $secrets" >&2
        return
    fi
    start_server
    umask 077
    mkdir -p "$secrets"
    # the suffix meets the rule for one of each kind of character
    printf '%sAa1!' "$(openssl rand -hex 16)" >"$secrets/admin-password"
    as_admin admin -X POST "$url/api/users/change_password" -d login=admin -d previousPassword=admin --data-urlencode "password@$secrets/admin-password"
    as_admin "$(cat "$secrets/admin-password")" -X POST "$url/api/user_tokens/generate" -d name=scripts -d type=GLOBAL_ANALYSIS_TOKEN | jq -r .token >"$secrets/token"
    echo "set up. sign in at $url as admin, with the password in $secrets/admin-password" >&2
}

# every page of one of the server's lists, one item to a line. takes the API call and the name of the list
search() {
    local page=1 body
    while :; do
        body="$(as_admin "$(cat "$secrets/admin-password")" "$url/api/$1&ps=500&p=$page")" || {
            echo "SonarQube refused api/$1: $body" >&2
            exit 2
        }
        jq -c ".$2[]" <<<"$body"
        if [ "$(jq ".paging.total <= $page * 500" <<<"$body")" = true ]; then
            return
        fi
        page=$((page + 1))
    done
}

# $1 is true to report on everything and not only the changed lines
analyze() {
    local all="$1" results
    if [ ! -s "$secrets/token" ]; then
        echo "run scripts/sonarqube.sh setup first" >&2
        exit 2
    fi
    work="$(mktemp -d)"
    trap 'rm -rf "$work"' EXIT
    echo '{}' >"$work/changed.json"
    if ! $all; then
        "$repo/scripts/changed_lines.sh" >"$work/changed.json"
        if [ "$(jq length "$work/changed.json")" = 0 ]; then
            echo "nothing changed" >&2
            return
        fi
    fi

    # the whole project is analyzed either way, since a part of it would be taken for all of it
    start_server
    SONAR_TOKEN="$(cat "$secrets/token")" docker run --rm --network host \
        -e SONAR_HOST_URL="$url" -e SONAR_TOKEN \
        -v "$repo:/usr/src:ro" -v sonar-scanner-cache:/opt/sonar-scanner/.sonar/cache \
        sonarsource/sonar-scanner-cli -Dsonar.working.directory=/tmp/scannerwork >"$work/log" 2>&1 ||
        # the server's own gate has its own idea of new code, so failing it is not the answer here
        grep -q 'QUALITY GATE STATUS: FAILED' "$work/log" || {
        tail -30 "$work/log" >&2
        exit 2
    }

    search "issues/search?components=$project&resolved=false" issues >"$work/found"
    search "hotspots/search?project=$project&status=TO_REVIEW" hotspots >>"$work/found"
    results="$(jq -r --argjson all "$all" --slurpfile changed "$work/changed.json" '
        def file: .component | sub("^[^:]*:"; "");
        # a finding with no lines of its own is on its whole file
        def touched:
            (.textRange.startLine // .line // 1) as $first
            | (.textRange.endLine // .line // 1000000000) as $last
            | any($changed[0][file] // [] | .[]; .[0] <= $last and .[1] >= $first);
        select($all or any(., .flows[]?.locations[]?; touched))
        | "\(file):\(.line // 1) \(.rule // .ruleKey) \(.message)"
    ' "$work/found")"

    if [ -n "$results" ]; then
        echo "$results"
        echo "see $url/dashboard?id=$project" >&2
        exit 1
    fi
    echo "nothing to report: $url/dashboard?id=$project" >&2
}

case "${1:-}" in
setup) setup ;;
"") analyze false ;;
--all) analyze true ;;
*)
    echo "usage: scripts/sonarqube.sh [setup | --all]" >&2
    exit 2
    ;;
esac
