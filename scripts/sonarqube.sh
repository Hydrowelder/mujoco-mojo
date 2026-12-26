#!/usr/bin/env bash
# analyzes the working tree with a SonarQube Community Build on this machine, and exits 1 when new code fails its quality gate. nothing leaves the machine.
# usage: scripts/sonarqube.sh setup   once: starts the server, replaces the default password and makes a token
#        scripts/sonarqube.sh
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

analyze() {
    if [ ! -s "$secrets/token" ]; then
        echo "run scripts/sonarqube.sh setup first" >&2
        exit 2
    fi
    start_server
    log="$(mktemp)"
    trap 'rm -f "$log"' EXIT
    SONAR_TOKEN="$(cat "$secrets/token")" docker run --rm --network host \
        -e SONAR_HOST_URL="$url" -e SONAR_TOKEN \
        -v "$repo:/usr/src:ro" -v sonar-scanner-cache:/opt/sonar-scanner/.sonar/cache \
        sonarsource/sonar-scanner-cli -Dsonar.working.directory=/tmp/scannerwork >"$log" 2>&1 && {
        echo "the quality gate passed: $url/dashboard?id=$project" >&2
        return
    }
    if ! grep -q 'QUALITY GATE STATUS: FAILED' "$log"; then
        tail -30 "$log" >&2
        exit 2
    fi
    echo "the quality gate failed: $url/dashboard?id=$project" >&2
    as_admin "$(cat "$secrets/admin-password")" "$url/api/issues/search?components=$project&inNewCodePeriod=true&resolved=false&ps=100" |
        jq -r '.issues[] | "\(.component | sub("^[^:]*:"; "")):\(.line // 1) \(.rule) \(.message)"'
    exit 1
}

case "${1:-}" in
setup) setup ;;
"") analyze ;;
*)
    echo "usage: scripts/sonarqube.sh [setup]" >&2
    exit 2
    ;;
esac
