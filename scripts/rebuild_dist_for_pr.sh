#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
#
# SPDX-License-Identifier: Apache-2.0

# rebuilds the Dojo's committed frontend (static/dist) on a pull request's branch and pushes the result.
#
# a Dependabot update to an npm package changes package-lock.json but not static/dist, which is committed and is what
# ships, so the frontend job in CI fails its "committed build is current" check. CI stays strict on purpose, so the
# fix is this commit on the branch: the push starts CI again, and every check then runs on the exact commit that gets
# merged.
#
#     scripts/rebuild_dist_for_pr.sh 123
#
# needs the GitHub CLI (gh), signed in, and npm. it starts from a clean working tree, checks the pull request's branch
# out, installs exactly what package-lock.json says, builds, and commits and pushes static/dist only when the build
# changed it. it then returns to the branch it started on. the commit is made with your own git settings, so it is
# signed as the rest of yours are.

set -euo pipefail

if [ "$#" -ne 1 ] || ! [[ "$1" =~ ^[0-9]+$ ]]; then
  echo "usage: $0 <pull request number>" >&2
  exit 2
fi
pr="$1"

root="$(git rev-parse --show-toplevel)"
cd "$root"
frontend="frontend"
dist="src/mujoco_mojo/utils/layers/dojo/templates/static/dist"

if [ -n "$(git status --porcelain)" ]; then
  echo "the working tree has changes. commit or stash them first." >&2
  exit 1
fi

start="$(git rev-parse --abbrev-ref HEAD)"
trap 'git checkout --quiet "$start"' EXIT

gh pr checkout "$pr"
git pull --ff-only

(cd "$frontend" && npm ci && npm run build)

if [ -z "$(git status --porcelain -- "$dist")" ]; then
  echo "static/dist is already current on pull request $pr. nothing to do."
  exit 0
fi

git add -- "$dist"
git commit -m "Rebuild the Dojo frontend for the dependency update"
git push
echo "pushed. CI runs again on pull request $pr: gh pr checks $pr --watch"
