#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/repo/scripts"
cp "$ROOT/scripts/version.sh" "$WORK/repo/scripts/version.sh"
cd "$WORK/repo"
git init -q
git config user.name 'Version Test'
git config user.email 'version-test@example.invalid'
git add scripts/version.sh
git commit -qm initial

if bash scripts/version.sh patch >/dev/null 2>&1; then
  echo 'Expected an explicit first version' >&2
  exit 1
fi
[[ "$(bash scripts/version.sh v0.1.0)" == v0.1.0 ]]
[[ -z "$(git tag --list)" ]]
git tag v0.1.0
[[ "$(bash scripts/version.sh patch)" == v0.1.1 ]]
[[ "$(bash scripts/version.sh minor)" == v0.2.0 ]]
git tag v0.2.0
for version in v0.1.0 v0.0.9 v2.0.0 v0.01.0 v0.3.0-rc1; do
  if bash scripts/version.sh "$version" >/dev/null 2>&1; then
    printf 'Unexpectedly accepted %s\n' "$version" >&2
    exit 1
  fi
done
printf 'Version script tests passed.\n'
