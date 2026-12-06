#!/usr/bin/env bash
# Differential test against the Go reference implementation.
#
# Checks out github.com/Roasbeef/secp384k1 at UPSTREAM_REV, runs
# tests/differential/diffgen_test.go there to draw random and edge-case
# inputs and record Go's outputs, then replays them through the Rust code
# with the ignored test `differential_vs_go`.
#
#   scripts/differential.sh [cases-per-kind] [seed]
#
# Needs git, Go 1.22+ and cargo. UPSTREAM_REV defaults to the commit the
# port was made from; set UPSTREAM_REV=HEAD to compare against the latest.
set -euo pipefail

N="${1:-10000}"
SEED="${2:-$RANDOM$RANDOM}"
REV="${UPSTREAM_REV:-5fd2d4fd41e9d4d4765dd297f05bb43856cbbb9f}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

git clone -q https://github.com/Roasbeef/secp384k1.git "$WORK/go"
git -C "$WORK/go" checkout -q "$REV"
cp "$ROOT/tests/differential/diffgen_test.go" "$WORK/go/"

echo "upstream $(git -C "$WORK/go" rev-parse --short HEAD), $N cases per kind, seed $SEED"
(cd "$WORK/go" && DIFF_OUT="$WORK/cases.txt" DIFF_N="$N" DIFF_SEED="$SEED" \
    go test -run '^TestDiffGen$' -count=1 -timeout 30m .)

cd "$ROOT"
SECP384K1_DIFF_VECTORS="$WORK/cases.txt" \
    cargo test --release --lib differential_vs_go -- --ignored --nocapture
