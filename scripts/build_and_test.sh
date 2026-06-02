#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
source "$repo/scripts/toolchain_env.sh"
build=${1:-$KVPAGER_ROOT/build/kvpager}
n=$(nproc)
jobs=${KVPAGER_JOBS:-$((n < 8 ? n : 8))}
cmake -S "$repo" -B "$build" -G Ninja
cmake --build "$build" -j "$jobs"
ctest --test-dir "$build" -j "$jobs" --output-on-failure
