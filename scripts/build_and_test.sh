#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
source "$repo/scripts/toolchain_env.sh"
build=${1:-$KVPAGER_ROOT/build/kvpager}
shift || true
n=$(nproc)
jobs=${KVPAGER_JOBS:-$((n < 8 ? n : 8))}
timeout 600 cmake -S "$repo" -B "$build" -G Ninja "$@"
timeout 1200 cmake --build "$build" -j "$jobs"
# one test at a time, the GPU tests share a device
timeout 900 ctest --test-dir "$build" -j 1 --timeout 300 --output-on-failure --test-output-size-passed 1000 --test-output-size-failed 20000
