#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "usage: reproduce.sh CACHE_DIR OUT_DIR [allocator|gpu|all]" >&2
  echo "installs the pinned toolchain and Python environments under \$HOME/\$KV_ROOT (default kv) if they are missing, then reruns the scored stages" >&2
  echo "allocator runs on the CPU when the cached W5 model text is present and samples it on a GPU first when it is not" >&2
  echo "gpu needs the traces of an earlier allocator run in OUT_DIR" >&2
  exit 2
fi
mkdir -p "$1" "$2"
cache=$(cd "$1" && pwd)
out=$(cd "$2" && pwd)
stage=${3:-allocator}
repo=$(cd "$(dirname "$0")/.." && pwd)
frozen=fef60966f0e2cad649c94ee3ed54c485ea94a25e
export KV_ROOT=${KV_ROOT:-kv}
export KVPAGER_ROOT=$HOME/$KV_ROOT KVPAGER_CACHE=$cache KV_HOME=$HOME/$KV_ROOT

case $stage in
  allocator|gpu|all) ;;
  *) echo "stage is allocator, gpu or all" >&2; exit 2 ;;
esac

[ -e "$KVPAGER_ROOT/toolchain/envs/kvpager" ] || bash "$repo/scripts/toolchain_bootstrap.sh"
bash "$repo/scripts/setup_env.sh" "$cache"
w5=$cache/data/w5-confirm
if [ ! -f "$w5/w5-confirm.jsonl" ] && [ -f "$repo/data/w5-confirm/w5-confirm.jsonl.gz" ]; then
  mkdir -p "$w5"
  gunzip -c "$repo/data/w5-confirm/w5-confirm.jsonl.gz" > "$w5/w5-confirm.jsonl"
  cp "$repo/data/w5-confirm/w5-confirm.run.json" "$w5/"
fi
if [ "$stage" != allocator ] || [ ! -f "$w5/w5-confirm.jsonl" ]; then
  KV_VENV=$KV_HOME/venv-cuda bash "$repo/scripts/setup_env.sh" "$cache" "$repo/env/requirements-cuda.lock"
fi

# the generator refuses confirm traces without this file
unlock=$out/CONFIRM_UNLOCKED.md
echo "$frozen" > "$unlock"

if [ "$stage" != gpu ]; then
  bash "$repo/scripts/experiment.sh" confirm "$frozen" "$cache" "$out" "$unlock"
  if diff "$out/traces-confirm.sha256" "$repo/results/traces-confirm.sha256" > "$out/trace-hash-diff.txt"; then
    echo "all trace hashes match results/traces-confirm.sha256"
  elif ! grep -E "^[<>]" "$out/trace-hash-diff.txt" | grep -qv "/W5-"; then
    echo "only W5 traces differ, which is expected when the model text was sampled again, see $out/trace-hash-diff.txt"
  else
    echo "trace hashes differ, see $out/trace-hash-diff.txt"
  fi
fi
if [ "$stage" != allocator ]; then
  [ -d "$out/traces/confirm" ] || { echo "no traces in $out, run the allocator stage first" >&2; exit 1; }
  bash "$repo/scripts/gpu.sh" "$cache" "$out/traces/confirm" "$out/results/confirm/gpu" 101
fi
