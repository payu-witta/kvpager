#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 3 ]; then
  echo "usage: gpu.sh CACHE_DIR TRACE_DIR OUT_DIR [SEED]" >&2
  echo "installs are looked up under \$HOME/\$KV_ROOT (default kv), KV_MODEL_VENV, KV_GPU_BUILD and KV_CONFIG override the CUDA environment, the build path and the experiment config" >&2
  exit 2
fi
cache=$1 traces=$2 out=$3 seed=${4:-101}
repo=$(cd "$(dirname "$0")/.." && pwd)
root=$HOME/${KV_ROOT:-kv}
py=${KV_MODEL_VENV:-$root/venv-cuda}/bin/python
build=${KV_GPU_BUILD:-$root/build/gpu}
config=${KV_CONFIG:-$repo/python/experiments/final.toml}
model=$cache/data/qwen2.5-0.5b-instruct
mkdir -p "$out"

step() { echo "[$(date +%T)] $*"; }

found=$("$py" -I -B -c "import kvpager_eval, pathlib; print(pathlib.Path(kvpager_eval.__path__[0]).parent)")
if [ "$found" != "$repo/python" ]; then
  echo "$py imports kvpager_eval from $found and not from this checkout, run scripts/setup_env.sh from here" >&2
  exit 1
fi

step "build the driver, the bindings and the kernel benchmark with CUDA"
(
  source "$repo/scripts/toolchain_env.sh"
  export KVPAGER_CACHE=$cache
  cmake_dir=$("$py" -I -B -c "import pybind11; print(pybind11.get_cmake_dir())")
  timeout 600 cmake -S "$repo" -B "$build" -G Ninja -DKVPAGER_CUDA=ON -DKVPAGER_TESTS=OFF -DPython_EXECUTABLE="$py" -Dpybind11_DIR="$cmake_dir" > /dev/null
  timeout 1200 cmake --build "$build" --target kvreplay kvpager_native kvpager_bench_kernels -j 4 > /dev/null
)
echo "$build/python" > "$("$py" -I -B -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")/kvpager_native.pth"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv | tee "$out/gpu.txt"
(
  while true; do
    echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader) apps: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | paste -sd';' -)"
    sleep 10
  done
) > "$out/gpu-monitor.log" &
monitor=$!
trap 'kill "$monitor" 2> /dev/null' EXIT

step "T-B: manager operations on the CUDA arena"
for name in W0-base W1-base W2-job W3-job W4-base W5-n4; do
  timeout 3600 "$py" -I -B -m kvpager_eval.latency --driver "$build/bench/replay/kvreplay" --trace "$traces/$name-32-s$seed.trace" --config "$config" --arena cuda --geometry 24 2 64 --out "$out/tb/$name.json"
done

step "arena footprint, attention kernels and page copies"
kernels=$build/bench/micro/kvpager_bench_kernels
timeout 300 "$kernels" footprint --mib 4096 --hold 10 > "$out/footprint.csv"
for run in 1 2 3; do
  timeout 3600 "$kernels" attention --run "$run" > "$out/attention-$run.csv"
  timeout 3600 "$kernels" copy --run "$run" > "$out/copy-$run.csv"
done

for dtype in float16 float32; do
  step "T-C: real model, $dtype"
  timeout 7200 "$py" -I -B -m kvpager_eval.real_model --model "$model" --traces "$traces/W1-base-32-s$seed.trace" "$traces/W3-job-32-s$seed.trace" --out "$out/tc-$dtype.json" --dtype "$dtype" 2>&1 | grep -v "Loading weights"
done
step "done"
