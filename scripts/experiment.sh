#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 4 ]; then
  echo "usage: experiment.sh dev|confirm COMMIT CACHE_DIR OUT_DIR [UNLOCK_FILE]" >&2
  echo "installs are looked up under \$HOME/\$KV_ROOT (default kv), KV_VENV, KV_MODEL_VENV and KV_BUILD override single paths" >&2
  echo "KV_CHECK=scope (default) checks the agreement scope of the protocol against the oracle, all checks every job" >&2
  echo "KV_JOBS caps the parallel jobs (default 12 on an idle machine, else 4), KV_ONLY limits a trial run to matching trace names" >&2
  exit 2
fi
split=$1 commit=$2 cache=$3 out=$4
unlock=()
[ $# -ge 5 ] && unlock=(--unlock "$5")
repo=$(cd "$(dirname "$0")/.." && pwd)
root=$HOME/${KV_ROOT:-kv}
py=${KV_VENV:-$root/venv}/bin/python
model_py=${KV_MODEL_VENV:-$root/venv-cuda}/bin/python
build=${KV_BUILD:-$root/build/eval}
traces=$out/traces/$split
seed=1
[ "$split" = confirm ] && seed=101
check=${KV_CHECK:-scope}
case $check in
  scope) scope=(--scope-seed "$seed") ;;
  all) scope=() ;;
  *) echo "KV_CHECK is scope or all" >&2; exit 2 ;;
esac
only=()
if [ -n "${KV_ONLY:-}" ]; then
  read -ra only <<< "$KV_ONLY"
  only=(--only "${only[@]}")
fi
load=$(cut -d' ' -f1 /proc/loadavg)
cap=${KV_JOBS:-$(awk -v l="$load" 'BEGIN { print (l < 2 ? 12 : 4) }')}
mkdir -p "$out"

step() { echo "[$(date +%T)] $*"; }
step "$split at $commit, load $load, up to $cap parallel jobs, oracle check: $check ${KV_ONLY:+on part of the traces}"
free -m | head -n 2

found=$("$py" -I -B -c "import kvpager_eval, pathlib; print(pathlib.Path(kvpager_eval.__path__[0]).parent)")
if [ "$found" != "$repo/python" ]; then
  echo "$py imports kvpager_eval from $found and not from this checkout, run scripts/setup_env.sh from here" >&2
  exit 1
fi

step "build the replay driver"
(
  source "$repo/scripts/toolchain_env.sh"
  timeout 300 cmake -S "$repo" -B "$build" -G Ninja -DKVPAGER_TESTS=OFF > /dev/null
  timeout 900 cmake --build "$build" --target kvreplay -j 4 > /dev/null
)
driver=$build/bench/replay/kvreplay
sha256sum "$driver"

step "check inputs"
timeout 3600 "$py" -I -B -m kvpager_eval.fetch --cache "$cache/data" > /dev/null

step "model outputs for W5"
w5=$cache/data/w5-$split/w5-$split.jsonl
if [ -f "$w5" ]; then
  sha256sum "$w5" "${w5%.jsonl}.run.json"
else
  timeout 14400 "$model_py" -I -B -m kvpager_eval.model_outputs --cache "$cache/data" --split "$split" --commit "$commit" "${unlock[@]}" | tail -n 1
fi

step "traces"
extra=()
[ "$split" = dev ] && extra=(sweep)
timeout 7200 "$py" -I -B -m kvpager_eval.generate --cache "$cache/data" --out "$out/traces" --split "$split" --commit "$commit" "${unlock[@]}" --workloads W0 W1 W2 W3 W4 W5 hash "${extra[@]}" >> "$out/traces-$split.tsv"
(cd "$traces" && sha256sum ./*.trace) > "$out/traces-$split.sha256"
wc -l < "$out/traces-$split.sha256"

# more parallel mooncake jobs would pass 6 GB of RAM
runs=(hash-bailian:10 hash-mooncake:3 final:12)
[ "$split" = dev ] && runs+=(sweep:12)
for spec in "${runs[@]}"; do
  name=${spec%:*}
  n=${spec#*:}
  [ "$n" -gt "$cap" ] && n=$cap
  checks=("${scope[@]}")
  [ "$name" = sweep ] && checks=()
  step "replay and agreement: $name, $n parallel jobs"
  timeout 43200 "$py" -I -B -m kvpager_eval.run experiment "$repo/python/experiments/$name.toml" --traces "$traces" --out "$out/results/$split/$name" --logs "$out/logs/$split/$name" --commit "$commit" --driver "$driver" --workers "$n" "${checks[@]}" "${only[@]}"
done

step "latency of manager operations on the null arena"
for name in W0-base W1-base W2-job W3-job W4-base W5-n4; do
  timeout 3600 "$py" -I -B -m kvpager_eval.latency --driver "$driver" --trace "$traces/$name-32-s$seed.trace" --config "$repo/python/experiments/final.toml" --out "$out/results/$split/latency/$name.json"
done

step "tables and thresholds"
for name in final hash-bailian hash-mooncake; do
  timeout 7200 "$py" -I -B -m kvpager_eval.report --results "$out/results/$split/$name" --traces "$traces" --config "$repo/python/experiments/$name.toml" --table "$out/$split-$name.csv" --cells "$out/$split-$name-cells.csv" --verdicts "$out/$split-$name-verdicts.json"
done
step "done"
