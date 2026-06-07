import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FROZEN = "fef60966f0e2cad649c94ee3ed54c485ea94a25e"
NAMES = ["W0-base", "W1-base", "W2-job", "W3-job", "W4-base", "W5-n4"]
INPUTS = ["dolly", "prompts", "mmlu-dev", "mmlu-test", "narrativeqa-qaps", "narrativeqa-summaries", "oasst1", "humaneval", "gsm8k", "tokenizer", "model-config", "model-generation-config", "model-tokenizer-config", "model-vocab", "model-merges", "model-weights"]
BUILD = """set -euo pipefail
source scripts/toolchain_env.sh
cmake_dir=$("$2" -I -B -c "import pybind11; print(pybind11.get_cmake_dir())")
cmake -S . -B "$1" -G Ninja -DKVPAGER_CUDA=ON -DKVPAGER_TESTS=OFF -DPython_EXECUTABLE="$2" -Dpybind11_DIR="$cmake_dir" > /dev/null
cmake --build "$1" --target kvreplay kvpager_native kvpager_bench_kernels -j 2
"""

p = argparse.ArgumentParser(description="Rebuild on a GPU machine and rerun the device and real-model checks on the confirm traces of seed 101.")
p.add_argument("--work", type=Path, default=Path("/content/work"))
p.add_argument("--out", type=Path, default=Path("/content/out"))
p.add_argument("--requests", default="8", help="requests per trace in the real-model check, the recorded T4 run used 8 and the laptop run 32")
args = p.parse_args()
work, out = args.work.resolve(), args.out.resolve()
cache, build, traces, gpu = work / "cache", work / "build", out / "traces", out / "gpu"
(gpu / "tb").mkdir(parents=True, exist_ok=True)
env = dict(os.environ, KV_HOME=str(work / "kv"), KV_VENV=str(work / "venv"), KVPAGER_ROOT=str(work / "kv"), KVPAGER_CACHE=str(cache))
for name in ("PYTHONPATH", "PYTHONHOME", "UV_INDEX_URL", "PIP_INDEX_URL", "UV_DEFAULT_INDEX"):
    env.pop(name, None)


def run(cmd, timeout, keep=None):
    print("+", " ".join(str(c) for c in cmd[:6]), flush=True)
    if keep:
        with open(keep, "w", encoding="utf-8") as f:
            subprocess.run(cmd, cwd=REPO, env=env, timeout=timeout, check=True, stdout=f)
    else:
        subprocess.run(cmd, cwd=REPO, env=env, timeout=timeout, check=True)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv"], 60, gpu / "gpu.txt")
if not (work / "kv" / "toolchain" / "envs" / "kvpager").exists():
    run(["bash", "scripts/toolchain_bootstrap.sh"], 900)
run(["bash", "scripts/setup_env.sh", str(cache), str(REPO / "env" / "requirements-cuda.lock")], 1200)
py = str(work / "venv" / "bin" / "python")
run(["bash", "-c", BUILD, "build", str(build), py], 1800)
site = next((work / "venv" / "lib").glob("python*/site-packages"))
(site / "kvpager_native.pth").write_text(f"{build / 'python'}\n", encoding="utf-8")
run([py, "-I", "-B", "-m", "kvpager_eval.fetch", "--cache", str(cache / "data"), *INPUTS], 1800)

kept = REPO / "data" / "w5-confirm"
workloads = ["W0", "W1", "W2", "W3", "W4"]
if (kept / "w5-confirm.jsonl.gz").exists():
    w5 = cache / "data" / "w5-confirm"
    w5.mkdir(parents=True, exist_ok=True)
    with gzip.open(kept / "w5-confirm.jsonl.gz", "rb") as src, open(w5 / "w5-confirm.jsonl", "wb") as dst:
        shutil.copyfileobj(src, dst)
    shutil.copy(kept / "w5-confirm.run.json", w5)
    workloads.append("W5")
else:
    NAMES.remove("W5-n4")
    print("no cached W5 model outputs in this checkout, leaving out the W5 trace", flush=True)

cfg = (REPO / "python" / "kvpager_eval" / "traces.toml").read_text(encoding="utf-8")
small = cfg.replace("loads = [8, 32, 128]", "loads = [32]").replace("confirm = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]", "confirm = [101]")
if small.count("loads = [32]") != 1 or small.count("confirm = [101]") != 1:
    raise SystemExit("traces.toml no longer has the lines this script narrows")
(work / "traces-seed101.toml").write_text(small, encoding="utf-8")
unlock = work / "CONFIRM_UNLOCKED.md"
unlock.write_text(FROZEN + "\n", encoding="utf-8")
run([py, "-I", "-B", "-m", "kvpager_eval.generate", "--cache", str(cache / "data"), "--out", str(traces), "--split", "confirm", "--commit", FROZEN, "--unlock", str(unlock), "--config", str(work / "traces-seed101.toml"), "--workloads", *workloads], 3600, out / "traces.tsv")
recorded = dict(line.split()[::-1] for line in (REPO / "results" / "traces-confirm.sha256").read_text(encoding="utf-8").splitlines())
for name in NAMES:
    file = f"{name}-32-s101.trace"
    same = digest(traces / "confirm" / file) == recorded[f"./{file}"]
    print(f"trace {file}: {'same hash as the recorded run' if same else 'DIFFERENT from the recorded run'}", flush=True)

driver = str(build / "bench" / "replay" / "kvreplay")
config = str(REPO / "python" / "experiments" / "final.toml")
for name in NAMES:
    run([py, "-I", "-B", "-m", "kvpager_eval.latency", "--driver", driver, "--trace", str(traces / "confirm" / f"{name}-32-s101.trace"), "--config", config, "--arena", "cuda", "--geometry", "24", "2", "64", "--out", str(gpu / "tb" / f"{name}.json")], 1800)
kernels = str(build / "bench" / "micro" / "kvpager_bench_kernels")
run([kernels, "footprint", "--mib", "4096", "--hold", "10"], 300, gpu / "footprint.csv")
for n in ("1", "2", "3"):
    for mode in ("attention", "copy"):
        run([kernels, mode, "--run", n], 1800, gpu / f"{mode}-{n}.csv")
model = str(cache / "data" / "qwen2.5-0.5b-instruct")
inputs = [str(traces / "confirm" / f"{n}-32-s101.trace") for n in ("W1-base", "W3-job")]
for dtype in ("float16", "float32"):
    run([py, "-I", "-B", "-m", "kvpager_eval.real_model", "--model", model, "--traces", *inputs, "--out", str(gpu / f"tc-{dtype}.json"), "--dtype", dtype, "--requests", args.requests], 3600)
    r = json.loads((gpu / f"tc-{dtype}.json").read_text(encoding="utf-8"))
    for key in (k for k in r if k.startswith("W")):
        full = r[key]["against_full_prefill"]
        print(f"{dtype} {key}: storage exact {r[key]['c1_storage_exact']}, against a full prefill {full['largest_logit_difference']:.3g} with {full['requests_with_a_changed_token']} of {full['requests']} requests changed", flush=True)
print(f"results are in {gpu}", flush=True)
