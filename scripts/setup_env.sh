#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
  echo "usage: setup_env.sh CACHE_DIR [LOCK_FILE]   (KV_HOME and KV_VENV override the install paths)" >&2
  exit 2
fi
cache=$1
repo=$(cd "$(dirname "$0")/.." && pwd)
lock=${2:-$repo/env/requirements.lock}
home=${KV_HOME:-$HOME/kv}
venv=${KV_VENV:-$home/venv}
export UV_CACHE_DIR=$cache/uv UV_PYTHON_DOWNLOADS=never

uv=$home/bin/uv-0.11.15
uv_url=https://files.pythonhosted.org/packages/d3/16/fe392d618af6b00c064b3e718d585dcf791546a77c5123a5bec07ce53a0a/uv-0.11.15-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
uv_sha=98edf1bdaf82447014852051d93e3ee95012509c567bf057fd117e6bdbd9a807
python=$home/python/cpython-3.12.13-20260510
python_url=https://github.com/astral-sh/python-build-standalone/releases/download/20260510/cpython-3.12.13%2B20260510-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz
python_sha=d480f5d5878910ecbae212bf23bd7c25d7b209eb8cf5e98823c977384d272e88

fetch() {
  mkdir -p "$(dirname "$2")"
  if [ ! -f "$2" ]; then
    curl -fsSL --retry 3 --max-time 600 -o "$2.part" "$1"
    mv "$2.part" "$2"
  fi
  echo "$3  $2" | sha256sum -c --quiet
}

if [ ! -x "$uv" ]; then
  wheel=$cache/tools/uv-0.11.15/uv.whl
  fetch "$uv_url" "$wheel" "$uv_sha"
  mkdir -p "$home/bin"
  unzip -p "$wheel" uv-0.11.15.data/scripts/uv > "$uv.part"
  chmod +x "$uv.part"
  mv "$uv.part" "$uv"
fi

if [ ! -x "$python/python/bin/python3.12" ]; then
  tarball=$cache/tools/cpython-3.12.13-20260510/cpython.tar.gz
  fetch "$python_url" "$tarball" "$python_sha"
  mkdir -p "$python"
  tar -xzf "$tarball" -C "$python"
fi

[ -x "$venv/bin/python" ] || "$uv" venv --python "$python/python/bin/python3.12" "$venv"
"$uv" pip sync --python "$venv/bin/python" --require-hashes "$lock"
echo "$repo/python" > "$venv/lib/python3.12/site-packages/kvpager.pth"
echo "ready: $venv/bin/python"
