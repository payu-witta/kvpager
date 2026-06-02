#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
lock=${1:-$repo/env/toolchain-linux-64.lock}
[ -f "$lock" ] || { echo "no lock file $lock" >&2; exit 1; }
root=${KVPAGER_ROOT:-$HOME/kv}
cache=${KVPAGER_CACHE:-$root/cache}
prefix=${KVPAGER_PREFIX:-$root/toolchain/envs/kvpager}
mm=$root/bin/micromamba
mm_url=https://github.com/mamba-org/micromamba-releases/releases/download/2.6.2-1/micromamba-linux-64
mm_sha=e9683b483df06dbd3fdd8a37f1b6826d7e5caf4e85bf15a0af4fbad3d4ad1a58

fetch() {
  local url=$1 sha=$2 file=$3
  if [ ! -f "$file" ] || ! echo "$sha  $file" | sha256sum -c --status; then
    curl -fsSL --retry 3 -o "$file.part" "$url"
    mv "$file.part" "$file"
  fi
  echo "$sha  $file" | sha256sum -c --quiet
}

mkdir -p "$root/bin" "$root/toolchain" "$cache/micromamba" "$cache/conda-pkgs"
fetch "$mm_url" "$mm_sha" "$cache/micromamba/micromamba-2.6.2-1"
install -m 755 "$cache/micromamba/micromamba-2.6.2-1" "$mm"

list=$root/toolchain/explicit.txt
echo "@EXPLICIT" > "$list"
while IFS= read -r line; do
  url=${line%%#*}
  sha=${line##*#sha256:}
  file=$cache/conda-pkgs/${url##*/}
  fetch "$url" "$sha" "$file"
  echo "file://$file#sha256:$sha" >> "$list"
done < <(grep '^https://' "$lock" | tr -d '\r')

if [ -e "$prefix" ]; then
  echo "$prefix already exists, remove it to reinstall" >&2
  exit 1
fi
# NTFS merges sysroot headers that differ only in case
CONDA_PKGS_DIRS=$root/toolchain/pkgs "$mm" create --no-rc --offline -y -r "$root/toolchain" -p "$prefix" --file "$list"
rm -f "$root"/toolchain/pkgs/*.conda "$root"/toolchain/pkgs/*.tar.bz2

"$prefix/bin/nvcc" --version | tail -n 1
"$prefix/bin/x86_64-conda-linux-gnu-g++" --version | head -n 1
"$prefix/bin/cmake" --version | head -n 1
du -sh "$root/toolchain"
