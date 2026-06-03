import argparse
import hashlib
import tomllib
import urllib.request
from pathlib import Path


def manifest():
    with open(Path(__file__).with_name("data.toml"), "rb") as f:
        return tomllib.load(f)


def locate(root, name, items):
    if name not in items:
        return root / name / f"{name}.jsonl"
    item = items[name]
    return root / item.get("dir", name) / item["url"].rsplit("/", 1)[1]


def digest(path, kind):
    h = hashlib.new("sha1" if kind == "git_sha1" else "sha256")
    if kind == "git_sha1":
        h.update(b"blob %d\0" % path.stat().st_size)
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest, timeout):
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=timeout) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    part.replace(dest)


def main():
    p = argparse.ArgumentParser(description="Download pinned inputs and check their sizes and hashes.")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("names", nargs="*", help="manifest entries, all of them when omitted")
    args = p.parse_args()
    items = manifest()
    for name in args.names or items:
        item = items[name]
        dest = locate(args.cache, name, items)
        if not dest.exists():
            fetch(item["url"], dest, args.timeout)
        kind = "sha256" if "sha256" in item else "git_sha1"
        got = digest(dest, kind)
        if got != item[kind] or dest.stat().st_size != item["bytes"]:
            raise SystemExit(f"{name}: {kind} {got} does not match the manifest")
        print(f"{name}\t{dest.stat().st_size}\t{digest(dest, 'sha256')}", flush=True)


if __name__ == "__main__":
    main()
