"""Stage pinned public source archives into a fresh directory. No model download."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile
import urllib.request

REPOS = {
    "FlashRT": ("flashrt-project/FlashRT", "bd21286295860f81b6f4e5d3e425ecfb06f8873e",
                "3fccdad610a7b91a82985eef1993875b1967e8e86a6866e30e1f10ee5a64cb6b"),
    "FlagScale": ("flagos-ai/FlagScale", "703ab41586aaea80c345ce008ce0c2c98a1c8494",
                  "dff8bdd8e15ba046cf5850e40f203457d90fb64da1a3d7dc345e3fdf8689aaab"),
    "cutlass": ("NVIDIA/cutlass", "da5e086dab31d63815acafdac9a9c5893b1c69e2",
                "bdda6c23768ee84f2b776f3e5c1340b6d27d922c845cf9a52f8da5711761e4aa"),
}


def fingerprint(records):
    return hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def obtain(name, root):
    owner, revision, expected = REPOS[name]
    tarball = root / (name + ".tar.gz")
    dst = root / name
    if dst.exists() or dst.is_symlink() or tarball.exists():
        raise FileExistsError(name)
    url = f"https://codeload.github.com/{owner}/tar.gz/{revision}"
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=75) as r, tarball.open("xb") as f:
        if r.status != 200 or not r.url.startswith("https://codeload.github.com/"):
            raise ValueError("source endpoint")
        while block := r.read(1024 * 1024):
            if f.tell() + len(block) > 300 * 1024**2:
                raise ValueError("archive too large")
            h.update(block)
            f.write(block)
    dst.mkdir()
    files, links, raw_bytes = {}, [], 0
    with tarfile.open(tarball, mode="r:gz") as t:
        if t.pax_headers.get("comment", revision) != revision:
            raise ValueError("commit mismatch")
        for entry in t:
            path = PurePosixPath(entry.name)
            if not path.parts or path.is_absolute() or ".." in path.parts or not path.parts[0].endswith("-" + revision):
                raise ValueError("invalid archive member")
            if entry.isdir():
                continue
            rel = PurePosixPath(*path.parts[1:])
            raw_bytes += entry.size
            if raw_bytes > 1500 * 1024**2 or entry.size > 120 * 1024**2 or len(files) > 80_000:
                raise ValueError("uncompressed size")
            if entry.issym():
                links.append(str(rel))
                data = entry.linkname.encode()
            elif entry.isfile():
                p = dst / rel
                p.parent.mkdir(exist_ok=True, parents=True)
                data = t.extractfile(entry).read()
                with p.open("xb") as f:
                    f.write(data)
                if entry.mode & 0o111:
                    p.chmod(0o700)
            else:
                raise ValueError("unsupported archive member")
            files[str(rel)] = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    digest = fingerprint(files)
    result = {"repo": owner, "commit": revision, "sha256": h.hexdigest(), "uncompressed": raw_bytes,
              "files": len(files), "links_not_materialized": links, "tree_inventory": digest,
              "inventory_verified": expected == digest}
    with (root / (name + ".inventory.json")).open("x") as f:
        json.dump(files, f, sort_keys=True)
    print(name, len(files), len(links), raw_bytes, digest, h.hexdigest(), flush=True)
    if expected is not None and expected != digest:
        raise ValueError("tree inventory differs")
    with (root / (name + ".source.json")).open("x") as f:
        json.dump(result, f, sort_keys=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("repos", choices=REPOS, nargs="+")
    args = ap.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in args.repos:
        try:
            obtain(name, args.directory)
        except Exception as e:
            print("FAILED", name, type(e).__name__, str(e)[:120], flush=True)
            failed.append(name)
    sys.exit(int(bool(failed)))
