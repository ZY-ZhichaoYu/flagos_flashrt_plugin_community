"""Validate a read-only, clean source checkout and the caller's own build receipt."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sys

# SHA-256 of the sorted (relative path -> Git blob ID) map of each pinned commit.
SOURCES = {
    "FlashRT": ("c3b7db03e0e47969c3c54e98206e4843b415eaa2",
                "e5d9ffd38252d013e924dbd6c0a6d45835cd254ca29aad3318a2d39009dd6e04"),
    "FlagScale": ("703ab41586aaea80c345ce008ce0c2c98a1c8494",
                  "dff8bdd8e15ba046cf5850e40f203457d90fb64da1a3d7dc345e3fdf8689aaab"),
}


@dataclass(frozen=True)
class Layout:
    runtime: Path = Path("/src/FlashRT")
    build_log: Path = Path("/provenance/extensions.sha256")
    weights: Path = Path("/weights")
    platform: Path = Path("/src/FlagScale")


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def readonly(path):
    if (not path.is_absolute() or path.resolve(strict=True) != path or
            not (os.statvfs(path).f_flag & os.ST_RDONLY)):
        raise ValueError(f"not a read-only asset: {path.name}")


def tree(root, name, skip=()):
    readonly(root)
    index = {}
    for p in root.rglob("*"):
        if p.is_symlink():
            raise ValueError(f"source link: {p.name}")
        if p.is_dir() or p in skip:
            continue
        if not p.is_file() or p.stat().st_size > 128 * 2**20:
            raise ValueError("unexpected source entry")
        data = p.read_bytes()
        index[p.relative_to(root).as_posix()] = hashlib.sha1(
            b"blob %d\0" % len(data) + data).hexdigest()
    encoded = json.dumps(index, sort_keys=True, separators=(",", ":")).encode()
    commit, expected = SOURCES[name]
    if hashlib.sha256(encoded).hexdigest() != expected:
        raise ValueError(f"{name} inventory differs from {commit}")
    return commit


def build(layout, expected):
    readonly(layout.build_log)
    binaries = {}
    for line in layout.build_log.read_text().splitlines():
        sha, location = line.split()
        if not re.fullmatch(r"src/flash_rt/[A-Za-z0-9_.-]+\.so", location):
            raise ValueError("extension path")
        path = layout.runtime / location[4:]
        readonly(path)
        if path in binaries or not path.is_file() or sha256(path) != sha:
            raise ValueError("extension digest")
        binaries[path] = sha
    if {p.name for p in binaries} != set(expected):
        raise ValueError("wrong extension set")
    revision = tree(layout.runtime, "FlashRT", binaries)
    return revision, {p.name: h for p, h in binaries.items()}


def activate(layout):
    if any(k.split(".")[0] == "flash_rt" for k in sys.modules):
        raise RuntimeError("use a fresh worker")
    os.environ["FLASHRT_AUTO_BUILD"] = "0"
    sys.path.insert(0, str(layout.runtime))
    import flash_rt
    if Path(flash_rt.__file__).resolve() != layout.runtime / "flash_rt/__init__.py":
        raise RuntimeError("unexpected runtime")
    from flash_rt import flash_rt_kernels
    reject_fused(flash_rt_kernels)


def reject_fused(kernels):
    if any(hasattr(kernels, prefix + suffix)
           for prefix in ("pi05_fused_nvfp4", "groot_n17_fused")
           for suffix in ("_kernels", "_kernel_handle")):
        raise RuntimeError("dev4 requires both experimental fused pipelines disabled")


def check_loaded(layout, binaries, required):
    base = layout.runtime / "flash_rt"
    for name, obj in tuple(sys.modules.items()):
        if name.split(".")[0] == "flash_rt":
            origin = getattr(obj, "__file__", None)
            if origin and not Path(origin).resolve().is_relative_to(base):
                raise RuntimeError(f"wrong module origin {name}")
    paths = {Path(line.split()[-1]) for line in Path("/proc/self/maps").read_text().splitlines()
             if "/" in line and "flash_rt" in line and ".so" in line}
    if any(p.parent != base or p.name not in binaries for p in paths):
        raise RuntimeError("unexpected mapped runtime")
    if not set(required).issubset({p.name for p in paths}):
        raise RuntimeError("missing mapped extension")
    return sorted(p.name for p in paths)
