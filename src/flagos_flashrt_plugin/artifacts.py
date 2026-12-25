"""Read only the allowlisted checkpoints. Never resolve a model name over the network."""
import hashlib
import json

from .integrity import readonly, sha256

KERNELS = "flash_rt_kernels.cpython-312-x86_64-linux-gnu.so"
FA2 = "flash_rt_fa2.cpython-312-x86_64-linux-gnu.so"
# Exact outputs of the shared SM120 build. A build can produce more than a model maps.
SM120 = (KERNELS, FA2, "libflash_rt_pi05_mega_prefix.so")


def checkpoint(layout, files):
    actual = {p.relative_to(layout.weights).as_posix()
              for p in layout.weights.rglob("*") if not p.is_dir() or p.is_symlink()}
    if actual != set(files):
        raise ValueError("unexpected weight directory inventory")
    for name, (size, digest) in files.items():
        path = layout.weights / name
        readonly(path)
        if not path.is_file() or path.stat().st_size != size or sha256(path) != digest:
            raise ValueError("checkpoint mismatch: " + name)
    return checkpoint_id(files)


def checkpoint_id(files):
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def require_tensor(x, shape, dtype):
    if (tuple(x.shape) != shape or str(x.dtype) != "torch." + dtype or not x.is_cuda
            or x.device.index != 0 or not x.is_contiguous()):
        raise ValueError(f"expected contiguous {dtype} {shape} on cuda:0")
