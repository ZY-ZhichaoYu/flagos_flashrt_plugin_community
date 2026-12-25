#!/usr/bin/env bash
# Inside a CPU-only, offline Ubuntu container. /upstream read-only, /build fresh.
set -euo pipefail
umask 077
cd /build
test -s /upstream/FlashRT.source.json
test -s /upstream/cutlass.source.json
test ! -e src
test ! -e cmake
test ! -e /dev/nvidia0
test ! -e /dev/nvidiactl
# Each variant gets a fresh build directory. The second is for static inspection only.
case "${1:-control}" in
    control) fused=OFF ;;
    static-only) fused=ON ;;
    *) echo "unknown build"; exit 2 ;;
esac
export PATH="/usr/local/cuda-13.0/bin:$PATH" HOME=/tmp PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_HOME=/usr/local/cuda-13.0
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
py=${BUILD_PYTHON:-/opt/flagscale-env/bin/python}
nvcc --version
cmake --version
"$py" -V
g++ --version | head -n1
cp -a /upstream/FlashRT src
"$py" -I -S -B - <<'PY'
import json,hashlib,pathlib
pins={
 'FlashRT':('c3b7db03e0e47969c3c54e98206e4843b415eaa2','e5d9ffd38252d013e924dbd6c0a6d45835cd254ca29aad3318a2d39009dd6e04'),
 'cutlass':('da5e086dab31d63815acafdac9a9c5893b1c69e2','bdda6c23768ee84f2b776f3e5c1340b6d27d922c845cf9a52f8da5711761e4aa')
}
for name,directory in [('FlashRT','src'),('cutlass','/upstream/cutlass')]:
 root=pathlib.Path(directory)
 before=json.load(open('/upstream/'+name+'.source.json'))
 inventory={}
 for p in root.rglob('*'):
  if p.is_symlink():raise ValueError('link')
  if p.is_file():
   b=p.read_bytes()
   inventory[p.relative_to(root).as_posix()]=hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest()
 tree=hashlib.sha256(json.dumps(inventory,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 if (before['commit'],tree)!=pins[name] or tree!=before['tree_inventory']:raise ValueError('source fingerprint')
 if any(s.endswith(('.so','.a','.whl','.dll','.cubin','.fatbin')) for s in inventory):raise ValueError('binary')
 print('INPUT_OK',name,before['commit'],len(inventory))
PY
cmake -S src -B cmake -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGPU_ARCH=120 \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME" \
  -DPython3_EXECUTABLE="$py" -Dpybind11_DIR="$("$py" -m pybind11 --cmakedir)" \
  -DCCACHE_PROGRAM:FILEPATH=OFF -DCUTLASS_DIR=/upstream/cutlass \
  -DFLASHRT_ENABLE_GROOT_N17_FUSED="$fused" \
  -DFLASHRT_ENABLE_PI05_FUSED_NVFP4="$fused" \
  -DFLASHRT_ENABLE_FUSED_SM89=OFF \
  -DFA2_ARCH_NATIVE_ONLY=ON -DFLASHRT_SLIM_BUILD=ON \
  -DFLASHRT_ENABLE_PI05_SKINNY=ON -DFLASHRT_ENABLE_PI05_NVFP4=ON \
  -DFLASHRT_ENABLE_PI05_FUSED_BF16=ON -DFLASHRT_ENABLE_PERIODIC_STYLE_NORMS=ON
for name in GROOT_N17_FUSED PI05_FUSED_NVFP4; do
  grep -Eq "^FLASHRT_ENABLE_${name}:[A-Z]+=${fused}$" cmake/CMakeCache.txt
done
grep -Eq '^FLASHRT_ENABLE_FUSED_SM89:[A-Z]+=OFF$' cmake/CMakeCache.txt
cmake --build cmake --parallel 2 --target flash_rt_kernels flash_rt_fa2
sha256sum src/flash_rt/*.so > extensions.sha256
for lib in src/flash_rt/*.so; do readelf -d "$lib" | grep -E 'NEEDED|RPATH|RUNPATH'; done
echo BUILD_OK
