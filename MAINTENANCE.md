# Maintaining the FlashRT plugin

**English** · [简体中文](MAINTENANCE.zh-CN.md)　|　[Home](README.md)

**0.1.0.dev4** — See [Build and run](REPRODUCE.md) for `control` vs `static-only` builds, preview commands and a worker example.

## 01 · Upgrading from `dev3` to `dev4`

1. **Pinned revision & build.** Verify FlashRT commit `c3b7db03` (PR #328) and tree digest in [stage_public.py](recipes/stage_public.py), [build_rtx.sh](recipes/build_rtx.sh) and [integrity.py](src/flagos_flashrt_plugin/integrity.py). Keep earlier `bd212862` builds and receipts separate; regenerate previews and plans after upgrading.
2. **Multi-precision requests.** [The registry](src/flagos_flashrt_plugin/__init__.py) retains default `precision` and adds `profile_precision`. `upstream` and `flagscale-hf457` use `bf16`; `flagscale-hf457-nvfp4-skinny` requires `nvfp4`. Callers should resolve precision via `precision_for(model, profile)`; mismatched pairs are rejected before touching assets.
3. **π0.5 Skinny guardrails.** [pi05.py](src/flagos_flashrt_plugin/pi05.py) restricts `flagscale-hf457-nvfp4-skinny` to 36-SM SM120, 144 valid tokens, and `FLASHRT_PI05_SKINNY_PDL=0`, then verifies active kernel flags via `check_skinny`.
4. **GR00T & Qwen3 stability.** `flagscale_backend.py`, `groot.py` and `qwen3.py` required **0 code changes** from `dev3` to `dev4`. GR00T continues to require `FLASHRT_ENABLE_GROOT_N17_FUSED=OFF`.

## 02 · Choose the smallest change

| Change | When to use it | Review before merging |
|---|---|---|
| Configuration | An existing model, precision and profile express the request. | Accept valid requests. Reject unknown models, incorrect precision and extra fields. |
| Parameter mapping | The frontend is reusable but field names, layout or numerical conventions differ. | Preserve the original mapping. For example, [π0.5](src/flagos_flashrt_plugin/pi05.py) adjusts projection scaling in memory. Compare the full action tensor and critical dimensions separately. |
| Dedicated adapter | Checkpoint checks, preparation or output semantics change. | Implement `verify_checkpoint` and `Engine.prepare/predict/evidence`. Declare `BINARIES` and `MAPPED`. Update the [registry](src/flagos_flashrt_plugin/__init__.py), examples and asset manifest. |
| Core interface | A new behavior exceeds the request, session or dispatch contract. | Document migration, existing callers and rollback. Test every affected model. Continuous decoding, multi-host execution and background jobs need separate designs. |

## 03 · Keep the integration reproducible

- **Build.** Check full commit IDs and tree fingerprints in [SOURCES](src/flagos_flashrt_plugin/integrity.py). When updating the [recipes](recipes/), review source staging, CUTLASS, CUDA, Python ABI, GPU architecture, extensions and checkpoint hashes together. The minimum Python version for the package does not determine the CUDA extension ABI.
- **Registration.** Call [register(worker, output)](src/flagos_flashrt_plugin/flagscale_backend.py) in a fresh process before invoking the pinned FlagScale V1 CLI in that same process. Use a trusted local worker and a separate output directory. Stop if a backend already has that name or if the allowlist changes structure.
- **Dispatch.** Use a single foreground process on one host. The `preview` stage uses `--dryrun`. Both `plan` and `C` use `--test` and launch a subprocess. Validate the request ID, stage and approved plan. Only stage `C` may open an inference session. Never repurpose the preview script for inference.
- **Evidence.** In `0.1.0.dev4`, π0.5 (BF16 and NVFP4 Skinny), GR00T N1.7 NVFP4, and Qwen3-4B BF16 have all completed B/C bitwise GPU verification on the same wheel and `c3b7db03` `control` build. Repeat full regression whenever pinned commits or runtime adapters change.

## 04 · Handle failures, safety and timeouts

**Only `control` builds may enter GPU runtime containers.** The external job manager must verify the build directory, CMake cache and extension manifest confirm `FLASHRT_ENABLE_PI05_FUSED_NVFP4=OFF` and `FLASHRT_ENABLE_GROOT_N17_FUSED=OFF`. Because `control` and `static-only` produce identically named `.so` files, never mount or import `static-only` outputs in GPU containers; `integrity.reject_fused` acts as a secondary post-import guard only.

The job manager owns GPU idle checks (3 consecutive idle readings before and after each GPU run), resource limits, read-only mounts, job ownership, external timeouts (90 s ceiling including initialization) and process records. The plugin does not manage containers or devices.

Stop on a changed plan, unexpected library origin, tensor mismatch or timeout. Record the last completed stage, error and exit code. Reclaim only jobs belonging to the request. If process exit is uncertain or device monitoring looks abnormal, pause subsequent work and contact the operator. Never reset the device automatically or blindly retry. Missing outputs cannot count as successful requests or latency measurements.

## 05 · Before merging or releasing

- [ ] Run `python -I -S -B -m unittest discover -s tests` in a clean checkout. Extend [contract tests](tests/test_contracts.py) for rejected requests, asset changes, registration conflicts, call order and invalid inputs. Exercise real kernels separately.
- [ ] Check [package metadata](pyproject.toml), version, CLI, dependencies and wheel contents. Verify source, recipe and build digests. Exclude credentials, model assets, runtime logs and unreviewed binaries.
- [ ] Validate the plan and preview first. In an isolated environment, compare direct calls and platform calls with identical inputs, precision, build and timing boundaries. Record outputs, loaded extensions, errors and failures. Evaluate task quality and the native baseline separately.
- [ ] Record compatible versions, unresolved checks, known limitations and rollback steps. Review third-party terms, required notices, publication scope and release ownership.
