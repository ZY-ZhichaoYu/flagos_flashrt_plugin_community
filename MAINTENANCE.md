# Maintaining the FlashRT plugin

**English** · [简体中文](MAINTENANCE.zh-CN.md)　|　[Home](README.md)

**0.1.0.dev3** — See [Build and run](REPRODUCE.md) for environment setup, preview commands and a worker example.

## 01 · Choose the smallest change

| Change | When to use it | Review before merging |
|---|---|---|
| Configuration | An existing model, precision and profile express the request. | Accept valid requests. Reject unknown models, incorrect precision and extra fields. |
| Parameter mapping | The frontend is reusable but field names, layout or numerical conventions differ. | Preserve the original mapping. For example, [π0.5](src/flagos_flashrt_plugin/pi05.py) adjusts projection scaling in memory. Compare the full action tensor and critical dimensions separately. |
| Dedicated adapter | Checkpoint checks, preparation or output semantics change. | Implement `verify_checkpoint` and `Engine.prepare/predict/evidence`. Declare `BINARIES` and `MAPPED`. Update the [registry](src/flagos_flashrt_plugin/__init__.py), examples and asset manifest. |
| Core interface | A new behavior exceeds the request, session or dispatch contract. | Document migration, existing callers and rollback. Test every affected model. Continuous decoding, multi-host execution and background jobs need separate designs. |

## 02 · Keep the integration reproducible

- **Build.** Check full commit IDs and tree fingerprints in [SOURCES](src/flagos_flashrt_plugin/integrity.py). When updating the [recipes](recipes/), review source staging, CUTLASS, CUDA, Python ABI, GPU architecture, extensions and checkpoint hashes together. The minimum Python version for the package does not determine the CUDA extension ABI.
- **Registration.** Call [register(worker, output)](src/flagos_flashrt_plugin/flagscale_backend.py) in a fresh process before invoking the pinned FlagScale V1 CLI in that same process. Use a trusted local worker and a separate output directory. Stop if a backend already has that name or if the allowlist changes structure.
- **Dispatch.** Use a single foreground process on one host. The `preview` stage uses `--dryrun`. Both `plan` and `C` use `--test` and launch a subprocess. Validate the request ID, stage and approved plan. Only stage `C` may open an inference session. Never repurpose the preview script for inference.
- **Evidence.** The previous π0.5, Qwen3 and GR00T runs used dev1, dev2 and dev3 respectively. Before reporting all three as passing on a single version, repeat the tests with one candidate build.

## 03 · Handle failures and timeouts

The job manager owns GPU availability checks, resource limits, read-only mounts, job ownership, timeouts and process records. The plugin does not manage containers or devices. Earlier short runs used a 90-second external timeout. For GR00T, stay on `libero10-nvfp4` with `FLASHRT_ENABLE_GROOT_N17_FUSED=OFF`. Keep the old INT8 fused extension disabled.

Stop on a changed plan, unexpected library origin, tensor mismatch or timeout. Record the last completed stage, error and exit code. Reclaim only jobs belonging to the request. If process exit is uncertain or device monitoring looks abnormal, pause subsequent work and contact the operator. Never reset the device automatically or blindly retry. Missing outputs cannot count as successful requests or latency measurements.

## 04 · Before merging or releasing

- [ ] Run `python -I -S -B -m unittest discover -s tests` in a clean checkout. Extend [contract tests](tests/test_contracts.py) for rejected requests, asset changes, registration conflicts, call order and invalid inputs. Exercise real kernels separately.
- [ ] Check [package metadata](pyproject.toml), version, CLI, dependencies and wheel contents. Verify source, recipe and build digests. Exclude credentials, model assets, runtime logs and unreviewed binaries.
- [ ] Validate the plan and preview first. In an isolated environment, compare direct calls and platform calls with identical inputs, precision, build and timing boundaries. Record outputs, loaded extensions, errors and failures. Evaluate task quality and the native baseline separately.
- [ ] Record compatible versions, unresolved checks, known limitations and rollback steps. Review third-party terms, required notices, publication scope and release ownership.
