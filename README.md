<h1 align="center"><img src="docs/assets/banner.svg" alt="FlashRT for FlagScale" width="100%"></h1>

<p align="center"><strong>English</strong> · <a href="README.zh-CN.md">简体中文</a></p>
<p align="center"><a href="#quickstart">Quick start</a>　·　<a href="#models">Adapters</a>　·　<a href="#results">Benchmarks</a>　·　<a href="REPRODUCE.md">Build &amp; run</a>　·　<a href="MAINTENANCE.md">Maintenance</a></p>

**Run vision-language-action and text models through one Python interface.** This independent plugin registers a backend with [FlagScale V1](https://github.com/flagos-ai/FlagScale/tree/703ab41586aaea80c345ce008ce0c2c98a1c8494). Your worker verifies the plan and starts a [source-built FlashRT](https://github.com/flashrt-project/FlashRT/tree/c3b7db03e0e47969c3c54e98206e4843b415eaa2) session (pinned to [PR #328](https://github.com/flashrt-project/FlashRT/pull/328)) with one model adapter.

![FlagScale dispatches a worker that checks the plan. Each FlashRT session returns actions or last-position logits for one model.](docs/assets/flow.svg)

> **0.1.0.dev4 · Independent prototype (Apache-2.0)**
> FlagScale does not discover this plugin automatically. The examples below need only Python 3.11+ and run offline after cloning. For GPU inference, follow the [build and runtime guide](REPRODUCE.md).
> **Safety boundary:** Only the `control` build (`FLASHRT_ENABLE_PI05_FUSED_NVFP4=OFF`, `FLASHRT_ENABLE_GROOT_N17_FUSED=OFF`) is permitted on GPU. The `static-only` build is for offline static inspection only.

<a id="quickstart"></a>
## 01 · Quick start

```sh
git clone https://github.com/ZY-ZhichaoYu/flagos_flashrt_plugin_community.git
cd flagos_flashrt_plugin_community
python -I -S -B examples/quickstart.py pi05-skinny
python -I -S -B examples/preview.py groot
python -I -S -B -m unittest discover -s tests
```

[Quickstart](examples/quickstart.py) prints a four-field request. Expect `assets_checked: false` until you supply read-only mounts and pass `--check-assets`. The CLI example never calls the GPU helper `one_call`.

[Preview](examples/preview.py) prints a single-host configuration with `platform_launched: false`. A [real platform dry run](REPRODUCE.md#preview) requires FlagScale and a fresh output directory. The [placeholder worker](examples/no_inference.py) refuses to run inference.

Both examples accept `pi05`, `pi05-skinny`, `groot` and `qwen3`. The [contract tests](tests/test_contracts.py) use a simulated Runner (12 offline tests).

<a id="models"></a>
## 02 · Model adapters

| Model ID · source | Precision | Profile | Input → output |
|---|---|---|---|
| [lerobot/pi05_libero_finetuned_v044](src/flagos_flashrt_plugin/pi05.py) | `bf16` | `upstream` or `flagscale-hf457` | Two 224×224 views, 1–200 token IDs and noise → normalized actions `[1,50,7]` |
| [lerobot/pi05_libero_finetuned_v044](src/flagos_flashrt_plugin/pi05.py) | `nvfp4` | `flagscale-hf457-nvfp4-skinny` | Same 2×224×224 views, 144 token IDs and noise → normalized actions `[1,50,7]` (SM120 36-SM, `FLASHRT_PI05_SKINNY_PDL=0`) |
| [nvidia/GR00T-N1.7-LIBERO](src/flagos_flashrt_plugin/groot.py) | `fp16-fp8-nvfp4` | `libero10-nvfp4` | Two processed views, fixed layout, state and noise → `[1,40,132]` |
| [Qwen/Qwen3-4B](src/flagos_flashrt_plugin/qwen3.py) | `bf16` | `prefill-last` | 1–128 token IDs → last-position logits `[1,151936]` |

For π0.5, `upstream` uses the upstream frontend; `flagscale-hf457` scales the visual projection weights and bias in memory by `1/√2048` to match Transformers 4.57.6; `flagscale-hf457-nvfp4-skinny` keeps the same projection alignment and enables the safe non-fused NVFP4 Skinny path. GR00T targets `libero_10` and requires `FLASHRT_ENABLE_GROOT_N17_FUSED=OFF` and the adapter's `ENV` settings.

`models` keeps each model's default `precision` and adds per-profile `profile_precision`. Call `precision_for(model, profile)` when building requests.

<a id="results"></a>
## 03 · Same-wheel validation summary (RTX 5060 Ti 16 GB · `control` build)

All four rows below ran on the exact same `0.1.0.dev4` wheel and `c3b7db03` `control` build in isolated offline containers (1 first + 2 warmup + 9 timed calls across 3 synthetic inputs; steady policy-API wall time with GPU synchronization, excluding launch/loading/preprocessing/denormalization):

| Configuration | FlashRT direct B median | FlagScale V1 + `dev4` C median | C first call | B/C bitwise match | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| π0.5 BF16 (`flagscale-hf457`, 50-step / 144 tok) | `96.782 ms` | `96.737 ms` | `97.252 ms` | `12/12` | `12,596 MiB` |
| π0.5 NVFP4 Skinny (`flagscale-hf457-nvfp4-skinny`, 50-step / 144 tok) | `33.082 ms` | `33.088 ms` | `34.260 ms` | `12/12` | `12,634 MiB` |
| GR00T N1.7 NVFP4 (`libero10-nvfp4`, 40-step / 149 tok) | `23.917 ms` | `23.946 ms` | `513.725 ms` | `12/12` | `8,128 MiB` |
| Qwen3-4B BF16 (`prefill-last`, 64 tok) | `22.547 ms` | `22.545 ms` | `84.783 ms` | `12/12` | `8,010 MiB` |

- **Upgrade footprint (`dev3` → `dev4` for FlashRT PR #328):** 4 runtime files modified (`+65 / −18` lines across `pi05.py`, `integrity.py`, `__init__.py`, `__main__.py`); `flagscale_backend.py`, `groot.py`, `qwen3.py` and FlagScale source had **0 lines changed**.
- **Precision & scope notes:** Compared with the frozen native FlagScale π0.5 baseline (A2, 50-step / 144 tok), BF16 restored relative L2 is `0.00503` (`0/150` dim-7 sign flips), whereas NVFP4 Skinny is `0.42674` (`7/150` dim-7 sign flips on seed 4100) — keep BF16 as the accuracy baseline and treat Skinny as an experimental speed profile. In a separate workload-aligned check on the same safe `control` build (`chunk_size=10`, 10 steps, 13-token no-state prompt), π0.5 NVFP4 Skinny reached `21.412 ms` (B) / `21.387 ms` (C) with `12/12` bitwise match (not added as a registered profile in `dev4`). Experimental fused kernels from PR #328 were statically checked only (`0` GPU runs on 36-SM RTX 5060 Ti).

## 04 · Check a plan

Use the default read-only Linux mounts from [Layout](src/flagos_flashrt_plugin/integrity.py) or pass absolute paths via Python.

| Mount | Expected contents |
|---|---|
| `/src/FlashRT` | Pinned tree at `c3b7db03` with the [three SM120 libraries](src/flagos_flashrt_plugin/artifacts.py) under `flash_rt/` (`control` build only) |
| `/src/FlagScale` | Pinned tree at `703ab415`, checked separately by the platform launcher |
| `/provenance/extensions.sha256` | Trusted local build manifest with one SHA-256 and `src/flash_rt/<name>.so` per line |
| `/weights` | One model only. π0.5 checks `config.json` and `model.safetensors`. GR00T and Qwen3 check the full file list, sizes and hashes. |

Exclude Git metadata and caches from source mounts. From the repository root, run the following after preparing the assets.

```sh
cd src
python -B -S -m flagos_flashrt_plugin --version
python -B -S -m flagos_flashrt_plugin models
python -B -S -m flagos_flashrt_plugin plan lerobot/pi05_libero_finetuned_v044 --profile flagscale-hf457-nvfp4-skinny --id review-pi05-skinny
cd ..
```

Missing assets or mismatched hashes stop the check. A successful local plan reports `submitted_to_platform: false`. It does not exercise GPU kernels.

## 05 · Integrate and extend

- **[Session API](src/flagos_flashrt_plugin/__init__.py)** accepts four strings named `request_id`, `model`, `precision` and `profile`. IDs match `[a-z][a-z0-9-]{2,63}`. The CLI fills in precision from `precision_for(model, profile)`. In a fresh worker, call `open_session(request, expected=report)`, run `prepare` once, reuse `infer` or `predict`, then inspect loaded extensions via `evidence()`.
- **[FlagScale backend](src/flagos_flashrt_plugin/flagscale_backend.py)** registers `flashrt` in the V1 Runner and its inference allowlist. Call `register(worker, output)` in the launcher process. Only single-host, single-process foreground execution is supported. Use `--dryrun` for preview. The `--test` action starts a worker for the specified stage.
- **[New adapters](MAINTENANCE.md)** declare the model ID, precision, profiles and extensions, implement checkpoint verification and engine methods, and join the explicit registry. Validate numerical behavior and performance separately.

## 06 · Further reading

- [Build and run](REPRODUCE.md) covers the CPU checks, `control` vs `static-only` builds, runtime setup and tensor contracts.
- [Maintenance](MAINTENANCE.md) covers `dev3 → dev4` upgrade checks, adapter boundaries, safety guards and release checklists.

## 07 · Scope and licensing

This plugin repository is licensed under the [Apache License 2.0](LICENSE). It includes only the plugin, examples, tests, build recipes and asset manifests. You supply the worker, dependencies, weights, resource checks, isolation, timeouts, preprocessing and result storage. The robotics examples cover offline synthetic tensors only and never control hardware.

Check the separate licenses and terms for FlashRT, FlagScale, CUTLASS, tokenizers and each model checkpoint before use or distribution.
