<h1 align="center"><img src="docs/assets/banner.svg" alt="FlashRT for FlagScale" width="100%"></h1>

<p align="center"><strong>English</strong> · <a href="README.zh-CN.md">简体中文</a></p>
<p align="center"><a href="#quickstart">Quick start</a>　·　<a href="#models">Adapters</a>　·　<a href="REPRODUCE.md">Build &amp; run</a>　·　<a href="MAINTENANCE.md">Maintenance</a></p>

**Run vision-language-action and text models through one Python interface.** This independent plugin registers a backend with [FlagScale V1](https://github.com/flagos-ai/FlagScale/tree/703ab41586aaea80c345ce008ce0c2c98a1c8494). Your worker verifies the plan and starts a [source-built FlashRT](https://github.com/flashrt-project/FlashRT/tree/bd21286295860f81b6f4e5d3e425ecfb06f8873e) session with one model adapter.

![FlagScale dispatches a worker that checks the plan. Each FlashRT session returns actions or last-position logits for one model.](docs/assets/flow.svg)

> **0.1.0.dev3 · Independent prototype**
> FlagScale does not discover this plugin automatically. The examples below need only Python 3.11+ and run offline after cloning. For GPU inference, follow the [build and runtime guide](REPRODUCE.md).

<a id="quickstart"></a>
## 01 · Quick start

```sh
git clone https://github.com/ZY-ZhichaoYu/flagos_flashrt_plugin_community.git
cd flagos_flashrt_plugin_community
python -I -S -B examples/quickstart.py pi05
python -I -S -B examples/preview.py qwen3
python -I -S -B -m unittest discover -s tests
```

[Quickstart](examples/quickstart.py) prints a four-field request. Expect `assets_checked: false` until you supply read-only mounts and pass `--check-assets`. The CLI example never calls the GPU helper `one_call`.

[Preview](examples/preview.py) prints a single-host configuration with `platform_launched: false`. A [real platform dry run](REPRODUCE.md#preview) requires FlagScale and a fresh output directory. The [placeholder worker](examples/no_inference.py) refuses to run inference.

Both examples accept `pi05`, `groot` and `qwen3`. The [contract tests](tests/test_contracts.py) use a simulated Runner.

<a id="models"></a>
## 02 · Model adapters

| Model ID · source | Precision | Profile | Input → output |
|---|---|---|---|
| [lerobot/pi05_libero_finetuned_v044](src/flagos_flashrt_plugin/pi05.py) | `bf16` | `upstream` or `flagscale-hf457` | Two 224×224 views, 1–200 token IDs and noise → normalized actions `[1,50,7]` |
| [nvidia/GR00T-N1.7-LIBERO](src/flagos_flashrt_plugin/groot.py) | `fp16-fp8-nvfp4` | `libero10-nvfp4` | Two processed views, fixed layout, state and noise → `[1,40,132]` |
| [Qwen/Qwen3-4B](src/flagos_flashrt_plugin/qwen3.py) | `bf16` | `prefill-last` | 1–128 token IDs → last-position logits `[1,151936]` |

For π0.5, `upstream` uses the upstream frontend. The `flagscale-hf457` profile scales the visual projection weights and bias in memory by `1/√2048` to match Transformers 4.57.6. GR00T targets `libero_10` and requires `FLASHRT_ENABLE_GROOT_N17_FUSED=OFF` and the adapter's `ENV` settings.

**Validation scope** — π0.5, Qwen3-4B and GR00T N1.7 were tested with dev1, dev2 and dev3 respectively. A single dev3 build has yet to complete GPU regression testing across all three models.

## 03 · Check a plan

Use the default read-only Linux mounts from [Layout](src/flagos_flashrt_plugin/integrity.py) or pass absolute paths via Python.

| Mount | Expected contents |
|---|---|
| `/src/FlashRT` | Pinned tree at `bd212862` with the [three SM120 libraries](src/flagos_flashrt_plugin/artifacts.py) under `flash_rt/` |
| `/src/FlagScale` | Pinned tree at `703ab415`, checked separately by the platform launcher |
| `/provenance/extensions.sha256` | Trusted local build manifest with one SHA-256 and `src/flash_rt/<name>.so` per line |
| `/weights` | One model only. π0.5 checks `config.json` and `model.safetensors`. GR00T and Qwen3 check the full file list, sizes and hashes. |

Exclude Git metadata and caches from source mounts. From the repository root, run the following after preparing the assets.

```sh
cd src
python -B -S -m flagos_flashrt_plugin models
python -B -S -m flagos_flashrt_plugin plan Qwen/Qwen3-4B --profile prefill-last --id review-q3
cd ..
```

Missing assets or mismatched hashes stop the check. A successful local plan reports `submitted_to_platform: false`. It does not exercise GPU kernels.

## 04 · Integrate and extend

- **[Session API](src/flagos_flashrt_plugin/__init__.py)** accepts four strings named `request_id`, `model`, `precision` and `profile`. IDs match `[a-z][a-z0-9-]{2,63}`. The CLI fills in precision. In a fresh worker, call `open_session(request, expected=report)`, run `prepare` once, reuse `infer` or `predict`, then inspect loaded extensions via `evidence()`.
- **[FlagScale backend](src/flagos_flashrt_plugin/flagscale_backend.py)** registers `flashrt` in the V1 Runner and its inference allowlist. Call `register(worker, output)` in the launcher process. Only single-host, single-process foreground execution is supported. Use `--dryrun` for preview. The `--test` action starts a worker for the specified stage.
- **[New adapters](MAINTENANCE.md)** declare the model ID, precision, profiles and extensions, implement checkpoint verification and engine methods, and join the explicit registry. Validate numerical behavior and performance separately.

## 05 · Further reading

- [Build and run](REPRODUCE.md) covers the CPU checks, runtime setup and tensor contracts.
- [Maintenance](MAINTENANCE.md) covers adapter changes, compatibility and release checks.

## 06 · Scope and licensing

This repository includes the plugin, examples, tests, build recipes and asset manifests. You supply the worker, dependencies, weights, resource checks, isolation, timeouts, preprocessing and result storage. The robotics examples cover offline tensors only and never control hardware.

No open-source license has been assigned to this plugin. Public visibility does not grant redistribution rights. Check the separate terms for FlashRT, FlagScale, CUTLASS and each model before use or distribution.
