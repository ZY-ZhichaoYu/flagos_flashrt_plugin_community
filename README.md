<h1 align="center">
  <img src="docs/assets/banner.svg" alt="FlashRT for FlagScale — Python inference plugin" width="100%">
</h1>

<p align="center">
  <a href="https://github.com/ZY-ZhichaoYu/flagos_flashrt_plugin_community/tree/v0.1.0.dev4"><img src="https://img.shields.io/badge/version-0.1.0.dev4-14c8ff?style=flat-square" alt="Version 0.1.0.dev4"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-53ed96?style=flat-square" alt="License Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776ab?style=flat-square" alt="Python 3.11+">
  <a href="https://github.com/flashrt-project/FlashRT/tree/c3b7db03e0e47969c3c54e98206e4843b415eaa2"><img src="https://img.shields.io/badge/FlashRT-PR%20%23328%20(c3b7db03)-ffd050?style=flat-square" alt="FlashRT PR #328"></a>
  <a href="https://github.com/flagos-ai/FlagScale/tree/703ab41586aaea80c345ce008ce0c2c98a1c8494"><img src="https://img.shields.io/badge/FlagScale-V1%20(703ab415)-a78bfa?style=flat-square" alt="FlagScale V1"></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#highlights">Highlights</a>　·　
  <a href="#quickstart">Quick Start</a>　·　
  <a href="#benchmarks">Benchmarks</a>　·　
  <a href="#adapters">Adapters</a>　·　
  <a href="#architecture">Architecture</a>　·　
  <a href="REPRODUCE.md">Build &amp; Run</a>　·　
  <a href="MAINTENANCE.md">Maintenance</a>
</p>

<p align="center">
  <strong>One minimal, auditable Python plugin connecting <a href="https://github.com/flagos-ai/FlagScale/tree/703ab41586aaea80c345ce008ce0c2c98a1c8494">FlagScale V1</a> to source-built <a href="https://github.com/flashrt-project/FlashRT/tree/c3b7db03e0e47969c3c54e98206e4843b415eaa2">FlashRT</a></strong><br>
  Unified session API &amp; process-local backend registration for embodied VLA (<strong>π0.5</strong>, <strong>GR00T N1.7</strong>) and LLM (<strong>Qwen3-4B</strong>) models.
</p>

---

<a id="highlights"></a>
## ✨ Highlights

| Zero-Touch Platform Integration | Lightweight &amp; Easy to Maintain | Bitwise-Verified Same-Wheel Parity | Safety &amp; Provenance Guards |
| :--- | :--- | :--- | :--- |
| Registers `flashrt` into FlagScale V1 `RunnerFactory` in-process. **0 lines edited** in FlagScale source. | **8 Python modules · 688 physical LOC** (573 SLOC) and 0 runtime core dependencies. Upgrading to FlashRT PR #328 touched only **4 files (`+65 / −18` LOC)**. | **48/48 B/C pairs bitwise identical** across π0.5, GR00T N1.7 and Qwen3-4B on the **same `0.1.0.dev4` wheel** (`< 0.03 ms` delta). | Enforces read-only mounts and SHA-256 tree/extension/weight checks before importing GPU code; **blocks experimental fused kernels** on 36-SM GPUs. |

> [!CAUTION]
> **GPU Safety Boundary (`control` vs `static-only`):** Only the `control` build (`FLASHRT_ENABLE_PI05_FUSED_NVFP4=OFF`, `FLASHRT_ENABLE_GROOT_N17_FUSED=OFF`) is permitted on GPU. The `static-only` build is strictly for offline `cuobjdump` / symbol review and must **never** be mounted into a GPU container or imported on 36-SM GPUs.

---

<a id="architecture"></a>
## 🧭 Architecture

![FlagScale dispatches a worker that checks the plan. Each FlashRT session returns actions or last-position logits for one model.](docs/assets/flow.svg)

1. **Dispatch (`flagscale_backend.py`)** — Launcher process calls `register(worker, output)` before invoking pinned FlagScale V1 CLI (`--dryrun` for preview, `--test` for plan/inference). Default FlagScale CLI never auto-discovers this plugin.
2. **Verify (`integrity.py`)** — Before importing `torch` or `flash_rt`, `plan(request)` verifies read-only mounts, full Git-blob tree SHA-256 of FlashRT/FlagScale, build manifest `extensions.sha256`, and model checkpoint hashes.
3. **Execute (`__init__.py` → Adapter)** — A fresh worker calls `open_session(request, expected=report)`, runs `prepare(...)` once, reuses `infer(...)` / `predict(...)` with near-zero Python overhead, and reports mapped `.so` files via `evidence()`.

---

<a id="quickstart"></a>
## 🚀 Quick Start (Offline · CPU Only · 30 Seconds)

> [!TIP]
> Everything below requires **only Python 3.11+ standard library** — no GPU, no model weights, and no network downloads.

```sh
git clone https://github.com/ZY-ZhichaoYu/flagos_flashrt_plugin_community.git
cd flagos_flashrt_plugin_community

# 1. Run all 12 offline contract tests (simulated FlagScale V1 Runner)
python -I -S -B -m unittest discover -s tests

# 2. Generate a validated four-field request & single-host FlagScale preview config
python -I -S -B examples/quickstart.py pi05-skinny
python -I -S -B examples/preview.py groot

# 3. Inspect CLI version and static model/precision registry
cd src
python -B -S -m flagos_flashrt_plugin --version
python -B -S -m flagos_flashrt_plugin models
cd ..
```

- Supported example targets: `pi05`, `pi05-skinny`, `groot`, `qwen3`.
- [quickstart.py](examples/quickstart.py) returns `assets_checked: false` until read-only mounts are supplied with `--check-assets`; its CLI entrypoint never invokes the GPU helper `one_call`.
- [preview.py](examples/preview.py) returns `platform_launched: false` by default; pass `--dryrun-in /work/preview01` in a FlagScale V1 CPU container for a real dry run against [no_inference.py](examples/no_inference.py).

---

<a id="benchmarks"></a>
## 📊 Same-Wheel Verification Results

![FlagScale V1 + FlashRT 0.1.0.dev4 benchmark summary on RTX 5060 Ti 16 GB](docs/assets/benchmarks.svg)

All runs below executed serially in isolated, offline, read-only containers on **RTX 5060 Ti 16 GB (SM120, 36 SMs)** using the **same `0.1.0.dev4` wheel** and **`c3b7db03` safe `control` build** (1 first + 2 warmup + 9 timed calls across 3 synthetic inputs; synchronized policy-API latency excluding launch, loading, preprocessing, and denormalization):

| Model &amp; Profile | Precision | Workload | Direct `B` Median | FlagScale V1 + `dev4` `C` Median | `C` First Call | `B/C` Bitwise | Peak VRAM |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **π0.5** · `flagscale-hf457` | `bf16` | 50-step · 144 tok | `96.782 ms` | **`96.737 ms`** | `97.252 ms` | `12/12` | `12,596 MiB` |
| **π0.5** · `flagscale-hf457-nvfp4-skinny` | `nvfp4` | 50-step · 144 tok | `33.082 ms` | **`33.088 ms`** | `34.260 ms` | `12/12` | `12,634 MiB` |
| **GR00T N1.7** · `libero10-nvfp4` | `fp16-fp8-nvfp4` | 40-step · 149 tok | `23.917 ms` | **`23.946 ms`** | `513.725 ms` | `12/12` | `8,128 MiB` |
| **Qwen3-4B** · `prefill-last` | `bf16` | 64 tok prefill | `22.547 ms` | **`22.545 ms`** | `84.783 ms` | `12/12` | `8,010 MiB` |

> [!NOTE]
> **Accuracy, workload &amp; hardware boundaries (read before quoting numbers):**
> - **π0.5 accuracy vs frozen FlagScale native baseline (A2, `229.289 ms`):** BF16 achieves restored relative L2 `0.00503` (`0/150` dim-7 sign flips). NVFP4 Skinny drops latency `2.92×` vs BF16, but restored relative L2 rises to `0.42674` (`7/150` dim-7 sign flips on seed 4100) — keep **BF16** as the accuracy reference and **Skinny** as an experimental speed profile.
> - **π0.5 light-load check (`*` in chart):** In an isolated workload-aligned experiment on the exact same safe `control` build (`chunk_size=10`, 10 denoising steps, 13-token no-state prompt, matching PR #328's workload shape without enabling experimental fused kernels), π0.5 NVFP4 Skinny reached **`21.412 ms` (B) / `21.387 ms` (C)** with `12/12` bitwise match (not added as a registered `dev4` profile).
> - **PR #328 5090 fused kernels (`3.87 / 3.50 ms`):** Require 68–101 KiB dynamic shared memory/block (`≤ 1` resident block/SM) with 72–168 grid blocks and cross-block waiting — fits concurrently on RTX 5090 (170 SMs), but exceeds 36-SM RTX 5060 Ti resident capacity (`0` GPU runs on 5060 Ti).
> - **Qwen3-4B cross-version parity:** `B.npz` and `C.npz` on `c3b7db03` + `dev4` are bit-for-bit identical to the earlier `bd212862` + `dev2` baseline (`22.540 ms`, 0 regression).

---

<a id="adapters"></a>
## 🧩 Model Adapters

| Adapter | Model ID | Precision | Profiles | Single-Call Input → Output |
| :--- | :--- | :---: | :--- | :--- |
| [pi05.py](src/flagos_flashrt_plugin/pi05.py) | `lerobot/pi05_libero_finetuned_v044` | `bf16` / `nvfp4` | `upstream`<br>`flagscale-hf457`<br>`flagscale-hf457-nvfp4-skinny` | 2×`224×224` views, valid token IDs &amp; noise → normalized actions `[1,50,7]` |
| [groot.py](src/flagos_flashrt_plugin/groot.py) | `nvidia/GR00T-N1.7-LIBERO` | `fp16-fp8-nvfp4` | `libero10-nvfp4` | Dual processed views, fixed layout, state &amp; noise → `[1,40,132]` |
| [qwen3.py](src/flagos_flashrt_plugin/qwen3.py) | `Qwen/Qwen3-4B` | `bf16` | `prefill-last` | 1–128 token IDs → last-position logits `[1,151936]` |

- `flagscale-hf457` scales the PaliGemma visual projection weights and bias in memory by `1/√2048` to align with Transformers 4.57.6 without modifying weights on disk.
- `flagscale-hf457-nvfp4-skinny` enforces 36-SM SM120, 144 valid tokens, and `FLASHRT_PI05_SKINNY_PDL=0`, then checks active kernel flags via `check_skinny`.
- Use `precision_for(model, profile)` or read `profile_precision[profile]` from `available_models()` when constructing requests.

<details>
<summary><strong>📦 Read-only mount layout &amp; local plan verification (click to expand)</strong></summary>

Default container mounts defined in [Layout](src/flagos_flashrt_plugin/integrity.py) (all Linux read-only; Python API also accepts custom absolute paths):

| Mount Path | Expected Contents |
| :--- | :--- |
| `/src/FlashRT` | Pinned `c3b7db03` tree with the [three SM120 libraries](src/flagos_flashrt_plugin/artifacts.py) under `flash_rt/` (`control` build only) |
| `/src/FlagScale` | Pinned `703ab415` tree (verified separately by the platform launcher) |
| `/provenance/extensions.sha256` | Trusted local build manifest (`<sha256>  src/flash_rt/<name>.so` per line) |
| `/weights` | Single model checkpoint only (`pi05`: `config.json` + `model.safetensors`; `groot` &amp; `qwen3`: full manifest files, sizes &amp; SHA-256) |

Run a read-only plan check (returns `submitted_to_platform: false`, never imports GPU code):

```sh
cd src
python -B -S -m flagos_flashrt_plugin plan lerobot/pi05_libero_finetuned_v044 \
  --profile flagscale-hf457-nvfp4-skinny --id review-pi05-skinny
cd ..
```

Example four-field request payload:

```json
{
  "request_id": "review-pi05-skinny",
  "model": "lerobot/pi05_libero_finetuned_v044",
  "precision": "nvfp4",
  "profile": "flagscale-hf457-nvfp4-skinny"
}
```

</details>

<details>
<summary><strong>🗂️ Repository layout (30 files · 0 weights · 0 prebuilt binaries)</strong></summary>

```text
flagos_flashrt_plugin_community/
├── src/flagos_flashrt_plugin/
│   ├── __init__.py            # Public API: available_models, precision_for, plan, open_session, infer
│   ├── __main__.py            # CLI entrypoint: --version, models, plan
│   ├── flagscale_backend.py   # Process-local FlagScale V1 RunnerFactory registration (0 edits to FlagScale)
│   ├── integrity.py           # Read-only mount, Git-blob tree SHA-256 & reject_fused guards
│   ├── artifacts.py           # SM120 extension manifest & tensor/checkpoint validators
│   ├── pi05.py                # π0.5 adapter (upstream / flagscale-hf457 / flagscale-hf457-nvfp4-skinny)
│   ├── groot.py               # GR00T N1.7 adapter (libero10-nvfp4, FUSED=OFF guard)
│   └── qwen3.py               # Qwen3-4B adapter (prefill-last BF16)
├── recipes/                   # Pinned source staging, control/static-only build script & asset manifests
├── examples/                  # Offline quickstart, FlagScale V1 preview & placeholder worker
├── tests/                     # 12 stdlib-only offline contract tests
├── docs/assets/               # Vector banner, call-path diagram & benchmark chart
├── README.md / README.zh-CN.md
├── REPRODUCE.md / REPRODUCE.zh-CN.md
├── MAINTENANCE.md / MAINTENANCE.zh-CN.md
├── pyproject.toml
└── LICENSE                    # Apache License 2.0
```

</details>

---

## 📚 Documentation &amp; Guides

| Document | English | 简体中文 |
| :--- | :--- | :--- |
| **Build, Mount &amp; Run Guide** | [REPRODUCE.md](REPRODUCE.md) | [REPRODUCE.zh-CN.md](REPRODUCE.zh-CN.md) |
| **Maintenance, Safety &amp; Upgrade Checklist** | [MAINTENANCE.md](MAINTENANCE.md) | [MAINTENANCE.zh-CN.md](MAINTENANCE.zh-CN.md) |
| **Previous `dev3` Tag (`bd212862`)** | [`v0.1.0.dev3`](https://github.com/ZY-ZhichaoYu/flagos_flashrt_plugin_community/tree/v0.1.0.dev3) | [`v0.1.0.dev3`](https://github.com/ZY-ZhichaoYu/flagos_flashrt_plugin_community/tree/v0.1.0.dev3) |

---

## 📄 Scope &amp; License

This plugin repository is released under the **[Apache License 2.0](LICENSE)**. It contains only the plugin source, examples, offline tests, build recipes, and asset manifests — no model weights, third-party binaries, runtime logs, or credentials. The caller owns job isolation, GPU idle checks, timeouts, preprocessing, and result archiving. Robotics adapters target **offline synthetic tensors only** and never control physical hardware.

Please review the separate licenses and terms of **FlashRT**, **FlagScale**, **CUTLASS**, tokenizers, and each model checkpoint before use or redistribution.
