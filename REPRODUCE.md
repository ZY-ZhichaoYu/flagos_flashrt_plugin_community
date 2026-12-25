# From offline checks to a GPU call

**English** · [简体中文](REPRODUCE.zh-CN.md)　|　[Home](README.md)

**0.1.0.dev3** — Start in the repository root. The [recipes](recipes/) describe a pinned build. Supply your own model files, runtime dependencies and job manager.

## 01 · Check the interface on CPU

Python 3.11+ is sufficient. These commands run offline without starting FlagScale or using a GPU.

```sh
python -I -S -B -m unittest discover -s tests
python -I -S -B examples/quickstart.py qwen3
python -I -S -B examples/preview.py qwen3
cd src
python -B -S -m flagos_flashrt_plugin --version
python -B -S -m flagos_flashrt_plugin models
cd ..
```

[Quickstart](examples/quickstart.py) prints a request and [preview](examples/preview.py) prints a configuration. Substitute `pi05` or `groot` for `qwen3`. The [CLI](src/flagos_flashrt_plugin/__main__.py) exposes only `models` and `plan`. Installing a verified local wheel adds the `flagos-flashrt` command.

## 02 · Prepare the pinned sources and read-only assets

Review the applicable terms before obtaining any assets. Prepare source archives online, then build and run in separate isolated environments. Paths below follow [Layout](src/flagos_flashrt_plugin/integrity.py).

1. **Stage sources.** Use a fresh destination. The [staging script](recipes/stage_public.py) downloads and verifies source trees only. Check the generated `*.source.json` files against the full revisions in the script.

   ```sh
   python -I -S -B recipes/stage_public.py upstream FlashRT FlagScale cutlass
   ```

   | Project | Pinned commit |
   |---|---|
   | FlashRT | [bd212862](https://github.com/flashrt-project/FlashRT/tree/bd21286295860f81b6f4e5d3e425ecfb06f8873e) |
   | FlagScale | [703ab415](https://github.com/flagos-ai/FlagScale/tree/703ab41586aaea80c345ce008ce0c2c98a1c8494) |
   | CUTLASS | [da5e086d](https://github.com/NVIDIA/cutlass/tree/da5e086dab31d63815acafdac9a9c5893b1c69e2) |

2. **Compile.** Use an offline Linux x86-64 container without GPU access. Provide CUDA 13.0 development tools, G++, CMake, Ninja, pybind11, readelf and CPython 3.12. Mount the staged directory read-only at `/upstream` and an empty writable directory at `/build`. Set `BUILD_PYTHON` to the interpreter with pybind11. Run [the build script](recipes/build_rtx.sh) with `bash recipes/build_rtx.sh sm120`. Require exit code 0, `BUILD_OK`, `FLASHRT_ENABLE_GROOT_N17_FUSED=OFF` and hashes for [all three extensions](src/flagos_flashrt_plugin/artifacts.py).
3. **Mount the outputs read-only.** Map `/build/src` to `/src/FlashRT` and `/build/extensions.sha256` to `/provenance/extensions.sha256`. For platform preview, mount FlagScale at `/src/FlagScale`. Mount the chosen checkpoint at `/weights` using the relative paths in the [π0.5](recipes/pi05_assets.json), [GR00T](recipes/groot_assets.json) or [Qwen3](recipes/qwen3_assets.json) manifest. The plugin never fetches weights.
4. **Install runtime dependencies separately.** The [trial extra](pyproject.toml) declares only PyYAML and NumPy. The reference environment used CPython 3.12.3, PyTorch 2.14.1+cu130, Transformers 4.57.6 and safetensors 0.6.2. Supply the driver, CUDA runtime and upstream dependencies. The dependency review found gaps for `hf-xet` and `lazy-importer`. A complete lockfile has yet to be verified with a clean install.

<a id="preview"></a>
## 03 · Check platform dispatch and model assets separately

**Platform preview.** Install FlagScale V1 dependencies and PyYAML in a Linux CPU container. Provide a writable `/work` with no existing `preview01` directory.

```sh
FLAGSCALE_USE_V1=1 CUDA_VISIBLE_DEVICES="" python -I -B examples/preview.py qwen3 --dryrun-in /work/preview01
```

Expect `PREVIEW_ONLY`. This checks the platform source, process-local registration, child configuration and generated command. The [placeholder worker](examples/no_inference.py) refuses inference. Preview skips model assets.

**Model plan.** With the runtime mounts ready, choose one of these commands. The second requires an installed plugin.

```sh
python -I -S -B examples/quickstart.py qwen3 --check-assets
flagos-flashrt plan Qwen/Qwen3-4B --profile prefill-last --id review-q3
```

Keep the request ID and the returned `plan` or `local_plan`. The check verifies the FlashRT tree, extensions and model files without loading a model or submitting a task. GPU execution still needs separate verification.

## 04 · Start a trusted worker

The [session API](src/flagos_flashrt_plugin/__init__.py) separates planning from inference. Pass the original request and approved plan unchanged to a fresh process with the same plugin, mounts and one visible SM120 GPU. Call the second function only in that worker.

```python
import flagos_flashrt_plugin as plugin

def make_plan():
    req = dict(request_id="review-q3", model="Qwen/Qwen3-4B",
               precision="bf16", profile="prefill-last")
    return req, plugin.plan(req)

def run_worker(req, approved_plan, ids):
    if not isinstance(approved_plan, dict):
        raise ValueError("missing approved plan")
    session = plugin.open_session(req, expected=approved_plan)
    import torch
    with torch.no_grad():
        session.prepare(ids=ids)
        logits = plugin.infer(session, ids=ids)
        torch.cuda.synchronize()
        return logits, session.evidence()
```

`open_session` recomputes the plan. Prepare once per session and reuse `infer`. Supply IDs from the model tokenizer. See [one_call](examples/quickstart.py) for all three models. For FlagScale dispatch, provide a real worker, check the request and collect the result as described in [Maintenance](MAINTENANCE.md).

## 05 · Input contracts

Use contiguous tensors on `cuda:0`. Pass token IDs as lists of Python integers and keep the prompt length fixed within a session.

| Adapter | Preparation and inference | Output |
|---|---|---|
| [Qwen3](src/flagos_flashrt_plugin/qwen3.py) | Both calls take 1–128 `ids` in 0–151935 | BF16 `[1,151936]` last-position logits |
| [π0.5](src/flagos_flashrt_plugin/pi05.py) | Prepare with FP32 `pixels` of shape `[2,3,224,224]` in [0,1] and 1–200 valid `ids`. Add FP32 `noise` of shape `[1,50,32]` for inference. | FP32 `[1,50,7]` normalized actions |
| [GR00T](src/flagos_flashrt_plugin/groot.py) | Prepare with `aux`. Add FP32 `state` of shape `[1,1,132]` and BF16 `noise` of shape `[1,40,132]` for inference. | FP32 `[1,40,132]` for offline validation |

For GR00T, set every `FLASHRT_GROOT_N17_` variable listed in the adapter's `ENV`, including empty strings. Supply processed pixels and IDs from `FRAME` and the four `LAYOUT` tensors in `aux`. Preserve both identity and contents of the grid, visual mask and rotary position tensors. The caller handles image processing, tokenization, action denormalization and task evaluation.
