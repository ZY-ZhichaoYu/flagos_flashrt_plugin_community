# 从离线检查到一次推理

[English](REPRODUCE.md) · **简体中文**　|　[主页](README.zh-CN.md)

**0.1.0.dev4**　命令从仓库根目录执行。构建配方位于 `recipes/`，已固定至 FlashRT PR #328（`c3b7db03`）。示例不包含权重、第三方库、完整运行环境或作业管理服务。

## 01 · 用标准库检查接口

使用 Python 3.11 及以上版本。以下命令不下载文件、不启动平台或 GPU。

```sh
python -I -S -B -m unittest discover -s tests
python -I -S -B examples/quickstart.py pi05
python -I -S -B examples/quickstart.py pi05-skinny
python -I -S -B examples/preview.py groot
python -I -S -B examples/quickstart.py qwen3
cd src
python -B -S -m flagos_flashrt_plugin --version
python -B -S -m flagos_flashrt_plugin models
cd ..
```

核对版本为 `0.1.0.dev4`，并检查 `models` 输出中的 `profile_precision`。[quickstart](examples/quickstart.py) 输出请求，[preview](examples/preview.py) 输出配置。[CLI](src/flagos_flashrt_plugin/__main__.py) 仅提供 `models` 和 `plan`。安装经核对的本地 wheel 后，命令名为 `flagos-flashrt`。

## 02 · 准备固定版本与安全版构建

以下绝对路径均为配方或 [Layout](src/flagos_flashrt_plugin/integrity.py) 约定的容器挂载点。先核对各项许可和来源。只有源码准备步骤需要访问公开仓库，编译和运行应分开隔离。

1. **源码。** 在获准联网的准备环境执行 `python -I -S -B recipes/stage_public.py upstream FlashRT FlagScale cutlass`，使用新目录。核对生成的 `*.source.json` 和 `*.inventory.json`：FlashRT 固定为 `c3b7db03`（PR #328，3,367 个文件），FlagScale 为 `703ab415`，CUTLASS 为 `da5e086d`。
2. **编译可用于推理的安全版 `control`。** 在无 GPU、断网的 Linux x86-64 构建容器内，准备 CUDA 13.0 开发工具链、G++、CMake、Ninja、pybind11、readelf 及 CPython 3.12。将上一步目录只读挂载到 `/upstream`，提供空的可写 `/build`，将 `BUILD_PYTHON` 指向含 pybind11 的解释器，执行：

   ```sh
   bash recipes/build_rtx.sh control
   ```

   确认 `/build/cmake/CMakeCache.txt` 中 `GPU_ARCH=120`、`FLASHRT_ENABLE_PI05_FUSED_NVFP4=OFF`、`FLASHRT_ENABLE_GROOT_N17_FUSED=OFF`、`FLASHRT_ENABLE_FUSED_SM89=OFF`，同时保留 `FLASHRT_ENABLE_PI05_SKINNY=ON` 与 `FLASHRT_ENABLE_PI05_NVFP4=ON`。确认退出码 0、`BUILD_OK` 及[三份库](src/flagos_flashrt_plugin/artifacts.py)的摘要。
3. **可选的 `static-only`（仅限离线静态审查，禁止上卡）。** 在另一独立无 GPU 容器和空目录中执行 `bash recipes/build_rtx.sh static-only` 可开启两条实验性融合开关，仅用于离线读取符号与 `cuobjdump` 资源用量。**禁止导入、挂入 GPU 容器或执行 `static-only` 产物。**
4. **运行挂载。** 将 `control` 的 `/build/src` 和 `/build/extensions.sha256` 分别只读映射到 `/src/FlashRT` 和 `/provenance/extensions.sha256`。平台预览与 C 路另需只读 `/src/FlagScale`。按 `recipes/pi05_assets.json`、`recipes/groot_assets.json` 或 `recipes/qwen3_assets.json` 单独核对目标模型，保持清单中的相对路径，只读挂载到 `/weights`。插件不代取权重。
5. **依赖。** [打包配置](pyproject.toml) 的 `trial` 只列 PyYAML 和 NumPy。参考环境为 CPython 3.12.3、PyTorch 2.14.1+cu130、Transformers 4.57.6、safetensors 0.6.2。调用方还需准备驱动、CUDA 运行库（含 cuBLASLt）和所选上游依赖。已有依赖审阅发现 `hf-xet`、`lazy-importer` 两项声明缺口，尚无经过干净安装验证的完整锁文件。

<a id="preview"></a>
## 03 · 分别检查平台预览和模型计划

**平台预览。** 在 Linux CPU 容器中预装 FlagScale V1 依赖和 PyYAML，不挂载 GPU。下例要求 `/work` 可写且目标子目录尚不存在。

```sh
FLAGSCALE_USE_V1=1 CUDA_VISIBLE_DEVICES="" python -I -B examples/preview.py pi05-skinny --dryrun-in /work/preview01
```

预期 `PREVIEW_ONLY`。脚本核对平台源码、进程内注册、子配置和生成的命令。[占位入口](examples/no_inference.py)会拒绝执行。预览不检查模型资产。

**模型计划。** 在具备运行挂载的环境中执行下列任一命令，第二条适用于已安装插件的环境。

```sh
python -I -S -B examples/quickstart.py pi05-skinny --check-assets
flagos-flashrt plan lerobot/pi05_libero_finetuned_v044 --profile flagscale-hf457-nvfp4-skinny --id review-pi05-skinny
```

分别读取输出中的 `plan` 或 `local_plan`，保留该次请求 ID。计划检查 FlashRT 源码、扩展和权重，不加载模型、提交平台任务或证明算子可运行。

## 04 · 由受信任的调用方启动 worker

以下为 [Python 会话接口](src/flagos_flashrt_plugin/__init__.py) 示例。计划阶段与 GPU 阶段分开执行。调用方需将核对通过的请求和计划原样传给全新进程，使用同版插件、相同挂载和单张可见 SM120。仅在具备运行条件且获准执行时调用第二个函数。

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

`open_session` 会重算计划并拒绝暴露实验性融合入口的扩展库。一个会话只做一次 `prepare`，随后可重复调用 `infer`。各模型的单次调用封装见 [one_call](examples/quickstart.py)。通过 FlagScale 派发时另需真实 worker、请求核对和回执收集，详见[维护说明](MAINTENANCE.zh-CN.md)。

## 05 · 输入边界

所有张量均需在 `cuda:0` 上连续存储。下表中的普通 ID 列表使用 Python 整数，固定同一会话的提示长度。

| 适配器 | 准备与推理输入 | 输出 |
|---|---|---|
| [Qwen3](src/flagos_flashrt_plugin/qwen3.py) | 两步均传 `ids`，长度 1–128，取值 0–151935 | BF16 `[1,151936]`，仅末位置 logits |
| [π0.5](src/flagos_flashrt_plugin/pi05.py) | 准备时传 `pixels` FP32 `[2,3,224,224]`，范围 0–1，另传有效 `ids`（BF16 为 1–200；`flagscale-hf457-nvfp4-skinny` 固定为 144）。推理再加 `noise` FP32 `[1,50,32]` | FP32 `[1,50,7]` 归一化动作 |
| [GR00T](src/flagos_flashrt_plugin/groot.py) | 准备时传 `aux`。推理另加 `state` FP32 `[1,1,132]` 和 `noise` BF16 `[1,40,132]` | FP32 `[1,40,132]`，仅供验证 |

- **π0.5 Skinny**：限定具备 36 个 SM 的 SM120、144 个有效 token，导入前须设置 `FLASHRT_PI05_SKINNY_PDL=0`。
- **GR00T**：按适配器的 `ENV` 设置带 `FLASHRT_GROOT_N17_` 前缀的变量，空串也要显式设置。`aux` 必须包含 `FRAME` 的预处理像素和 ID 以及 `LAYOUT` 的四个张量。保持网格、视觉掩码、旋转位置编码张量的对象与内容不变。图像预处理、分词、动作还原及任务评估均由调用方负责。
