<h1 align="center"><img src="docs/assets/banner.svg" alt="FlashRT 接入 FlagScale" width="100%"></h1>

<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="#quickstart">快速上手</a>　·　<a href="#models">模型适配器</a>　·　<a href="#results">实测摘要</a>　·　<a href="REPRODUCE.zh-CN.md">构建与运行</a>　·　<a href="MAINTENANCE.zh-CN.md">维护指南</a></p>

**用同一套 Python 接口调用视觉语言动作模型和文本模型。** 这个独立插件在 [FlagScale V1](https://github.com/flagos-ai/FlagScale/tree/703ab41586aaea80c345ce008ce0c2c98a1c8494) 中注册推理后端，由调用方的 worker 运行[从源码构建的 FlashRT](https://github.com/flashrt-project/FlashRT/tree/c3b7db03e0e47969c3c54e98206e4843b415eaa2)（已同步至 [PR #328](https://github.com/flashrt-project/FlashRT/pull/328)）。每次会话选择一个适配器。

![FlagScale 通过 worker 校验计划，FlashRT 会话按模型返回动作张量或末位置 logits](docs/assets/flow.svg)

> **0.1.0.dev4 · 独立原型（Apache-2.0）**　默认 FlagScale CLI 不会自动发现此插件。下方示例只需 Python 3.11+，不下载权重，不使用 GPU。真实推理请参阅[复现指南](REPRODUCE.zh-CN.md)。
> **安全边界：** 只允许安全版 `control` 构建（`FLASHRT_ENABLE_PI05_FUSED_NVFP4=OFF`、`FLASHRT_ENABLE_GROOT_N17_FUSED=OFF`）进入推理环境。`static-only` 融合构建仅供离线静态审查，禁止上卡。

<a id="quickstart"></a>
## 01 · 快速上手

```sh
git clone https://github.com/ZY-ZhichaoYu/flagos_flashrt_plugin_community.git
cd flagos_flashrt_plugin_community
python -I -S -B examples/quickstart.py pi05-skinny
python -I -S -B examples/preview.py groot
python -I -S -B -m unittest discover -s tests
```

[quickstart](examples/quickstart.py) 输出四字段请求。保留 `assets_checked: false` 表示尚未检查资产；在准备好只读挂载的环境可加 `--check-assets` 生成计划。命令行入口不会调用同文件中的 GPU 辅助函数 `one_call`。

[preview](examples/preview.py) 输出单机配置，默认只生成示例（`platform_launched: false`）。在安装 FlagScale V1 依赖并设置 `FLAGSCALE_USE_V1=1` 的 Linux CPU 容器内，使用 `--dryrun-in /work/preview01` 可执行真实平台预览；预览目标 [no_inference.py](examples/no_inference.py) 明确拒绝执行推理。

两个示例均支持 `pi05`、`pi05-skinny`、`groot` 与 `qwen3`。[契约测试](tests/test_contracts.py)用模拟 Runner 检查接口行为（共 12 项离线测试）。

<a id="models"></a>
## 02 · 模型与输入约定

| 模型 ID | `precision` | `profile` | 单次调用的输入与输出 |
|---|---|---|---|
| [lerobot/pi05_libero_finetuned_v044](src/flagos_flashrt_plugin/pi05.py) | `bf16` | `upstream`、`flagscale-hf457` | 两路 224×224 图像、1–200 个有效 token 和噪声，返回 `[1,50,7]` 归一化动作 |
| [lerobot/pi05_libero_finetuned_v044](src/flagos_flashrt_plugin/pi05.py) | `nvfp4` | `flagscale-hf457-nvfp4-skinny` | 同上两路 224×224 图像、144 个有效 token 和噪声，返回 `[1,50,7]`（限定 36-SM SM120、`FLASHRT_PI05_SKINNY_PDL=0`） |
| [nvidia/GR00T-N1.7-LIBERO](src/flagos_flashrt_plugin/groot.py) | `fp16-fp8-nvfp4` | `libero10-nvfp4` | 双视角预处理像素、固定布局、状态和噪声，返回 `[1,40,132]` 张量 |
| [Qwen/Qwen3-4B](src/flagos_flashrt_plugin/qwen3.py) | `bf16` | `prefill-last` | 1–128 个 token ID，仅返回预填充末位置的 `[1,151936]` logits |

π0.5 的 `upstream` 沿用公开前端加载方式；`flagscale-hf457` 对齐 Transformers 4.57.6 的视觉投影约定，只在内存中将投影权重与偏置按 `1/√2048` 缩放；`flagscale-hf457-nvfp4-skinny` 沿用该对齐约定并启用安全版非融合 NVFP4 Skinny 路径。GR00T 限定 `libero_10`，要求构建时 `FLASHRT_ENABLE_GROOT_N17_FUSED=OFF` 且运行环境满足适配器的 `ENV`。

`models` 保留模型默认值 `precision`，新增逐项映射 `profile_precision`。生成请求时可使用 `precision_for(model, profile)`。

<a id="results"></a>
## 03 · 同版 `dev4` wheel 实测摘要（RTX 5060 Ti 16 GB · `control` 安全构建）

以下四组对照均在断网只读隔离容器内、使用**同一份 `0.1.0.dev4` wheel 与 `c3b7db03` 安全 `control` 构建**串行测得（1 首调 + 2 预热 + 3 组合成输入各 3 次正式计时；计时为设备输入到 GPU 同步完成的策略 API 稳态耗时，不含容器启动、加载、预处理与动作还原）：

| 安全配置 | FlashRT 直调 B 中位 | FlagScale V1 + `dev4` C 中位 | C 首调 | B/C 逐字节一致 | 进程峰值显存 |
|---|---:|---:|---:|---:|---:|
| π0.5 BF16（`flagscale-hf457`，50 步 / 144 tok） | `96.782 ms` | `96.737 ms` | `97.252 ms` | `12/12` | `12,596 MiB` |
| π0.5 NVFP4 Skinny（`flagscale-hf457-nvfp4-skinny`，50 步 / 144 tok） | `33.082 ms` | `33.088 ms` | `34.260 ms` | `12/12` | `12,634 MiB` |
| GR00T N1.7 NVFP4（`libero10-nvfp4`，40 步 / 149 tok） | `23.917 ms` | `23.946 ms` | `513.725 ms` | `12/12` | `8,128 MiB` |
| Qwen3-4B BF16（`prefill-last`，64 tok） | `22.547 ms` | `22.545 ms` | `84.783 ms` | `12/12` | `8,010 MiB` |

- **跟进 FlashRT PR #328 的升级改动量（`dev3` → `dev4`）**：仅改动 4 个运行时文件（`+65 / −18` 行，涉及 `pi05.py`、`integrity.py`、`__init__.py`、`__main__.py`）；`flagscale_backend.py`、`groot.py`、`qwen3.py` 及 FlagScale 源码均 **0 改动**。
- **精度与口径边界**：相对冻结的 FlagScale 原生 π0.5 基线（A2，50 步 / 144 tok），BF16 还原动作相对 L2 为 `0.00503`（第 7 维异号 `0/150`），NVFP4 Skinny 为 `0.42674`（第 7 维异号 `7/150`，集中在第一组输入），建议保留 BF16 作精确回归基准、将 Skinny 作为实验提速配置。另在同一安全 `control` 构建下做了一次轻负载口径对照（`chunk_size=10`、10 步去噪、13 token 无状态），π0.5 NVFP4 Skinny 测得 `21.412 ms`（B）/ `21.387 ms`（C）且 `12/12` 逐字节一致（该实验参数未作为正式 profile 合入 `dev4`）。PR #328 新增的两条 5090 实验性融合内核仅做离线静态检查，在 36-SM RTX 5060 Ti 上 **0 次 GPU 执行**。

## 04 · 计划与资产检查

以下为 [Layout](src/flagos_flashrt_plugin/integrity.py) 的默认容器挂载点。使用 Linux 只读挂载。Python API 可传入其他绝对路径。

1. **公开源码**　`/src/FlashRT` 对应 `c3b7db03e0e47969c3c54e98206e4843b415eaa2`（仅允许 `control` 安全构建）。接入平台时另备 `/src/FlagScale`，对应 `703ab41586aaea80c345ce008ce0c2c98a1c8494`。源码目录须与固定提交的文件清单一致，排除版本库元数据和缓存。
2. **自编译扩展与记录**　以 Linux x86-64、CPython 3.12、SM120 为目标。将 [SM120 清单](src/flagos_flashrt_plugin/artifacts.py) 中的三份库保留在 FlashRT 的 `flash_rt/` 下。`/provenance/extensions.sha256` 每行给出 SHA-256 和 `src/flash_rt/<文件名>.so`。清单须来自可信的本地构建。
3. **模型文件**　`/weights` 仅挂载选定模型的资产。π0.5 计划校验 `config.json` 和 `model.safetensors`，分词与动作还原由调用方负责。GR00T 和 Qwen3 按各自的 `FILES` 校验完整目录、大小和摘要。

备齐资产后，从仓库根目录进入 `src` 做只读计划检查。缺少挂载或摘要不符会报错。

```sh
cd src
python -B -S -m flagos_flashrt_plugin --version
python -B -S -m flagos_flashrt_plugin models
python -B -S -m flagos_flashrt_plugin plan lerobot/pi05_libero_finetuned_v044 --profile flagscale-hf457-nvfp4-skinny --id review-pi05-skinny
cd ..
```

可用 `models` 查看静态注册表。本地 `plan` 校验 FlashRT 树、扩展与模型文件，成功时返回 `submitted_to_platform: false`，不检查 GPU 算子可用性。

## 05 · 工程接入与扩展

- [Python API](src/flagos_flashrt_plugin/__init__.py) 的请求只接受四个字符串字段 `request_id`、`model`、`precision`、`profile`，其中 ID 须匹配 `[a-z][a-z0-9-]{2,63}`。CLI 通过 `precision_for(model, profile)` 填入精度。独立 worker 用 `open_session(request, expected=report)` 复核计划，调用一次 `prepare`，再复用 `infer` 或 `predict`，最后用 `evidence()` 检查实际加载的扩展。
- [FlagScale 后端](src/flagos_flashrt_plugin/flagscale_backend.py) 要求在同一启动进程内先调用 `register(worker, output)`，向 V1 Runner 注册 `flashrt` 并临时加入 `inference` 允许列表。默认 CLI 不会自动发现插件。仅支持单机单进程前台模式，`--dryrun` 对应预览，`--test` 启动 worker。
- **新增模型**　参照现有适配器定义模型 ID、精度、profile、扩展清单及 `verify_checkpoint`，实现 `Engine.prepare/predict/evidence`，再显式加入 `_ADAPTERS`。补充离线契约测试并独立复测数值与性能。

## 06 · 评审与复现

- [接入步骤与构建约定](REPRODUCE.zh-CN.md)给出只需 CPU 的检查、`control` 与 `static-only` 构建方式、运行环境与模型输入边界。
- [维护与兼容性](MAINTENANCE.zh-CN.md)列出 `dev3 → dev4` 升级要点、适配工作量判断、安全护栏与合并前检查项。

## 07 · 许可与使用范围

本插件仓库采用 [Apache License 2.0](LICENSE) 开源许可。仓库仅提供插件、示例、测试、构建配方和资产清单，不含权重、第三方二进制、实验日志或清理脚本；调用方负责任务审批、GPU 空闲与超时检查、隔离、输入预处理和结果归档。机器人适配器仅用于离线合成张量验证，不连接真实设备。

FlashRT、FlagScale、CUTLASS、分词器及各模型权重分别适用其各自的开源许可与使用条款，使用或再分发前请单独核对。
