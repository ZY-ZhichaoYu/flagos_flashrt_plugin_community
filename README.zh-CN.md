<h1 align="center"><img src="docs/assets/banner.svg" alt="FlashRT 接入 FlagScale" width="100%"></h1>

<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="#quickstart">快速上手</a>　·　<a href="#models">模型适配器</a>　·　<a href="REPRODUCE.zh-CN.md">构建与运行</a>　·　<a href="MAINTENANCE.zh-CN.md">维护指南</a></p>

**用同一套 Python 接口调用视觉语言动作模型和文本模型。** 这个独立插件在 [FlagScale V1](https://github.com/flagos-ai/FlagScale/tree/703ab41586aaea80c345ce008ce0c2c98a1c8494) 中注册推理后端，由调用方的 worker 运行[从源码构建的 FlashRT](https://github.com/flashrt-project/FlashRT/tree/bd21286295860f81b6f4e5d3e425ecfb06f8873e)。每次会话选择一个适配器。

![FlagScale 通过 worker 校验计划，FlashRT 会话按模型返回动作张量或末位置 logits](docs/assets/flow.svg)

> **0.1.0.dev3 · 独立原型**　默认 FlagScale CLI 不会自动发现此插件。下方示例只需 Python 3.11+，不下载权重，不使用 GPU。真实推理请参阅[复现指南](REPRODUCE.zh-CN.md)。

<a id="quickstart"></a>
## 01 · 快速上手

```sh
git clone https://github.com/ZY-ZhichaoYu/flagos_flashrt_plugin_community.git
cd flagos_flashrt_plugin_community
python -I -S -B examples/quickstart.py pi05
python -I -S -B examples/preview.py qwen3
python -I -S -B -m unittest discover -s tests
```

[quickstart](examples/quickstart.py)输出四字段请求。保留 `assets_checked: false` 表示尚未检查资产。另可在已准备好只读挂载的环境加 `--check-assets` 生成计划。应用可在独立 GPU worker 内调用同文件中的 `one_call`，传入已核对的计划和预处理张量。示例的命令行入口不会调用该函数。

[preview](examples/preview.py)输出可读的单机配置，默认只生成示例，`platform_launched` 为 `false`。在已核对的 Linux CPU 容器内安装平台依赖、按下文挂载 FlagScale 源码并设置 `FLAGSCALE_USE_V1=1` 后，使用 `--dryrun-in /work/preview01` 可请求真正的平台预览。此参数须指定全新的绝对目录。预览只检查后端注册、子配置和生成的本机命令，预览目标 [no_inference.py](examples/no_inference.py) 明确拒绝执行推理。本地只核验过默认配置生成，实际平台预览结果按独立实验记录判断。

两个示例均可选择 `pi05`、`groot` 或 `qwen3`。[契约测试](tests/test_contracts.py)用模拟 Runner 检查接口行为。

<a id="models"></a>
## 02 · 模型与输入约定

| 模型 ID | precision | profile | 单次调用的输入与输出 |
|---|---|---|---|
| [lerobot/pi05_libero_finetuned_v044](src/flagos_flashrt_plugin/pi05.py) | `bf16` | `upstream`、`flagscale-hf457` | 两路 224×224 图像、1–200 个有效 token 和噪声，返回 `[1,50,7]` 归一化动作 |
| [nvidia/GR00T-N1.7-LIBERO](src/flagos_flashrt_plugin/groot.py) | `fp16-fp8-nvfp4` | `libero10-nvfp4` | 双视角预处理像素、固定布局、状态和噪声，返回 `[1,40,132]` 张量 |
| [Qwen/Qwen3-4B](src/flagos_flashrt_plugin/qwen3.py) | `bf16` | `prefill-last` | 1–128 个 token ID，仅返回预填充末位置的 `[1,151936]` logits |

π0.5 的 `upstream` 沿用公开前端加载方式。`flagscale-hf457` 对齐 Transformers 4.57.6 的视觉投影约定，只在内存中将投影权重与偏置按 `1/√2048` 缩放。GR00T 限定 `libero_10`，要求构建时 `FLASHRT_ENABLE_GROOT_N17_FUSED=OFF`，运行环境须满足适配器的 `ENV`。这些约定只说明接口范围。

**验证范围**　π0.5、Qwen3-4B、GR00T N1.7 分别在 dev1、dev2 和 dev3 做过验证。尚未用同一份 dev3 构建完成三个模型的 GPU 回归。

## 03 · 计划与资产检查

以下为 [Layout](src/flagos_flashrt_plugin/integrity.py) 的默认容器挂载点。使用 Linux 只读挂载。Python API 可传入其他绝对路径。

1. **公开源码**　`/src/FlashRT` 对应 `bd21286295860f81b6f4e5d3e425ecfb06f8873e`。接入平台时另备 `/src/FlagScale`，对应 `703ab41586aaea80c345ce008ce0c2c98a1c8494`。源码目录须与固定提交的文件清单一致，排除版本库元数据和缓存。
2. **自编译扩展与记录**　以 Linux x86-64、CPython 3.12、SM120 为目标。将 [SM120 清单](src/flagos_flashrt_plugin/artifacts.py)中的三份库保留在 FlashRT 的 `flash_rt/` 下。`/provenance/extensions.sha256` 每行给出 SHA-256 和 `src/flash_rt/<文件名>.so`。清单须来自可信的本地构建。
3. **模型文件**　`/weights` 仅挂载选定模型的资产。π0.5 计划校验 `config.json` 和 `model.safetensors`，分词与动作还原由调用方负责。GR00T 和 Qwen3 按各自的 `FILES` 校验完整目录、大小和摘要。使用或分发前分别核对源码、依赖与模型许可。

备齐资产后，从仓库根目录进入 `src` 做只读计划检查。缺少挂载或摘要不符会报错。

```sh
cd src
python -B -S -m flagos_flashrt_plugin models
python -B -S -m flagos_flashrt_plugin plan Qwen/Qwen3-4B --profile prefill-last --id review-q3
cd ..
```

可用 `models` 查看静态注册表。本地 `plan` 校验 FlashRT 树、扩展与模型文件。成功时返回 `submitted_to_platform: false`。FlagScale 树由平台启动程序另行核对。计划不检查 GPU 算子可用性。

## 04 · 工程接入与扩展

- [Python API](src/flagos_flashrt_plugin/__init__.py) 的请求只接受四个字符串字段 `request_id`、`model`、`precision`、`profile`，其中 ID 须匹配 `[a-z][a-z0-9-]{2,63}`。CLI 根据模型填入精度。经专门验证的运行环境需有 PyTorch、上游依赖及单张可见 SM120。独立 worker 用 `open_session(request, expected=report)` 复核计划，调用一次 `prepare`，再复用 `infer` 或 `predict`，最后用 `evidence()` 检查实际加载的扩展。
- [FlagScale 后端](src/flagos_flashrt_plugin/flagscale_backend.py) 要求在同一启动进程内先调用 `register(worker, output)`，提供可信 worker 和独立输出目录。它向 V1 Runner 注册 `flashrt` 并临时加入 `inference` 允许列表。默认 CLI 不会自动发现插件。仅支持单机单进程前台模式，`--dryrun` 对应预览，`--test` 会真实启动 worker，计划和推理由子任务区分。其他提交或 Runner 版本须另验。
- **新增模型**　参照现有适配器定义模型 ID、精度、profile、扩展清单及 `verify_checkpoint`，实现 `Engine.prepare/predict/evidence`，再显式加入 `_ADAPTERS`。补充错误请求、资产变动、张量布局及会话顺序的离线测试，重新核对打包清单。数值和性能结论需独立实测。

## 05 · 评审与复现

- [接入步骤与构建约定](REPRODUCE.zh-CN.md)给出只需 CPU 的检查、构建所需环境及模型输入边界。
- [维护与兼容性](MAINTENANCE.zh-CN.md)列出适配工作量的判断依据、版本检查与合并前的测试条件。
- 仓库内没有权重、第三方二进制、实验日志或清理脚本。调用方负责任务审批、GPU 空闲与超时检查、隔离、输入预处理和结果归档。


## 06 · 许可与使用范围

本仓库供技术交流，尚未指定插件的开源许可证。公开可见不代表已授权再分发。FlashRT、FlagScale、CUTLASS 和模型权重分别适用各自的许可和访问条件。仓库仅提供插件、示例、测试、构建配方和资产清单，不附带第三方模型或编译产物。机器人适配器仅用于离线张量验证，不连接真实设备。
