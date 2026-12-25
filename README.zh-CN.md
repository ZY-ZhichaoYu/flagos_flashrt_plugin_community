<h1 align="center">
  <img src="docs/assets/banner.svg" alt="FlashRT 接入 FlagScale 推理插件" width="100%">
</h1>

<p align="center">
  <a href="https://github.com/ZY-ZhichaoYu/flagos_flashrt_plugin_community/tree/v0.1.0.dev4"><img src="https://img.shields.io/badge/版本-0.1.0.dev4-14c8ff?style=flat-square" alt="版本 0.1.0.dev4"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/协议-Apache--2.0-53ed96?style=flat-square" alt="协议 Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square" alt="Python 3.11+">
  <a href="https://github.com/flashrt-project/FlashRT/tree/c3b7db03e0e47969c3c54e98206e4843b415eaa2"><img src="https://img.shields.io/badge/FlashRT-PR%20%23328%20(c3b7db03)-ffd050?style=flat-square" alt="FlashRT PR #328"></a>
  <a href="https://github.com/flagos-ai/FlagScale/tree/703ab41586aaea80c345ce008ce0c2c98a1c8494"><img src="https://img.shields.io/badge/FlagScale-V1%20(703ab415)-a78bfa?style=flat-square" alt="FlagScale V1"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="#highlights">核心特性</a>　·　
  <a href="#quickstart">快速上手</a>　·　
  <a href="#benchmarks">实测结果</a>　·　
  <a href="#adapters">模型适配器</a>　·　
  <a href="#architecture">调用架构</a>　·　
  <a href="REPRODUCE.zh-CN.md">构建与运行</a>　·　
  <a href="MAINTENANCE.zh-CN.md">维护指南</a>
</p>

<p align="center">
  <strong>用极简、可审计的独立 Python 插件，将 <a href="https://github.com/flagos-ai/FlagScale/tree/703ab41586aaea80c345ce008ce0c2c98a1c8494">FlagScale V1</a> 接入源码构建的 <a href="https://github.com/flashrt-project/FlashRT/tree/c3b7db03e0e47969c3c54e98206e4843b415eaa2">FlashRT</a></strong><br>
  一套统一会话接口与进程内后端注册，覆盖具身 VLA（<strong>π0.5</strong>、<strong>GR00T N1.7</strong>）与文本模型（<strong>Qwen3-4B</strong>）。
</p>

---

<a id="highlights"></a>
## ✨ 核心特性

| 零侵入接入 FlagScale | 极轻量化、低维护成本 | 同版 Wheel 逐字节对齐 | 安全护栏与来源校验 |
| :--- | :--- | :--- | :--- |
| 通过进程内 `RunnerFactory` 显式注册 `flashrt` 后端，**不修改 FlagScale 一行源码**。 | 核心仅 **8 个模块 · 688 物理行**（573 有效行），零第三方运行依赖；升级 FlashRT PR #328 仅改动 **4 个文件（`+65 / −18` 行）**。 | 同一份 `0.1.0.dev4` wheel 覆盖 π0.5、GR00T N1.7、Qwen3-4B，**48/48 对 B/C 输出逐字节一致**（插件开销 `< 0.03 ms`）。 | 加载 GPU 代码前强制校验只读挂载与完整源码/扩展/权重 SHA-256；在 36-SM 显卡上**拒绝实验性融合内核**。 |

> [!CAUTION]
> **GPU 安全边界（`control` vs `static-only`）：** 仅允许安全版 `control` 构建（`FLASHRT_ENABLE_PI05_FUSED_NVFP4=OFF`、`FLASHRT_ENABLE_GROOT_N17_FUSED=OFF`）进入推理容器。`static-only` 融合构建严格限于离线 `cuobjdump` / 符号审查，**严禁**挂入 GPU 容器或在 36-SM 显卡上加载运行。

---

<a id="architecture"></a>
## 🧭 调用架构

![FlagScale 通过 worker 校验计划，FlashRT 会话按模型返回动作张量或末位置 logits](docs/assets/flow.svg)

1. **派发（`flagscale_backend.py`）** — 启动进程先调用 `register(worker, output)`，再在同一进程运行固定版 FlagScale V1 CLI（`--dryrun` 预览，`--test` 执行计划或推理）。默认 CLI 不会自动发现本插件。
2. **核验（`integrity.py`）** — 在导入 `torch` 或 `flash_rt` 前，`plan(request)` 先校验 Linux 只读挂载、FlashRT/FlagScale 完整源码树 SHA-256、`extensions.sha256` 清单以及权重摘要。
3. **执行（`__init__.py` → 适配器）** — 全新 worker 调用 `open_session(request, expected=report)` 复核计划，执行一次 `prepare(...)` 后复用 `infer(...)` / `predict(...)`，并通过 `evidence()` 核对进程实际映射的 `.so` 库。

---

<a id="quickstart"></a>
## 🚀 30 秒快速上手（纯离线 · 无需 GPU）

> [!TIP]
> 以下所有命令**只需 Python 3.11+ 标准库**——无需 GPU、无需下载权重、无需联网即可跑通。

```sh
git clone https://github.com/ZY-ZhichaoYu/flagos_flashrt_plugin_community.git
cd flagos_flashrt_plugin_community

# 1. 运行全部 12 项离线契约测试（模拟 FlagScale V1 Runner）
python -I -S -B -m unittest discover -s tests

# 2. 生成四字段请求与单机 FlagScale 预览配置
python -I -S -B examples/quickstart.py pi05-skinny
python -I -S -B examples/preview.py groot

# 3. 查看 CLI 版本与静态模型/精度注册表
cd src
python -B -S -m flagos_flashrt_plugin --version
python -B -S -m flagos_flashrt_plugin models
cd ..
```

- 支持的示例目标：`pi05`、`pi05-skinny`、`groot`、`qwen3`。
- [quickstart.py](examples/quickstart.py) 默认返回 `assets_checked: false`，准备好只读挂载后可加 `--check-assets` 校验资产；命令行入口不会调用同文件中的 GPU 辅助函数 `one_call`。
- [preview.py](examples/preview.py) 默认返回 `platform_launched: false`；在安装 FlagScale V1 的 Linux CPU 容器中加 `--dryrun-in /work/preview01` 可针对占位入口 [no_inference.py](examples/no_inference.py) 执行真实平台预览。

---

<a id="benchmarks"></a>
## 📊 同版 `dev4` 实测结果

![RTX 5060 Ti 16 GB 上 FlagScale V1 + FlashRT 0.1.0.dev4 同版实测延迟对比](docs/assets/benchmarks.svg)

以下四组对照均在断网只读隔离容器内、于 **RTX 5060 Ti 16 GB（SM120，36 SM）** 上使用**同一份 `0.1.0.dev4` wheel 与 `c3b7db03` 安全 `control` 构建**串行测得（1 首调 + 2 预热 + 3 组合成输入各 3 次正式计时；计时为设备输入到 GPU 同步完成的策略 API 稳态耗时，不含容器启动、加载、预处理与动作还原）：

| 模型与配置 | 精度 | 输入与输出口径 | FlashRT 直调 `B` 中位 | FlagScale V1 + `dev4` `C` 中位 | `C` 首调 | `B/C` 逐字节一致 | 进程峰值显存 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **π0.5** · `flagscale-hf457` | `bf16` | 50 步 · 144 tok | `96.782 ms` | **`96.737 ms`** | `97.252 ms` | `12/12` | `12,596 MiB` |
| **π0.5** · `flagscale-hf457-nvfp4-skinny` | `nvfp4` | 50 步 · 144 tok | `33.082 ms` | **`33.088 ms`** | `34.260 ms` | `12/12` | `12,634 MiB` |
| **GR00T N1.7** · `libero10-nvfp4` | `fp16-fp8-nvfp4` | 40 步 · 149 tok | `23.917 ms` | **`23.946 ms`** | `513.725 ms` | `12/12` | `8,128 MiB` |
| **Qwen3-4B** · `prefill-last` | `bf16` | 64 tok 预填充 | `22.547 ms` | **`22.545 ms`** | `84.783 ms` | `12/12` | `8,010 MiB` |

> [!NOTE]
> **精度、负载与硬件口径边界（引用数据时请一并保留）：**
> - **π0.5 精度对照冻结 FlagScale 原生基线（A2，`229.289 ms`）：** BF16 还原动作相对 L2 为 `0.00503`（第 7 维异号 `0/150`）；NVFP4 Skinny 较 BF16 提速 `2.92×`，但还原相对 L2 升至 `0.42674`（第 7 维异号 `7/150`，集中在 seed 4100）——建议保留 **BF16** 作精确回归基线，将 **Skinny** 视为实验提速配置。
> - **π0.5 轻负载对照（图中 `*` 标示项）：** 在同一安全 `control` 构建下做了一次负载口径对齐实验（`chunk_size=10`、10 步去噪、13 token 无状态提示，对齐 PR #328 负载但不启用实验融合内核），安全版 Skinny 实测 **`21.412 ms`（B）/ `21.387 ms`（C）** 且 `12/12` 逐字节一致（该实验参数未作为正式 profile 注册进 `dev4`）。
> - **PR #328 5090 全融合内核（`3.87 / 3.50 ms`）：** 经 `cuobjdump` 静态核查，其单线程块需 68–101 KiB 动态共享内存（每 SM 驻留上界 1 块），网格达 72–168 块且含跨块等待——在 170-SM 的 RTX 5090 上可一次性全驻留，但超过 36-SM RTX 5060 Ti 驻留容量，故在 5060 Ti 上 **0 次 GPU 执行**。
> - **Qwen3-4B 跨版本回归：** `c3b7db03 + dev4` 的 `B.npz` / `C.npz` 与旧版 `bd212862 + dev2`（`22.540 ms`）逐字节完全相同，零回归。

---

<a id="adapters"></a>
## 🧩 模型适配器

| 适配器 | 模型 ID | 精度 | 可选 Profile | 单次调用输入 → 输出 |
| :--- | :--- | :---: | :--- | :--- |
| [pi05.py](src/flagos_flashrt_plugin/pi05.py) | `lerobot/pi05_libero_finetuned_v044` | `bf16` / `nvfp4` | `upstream`<br>`flagscale-hf457`<br>`flagscale-hf457-nvfp4-skinny` | 两路 `224×224` 图像、有效 token ID 与噪声 → `[1,50,7]` 归一化动作 |
| [groot.py](src/flagos_flashrt_plugin/groot.py) | `nvidia/GR00T-N1.7-LIBERO` | `fp16-fp8-nvfp4` | `libero10-nvfp4` | 双视角预处理像素、固定布局、状态与噪声 → `[1,40,132]` |
| [qwen3.py](src/flagos_flashrt_plugin/qwen3.py) | `Qwen/Qwen3-4B` | `bf16` | `prefill-last` | 1–128 个 token ID → 末位置 `[1,151936]` logits |

- `flagscale-hf457` 仅在内存中将 PaliGemma 视觉投影权重与偏置按 `1/√2048` 缩放，以对齐 Transformers 4.57.6，不改动磁盘权重。
- `flagscale-hf457-nvfp4-skinny` 强制校验 36-SM SM120、144 有效 token 与 `FLASHRT_PI05_SKINNY_PDL=0`，并在校准后用 `check_skinny` 复核执行分支。
- 构造请求时请调用 `precision_for(model, profile)` 或读取 `available_models()` 中的 `profile_precision[profile]`。

<details>
<summary><strong>📦 只读容器挂载布局与本地计划检查（点击展开）</strong></summary>

[Layout](src/flagos_flashrt_plugin/integrity.py) 定义的默认 Linux 只读挂载点（Python API 同样支持传入自定义绝对路径）：

| 容器挂载路径 | 预期内容 |
| :--- | :--- |
| `/src/FlashRT` | 固定 `c3b7db03` 源码树，且 `flash_rt/` 下含[三份 SM120 扩展库](src/flagos_flashrt_plugin/artifacts.py)（仅 `control` 构建） |
| `/src/FlagScale` | 固定 `703ab415` 源码树（由平台启动器单独校验） |
| `/provenance/extensions.sha256` | 可信本地构建清单（每行 `<sha256>  src/flash_rt/<文件名>.so`） |
| `/weights` | 单一模型权重目录（π0.5 核对 `config.json` 与 `model.safetensors`；GR00T 与 Qwen3 核对完整文件列表、大小与 SHA-256） |

执行只读本地计划校验（返回 `submitted_to_platform: false`，不导入任何 GPU 代码）：

```sh
cd src
python -B -S -m flagos_flashrt_plugin plan lerobot/pi05_libero_finetuned_v044 \
  --profile flagscale-hf457-nvfp4-skinny --id review-pi05-skinny
cd ..
```

四字段请求示例：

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
<summary><strong>🗂️ 仓库目录结构（30 个文件 · 0 权重 · 0 预编译二进制）</strong></summary>

```text
flagos_flashrt_plugin_community/
├── src/flagos_flashrt_plugin/
│   ├── __init__.py            # 公共 API：available_models、precision_for、plan、open_session、infer
│   ├── __main__.py            # CLI 入口：--version、models、plan
│   ├── flagscale_backend.py   # 进程内 FlagScale V1 RunnerFactory 注册（不修改 FlagScale 源码）
│   ├── integrity.py           # 只读挂载、Git-blob 树 SHA-256 与 reject_fused 安全护栏
│   ├── artifacts.py           # SM120 扩展清单与张量/权重校验
│   ├── pi05.py                # π0.5 适配器（upstream / flagscale-hf457 / flagscale-hf457-nvfp4-skinny）
│   ├── groot.py               # GR00T N1.7 适配器（libero10-nvfp4，禁用融合护栏）
│   └── qwen3.py               # Qwen3-4B 适配器（prefill-last BF16）
├── recipes/                   # 固定源码拉取脚本、control/static-only 构建脚本与资产清单
├── examples/                  # 离线 quickstart、FlagScale V1 预览与占位 worker
├── tests/                     # 12 项纯标准库离线契约测试
├── docs/assets/               # 矢量横幅、调用流程图与实测延迟对比图
├── README.md / README.zh-CN.md
├── REPRODUCE.md / REPRODUCE.zh-CN.md
├── MAINTENANCE.md / MAINTENANCE.zh-CN.md
├── pyproject.toml
└── LICENSE                    # Apache License 2.0
```

</details>

---

## 📚 延伸文档

| 文档 | English | 简体中文 |
| :--- | :--- | :--- |
| **构建、挂载与运行指南** | [REPRODUCE.md](REPRODUCE.md) | [REPRODUCE.zh-CN.md](REPRODUCE.zh-CN.md) |
| **维护规范、安全边界与合并清单** | [MAINTENANCE.md](MAINTENANCE.md) | [MAINTENANCE.zh-CN.md](MAINTENANCE.zh-CN.md) |
| **历史 `dev3` 版本（`bd212862`）** | [`v0.1.0.dev3`](https://github.com/ZY-ZhichaoYu/flagos_flashrt_plugin_community/tree/v0.1.0.dev3) | [`v0.1.0.dev3`](https://github.com/ZY-ZhichaoYu/flagos_flashrt_plugin_community/tree/v0.1.0.dev3) |

---

## 📄 使用范围与开源许可

本插件仓库采用 **[Apache License 2.0](LICENSE)** 开源许可。仓库仅包含插件代码、示例、离线测试、构建配方与资产清单，不含模型权重、第三方二进制、实验日志或任何凭证。调用方负责作业隔离、GPU 空闲检查、硬超时、输入预处理与结果归档；机器人适配器仅面向**离线合成张量验证**，不连接或控制实体设备。

使用或再分发前，请分别核对 **FlashRT**、**FlagScale**、**CUTLASS**、分词器及各模型权重各自的开源协议与条款。
