# 插件维护与合并检查

[English](MAINTENANCE.md) · **简体中文**　|　[主页](README.zh-CN.md)

**0.1.0.dev4**　入口见 [README](README.zh-CN.md)，`control` / `static-only` 构建与调用示例见[复现步骤](REPRODUCE.zh-CN.md)。

## 01 · 从 `dev3` 升级到 `dev4` 先查什么

1. **版本与构建。** 核对[源码准备](recipes/stage_public.py)、[编译配方](recipes/build_rtx.sh)和[完整性检查](src/flagos_flashrt_plugin/integrity.py)中的 FlashRT 提交 `c3b7db03`（PR #328）及树指纹。保留旧版 `bd212862` 的独立构建和回执，切换版本后重新生成预览与计划，不混用旧扩展或旧计划。
2. **多精度请求。** [注册表](src/flagos_flashrt_plugin/__init__.py)保留默认 `precision`，新增 `profile_precision`。`upstream` 与 `flagscale-hf457` 为 `bf16`，`flagscale-hf457-nvfp4-skinny` 仅配 `nvfp4`。调用方用 `precision_for(model, profile)` 解析精度，错误组合在读取资产前拒绝。
3. **π0.5 Skinny 护栏。** [pi05.py](src/flagos_flashrt_plugin/pi05.py) 将 `flagscale-hf457-nvfp4-skinny` 限定在 36-SM SM120、144 个有效 token 与 `FLASHRT_PI05_SKINNY_PDL=0`，校准后通过 `check_skinny` 复核实际执行路径与 PDL 状态。
4. **GR00T 与 Qwen3 零侵入。** 从 `dev3` 到 `dev4`，`flagscale_backend.py`、`groot.py` 和 `qwen3.py` 均 **0 行改动**。GR00T 仍要求禁用独立 INT8 融合扩展（`FLASHRT_ENABLE_GROOT_N17_FUSED=OFF`）。

## 02 · 判断改动范围

| 改动 | 何时适用 | 合并前核对 |
|---|---|---|
| 配置 | 已登记的模型、精度和 profile 足以表达需求 | 有效请求可解析，未知模型、错误精度、额外字段会被拒绝 |
| 参数映射 | 公开前端可复用，字段、布局或数值约定不同 | 保留原映射并分开测量。例如 [π0.5](src/flagos_flashrt_plugin/pi05.py) 兼容选项仅在内存调整投影缩放，需比较完整动作和关键维度 |
| 专用适配器 | 权重、准备过程或输出语义变化 | 实现 `verify_checkpoint` 和 `Engine.prepare/predict/evidence`，声明 `BINARIES` 与 `MAPPED`，更新[显式注册表](src/flagos_flashrt_plugin/__init__.py)、示例及模型资产清单 |
| 核心接口 | 请求、会话或平台派发不能表达新行为 | 先写明版本迁移、旧调用方处理和回退方式，再对受影响模型逐一回归。持续解码、多机和后台作业需要另行设计 |

## 03 · 版本与调用边界

- **锁定构建。** 核对 [SOURCES](src/flagos_flashrt_plugin/integrity.py) 中 FlashRT、FlagScale 的完整提交与目录指纹。构建配方位于 `recipes/`，修改版本时同步检查源码准备、CUTLASS、CUDA、Python ABI、GPU 架构、扩展清单及权重摘要。Python 包声明的最低版本不能代替 CUDA 扩展的 ABI 要求。
- **注册范围。** 在新的启动进程先用 [register(worker, output)](src/flagos_flashrt_plugin/flagscale_backend.py) 注册，再在同一进程调用固定版 FlagScale V1 CLI。使用受信任的本地入口和独立输出目录。注册只在当前进程有效，默认 CLI 不会自动发现插件。若已有同名后端或允许列表结构变化，停止并检查兼容性。
- **执行范围。** 仅覆盖单机单进程前台。`preview` 对应 `--dryrun`，`plan` 和 `C` 对应 `--test`，后两者均会启动子进程。真实 worker 必须校验请求 ID、阶段和已核对的计划。计划阶段不得加载模型。仅实际推理阶段允许打开会话。不要执行预览生成的脚本来尝试推理。
- **证据范围。** 在 `0.1.0.dev4` 与 `c3b7db03` 安全 `control` 构建上，π0.5（BF16 与 NVFP4 Skinny）、GR00T N1.7 NVFP4 与 Qwen3-4B BF16 均已完成同版 wheel 的 B/C 逐字节 GPU 回归。后续若再升级固定提交或适配器代码，需重新回归受影响模型。

## 04 · 运行安全、异常与超时

**仅允许 `control` 构建进入 GPU 运行环境。** 外层作业管理器须先核对构建目录、CMake 缓存与扩展清单，确认 `FLASHRT_ENABLE_PI05_FUSED_NVFP4=OFF`、`FLASHRT_ENABLE_GROOT_N17_FUSED=OFF`。由于 `control` 与 `static-only` 产出同名 `.so`，严禁将 `static-only` 产物挂入推理容器、导入或上卡；插件内的 `integrity.reject_fused` 仅作导入后的二次兜底检查。

外层作业管理器负责设备空闲检查（每次 GPU 作业前后连续 3 次确认空闲）、资源限制、只读挂载、作业归属与外层硬超时（含初始化 90 秒上限）。插件自身不管理设备、容器或超时。

计划变化、加载来源异常、张量不匹配或超时均应中止本次调用。保留最后完成阶段、错误和退出码。只回收可确认属于本次请求的作业。若无法确认退出或设备监控异常，停止后续任务并交由维护方处理。禁止盲目重提或自动重置设备。缺少输出时不登记成功或推理耗时。

## 05 · 合并与发布前

- [ ] 在干净环境执行 `python -I -S -B -m unittest discover -s tests`。按[契约测试](tests/test_contracts.py)补齐请求拒绝、资产变更、注册冲突、调用顺序及错误输入。模拟测试不覆盖真实算子。
- [ ] 复核 [pyproject.toml](pyproject.toml) 与包内版本、CLI、依赖和 wheel 内容。核对源码、配方与构建摘要。确认归档未夹带凭证、模型资产、运行日志或未审查的二进制。
- [ ] 先验证计划和预览，再在经批准的隔离环境内做独立直调与平台调用对照。固定输入、精度、构建和计时边界，记录输出、实际加载扩展、误差和失败用例。任务质量及原生基准单独验收。
- [ ] 记录兼容版本、未通过项、已知限制和回退版本。逐项确认第三方许可、声明文件、可公开范围与发布责任人。
