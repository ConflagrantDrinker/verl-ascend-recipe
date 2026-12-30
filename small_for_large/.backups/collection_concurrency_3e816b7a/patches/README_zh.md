# 补丁用途与适用基线

当前专家采集流程由 `util/main_generation_server.py` 启动 `vllm serve --enable-return-routed-experts`，等待服务就绪后通过 HTTP 响应取得 `choices[0].routed_experts`，再按原始样例 ID 保存响应、汇总频次并裁剪。运行入口直接使用项目 `util/` 下的 Python 文件，脚本不会自动修改已安装的 vLLM、vLLM-Ascend 或 verl。

本方法不额外应用 `vllm-ascend_013.patch`、私有 `capture_patch.py` 或向模型前向过程插入保存 hook，也不使用 `TOPK_SAVE_PATH`。参考镜像中的 vLLM-Ascend `0.30.0.post3.dev16+g7ca06f1da` 自带官方 `vllm_ascend/patch/worker/patch_routed_experts_capture.py`，由库自身加载；“无需额外打采集补丁”不表示库内部没有 monkey patch。`vllm-ascend_013.patch` 和 `TOPK_SAVE_PATH` 属于写 rank TXT 的旧流程；私有 `capture_patch.py` 不能等同于官方原生支持。当前汇总程序不读取 TXT，也不把旧结果缺少的路由记录补成零。

参考镜像的 vLLM `0.30.0+empty` 已有 HTTP base64 NPY 路由接口。精确镜像和源码提交见 [环境参考记录](../image_runtime_reference.json)。Python 自启时检查两库基础版本均为 `0.30.0` 和所需 CLI；该检查不是源码提交或路由正确性的验收。客户端会检查返回字段、NPY 整数数组、逻辑专家 ID 范围以及 `(P + G - 1, L, K)` 的完整形状。缺失或不兼容的响应会使当前样例采集失败，不会切换到库补丁采集。0.30 尚未包含后续全部 Ascend SP 布局恢复修复，shape 合法不证明每行属于正确 token；详情见上级 README 的版本与限制说明。

## 官方 v0.10.0 源码到当前工具的补丁

以下三个补丁使用同一个官方 verl 基线：

```text
769b3e600203af5257caad7b7cdb4588b75e4e2e
```

| 补丁 | 修改对象 | 用途 |
| --- | --- | --- |
| `main_generation_server_v0.10.0.patch` | `verl/trainer/main_generation_server.py` | 将官方脚本转换为当前服务自启、单样例顺序生成、索引选择、增量 JSONL、SHA256 续跑校验及原生路由响应保存版本。对应项目的 `util/main_generation_server.py`。 |
| `main_eval_v0.10.0.patch` | `verl/trainer/main_eval.py` | 适配增量 JSONL、原始行位置 ID、数据集身份校验及准确率报告。对应 `util/main_eval.py`。 |
| `incremental_generation_v0.10.0.patch` | 上述两个文件 | 前两个补丁的合并版本，便于统一审核或应用。 |

这三个文件用于复现工具相对于官方基线的修改。当前脚本直接调用已经修改好的 `util/` 文件，正常运行无需再向镜像中的 verl 应用这些补丁。

如果需要在一份干净的固定提交 verl 检出中复现修改，先检查补丁，再选择“合并补丁”或“两个单独补丁”中的一种方式。不要将合并补丁与单独补丁重复应用，也不要把这些补丁应用到已经修改的 `util/` 文件。

```bash
git -C "$VERL_ROOT" rev-parse HEAD
git -C "$VERL_ROOT" apply --check "$PROJECT_ROOT/patches/incremental_generation_v0.10.0.patch"
git -C "$VERL_ROOT" apply "$PROJECT_ROOT/patches/incremental_generation_v0.10.0.patch"
```

以上 `--check` 只检查补丁能否应用；它不能验证已安装 vLLM-Ascend 对目标模型是否真正返回了原生路由。

## 本次采集方式迁移补丁

`native_routed_experts_migration.patch` 保留首次迁移到原生 HTTP 采集时的历史差异，供审核当时 README、脚本、Python 工具和补丁的变化。它的基线是首次迁移前保存的旧版项目文件，和上面的“官方 verl 固定提交”不同；后续服务回迁和镜像版本对齐分别记录在下面的补丁中。

迁移后的数据流如下：

```text
开启原生路由返回的 vLLM HTTP 服务
  → util/main_generation_server.py
  → results.jsonl + 每个样例的原始响应 .json.gz
  → util/merge_topk_logs.py
  → expert_frequencies.json + frequency_manifest.json
  → util/rebuild_model.py
  → 裁剪后的权重与 pruning_manifest.json
```

`merge_topk_logs.py` 保留历史文件名，但其输入已改为 JSONL 引用的原生响应。只有选中且已提交的样例参与计数；不扫描目录中未被引用的响应、warmup 日志或历史 TXT。裁剪前还会从原始响应重放频次，核对汇总文件及数据集、结果文件的 SHA256。

迁移补丁只适用于它记录的旧版文件。对其他工作副本应先核实基线并检查补丁，不能根据文件名相同就重复应用。项目当前文件已经包含迁移结果，无需再次应用。

## 服务启动回迁补丁

`generation_service_startup.patch` 记录将服务启动从 `script/_vllm_service.sh` 移回 `util/main_generation_server.py` 的修改，包括采集与测试脚本、文档、测试，以及更新后的官方基线补丁。基线是此次回迁前的项目快照。应用前先执行 `git apply --check`；当前项目已经包含修改，无需再次应用。

Python 默认自行启动和清理服务；传入 `--server-url` 时连接外部服务，并由外部管理其生命周期。数据及 checkpoint 校验失败，或没有待生成样例时，不启动服务。该补丁不会更改 vLLM 或 vLLM-Ascend 的路由实现。

`native_routed_experts_migration.patch` 保留首次改用原生 HTTP 路由采集时的历史快照；如需从该补丁的旧基线逐步复现当前版本，依次应用它、`generation_service_startup.patch`、`image030_runtime_alignment.patch`、`top16_rebuild_model.patch`、`full_test_default.patch`、`collection_v2_runner.patch`、`generation_progress.patch`、`collection_startup_timeout.patch`。直接从官方 verl 固定提交复现生成与评分两个 Python 工具时，使用官方基线补丁即可。

## 镜像 0.30 版本对齐补丁

`image030_runtime_alignment.patch` 的基线是服务启动回迁完成后的项目快照，记录本次双库 0.30 发行版本检查、README 与工具说明、环境参考记录、测试，以及官方基线补丁的更新。它不修改或升级镜像中的 vLLM、vLLM-Ascend，也不回移后续 SP 路由恢复实现。当前项目已包含修改，无需再次应用；用于其他工作副本时先核对基线并执行 `git apply --check`。

上述三份项目迁移补丁均保留各自历史基线；只有 `main_generation_server_v0.10.0.patch` 与 `incremental_generation_v0.10.0.patch` 持续更新到当前工具。参考镜像内 verl 源码提交为 `05d6f0be60126be5237e008369abd837b676bdc2`，不等于这些工具补丁的官方固定基线 `769b3e600203af5257caad7b7cdb4588b75e4e2e`，不能仅凭镜像标签就直接套用官方基线补丁。

## Top16 默认值与重建器重命名补丁

`top16_rebuild_model.patch` 以镜像 0.30 对齐完成后的项目快照为基线，将 `03`、`04` 的 `TOP_N` 默认值以及重建器和模型检查器的 `--top-k` 默认值统一为 16，把 `util/rebuild_top8.py` 重命名为 `util/rebuild_model.py`，同步脚本、测试和文档引用。它还记录本次修改前采集脚本已经删除 `unset TOPK_SAVE_PATH` 的现状；部署时保留该既有改动，不重写采集脚本。重命名不会改变专家选择和权重重建算法；仍可显式指定其他 Top n。

此补丁属于项目文件变更，不是 vLLM 或 vLLM-Ascend 底层补丁。当前文件已经包含修改，无需重复应用；在其他副本中使用时先核对基线并执行 `git apply --check`。

## 默认完整测试集补丁

`full_test_default.patch` 以 Top16 默认值和重建器重命名完成后的项目快照为基线，将 `04_test_pruned.sh` 的 `SMOKE_SELECTION` 默认值从 `:8` 改为 `null`，同步 README 和逐行说明。默认测试完整 `test.parquet`；仍可显式设置 `SMOKE_SELECTION=:8` 等范围。当前文件已经包含修改，无需重复应用；用于其他副本时先核对基线并执行 `git apply --check`。

## 采集启用 V2 Model Runner 补丁

`collection_v2_runner.patch` 以默认完整测试集修改完成后的项目快照为基线，在 `02_collect_experts.sh` 中显式设置 `export VLLM_USE_V2_MODEL_RUNNER=1`，同步逐行说明和直接调用生成器的采集示例。当前镜像的 vLLM-Ascend 要求原生路由返回使用 V2 Model Runner；Shell 导出的变量会由 Python 和其启动的 vLLM 子进程继承，无需修改 Python 或向库额外打补丁。此设置解决对应的启动配置校验错误，不代表已经验证模型推理或路由正确性。

当前文件已经包含修改，无需重复应用；用于其他副本时先核对基线并执行 `git apply --check`。

## 生成进度条补丁

`generation_progress.patch` 以采集启用 V2 Model Runner 后的项目快照为基线，为 `main_generation_server.py` 增加 `tqdm` 进度条，并同步说明与官方基线补丁。进度以本次待生成样例为总数，仅在结果成功保存后推进；异常退出时保留实际完成数。当前镜像已提供 `tqdm`，无需另行安装。该补丁不改变请求参数、checkpoint 格式或专家统计方法。当前文件已经包含修改，无需重复应用；用于其他副本时先核对基线并执行 `git apply --check`。

## 采集服务启动等待时间补丁

`collection_startup_timeout.patch` 以生成进度条修改完成后的项目快照为基线，为 `02_collect_experts.sh` 设置 `VLLM_ENGINE_READY_TIMEOUT_S` 默认 1800 秒，将 `SERVER_START_TIMEOUT` 默认值改为 2400 秒，并同步逐行说明。前者控制 vLLM 内部等待引擎启动的时限，后者控制采集程序等待 HTTP 服务就绪的时限；两者均允许非空外层环境变量覆盖。当前脚本已包含修改，无需重复应用；用于其他副本时先执行 `git apply --check`。该补丁不修改 04 测试脚本，也不代表实际推理已验证通过。

## 保留的数据集准备补丁

| 补丁 | 历史修改 | 使用边界 |
| --- | --- | --- |
| `prepare_gsm8k_custom_source.patch` | 为 `script/01_prepare_gsm8k.sh` 增加自有 GSM8K 源地址。 | 依赖加入该功能前的脚本版本。 |
| `prepare_gsm8k_overwrite.patch` | 在已有自有源功能的基础上，取消复用或检查现有 Parquet，每次重新处理并覆盖。 | 基线是应用上一补丁后的版本。 |

这两个补丁保留为历史记录，当前脚本已经包含相应功能。它们不修改官方 `util/gsm8k.py`，也与专家路由采集无关。重新生成 Parquet 后文件字节可能变化；已有结果只能在数据集 SHA256 仍然一致时继续使用。

## 独立的 gate.bias 参考补丁

`deepseek_v4_gate_bias_reference.patch` 是针对特定 vLLM-Ascend 源码布局的权重加载参考：将 checkpoint 中的 `.gate.bias` 名称映射到实现中的 `.gate.e_score_correction_bias`，替代原先跳过该张量的分支。

它解决的是模型权重加载问题，不负责采集路由，也不是启用 `--enable-return-routed-experts` 的必需补丁。当前工作流不会自动应用它。目标版本若已正确加载该张量，或模型实现的路径和参数命名不同，就不应直接套用。是否需要修改应依据实际加载器源码、权重名称和加载报告判断。
