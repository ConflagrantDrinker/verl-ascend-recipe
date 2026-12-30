# 补丁用途与适用基线

当前专家采集流程由 `util/main_generation_server.py` 启动 `vllm serve --enable-return-routed-experts`，等待服务就绪后通过 HTTP 响应取得 `choices[0].routed_experts`，再按样例的 `extra_info.index` ID 保存响应、汇总频次并裁剪。采集入口直接使用项目 `util/` 下的 Python 文件，不自动修改已安装的库；裁剪模型测试入口 `04` 会应用下文的受控 vLLM-Ascend 模型加载适配。

本方法不额外应用 `vllm-ascend_013.patch`、私有 `capture_patch.py` 或向模型前向过程插入保存 hook，也不使用 `TOPK_SAVE_PATH`。参考镜像中的 vLLM-Ascend `0.30.0.post3.dev16+g7ca06f1da` 自带官方 `vllm_ascend/patch/worker/patch_routed_experts_capture.py`，由库自身加载；“无需额外打采集补丁”不表示库内部没有 monkey patch。`vllm-ascend_013.patch` 和 `TOPK_SAVE_PATH` 属于写 rank TXT 的旧流程；私有 `capture_patch.py` 不能等同于官方原生支持。当前汇总程序不读取 TXT，也不把旧结果缺少的路由记录补成零。

参考镜像的 vLLM `0.30.0+empty` 已有 HTTP base64 NPY 路由接口。精确镜像和源码提交见 [环境参考记录](../image_runtime_reference.json)。Python 自启时检查两库基础版本均为 `0.30.0` 和所需 CLI；该检查不是源码提交或路由正确性的验收。客户端会检查返回字段、NPY 整数数组、逻辑专家 ID 范围以及 `(P + G - 1, L, K)` 的完整形状。缺失或不兼容的响应会使当前样例采集失败，不会切换到库补丁采集。0.30 尚未包含后续全部 Ascend SP 布局恢复修复，shape 合法不证明每行属于正确 token；详情见上级 README 的版本与限制说明。

## 官方 v0.10.0 基线补丁

以下三个补丁使用同一个官方 verl 基线：

```text
769b3e600203af5257caad7b7cdb4588b75e4e2e
```

| 补丁 | 修改对象 | 用途 |
| --- | --- | --- |
| `main_generation_server_v0.10.0.patch` | `verl/trainer/main_generation_server.py` | 将官方脚本转换为当前服务自启、可配置有界并发且每题只生成一个结果、索引选择、增量 JSONL、SHA256 续跑校验及原生路由响应保存版本。记录本次 index ID 变更前的生成器版本。 |
| `main_eval_v0.10.0.patch` | `verl/trainer/main_eval.py` | 适配增量 JSONL、样例 ID、数据集身份校验及准确率报告；summary 的 `ids` 输出排序合并后的闭区间，details 保留原 ID 和顺序。对应 `util/main_eval.py`。 |
| `incremental_generation_v0.10.0.patch` | 上述两个文件 | 前两个补丁的合并版本，便于统一审核或应用。 |

这三个文件保留本次 index ID 变更前相对于官方基线的修改；结果 ID 来源变更另存为下文的 `gsm8k_index_ids.patch`，后续 selection 规则变更另存为 `selection_by_index.patch`，本次恢复 Python 行位置选择另存为 `selection_row_positions.patch`，不回写这些历史补丁。当前脚本直接调用已经修改好的 `util/` 文件，正常运行无需再向镜像中的 verl 应用这些补丁。

如果需要在一份干净的固定提交 verl 检出中复现本次 index ID 变更前的工具快照，先检查补丁，再选择“合并补丁”或“两个单独补丁”中的一种方式。不要将合并补丁与单独补丁重复应用，也不要把这些补丁应用到已经修改的 `util/` 文件。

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

Python 自行启动和清理本地服务。数据及 checkpoint 校验失败，或没有待生成样例时，不启动服务。该补丁不会更改 vLLM 或 vLLM-Ascend 的路由实现。

`native_routed_experts_migration.patch` 保留首次改用原生 HTTP 路由采集时的历史快照；如需从该补丁的旧基线逐步复现当前版本，依次应用它、`generation_service_startup.patch`、`image030_runtime_alignment.patch`、`top16_rebuild_model.patch`、`full_test_default.patch`、`collection_v2_runner.patch`、`generation_progress.patch`、`collection_startup_timeout.patch`、`collection_concurrency.patch`，将 `02_collect_experts.sh` 的 `REQUEST_CONCURRENCY` 默认值设为 `1024`，再应用 `remove_server_url.patch`、`test_concurrency.patch`、`smoke_backend_fix.patch`、`train_test_id_ranges.patch`、`prune_artifact_names.patch`、`disable_thinking_default.patch`、`gsm8k_index_ids.patch`、`selection_by_index.patch`、`selection_row_positions.patch` 和 `prune_test_resume.patch`。其中 `selection_by_index.patch` 的基线是已复用 index ID、selection 仍按行位置选择的项目快照；`selection_row_positions.patch` 以按实际 ID 选择的版本为基线，将 selection 恢复为 Python 行位置选择；最后的 `prune_test_resume.patch` 在此基础上重命名测试变量，并为 04 增加显式导入 checkpoint 的参数；从官方 verl 固定提交应用官方基线补丁只会得到本次 index ID 变更前的两个 Python 工具，不能单凭它们复现当前 ID 语义。

## 镜像 0.30 版本对齐补丁

`image030_runtime_alignment.patch` 的基线是服务启动回迁完成后的项目快照，记录本次双库 0.30 发行版本检查、README 与工具说明、环境参考记录、测试，以及官方基线补丁的更新。它不修改或升级镜像中的 vLLM、vLLM-Ascend，也不回移后续 SP 路由恢复实现。当前项目已包含修改，无需再次应用；用于其他工作副本时先核对基线并执行 `git apply --check`。

上述三份项目迁移补丁均保留各自历史基线；`main_generation_server_v0.10.0.patch`、`main_eval_v0.10.0.patch` 与 `incremental_generation_v0.10.0.patch` 在此前改动中持续更新，本次保留修改前快照；复用 `extra_info.index` 的结果 ID 语义由独立的 `gsm8k_index_ids.patch` 记录；selection 曾改为按实际 ID 选择的变更由历史 `selection_by_index.patch` 记录，当前恢复 Python 行位置选择由 `selection_row_positions.patch` 记录。参考镜像内 verl 源码提交为 `05d6f0be60126be5237e008369abd837b676bdc2`，不等于这些工具补丁的官方固定基线 `769b3e600203af5257caad7b7cdb4588b75e4e2e`，不能仅凭镜像标签就直接套用官方基线补丁。

## Top16 默认值与重建器重命名补丁

`top16_rebuild_model.patch` 以镜像 0.30 对齐完成后的项目快照为基线，将 `03`、`04` 的 `TOP_N` 默认值以及重建器和模型检查器的 `--top-k` 默认值统一为 16，把 `util/rebuild_top8.py` 重命名为 `util/rebuild_model.py`，同步脚本、测试和文档引用。它还记录本次修改前采集脚本已经删除 `unset TOPK_SAVE_PATH` 的现状；部署时保留该既有改动，不重写采集脚本。重命名不会改变专家选择和权重重建算法；仍可显式指定其他 Top n。

此补丁属于项目文件变更，不是 vLLM 或 vLLM-Ascend 底层补丁。当前文件已经包含修改，无需重复应用；在其他副本中使用时先核对基线并执行 `git apply --check`。

## 默认完整测试集补丁

以下段落记录当时的 `SMOKE_*` 变量名；当前 04 已由 `prune_test_resume.patch` 改用 `PRUNE_TEST_SELECTION`、`PRUNE_TEST_RESULTS` 和 `PRUNE_TEST_RESUME_PATH`。历史补丁内容保持原样。

`full_test_default.patch` 以 Top16 默认值和重建器重命名完成后的项目快照为基线，将 `04_test_pruned.sh` 的 `SMOKE_SELECTION` 默认值从 `:8` 改为 `null`，同步 README 和逐行说明。默认测试完整 `test.parquet`；仍可显式设置 `SMOKE_SELECTION=:8` 等范围。当前文件已经包含修改，无需重复应用；用于其他副本时先核对基线并执行 `git apply --check`。

## 采集启用 V2 Model Runner 补丁

`collection_v2_runner.patch` 以默认完整测试集修改完成后的项目快照为基线，在 `02_collect_experts.sh` 中显式设置 `export VLLM_USE_V2_MODEL_RUNNER=1`，同步逐行说明和直接调用生成器的采集示例。当前镜像的 vLLM-Ascend 要求原生路由返回使用 V2 Model Runner；Shell 导出的变量会由 Python 和其启动的 vLLM 子进程继承，无需修改 Python 或向库额外打补丁。此设置解决对应的启动配置校验错误，不代表已经验证模型推理或路由正确性。

当前文件已经包含修改，无需重复应用；用于其他副本时先核对基线并执行 `git apply --check`。

## 生成进度条补丁

`generation_progress.patch` 以采集启用 V2 Model Runner 后的项目快照为基线，为 `main_generation_server.py` 增加 `tqdm` 进度条，并同步说明与官方基线补丁。进度以本次待生成样例为总数，仅在结果成功保存后推进；异常退出时保留实际完成数。当前镜像已提供 `tqdm`，无需另行安装。该补丁不改变请求参数、checkpoint 格式或专家统计方法。当前文件已经包含修改，无需重复应用；用于其他副本时先核对基线并执行 `git apply --check`。

## 采集服务启动等待时间补丁

`collection_startup_timeout.patch` 以生成进度条修改完成后的项目快照为基线，为 `02_collect_experts.sh` 设置 `VLLM_ENGINE_READY_TIMEOUT_S` 默认 1800 秒，将 `SERVER_START_TIMEOUT` 默认值改为 2400 秒，并同步逐行说明。前者控制 vLLM 内部等待引擎启动的时限，后者控制采集程序等待 HTTP 服务就绪的时限；两者均允许非空外层环境变量覆盖。当前脚本已包含修改，无需重复应用；用于其他副本时先执行 `git apply --check`。该补丁不修改 04 测试脚本，也不代表实际推理已验证通过。

## 采集并发补丁

`collection_concurrency.patch` 以采集服务启动等待时间修改完成后的项目快照为基线，增加 `--request-concurrency` 和共享 HTTP 连接池。Python 默认并发仍为 `1`；`02_collect_experts.sh` 通过 `REQUEST_CONCURRENCY` 配置采集并发。任务数和完成队列都有上限，完成结果由一个 writer 校验、保存路由并提交 JSONL 后才补位。并发大于 `1` 时按选中 ID 顺序发起请求、按完成顺序保存，原始 ID 和基于 ID 的续跑规则不变，每题始终 `n=1`。

异常退出时保留已经提交的结果；已收到但尚未提交的响应可能在续跑时重新生成。固定 seed 不保证不同批处理下逐 token 等价。该补丁不改变模型、数据集、512 token 输出预算、采样参数或原生路由采集方式，不修改 vLLM/vLLM-Ascend。当前文件已包含修改，无需重复应用；用于其他副本时先核对基线并执行 `git apply --check`。实测和校验范围记录在上级 `native_routed_experts_verification.json` 的 `collection_concurrency_update` 中。

## 统一本地服务启动补丁

`remove_server_url.patch` 以采集并发修改完成且 `02_collect_experts.sh` 默认并发已设为 `1024` 的项目快照为基线，取消生成器连接外部已有服务的命令行入口，统一由 `util/main_generation_server.py` 启动、等待并清理本地 `vllm serve`。服务端口继续通过 `--server-port` 配置；02 和 04 脚本分别通过 `VLLM_PORT` 传入。补丁同步生成器、测试、文档及两份持续更新的官方基线补丁，不改变 checkpoint 格式、续跑规则、路由采集或并发设置。历史迁移补丁保留各自原有内容；当前文件已包含本次修改，无需重复应用，用于其他副本时先核对基线并执行 `git apply --check`。

## 裁剪模型测试并发补丁

`test_concurrency.patch` 以 `remove_server_url.patch` 完成后的项目快照为基线，在 `04_test_pruned.sh` 中将 `REQUEST_CONCURRENCY` 默认值设为 `1024` 并传入 `--request-concurrency`，同步主 README 与脚本逐行说明。Python CLI 默认仍为 `1`；外层非空的同名环境变量可以覆盖测试脚本默认值。该补丁复用现有有界 HTTP 并发和单个结果写入者，不修改 Python、vLLM 或 vLLM-Ascend，不改变默认完整测试集、采样参数和按原始 ID 续跑规则。`MAX_NUM_SEQS` 仍默认 `48`，它是引擎调度序列上限，与 HTTP 请求窗口含义不同。

当前文件已包含修改，无需重复应用；用于其他副本时先核对基线并执行 `git apply --check`。补丁适用性与脚本参数检查不代表裁剪模型已经成功启动或完成全量测试；并发 `1024` 的实际吞吐需按部署测量。本节说明本身未包含在补丁中。

## 0.30 裁剪模型异构专家加载修复

`vllm_ascend030_heterogeneous_experts.patch` 修改 vLLM-Ascend 的 `vllm_ascend/models/deepseek_v4/model.py`。参考镜像原实现仅使用全局 `n_routed_experts=16`，未读取 `num_experts_per_layer=[256]*3+[16]*40`，因此加载第 0 层专家 100 时出现 `KeyError`。补丁使用每层配置的副本构造 gate、hash router 与专家，并为权重加载和专家查询生成各层独立映射；没有 per-layer 配置的原模型保持原有路径。

`04_test_pruned.sh` 会在启动服务前运行 `util/patch_vllm_ascend030.py`。工具只接受已核对的原始或已修复源码 SHA256，首次修改保留原文件备份，重复运行不重复修改，未知版本直接停止。它同时校验模型布局和 EP 整除条件；异构路径仅支持 PP1、普通解码，拒绝 EPLB、冗余专家、共享专家混放和 MTP 推测解码。补丁不重写模型权重，不属于路由采集补丁，也不证明路由行与 token 对齐。

`smoke_backend_fix.patch` 记录从测试并发补丁完成后的项目快照到上述修复的增量变化，包括安装器、后端源码补丁、04 调用、CPU 测试、说明文档和独立验收记录。当前项目已包含这些修改，无需再应用项目增量补丁。CPU 测试验证的是各层构造和权重映射等逻辑。

此修复已在 130 同参考镜像的 16 NPU、TP2/DP8/EP16/PP1 配置下完成全部 worker 的加载及单题普通解码，结果已落盘并通过完整性检查，评分流程完成，脚本退出码为 0。该题得分 0/1；124 本机、完整 GSM8K 测试、路由对齐和并发 1024 吞吐仍未验收，详见 [独立验收记录](../loader_validation130_20261226.json)。

## 训练集测试与 ID 区间汇总补丁

`train_test_id_ranges.patch` 以应用 `smoke_backend_fix.patch` 后、本次修改前的当前项目快照为基线，将 `04_test_pruned.sh` 改为默认在完整 `train.parquet` 上生成并评分。生成结果改用 `smoke_train_responses.jsonl`，评分产物改用 `smoke_train_eval.details.jsonl` 和 `smoke_train_eval.summary.json`，与旧 test 结果分开；续跑仍要求数据集 SHA256 一致，不能将旧 test checkpoint 当作 train checkpoint。`SMOKE_SELECTION` 仍可选择部分训练样例，训练集准确率不能作为独立 test 成绩。

`main_eval.py` 的 summary `ids` 改为升序合并的闭区间，例如 `{1,2,3,4,6,8,9,10}` 输出 `[[1,4],[6,6],[8,10]]`；details 的原始 ID 和顺序、评分顺序与样例总数不变。该增量同时更新说明、测试、`main_eval_v0.10.0.patch` 及合并补丁 `incremental_generation_v0.10.0.patch`；其余历史补丁保留原内容。当前文件已包含修改，无需重复应用；用于其他副本时先核对基线并执行 `git apply --check`。

## 裁剪模型测试产物命名补丁

`prune_artifact_names.patch` 以应用 `train_test_id_ranges.patch` 后的项目快照为基线，将 `04_test_pruned.sh` 的结果、评分和日志默认名称从 `smoke` 改为 `prune`：结果为 `prune_train_responses.jsonl`，评分前缀为 `prune_train_eval`，日志为 `vllm_prune_${stamp}.log`、`prune_${stamp}.log` 和 `prune_eval_${stamp}.log`。默认完整训练集和评分方法不变。

该历史补丁当时保留 `SMOKE_RESULTS`、`SMOKE_SELECTION` 和 `TEST_EVAL_PREFIX` 接口，旧产物不重命名或删除。当前 04 已改用新的 `PRUNE_TEST_*` 变量；如需继续同一训练集的旧结果，应设置 `PRUNE_TEST_RESULTS="$RUN_DIR/smoke_train_responses.jsonl"`，或通过 `PRUNE_TEST_RESUME_PATH` 导入到独立目标文件，续跑校验仍然生效。历史补丁内容和文件名保持原样。当前文件已包含修改，无需重复应用；用于其他副本时先核对基线并执行 `git apply --check`。

## 保留的数据集准备补丁


| 补丁 | 历史修改 | 使用边界 |
| --- | --- | --- |
| `prepare_gsm8k_custom_source.patch` | 为 `script/01_prepare_gsm8k.sh` 增加自有 GSM8K 源地址。 | 依赖加入该功能前的脚本版本。 |
| `prepare_gsm8k_overwrite.patch` | 在已有自有源功能的基础上，取消复用或检查现有 Parquet，每次重新处理并覆盖。 | 基线是应用上一补丁后的版本。 |

这两个补丁保留为历史记录，当前脚本已经包含相应功能。它们不修改官方 `util/gsm8k.py`，也与专家路由采集无关。重新生成 Parquet 后文件字节可能变化；已有结果只能在数据集 SHA256 仍然一致时继续使用。

## 独立的 gate.bias 参考补丁

`deepseek_v4_gate_bias_reference.patch` 是针对特定 vLLM-Ascend 源码布局的权重加载参考：将 checkpoint 中的 `.gate.bias` 名称映射到实现中的 `.gate.e_score_correction_bias`，替代原先跳过该张量的分支。

它解决的是模型权重加载问题，不负责采集路由，也不是启用 `--enable-return-routed-experts` 的必需补丁。当前工作流不会自动应用它。目标版本若已正确加载该张量，或模型实现的路径和参数命名不同，就不应直接套用。是否需要修改应依据实际加载器源码、权重名称和加载报告判断。

## 默认关闭 thinking 补丁

`disable_thinking_default.patch` 以产物命名调整完成后的当前项目为基线，将 `02_collect_experts.sh` 和 `04_test_pruned.sh` 显式改为 `--disable-thinking`，Python CLI 和公共生成 helper 也默认在 HTTP 请求中设置 `chat_template_kwargs.enable_thinking=false`。需要显式开启时可直接调用 Python 的 `--enable-thinking`；两项互斥。

模式随 `_generation.sampling.chat_template_kwargs` 保存，并写入生成日志。已有记录缺少显式模式或与本次模式不一致时，在启动服务、创建或修复输出之前退出，保留旧文件；不能给历史结果补填 false 来绕过校验。新的采集、频次、模型和评测应使用独立路径。历史结果仍可仅评分或离线汇总，离线读取兼容不表示允许混入新生成。该补丁不改写旧结果、路由 artifact、统计或模型权重，也不自动重跑采集和测试。

当前项目已包含修改，无需重复应用。`main_generation_server_v0.10.0.patch` 和 `incremental_generation_v0.10.0.patch` 在该次 thinking 改动中同步更新；本次 index ID 变更不回写这些历史补丁。`tests/test_thinking_mode.py` 验证采集/测试请求、模式记录、同模式续跑、旧/异模式拒绝及文件字节保留；这些是 CPU 编排测试，不证明准确率恢复。

## 复用 GSM8K index ID 补丁（历史增量）

`gsm8k_index_ids.patch` 以首次复用 index ID 前的项目快照为基线，记录生成器从“按输入行位置分配 ID”改为“结果顶层 `id` 复用 `extra_info.index`”，以及下游完整性检查、频次统计与重建回放的相应适配。该历史增量中 `--selection` 仍按行位置选择；后续 `selection_by_index.patch` 曾将其改为按实际 ID 选择，当前又由 `selection_row_positions.patch` 恢复为 Python 行位置选择。历史补丁内容保持原样。

完整输入在选择前即检查 index：缺失、bool、负数、非整数或重复值均拒绝。GSM8K train/test 各自从 0 编号，合并两 split 会冲突，须分开运行。旧 checkpoint 顶层 ID 与其 `extra_info.index` 不一致时拒绝续跑，不迁移或重新编号；标准单 split 的 index 等于行位置，原有 checkpoint 在 SHA256、模型、采样、明确 thinking 模式等全部校验通过后仍可使用。补丁不修改官方 `gsm8k.py`、源 Parquet 或既有结果文件。

当前项目文件已包含修改，无需重复应用。用于其他项目副本时先核对基线，并执行 `git apply --check`；它是项目增量补丁，与官方 verl 基线补丁的路径和基线不同，不能直接混用。历史 `.patch` 内容保持原样。

## 按实际 index ID 选择样例补丁（历史增量）

`selection_by_index.patch` 以已经复用 `extra_info.index` 作为结果 ID、但 selection 仍按行位置选择的项目快照为基线，记录生成、完整性检查、频次统计和重建回放曾共用的实际 ID 选择规则。以下是该补丁的历史规则，当前已由 `selection_row_positions.patch` 改回按 Python 行位置选择。`gsm8k_index_ids.patch` 等历史补丁不回写。

`--selection` 按 `extra_info.index` 的实际 ID 匹配，不按输入行位置选择。`null`、`None` 或省略表示全选，保留输入顺序；列表和单个整数精确匹配实际 ID，不存在的 ID 忽略，列表按给定顺序处理且重复 ID 报错。切片 `start:stop[:step]` 按 ID 数值范围选择，stop 不包含，步长以 start 为锚点，结果按 step 方向排序；step 不能为 0。省略边界时，正向默认从 0 到 `maxID+1`，反向默认从 `maxID` 到 -1。负数是字面 ID 或数值边界，不表示从末尾取位置；`::-1` 按 ID 降序。

例如输入 index 为 `[10,3,42]`：`[2,0]` 选不到任何样例，`[42,999,10]` 依次选中 ID `[42,10]`，`2:11:2` 仅选中 ID10。若 checkpoint 已有 ID42，选择 `[42,999,10]` 后只生成 ID10；先按 ID 选择，再排除已提交 ID，与 JSONL 行序无关。

选择为空或所选 ID 均已完成时不启动 vLLM；完整性检查允许 0 个选中样例。频次统计仍拒绝空集合，因此空选择不能用于裁剪。

该补丁保留历史内容，当前项目已在其后恢复为 Python 行位置选择。其他项目副本应按顺序核对基线，并执行 `git apply --check`，不能把历史 ID 选择规则当作当前行为。

## 恢复 Python 行位置选择补丁

`selection_row_positions.patch` 以已经按实际 index ID 选择的项目快照为基线，记录生成器、完整性检查、频次统计和重建回放恢复为共同的 Python 行位置选择规则。历史 `selection_by_index.patch` 等补丁保持原样。

`--selection` 按完整输入的 Python 行位置选择，位置从 0 开始，与 `extra_info.index` 的数值无关。`null`、`None`、空字符串或省略表示全选，保留输入顺序；单个整数或整数列表选择对应行，列表保留给定顺序，负数从末尾计数（`-1` 为最后一行）。显式整数或列表中的位置越界时报错，归一化后选中重复行也报错。切片 `start:stop[:step]` 使用 Python 列表切片规则：stop 不包含，支持负数边界、负步长和省略边界，越界边界自动裁到有效范围，step 不能为 0；`::-1` 按输入行倒序选择。选中行的结果 `id` 仍复用 `extra_info.index`，不按位置重新编号。

例如完整输入行的 index 依次为 `[10,3,42]`：`[2,0]` 选中行位置 2、0，结果 ID 为 `[42,10]`；`-1` 选中 ID42，`::-1` 得到 ID `[42,3,10]`，`[3]` 越界报错。若 checkpoint 已有 ID42，选择 `[2,0]` 后只生成 ID10；先按行位置选择，再排除已提交 ID，与 JSONL 行序无关。

生成、检查和统计使用同一个完整数据集及相同 selection。频次清单的 `selected_ids` 继续保存所选行的 index ID，重建回放先按 selection 选取行，再将这些行的 index ID 与清单核对；selection 的变化不改变结果身份，也不自动改写历史频次。

当前项目文件已包含修改，无需重复应用。用于其他项目副本时先核对基线并执行 `git apply --check`。补丁不改写 `gsm8k.py`、源 Parquet、既有 checkpoint、历史频次或模型权重；续跑仍须通过 index ID、完整数据集 SHA256、模型、采样及 thinking 模式检查。所选行均已完成或选择为空时不启动服务；频次统计仍拒绝空选择。

## 裁剪模型测试续跑与参数命名补丁

`prune_test_resume.patch` 以恢复 Python 行位置选择后的项目快照为基线，将 `04_test_pruned.sh` 的测试变量改为 `PRUNE_TEST_SELECTION`、`PRUNE_TEST_RESULTS`，并增加默认 `null` 的 `PRUNE_TEST_RESUME_PATH`。历史 `SMOKE_*` 名称只保留在旧补丁和历史说明中，不回写历史 `.patch` 文件。

`PRUNE_TEST_RESULTS` 指向目标结果，已有文件自动参与校验和续跑；`PRUNE_TEST_RESUME_PATH` 仅在非空且不为 `null` 时追加 `--resume-path`，显式导入另一份结果文件。选择仍按完整 train 的 Python 行位置，结果顶层 `id` 仍复用 `extra_info.index`，先选行再排除已完成 ID。全部有效导入记录及目标文件原有记录都会保留，包括本次 selection 之外的记录；完整性检查覆盖所选行，评测覆盖整个目标结果文件。

该补丁保留生成器的 checkpoint 格式、默认关闭 thinking 的模式及既有 SHA256、模型和采样等身份检查。导入失败按原检查退出，不自动迁移或重编号历史结果。正常运行直接使用当前脚本；在其他项目副本应用前核对基线并执行 `git apply --check`。
