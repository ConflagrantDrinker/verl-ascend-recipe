# GSM8K 单次生成、增量结果与离线评测

三个脚本均基于 verl **v0.10.0 / `769b3e600203af5257caad7b7cdb4588b75e4e2e`**。`gsm8k.py` 保持该提交的官方原版，仅 `main_generation_server.py` 与 `main_eval.py` 有修改补丁。官方原文件保存在 `upstream_v0.10.0/`，补丁位于 `../patches/`，SHA256 见 `artifact_manifest.json`。统一使用正确文件名 `main_generation_server.py`。

## 数据与生成

在包含匹配 verl、vLLM-Ascend 及模型适配的容器内执行，修改下面的模型和输出路径。此处直接运行 util 下的脚本，不替换容器已安装的 verl，也不额外封装生成入口。

```bash
UTIL=/mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large/util
RUN_DIR=/output/gsm8k_single_generation
SOURCE_MODEL=/models/DeepSeek-V4-Flash-BF16
mkdir -p "$RUN_DIR/data"
python3 "$UTIL/gsm8k.py" --local_save_dir "$RUN_DIR/data"

export TOPK_SAVE_PATH="$RUN_DIR/topk_ids_by_layer"
python3 "$UTIL/main_generation_server.py" \
  data.train_files="$RUN_DIR/data/train.parquet" \
  data.prompt_key=prompt \
  +data.output_path="$RUN_DIR/results.jsonl" \
  actor_rollout_ref.model.path="$SOURCE_MODEL" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.dtype=bfloat16 \
  actor_rollout_ref.rollout.load_format=safetensors \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.data_parallel_size=8 \
  actor_rollout_ref.rollout.expert_parallel_size=16 \
  actor_rollout_ref.rollout.pipeline_model_parallel_size=1 \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.prompt_length=512 \
  actor_rollout_ref.rollout.response_length=512 \
  actor_rollout_ref.rollout.max_model_len=1024 \
  actor_rollout_ref.rollout.max_num_seqs=48 \
  actor_rollout_ref.rollout.max_num_batched_tokens=1024 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
  actor_rollout_ref.rollout.enforce_eager=true \
  actor_rollout_ref.rollout.enable_chunked_prefill=false \
  actor_rollout_ref.rollout.enable_prefix_caching=false \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=false \
  trainer.device=npu \
  trainer.n_gpus_per_node=16 \
  trainer.nnodes=1
```

预处理直接使用官方脚本，无须向输入添加 `id`。生成器按 `data.train_files` 的配置顺序拼接全部输入，为每条样例分配其**切片前的全局原始行位置**作为结果 `id`，输入若已有 `id` 也不会控制结果身份；源 Parquet 不会被修改。原来的 `extra_info.index` 保留。上述预算沿用原单机示例，应根据实际模型与题目编码长度调整，未以实际模型验证该预算。

向生成命令末尾增加以下任意参数：

```bash
# 不提供 data.selection：全量。
'+data.selection=1:10:2'          # 位置 1、3、5、7、9
'+data.selection=[1,3,4,5,8]'    # 显式位置列表，按列表顺序
'+data.selection=::-1'          # 反序；负下标也遵循 Python 规则
```

例如 `'+data.selection=[0,3,10]'` 的结果 ID 仍为 `[0,3,10]`，不会重新编号为 `[0,1,2]`。选择始终基于全部输入的行位置，随后才排除 checkpoint 已完成项。

输出改为 **JSONL**：每行保存原样例字段，以全局位置设置顶层 `id`，增加顶层 `dataset_sha256`、`responses: ["唯一结果"]` 和 `_generation` 元数据（单条输入内容 SHA256、模型路径、采样参数、上游提交）。服务请求和 rollout 配置均固定为单结果；每次只提交一题，写入、flush、fsync 后才提交下一题。因此不会利用并发请求吞吐。

`dataset_sha256` 在切片和排除 checkpoint **之前**计算，覆盖配置中的全部输入文件，并随每条生成结果保存。单文件时，它是原始文件字节的 SHA256，等于 `sha256sum /path/input.parquet`。多文件时，按配置顺序构造以下清单，再对其规范 JSON 的 UTF-8 字节计算 SHA256：

```json
{"schema":"verl-input-files-v1","files":[{"sha256":"文件1的SHA256","size_bytes":123},{"sha256":"文件2的SHA256","size_bytes":456}]}
```

规范 JSON 使用 `ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':')`；清单不包含路径。输入文件内容或文件顺序变化会改变指纹；移动路径但保留完全相同的字节和顺序不会改变指纹。脚本在读入前后各计算一次，读入期间检测到变化会报错。

## 断点续跑

再次运行同一条命令，已有 `data.output_path` 会自动作为 checkpoint。也可以在新输出文件中导入旧结果：

```bash
+data.output_path=/output/new_results.jsonl \
+data.resume_path=/output/old_results.jsonl \
'+data.selection=[1,3,4,5,8]'
```

先从原数据选择，再按 ID 排除已完成项。例如结果已有 ID `{4,7}`，本次选择 `[1,3,4,5,8]`，仅依次请求 `{1,3,5,8}`。新文件会保留导入结果（含本次选择之外的 ID 7），随后追加新结果，结果行顺序可能不同于 ID 顺序。

生成续跑要求 checkpoint 和导入结果的**每一条记录**均有合法的顶层 `dataset_sha256`，且与当前全部输入文件的指纹完全一致；缺失、混合或不匹配直接报错。无此字段的旧 JSONL/Parquet 只可离线评测，不能生成续跑。带 ID、单结果和匹配指纹的 Parquet 可导入；不会用结果文件行号冒充原始输入 ID。

带 `_generation` 元数据的结果还会校验单条输入内容、模型路径与采样参数；模型路径校验不代表权重内容指纹。已有匹配全局指纹但缺少 `_generation` 的结果会告警，模型身份仍无法确认。遇到身份或数据不匹配应使用新输出路径，不应补填指纹来绕过校验。

文件加独占锁，在锁内先核验已有完整记录的 `dataset_sha256`，通过后才处理残缺末尾。只有末尾未换行的残缺 JSON 可备份为 `*.incomplete.*.bak` 后修复；中间损坏、重复 ID、无效结果、内容冲突均报错。若模型已完成请求，但程序在结果持久化前中断，这一题会重新生成。

## 热点专家日志与原入口补丁

已合入原 `main_generation_server_v0.10.0.patch` 的副本计算和预热隔离：外层副本数为 `总设备 / (TP × DP × PP)`，本例 16/(2×8×1)=1。**没有显式将 `TOPK_SAVE_PATH` 放入 Ray 的 `runtime_env.env_vars`**；按外层环境继承使用，现有或远端 Ray worker 是否继承仍取决于启动环境。

如设置了 `TOPK_SAVE_PATH`，启动前将已有 `*.txt` 移到同级 `<目录名>_previous_capture/`；server 初始化后，将启动 `*.txt` 移到同级 `<目录名>_warmup/`，随后才生成题目。归档目录若存在，会创建带时间后缀的新目录，保留旧文件。续跑的完整路由观察需合并所有 previous_capture 与当前目录，排除 warmup。

这延续原补丁的文件移动机制：要求路由 hook 每次写入重开路径，且服务初始化完成时启动写入已完成；持久打开的文件句柄或延迟后台写入需要在实际 hook 侧适配。脚本不安装路由 hook、不保证外层环境传播，也不按样例去重专家日志；失败或未持久化请求可能重复贡献统计。结果文件续跑不等于路由统计精确续跑。

## 离线评测

```bash
python3 "$UTIL/main_eval.py" \
  data.path="$RUN_DIR/results.jsonl" \
  +data.details_path="$RUN_DIR/eval.details.jsonl" \
  +data.summary_path="$RUN_DIR/eval.summary.json"
```

默认使用 verl 的 `default_compute_score`，或保留配置指定的 custom reward；支持同步与异步 scorer。评测逐行执行，不启动 Ray。JSONL 的残缺末行会告警忽略，不修改输入。

`eval.details.jsonl` 按原 ID 保存每题 `dataset_sha256`、response、ground_truth、score、reward_result；`eval.summary.json` 保存唯一的 `dataset_sha256`、实际评测数、ID 列表、平均分、逐数据源指标等。分母仅为结果文件中已完成的题目，不推断全量覆盖率。仅当分数都是 0/1 时输出 accuracy/correct，否则为 null。

评分前检查所有完整记录：若声明了 `dataset_sha256`，必须每条都有合法的 64 位小写十六进制值且全部相同，否则报错。声明一致时 summary 标注 `dataset_identity_status=consistent_declared_sha256`；评测没有重新读取原始输入文件，因此同时标注 `dataset_sha256_verified_against_input_files=false`。`input_records_sha256` 是本次实际评分的**结果记录快照**摘要，不是原数据集指纹。

整份旧 JSONL/Parquet 全无 `dataset_sha256` 时仍可离线评测，会告警并将 summary 标注 `dataset_identity_status=unverified`、`dataset_sha256=null`，明细的 hash 也为 null；该兼容不允许生成续跑。可评测旧 Parquet；若整表没有 ID，只为评测按结果文件位置补 ID，并在 summary 标注 `id_source=result_row_position`，不能据此作为生成续跑身份。空文件的实际评测数为 0、accuracy 为 null，身份状态为 `no_completed_results`。

## 补丁与验证

在官方固定提交的 verl 仓库根目录，可分别执行：

```bash
git apply --check /path/to/patches/main_generation_server_v0.10.0.patch
git apply --check /path/to/patches/main_eval_v0.10.0.patch
git apply /path/to/patches/main_generation_server_v0.10.0.patch
git apply /path/to/patches/main_eval_v0.10.0.patch
```

也可只应用一次合并补丁 `../patches/incremental_generation_v0.10.0.patch`，不要与单文件补丁重复应用。eval 与 generation 应配套更新。补丁应用后也支持 `python3 -m verl.trainer.main_generation_server` / `python3 -m verl.trainer.main_eval`。

在本目录运行 `python3 -m unittest -v test_incremental_generation test_incremental_eval` 可验证选择、逐题持久化、恢复、归档与评分逻辑，使用 mock，不加载模型、不占用 NPU；这不能替代容器内真实模型的运行验证。
