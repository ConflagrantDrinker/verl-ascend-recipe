# GSM8K 单次生成、原生专家路由与断点续跑

本说明对应 [main_generation_server.py](main_generation_server.py) 和 [main_eval.py](main_eval.py)。生成器默认自行启动并管理 `vllm serve` 子进程，通过原生 HTTP 逐题保存唯一回答，并归档该请求的 `routed_experts` 返回。显式传入 `--server-url` 时连接外部已有服务。生成器使用 argparse；评测器继续使用已安装 verl 的 Hydra `evaluation` 配置，两者参数格式不同。

`gsm8k.py` 保持 verl v0.10.0 提交 `769b3e600203af5257caad7b7cdb4588b75e4e2e` 的官方原版。生成器不再通过 verl/Ray rollout 启动服务；该来源提交也不表示 vLLM 服务版本。

## 1 服务前提与数据准备

执行环境须支持以下完整组合：原生 `--enable-return-routed-experts` 开关、非流式 Chat Completions 的 base64 NPY 返回、DeepSeek-V4 的全部 MoE 层路由，以及实际部署的 Ascend 后端。只有开关存在，不能证明模型和后端已经实现返回；缺少合法路由时本工具直接报错。

生成器自启服务时开启 prefix caching，使用 PP1、DCP1、PCP1。服务参数与版本条件见 [上级 README](../README_zh.md)、[工具说明](README_zh.md) 和 `script/02_collect_experts.sh`。不要沿用旧采集方案禁用 prefix caching 的参数，也不能仅凭旧 v0.10.0 镜像名认定原生接口可用。显式连接外部服务时，调用方须自行保证这些启动选项。

本方案不安装 TXT 路由采集补丁，不使用私有 `capture_patch.py`，不依赖 `TOPK_SAVE_PATH`。启动和 warmup 不属于某条已提交题目的响应，因此不被频次工具扫描，无须清除或合并 warmup TXT。

以下示例在 Linux 容器中执行，先修改模型与运行路径，再准备数据。已有 checkpoint 时不要重新预处理并覆盖输入 Parquet。

```bash
export PROJECT_ROOT=/mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
export SOURCE_MODEL=/path/to/DeepSeek-V4-Flash-BF16
export RUN_DIR=/path/to/pruning_run
source "$PROJECT_ROOT/script/00_config.sh"
mkdir -p "$DATA_DIR"
python3 "$UTIL_DIR/gsm8k.py" --local_save_dir "$DATA_DIR"
```

下载和预处理均由 `gsm8k.py` 完成，不给输入增加顶层 `id`。自有 GSM8K 地址由配套 `script/01_prepare_gsm8k.sh` 支持，详见 [脚本说明](../script/README_scripts_zh.md)。准备脚本每次覆盖产物；续跑采集时应跳过准备阶段。

## 2 每题一个结果，保存原始位置 ID

直接调用生成器；无需先单独启动服务：

```bash
python3 "$UTIL_DIR/main_generation_server.py" \
  --dataset "$DATA_DIR/train.parquet" \
  --model "$SOURCE_MODEL" \
  --served-model-name pruning-model --server-port 8000 \
  --server-log "$RUN_DIR/collection_vllm.log" --server-start-timeout 1800 \
  --npu-count 16 --tensor-parallel-size 2 --data-parallel-size 8 \
  --pipeline-parallel-size 1 --max-model-len 1024 \
  --max-num-batched-tokens 1024 --max-num-seqs 48 \
  --gpu-memory-utilization 0.8 \
  --output "$RUN_DIR/train_responses.jsonl" \
  --selection null \
  --capture-routed-experts \
  --routes-dir "$RUN_DIR/routed_experts" \
  --temperature 1.0 --top-p 1.0 --max-tokens 512 --seed 0 \
  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3
```

`--model` 同时用于启动服务和记录源模型绝对路径。设备数须等于 TP×DP×PP；设备可见性仍通过外部 `ASCEND_RT_VISIBLE_DEVICES` 设置。自启服务固定监听 `127.0.0.1`，启用 expert parallel、BF16、safetensors、`trust_remote_code`、eager 和 prefix caching；采集模式额外启用 `--enable-return-routed-experts`。`--server-log` 可省略，默认在 output 邻近目录生成时间戳日志。

生成器先验证数据与已有结果，确认有待生成样例后才检查端口并启动服务。它等待 `/health` 成功，检测提前退出和启动超时；正常结束、异常、INT/TERM 时仅清理自身启动的进程组。选中样例已全部完成时直接结束，不启动 vLLM。

若需使用已经运行的服务，显式增加 `--server-url http://127.0.0.1:8000`，并使 `--served-model-name` 对应实际服务。此模式不启动或终止外部服务。模型路径记录不能证明外部服务实际加载的权重内容，也不是权重内容 hash。服务要求 API key 时设置 `VLLM_API_KEY`；默认请求头使用 `token-abc123`。

每条请求固定 `n=1, stream=false`，同时只提交一道题。回答和路由校验成功后先保存原始响应 artifact，再追加结果 JSONL，`flush + fsync` 后才请求下一题。该设计优先保证提交边界，不以并发吞吐为目标。裁剪模型仅做答案测试时，省略 `--capture-routed-experts`、`--routes-dir` 及路由维度参数即可。

`--dataset` 可重复，全部输入按参数顺序拼接。结果顶层 `id` 是选择之前的全局原始行位置，输入原有 `id` 不控制结果身份；源文件不改，`extra_info.index` 等字段保留。

| `--selection` | 本次选中位置 |
| --- | --- |
| `null`、`None`、空字符串或省略 | 全量 |
| `'1:10:2'` | 1、3、5、7、9 |
| `'[0,3,10]'` | 按顺序选择 0、3、10；保存 ID 仍为 0、3、10 |
| `'::-1'` | 按原始位置倒序 |

负索引遵循 Python 规则；列表重复位置报错。选择只改变生成范围，不改变完整数据集指纹。配套完整 GSM8K 检查、统计和裁剪阶段一次使用一个原始 Parquet；生成器支持多文件不表示下游工具也接受多文件。

## 3 数据集 SHA256 与结果格式

每行 JSONL 包含原样例字段、`id`、`dataset_sha256`、`responses: ["唯一回答"]`、`_generation`，以及采集模式下的 `routed_experts_artifact`。

`dataset_sha256` 在选择和排除 checkpoint 之前计算，覆盖全部输入文件。单文件是原始字节 SHA256，等于 `sha256sum /path/input.parquet`。多文件按输入顺序构造下列清单，再对其规范 JSON 的 UTF-8 字节计算 SHA256：

```json
{"schema":"verl-input-files-v1","files":[{"sha256":"文件1的SHA256","size_bytes":123},{"sha256":"文件2的SHA256","size_bytes":456}]}
```

规范 JSON 使用 `ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':')`。清单不含路径，因此字节和顺序完全相同的文件移动不改变指纹；重写 Parquet 即使表格内容相同，也可能改变文件字节与指纹。读入前后各哈希一次，读入期间文件变化则退出。

`_generation` 记录输入行内容 SHA256、模型绝对路径、采样参数、后端 `vllm-http`、服务模型别名和采集开关；采集模式还记录 routing dimensions。模型路径校验不是权重内容哈希，不能替代服务部署记录。

## 4 原生路由返回与原始 artifact

采集请求显式传入 `routed_experts_prompt_start=0`，读取 `choices[0].routed_experts`。本工具接受 base64 编码的 NPY 字符串，严格解码 base64，使用 `np.load(..., allow_pickle=False)`，拒绝早期 nested-list 格式、尾随数据、浮点数组、错误维度和越界 ID。

设 `P=usage.prompt_tokens`、`G=usage.completion_tokens`，均为正整数；`L=layers`、`K=experts_per_token`。数组形状须为：

```text
(P + G - 1, L, K)
前 P 行：prefill
后 G-1 行：decode
```

最后一个采样 token 没有再执行下一次模型 forward，因此没有对应路由行。每层频次观测数为 `(P+G-1)×K`；它不等于生成 token 数，也不等于模型能力。

默认 DeepSeek-V4-Flash 为 43 层、每层原始 256 专家、每 token 6 专家、前 3 层 hash routing。所有 ID 须在 `[0,256)`；后 40 个 learned 层每行 6 个 ID 必须互异，以拦截空或未写 buffer。hash 层允许重复，真实专家 ID0 正常计数，不按 0 值过滤。

原始 HTTP JSON 响应保存在 gzip JSON wrapper：

```json
{
  "schema": "vllm-http-routed-experts-v1",
  "id": 3,
  "dataset_sha256": "完整输入指纹",
  "routed_experts_prompt_start": 0,
  "response": {"choices": [], "usage": {}}
}
```

上例只展示字段，实际 `response` 保存完整服务返回。文件名为 `id_<id>_<压缩文件SHA256>.json.gz`，gzip 固定 `mtime=0`。临时文件写入并 fsync 后，以无覆盖方式发布；相同内容不会覆盖已有文件。JSONL 保存下列引用：

```json
{
  "routed_experts_artifact": {
    "schema": "vllm-http-routed-experts-v1",
    "path": "/absolute/path/id_3_<sha256>.json.gz",
    "sha256": "压缩文件字节SHA256",
    "shape": [1023,43,6],
    "prompt_tokens": 512,
    "completion_tokens": 512,
    "routed_experts_prompt_start": 0
  }
}
```

核验包括引用 schema、绝对路径、文件存在且不是符号链接、压缩 hash、gzip/JSON、wrapper ID/数据指纹、offset、NPY 内容、usage/shape，以及原始响应回答与 `responses[0]` 一致。不能只移动 JSONL：续跑导入只复制引用，不复制 gzip，原绝对路径必须持续可访问。频次与重建还依赖原始数据集、结果和 artifact，应保留完整运行目录。

## 5 中断与续跑

再次运行同一命令，`--output` 的已有完整记录自动成为 checkpoint。可调整 selection，也可导入旧文件到新输出：

```bash
python3 "$UTIL_DIR/main_generation_server.py" \
  --dataset "$DATA_DIR/train.parquet" --model "$SOURCE_MODEL" \
  --served-model-name pruning-model --server-port 8000 \
  --server-log "$RUN_DIR/continued_vllm.log" --server-start-timeout 1800 \
  --npu-count 16 --tensor-parallel-size 2 --data-parallel-size 8 \
  --pipeline-parallel-size 1 --max-model-len 1024 \
  --max-num-batched-tokens 1024 --max-num-seqs 48 \
  --gpu-memory-utilization 0.8 \
  --output "$RUN_DIR/continued_responses.jsonl" \
  --resume-path "$RUN_DIR/train_responses.jsonl" \
  --selection '[1,3,4,5,8]' \
  --capture-routed-experts --routes-dir "$RUN_DIR/routed_experts" \
  --temperature 1.0 --top-p 1.0 --max-tokens 512 --seed 0 \
  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3
```

先选择原数据位置，再去除完成 ID。例如旧结果有 `{4,7}`，选择 `[1,3,4,5,8]`，仅按顺序生成 `[1,3,5,8]`。导入结果的 ID7 仍保留，文件行顺序可能不同于 ID 升序。

继续前检查已有与导入文件的全部记录，要求合法且一致的 `dataset_sha256`，与当前输入指纹相同；有 `_generation` 时还检查输入摘要、模型路径和采样参数。采集模式还要求后端、采集开关、模型别名、routing dimensions 匹配，并逐条核验 artifact。旧 TXT 流程无请求级 route 的 checkpoint 不能用于原生采集续跑，应在新目录重新采集，不能补填字段绕过。

上述校验在创建或修复输出前执行，在 Linux `fcntl` 独占锁内再次核验，并在默认自启服务前完成；校验失败不会启动 vLLM。仅末尾未换行的残缺记录可备份为 `*.incomplete.*.bak` 后修复；中间损坏、重复 ID、冲突结果和无效记录均报错。普通非采集生成可兼容有匹配数据指纹但缺 `_generation` 的旧结果并告警，该兼容不证明模型身份。

提交顺序始终是 artifact → JSONL。若响应归档后、JSONL 持久化前中断，可能留下未被引用的孤立 artifact；该题续跑重新请求。统计只读已提交 JSONL 的引用，孤立文件不计入，完整提交的样例不重复生成。无需再合并 `previous_capture` 或手动排除 warmup。

## 6 完整性检查与频次统计

生成结束并停止继续写入后，检查指定范围，同时核验所有已提交记录的 route：

```bash
python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \
  --dataset "$DATA_DIR/train.parquet" \
  --results "$RUN_DIR/train_responses.jsonl" \
  --selection null --require-routes

python3 "$UTIL_DIR/merge_topk_logs.py" \
  --dataset "$DATA_DIR/train.parquet" \
  --results "$RUN_DIR/train_responses.jsonl" \
  --selection null --output "$RUN_DIR/native_frequencies"
```

`merge_topk_logs.py` 保留旧文件名，当前只统计已提交样例引用的原生响应，不读取 rank TXT。输出目录必须不存在，产出 `expert_frequencies.json` 和最终 `frequency_manifest.json`。每个选中 ID 只计一次，分别统计 prefill/decode/total，以 total 降序、原始 ID 升序作为同频规则。重建命令见 [工具说明](README_zh.md)。

## 7 离线答案评测

```bash
python3 "$UTIL_DIR/main_eval.py" \
  data.path="$RUN_DIR/train_responses.jsonl" \
  +data.details_path="$RUN_DIR/train_eval.details.jsonl" \
  +data.summary_path="$RUN_DIR/train_eval.summary.json"
```

评测器保留 Hydra，从已安装 verl 读取 `evaluation.yaml`，默认调用 `default_compute_score`，也支持配置的自定义 reward 和同步/异步 scorer。串行评分，不启动 Ray。环境已经定义输出字段时，用不带 `+` 的覆盖写法。

评分覆盖文件中所有已完成记录，包括本次 selection 之外保留的旧记录；不接受评测阶段 `data.selection`。分母为实际评分数，只在分数均为 0/1 时输出 correct/accuracy，否则为 null。训练集采集回答的准确率不是 GSM8K test 成绩。残缺末行告警忽略，不改输入文件。

明细保留原 ID、数据指纹、回答、ground truth、评分、`_generation` 和 route 引用。summary 记录 ID 列表、实际数量、均分、逐数据源指标和 route 引用数。评测只检查声明的数据指纹合法一致，不重读原 Parquet，也不核验 route，因此标记 `dataset_sha256_verified_against_input_files=false` 和 `routed_experts_verified_by_evaluator=false`，应另用 `generation --require-routes` 检查。

整份旧 JSONL/Parquet 全无指纹时仍可仅评测，身份为 `unverified`；无 ID 的旧 Parquet 仅为评分按结果行位置补 ID，标记 `id_source=result_row_position`。这些兼容不能建立采集续跑身份。`input_records_sha256` 是评分记录快照摘要，不是数据集文件指纹。details 与 summary 共享 `evaluation_id`，summary 最后写出，中断时应确认两份 ID 一致。

## 8 验证范围

mock 测试验证选择、指纹、逐题提交、artifact 解码、严格续跑和评分逻辑，不加载真实模型。代码测试、文件结构检查和服务启动不能替代在目标 Ascend 环境中对真实 DeepSeek-V4 原生路由、裁剪后推理及后续训练的实际验证。
