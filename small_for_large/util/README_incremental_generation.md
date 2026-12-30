# GSM8K 单次生成、原生专家路由与断点续跑

本说明对应 [main_generation_server.py](main_generation_server.py) 和 [main_eval.py](main_eval.py)。生成器自行启动并管理本地 `vllm serve` 子进程，通过原生 HTTP 逐题保存唯一回答，并归档该请求的 `routed_experts` 返回。生成器使用 argparse；评测器继续使用已安装 verl 的 Hydra `evaluation` 配置，两者参数格式不同。

`gsm8k.py` 保持 verl v0.10.0 提交 `769b3e600203af5257caad7b7cdb4588b75e4e2e` 的官方原版。它是项目内工具的来源基线，与镜像中已安装 verl 的 commit 分开记录。生成器不通过 verl/Ray rollout 启动服务。

## 1 服务前提与数据准备

本流程默认镜像为 130 上已实查的 `quay.io/ascend/verl:v0.10.0-cann9.2.1-torch_npu2.10.0.post7-a3-ubuntu22.04-py3.12-vllm`，镜像 ID 与 RepoDigest 见 [上级 README 第 1.1 节](../README_zh.md#11-容器与接口要求)。对应实际版本为：

| 库 | 安装版本 | 源码 commit |
| --- | --- | --- |
| vLLM | `0.30.0+empty` | `ced6857afa0ea7b2e3f0846a62e1394e90f15607` |
| vllm-ascend | `0.30.0.post3.dev16+g7ca06f1da` | `7ca06f1da8f95e3870e9b6d26e6218c000894e66` |
| verl | `0.10.0` | `05d6f0be60126be5237e008369abd837b676bdc2` |

生成器自启服务时检查 vLLM、vllm-ascend 基础三元组均为 `0.30.0`，允许 `+empty`、`post`、`dev` 等后缀，输出两库实际版本并检查 CLI 开关。上表 commit 作为实查参考，不在运行时强制校验。工具不升级库。

接口以该 vLLM 0.30 的 [Chat Completions 协议](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/entrypoints/openai/chat_completion/protocol.py#L115)和[HTTP 返回实现](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/entrypoints/openai/chat_completion/serving.py#L1077)为依据：开启 `--enable-return-routed-experts` 后可在非流式返回中读取 base64 NPY，设置 `routed_experts_prompt_start=0` 获取全部 prompt 路由，shape 为 `(P+G-1, layers, top-k)`。缺少合法路由时本工具直接报错。

生成器自启服务时选择开启 prefix caching，使用 PP1、DCP1、PCP1；prefix caching 不是 vLLM 0.30 路由接口的强制要求。服务参数见 [上级 README](../README_zh.md)、[工具说明](README_zh.md) 和 `script/02_collect_experts.sh`。

该 vllm-ascend 已包含[官方内置路由采集 patch](https://github.com/vllm-project/vllm-ascend/blob/7ca06f1da8f95e3870e9b6d26e6218c000894e66/vllm_ascend/patch/worker/patch_routed_experts_capture.py)，并非完全没有布局修复；但它未覆盖后续 row-restorer 对 MC2/SP shard 内 padding、ALLGATHER 保留 DP-SP padding 等布局的全部修复，不能视为与后续 0.35 等价。本流程已在该镜像上完成小规模 NPU 生成与路由文件完整性检查，尚未验证 token 与路由行的对齐，也未验证全量裁剪质量；开关存在、接口返回和 shape 合法均不足以证明专家 ID 与 token 对齐。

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

下载和预处理均由 `gsm8k.py` 完成，为每个 split 的样例依次生成 `extra_info.index`，不给输入增加顶层 `id`。生成器复用该 index 作为结果顶层 `id`，不改写源文件。自有 GSM8K 地址由配套 `script/01_prepare_gsm8k.sh` 支持，详见 [脚本说明](../script/README_scripts_zh.md)。准备脚本每次覆盖产物；续跑采集时应跳过准备阶段。

## 2 每题一个结果，保存 GSM8K index ID

直接调用生成器；无需先单独启动服务：

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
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
  --disable-thinking \
  --temperature 1.0 --top-p 1.0 --max-tokens 512 --seed 0 \
  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3
```

`--model` 同时用于启动服务和记录源模型绝对路径。设备数须等于 TP×DP×PP；设备可见性仍通过外部 `ASCEND_RT_VISIBLE_DEVICES` 设置。自启服务固定监听 `127.0.0.1`，启用 expert parallel、BF16、safetensors、`trust_remote_code`、eager 和 prefix caching；采集模式额外启用 `--enable-return-routed-experts`。当前镜像的原生路由采集要求 `VLLM_USE_V2_MODEL_RUNNER=1`，配套 `02_collect_experts.sh` 固定导出该变量；直接调用 Python 时也须设置，由 vLLM 子进程继承。`--server-log` 可省略，默认在 output 邻近目录生成时间戳日志。

生成器先验证数据与已有结果，确认有待生成样例后才检查端口并启动服务。它等待 `/health` 成功，检测提前退出和启动超时；正常结束、异常、INT/TERM 时仅清理自身启动的进程组。选中样例已全部完成时直接结束，不启动 vLLM。

模型绝对路径不是权重内容 hash，不能证明路径下的权重内容保持不变。服务要求 API key 时设置 `VLLM_API_KEY`；默认请求头使用 `token-abc123`。

每条请求固定 `n=1, stream=false`。Python CLI 的 `--request-concurrency` 默认 `1`，保存并 `fsync` 当前题后才请求下一题，保持严格串行。`02_collect_experts.sh` 通过 `REQUEST_CONCURRENCY` 传入默认值 `1024`。历史小规模实测采用并发 `32` 和本例 16 NPU、TP2/DP8 配置，证据范围限于当时配置；数据见 `native_routed_experts_verification.json` 的 `collection_concurrency_update`。当前默认并发 `1024` 的吞吐收益需按实际部署测量。可用 `REQUEST_CONCURRENCY=1 bash "$PROJECT_ROOT/script/02_collect_experts.sh"` 恢复严格串行。客户端复用 HTTP session，按 selection 得到的输入行位置顺序发起请求，维持有界窗口，每提交一题后补位；并发大于 1 时，单个写入者按完成顺序先校验并保存原始响应 artifact，再追加结果 JSONL、`flush + fsync`，最后推进进度。结果行序可以不同于选择顺序，原始 ID 不变。

请求、路由校验或保存失败时停止补位，取消并等待全部自有在途任务，保留已提交记录；未提交样例续跑重做。此次并发调整不改变采样参数或长度限制。固定 seed 不保证不同并发和批处理下回答逐字相同，路由 shape 与文件检查也不证明底层 token/专家行对齐。裁剪模型仅做答案测试时，省略 `--capture-routed-experts`、`--routes-dir` 及路由维度参数即可；`04` 显式传入默认并发 `1024`。

生成默认关闭 thinking，`02` 与 `04` 均显式使用 `--disable-thinking`，请求发送 `chat_template_kwargs: {"enable_thinking": false}`。这仍是 chat 接口，只关闭专门的 thinking 模式。Python 支持互斥的 `--disable-thinking`（默认）与 `--enable-thinking`，采集与测试应选择相同模式；模式写入日志和结果元数据。

服务就绪后默认显示 `Generating` 进度条，展示百分比、完成数/总数、耗时、预计剩余时间、处理速度和当前原始样例 ID。总数等于此次选择并排除 checkpoint 已完成 ID 后的 `pending` 数量，从 0 开始；只有回答、可选路由和 JSONL 保存成功后才推进，异常退出会关闭进度条并保留实际完成数。此显示同时用于采集和普通答案生成，无需额外参数，不表示模型加载或逐 token 生成的进度。

`--dataset` 可重复，全部输入按参数顺序拼接。结果顶层 `id` 严格复用每行的 `extra_info.index`，输入原有顶层 `id` 不控制结果身份；不按行位置重新编号，不修改 `gsm8k.py` 或 Parquet，也不为切换 ID 来源而改写历史结果。`--selection` 按 Python 行位置选择。多文件按参数顺序拼接后，对拼接后的完整输入选择，不重新分配或平移 index ID。

| `--selection` | 本次选中的行位置 |
| --- | --- |
| `null`、`None`、空字符串或省略 | 全量，保留输入顺序 |
| `'1:10:2'` | Python 切片 `[1:10:2]`，依次选择有效行位置 1、3、5、7、9 |
| `'[0,3,10]'` | 按列表顺序选择行位置 0、3、10；任一位置越界时报错 |
| `'42'` | 选择行位置 42（第 43 条）；位置越界时报错 |
| `'::-1'` | 按完整输入的行顺序倒序选择 |
| `'-1'` | 选择完整输入的最后一行，结果 ID 取该行的 index |

`--selection` 按完整输入的 Python 行位置选择，位置从 0 开始，与 `extra_info.index` 的数值无关。`null`、`None`、空字符串或省略表示全选，保留输入顺序；单个整数或整数列表选择对应行，列表保留给定顺序，负数从末尾计数（`-1` 为最后一行）。显式整数或列表中的位置越界时报错，归一化后选中重复行也报错。切片 `start:stop[:step]` 使用 Python 列表切片规则：stop 不包含，支持负数边界、负步长和省略边界，越界边界自动裁到有效范围，step 不能为 0；`::-1` 按输入行倒序选择。选中行的结果 `id` 仍复用 `extra_info.index`，不按位置重新编号。

例如完整输入行的 index 依次为 `[10,3,42]`：`[2,0]` 选中行位置 2、0，结果 ID 为 `[42,10]`；`-1` 选中 ID42，`::-1` 得到 ID `[42,3,10]`，`[3]` 越界报错。若 checkpoint 已有 ID42，选择 `[2,0]` 后只生成 ID10；先按行位置选择，再排除已提交 ID，与 JSONL 行序无关。

选择为空或所选 ID 均已完成时不启动 vLLM；完整性检查允许 0 个选中样例。频次统计仍拒绝空集合，因此空选择不能用于裁剪。

生成前检查选择前整份输入的 index：缺失、bool、负数、非整数或重复值均拒绝，即使冲突行不在 selection 中。GSM8K train/test 各自从 0 编号，合并两 split 会冲突，须分开运行。选择只改变生成范围，不改变完整数据集指纹。配套完整 GSM8K 检查、统计和裁剪阶段一次使用一个原始 Parquet；生成器支持多文件不表示下游工具也接受多文件。

## 3 数据集 SHA256 与结果格式

每行 JSONL 包含原样例字段、`id`、`dataset_sha256`、`responses: ["唯一回答"]`、`_generation`，以及采集模式下的 `routed_experts_artifact`。

`dataset_sha256` 在选择和排除 checkpoint 之前计算，覆盖全部输入文件。单文件是原始字节 SHA256，等于 `sha256sum /path/input.parquet`。多文件按输入顺序构造下列清单，再对其规范 JSON 的 UTF-8 字节计算 SHA256：

```json
{"schema":"verl-input-files-v1","files":[{"sha256":"文件1的SHA256","size_bytes":123},{"sha256":"文件2的SHA256","size_bytes":456}]}
```

规范 JSON 使用 `ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':')`。清单不含路径，因此字节和顺序完全相同的文件移动不改变指纹；重写 Parquet 即使表格内容相同，也可能改变文件字节与指纹。读入前后各哈希一次，读入期间文件变化则退出。

`_generation` 记录输入行内容 SHA256、模型绝对路径、采样参数（包括 `sampling.chat_template_kwargs.enable_thinking`）、后端 `vllm-http`、服务模型别名和采集开关；采集模式还记录 routing dimensions。模型路径校验不是权重内容哈希，不能替代服务部署记录。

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

再次运行同一命令，`--output` 的已有完整记录在模式及其他身份校验通过后成为 checkpoint。可调整 selection，也可导入模式和配置相同的已有文件到新输出：

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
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
  --disable-thinking \
  --temperature 1.0 --top-p 1.0 --max-tokens 512 --seed 0 \
  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3
```

先按完整输入的 Python 行位置选择，取所选行的 `extra_info.index`，再去除已提交 ID 集合中的完成记录。例如完整输入行的 index 依次为 `[10,3,42]`：`[2,0]` 选中行位置 2、0，结果 ID 为 `[42,10]`；`-1` 选中 ID42，`::-1` 得到 ID `[42,3,10]`，`[3]` 越界报错。若 checkpoint 已有 ID42，选择 `[2,0]` 后只生成 ID10；先按行位置选择，再排除已提交 ID，与 JSONL 行序无关。标准 GSM8K 中，旧结果有 ID `{4,7}`、选择 `[1,3,4,5,8]` 时，依次请求 ID `[1,3,5,8]`，导入的 ID7 仍保留。并发按完成顺序保存，文件行序不影响续跑选择，也不一定是 ID 升序。

继续前检查已有与导入文件的全部记录，要求顶层 `id` 等于记录内的 `extra_info.index`，且属于当前完整数据集的 index 集合；不一致的旧结果拒绝续跑，不迁移或自动重编号。标准单 split 的既有 checkpoint 在 ID 和其余校验全部通过后仍可续跑。还要求合法且一致的 `dataset_sha256`，与当前输入指纹相同；`_generation` 记录输入摘要、模型路径和相同采样参数，包含明确一致的 thinking 模式。缺少模式元数据或模式不同的旧结果拒绝续跑，不能补填字段绕过。采集模式还要求后端、采集开关、模型别名、routing dimensions 匹配，并逐条核验 artifact。旧 TXT 流程无请求级 route 的 checkpoint 不能用于原生采集续跑，应在新目录重新采集。

配套 `04_test_pruned.sh` 使用 `PRUNE_TEST_RESULTS` 指定目标结果文件，自动读取该文件已有的完成记录续跑；`PRUNE_TEST_RESUME_PATH` 默认 `null`，仅非空且不为 `null` 时追加 `--resume-path`，显式导入另一份结果文件。`PRUNE_TEST_SELECTION` 仍按完整 train 的 Python 行位置选择，保存 ID 仍为所选行的 index。导入 checkpoint 中全部有效完成记录及目标文件已有记录都会保留，包括本次 selection 之外的记录；后续 `main_eval.py` 评分整个目标结果文件。独立续跑实验应另设 `PRUNE_TEST_RESULTS` 与 `TEST_EVAL_PREFIX`，示例见上级 README。

上述校验在创建或修复输出前执行，在 Linux `fcntl` 独占锁内再次核验，并在启动本地服务前完成；校验失败不会启动 vLLM，也不修改原结果文件。身份校验通过后，仅末尾未换行的残缺记录可备份为 `*.incomplete.*.bak` 后修复；中间损坏、重复 ID、冲突结果和无效记录均报错。普通非采集生成同样拒绝缺少模式元数据的旧结果；旧结果仍可单独评分。

已有 thinking 产物时，使用新的 `RUN_DIR`，或为采集和重建设置新的 `COLLECTION_RESULTS`、`ROUTES_DIR`、`FREQUENCY_DIR`、`OUTPUT_MODEL`；测试另设新的 `PRUNE_TEST_RESULTS` 和 `TEST_EVAL_PREFIX`。不要在非 thinking 流程导入旧 thinking checkpoint，原始数据 Parquet 可以复用。要按非 thinking 模式重选专家，须重新采集再裁剪，仅改变测试模式不会改变现有专家集合。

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

`merge_topk_logs.py` 保留旧文件名，当前只统计已提交样例引用的原生响应，不读取 rank TXT。输出目录必须不存在，产出 `expert_frequencies.json` 和最终 `frequency_manifest.json`。`--selection` 按 Python 行位置选择，频次清单的 `selected_ids` 保存所选行的 index ID，顺序来自 selection；每个选中样例 ID 只计一次。空选择报错，不能据此生成用于裁剪的频次。分别统计 prefill/decode/total，专家以 total 降序、原始专家 ID 升序作为同频规则。重建命令见 [工具说明](README_zh.md)。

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
