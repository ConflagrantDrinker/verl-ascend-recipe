# 单机 GSM8K 原生路由专家采集与模型裁剪

开发大模型训练组件时，可先裁剪小模型，降低训练程序功能验证所需的资源。本文以 **DeepSeek-V4 Flash BF16 → Top16** 为例：在 GSM8K train 上单次推理，使用 vLLM 的 `--enable-return-routed-experts` 返回激活的逻辑专家 ID，统计每层频次，保留 Top n 专家，再测试裁剪模型。

Top n 表示每个学习型 MoE 层保留 n 个专家。此处源模型为 43 层、每层 256 个路由专家、每 token 选择 6 个专家；第 0–2 层的 hash 专家全部保留，第 3–42 层各保留 n 个，`6 <= n <= 256`。默认单机 16 个逻辑 NPU，TP2 / DP8 / EP16 / PP1。频次描述本次数据与采样下的路由行为，不能证明裁剪模型保留原模型能力。

## 1. 容器、模型、数据集的准备

### 1.1 容器与接口要求

默认使用 130 服务器上已实查的 verl 镜像，直接拉取镜像准备环境，无需在本流程中重新安装或升级训练与推理库：

```bash
export PRUNING_IMAGE="${PRUNING_IMAGE:-quay.io/ascend/verl:v0.10.0-cann9.2.1-torch_npu2.10.0.post7-a3-ubuntu22.04-py3.12-vllm}"
docker pull "$PRUNING_IMAGE"
```

按所在主机的设备映射方式启动容器，透传 16 个逻辑 NPU、Ascend 驱动与共享内存，把 `/mnt/share` 按原路径挂载。后续命令在容器内执行。

130 上该镜像的实际版本如下；镜像 tag 可以变化，以下 ID 和 digest 标识本次实查对象：

| 库 | 实际安装版本 | 源码 commit |
| --- | --- | --- |
| vLLM | `0.30.0+empty` | `ced6857afa0ea7b2e3f0846a62e1394e90f15607` |
| vllm-ascend | `0.30.0.post3.dev16+g7ca06f1da` | `7ca06f1da8f95e3870e9b6d26e6218c000894e66` |
| verl | `0.10.0` | `05d6f0be60126be5237e008369abd837b676bdc2` |

```text
Image ID: sha256:0759207ef203f7235f30de7d98b4a43a69322ff1c47008527069da8a9b6d4f15
RepoDigest: quay.io/ascend/verl@sha256:07b2ea8e19dbcd246678fe0363631193d943caace277c89cdac35e4521774be5
```

可机读的镜像、版本与源码记录见 [环境参考记录](image_runtime_reference.json)。

生成器启动本地服务时，检查 vLLM 和 vllm-ascend 的基础三元组均为 `0.30.0`，允许 `+empty`、`post`、`dev` 等后缀，并输出两库实际版本；还检查 CLI 开关和实际响应。上述源码 commit 是镜像实查参考，不在运行时强制校验。工具不会自动升级库或回退到 TXT 采集。

本例使用上述 vLLM 0.30 的原生 HTTP 接口：[Chat Completions 协议](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/entrypoints/openai/chat_completion/protocol.py#L115)定义 `choices[0].routed_experts` 为 base64 NPY，形状为 `(P+G-1, layers, top-k)`；[同文件的请求字段](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/entrypoints/openai/chat_completion/protocol.py#L426)支持 `routed_experts_prompt_start=0`；[HTTP 返回实现](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/entrypoints/openai/chat_completion/serving.py#L1077)序列化路由数组。本流程选择显式开启 prefix caching；这不是 vLLM 0.30 路由接口的强制要求。配置限定 PP1，不启用 DCP/PCP。

该 vllm-ascend 已包含[官方内置路由采集 patch](https://github.com/vllm-project/vllm-ascend/blob/7ca06f1da8f95e3870e9b6d26e6218c000894e66/vllm_ascend/patch/worker/patch_routed_experts_capture.py)，处理部分 DP/TP/SP 布局，但没有后续 row-restorer 对 MC2/SP 每个 shard 内 padding、ALLGATHER 保留各 DP 的 SP padding 等布局的全部修复。不能将它视为完全未修复，也不能视为与后续 0.35 实现等价。**本流程已在该镜像上完成小规模 NPU 生成与路由文件完整性检查，尚未验证 token 与路由行的对齐，也未验证全量裁剪质量；接口存在、服务启动和数组 shape 合法，均不足以证明专家 ID 与 token 对齐正确。**

采集不需要 `vllm-ascend_013.patch`、`capture_patch.py` 或 `TOPK_SAVE_PATH`。参考镜像的模型实现尚不读取 `num_experts_per_layer`，直接加载裁剪产物会把前三个 hash 层也按 n 个专家创建，出现 `KeyError: model.layers.0.mlp.experts.100.gate_proj.weight`。`04` 会在启动服务前调用 [后端适配工具](util/patch_vllm_ascend030.py)，按层创建 gate、hash router 和专家，并按层生成权重映射。这是模型加载补丁，和原生路由采集独立；当前镜像已正确映射 `gate.bias`，无需再应用旧 [bias 参考补丁](patches/deepseek_v4_gate_bias_reference.patch)。

### 1.2 目录与模型

```text
/mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large/
├── README_zh.md
├── script/
│   ├── 00_config.sh                  # 共用路径与必填变量
│   ├── 01_prepare_gsm8k.sh           # 下载、预处理，每次覆盖 Parquet
│   ├── 02_collect_experts.sh         # 原生服务、逐题采集与评分
│   ├── 03_prune_model.sh             # 按提交结果统计频次并裁剪
│   ├── 04_test_pruned.sh             # 裁剪模型生成与评分
│   └── README_scripts_zh.md          # 脚本逐行说明
├── util/                            # 生成、评分、频次、裁剪与检查工具
├── patches/                         # 可审查补丁及说明
└── tests/                           # 原生采集与统计的 CPU 测试
```

准备源模型的完整 BF16 权重、safetensors 索引、配置、tokenizer 和匹配的 chat template。输出磁盘需容纳原始 HTTP 路由响应、频次与裁剪权重。设置实际路径：

```bash
export PROJECT_ROOT=/mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
export SOURCE_MODEL=/mnt/share/m00955517/models/DeepSeek-V4-Flash-BF16
export RUN_DIR=/mnt/share/m00955517/outputs/model-pruning/gsm8k-native-top16-run01
```

`SOURCE_MODEL`、`RUN_DIR` 必须非空，没有默认值。首次采集使用新的 `RUN_DIR`。`00_config.sh` 仅保留 `PROJECT_ROOT`、`UTIL_DIR`、`SOURCE_MODEL`、`RUN_DIR`、`DATA_DIR`；其余参数在各阶段脚本设置，可通过同名环境变量覆盖。当前镜像的原生路由采集要求 V2 Model Runner，因此 `02` 固定设置 `VLLM_USE_V2_MODEL_RUNNER=1`。

| 阶段 | 主要可覆盖参数 |
| --- | --- |
| `01` | `GSM8K_DATASET_PATH`、`DATA_DIR`、检查用 `PROMPT_LENGTH` |
| `02` | `COLLECTION_RESULTS`、`COLLECTION_SELECTION`、`RESUME_PATH`、`ROUTES_DIR`、服务并行及采样参数 |
| `03` | `TOP_N`、`OUTPUT_MODEL`、`FREQUENCY_DIR`，与采集一致的结果路径和选择 |
| `04` | 与裁剪一致的目标路径，`SMOKE_SELECTION`、`SMOKE_RESULTS`、`TEST_EVAL_PREFIX`、`REQUEST_CONCURRENCY`，独立的服务与采样参数 |

`TOP_N=16`、`OUTPUT_MODEL=$RUN_DIR/model-top${TOP_N}` 的默认值仅在 `03`、`04` 设置。子脚本不会把变量传回父 Shell；改用 Top32 等目标时，向两个阶段传相同值，或在外层 `export TOP_N=32`、`export OUTPUT_MODEL=...`。

### 1.3 数据集下载与处理

```bash
bash "$PROJECT_ROOT/script/01_prepare_gsm8k.sh"
```

数据集下载与处理均使用现有 `util/gsm8k.py`，不再下载另一个脚本。该文件保留 verl v0.10.0 固定提交 `769b3e600203af5257caad7b7cdb4588b75e4e2e` 的官方实现；这是工具基线，与镜像中已安装 verl 的 `05d6f0be...` 提交不同。默认调用 `datasets.load_dataset("openai/gsm8k", "main")`，输出 `$RUN_DIR/data/train.parquet`（7,473 题）和 `test.parquet`（1,319 题）。脚本检查实际 tokenizer 的提示长度，并记录 `data.sha256`。

使用自有 GSM8K 原始来源：

```bash
bash "$PROJECT_ROOT/script/01_prepare_gsm8k.sh" "/path/to/raw/gsm8k"
# 或：
GSM8K_DATASET_PATH="/path/to/raw/gsm8k" bash "$PROJECT_ROOT/script/01_prepare_gsm8k.sh"
```

非空位置参数优先于环境变量。来源会原样传给 `gsm8k.py --local_dataset_path`，须可由 `datasets.load_dataset(地址, "main")` 加载，具有 `train`/`test`、`question`/`answer`，答案含 `#### 数值`。它不是任意 URL、单个 JSONL 或 `save_to_disk` 目录的通用导入器；当前检查要求完整 GSM8K 的 7,473/1,319 行。

**每次运行 `01` 都覆盖输出 Parquet**。若已有可用的 verl 格式数据，可跳过 `01`，直接设置 `DATA_DIR`。中断续跑时不要重新处理或改写原 Parquet：即使内容相同，文件字节变化也会使 SHA256 检查失败。需要重新准备时使用新的数据和运行目录。`gsm8k.py` 为每个 split 的样例依次生成 `extra_info.index`，不新增顶层 `id`；生成工具直接复用 `extra_info.index` 作为结果顶层 `id`，不改写输入 Parquet。

## 2. 专家频次采集与准确率统计

### 2.1 原生服务与单次推理

```bash
bash "$PROJECT_ROOT/script/02_collect_experts.sh"
```

脚本直接调用 `util/main_generation_server.py`。生成器在内部启动本地 `vllm serve` 子进程，待 `/health` 就绪后发起请求，结束时清理自身服务。`02` 通过 `REQUEST_CONCURRENCY` 设置最多同时在途的 HTTP 请求数，默认值为 `1024`；每完成并保存一题后补充一个请求，窗口大小有界。历史小规模实测采用并发 `32` 和本例 16 NPU、TP2/DP8 配置，证据范围限于当时配置；数据见 `native_routed_experts_verification.json` 的 `collection_concurrency_update`。当前默认并发 `1024` 的吞吐收益需按实际部署测量。可设置 `REQUEST_CONCURRENCY=1` 恢复严格串行。直接调用 Python 时，`--request-concurrency` 默认仍为 `1`；以下显式传入与采集脚本相同的默认值：

```bash
source "$PROJECT_ROOT/script/00_config.sh"
export VLLM_USE_V2_MODEL_RUNNER=1
python3 "$PROJECT_ROOT/util/main_generation_server.py" \
  --dataset "$DATA_DIR/train.parquet" --model "$SOURCE_MODEL" \
  --output "$RUN_DIR/train_responses.jsonl" --selection null \
  --capture-routed-experts --routes-dir "$RUN_DIR/routed_experts" \
  --served-model-name pruning-model --server-port 8000 \
  --server-log "$RUN_DIR/collection_vllm.log" --server-start-timeout 1800 \
  --npu-count 16 \
  --tensor-parallel-size 2 --data-parallel-size 8 \
  --pipeline-parallel-size 1 \
  --max-model-len 1024 --max-num-seqs 48 \
  --request-concurrency 1024 \
  --max-num-batched-tokens 1024 --gpu-memory-utilization 0.8 \
  --disable-thinking \
  --temperature 1.0 --top-p 1.0 --max-tokens 512 --seed 0 \
  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3
```

生成器自启服务时固定使用本机 `127.0.0.1`，启用 BF16、safetensors、`trust_remote_code`、eager、prefix caching 和 expert parallel；采集模式额外传入 `--enable-return-routed-experts`。`02` 导出的 `VLLM_USE_V2_MODEL_RUNNER=1` 会经 Python 继承给 vLLM 子进程；直接调用 Python 时也须设置该变量。服务共用 16 个设备，包含 8 个 TP2 推理组；EP 跨对应设备分布专家。客户端请求并发由 `REQUEST_CONCURRENCY` 控制，`MAX_NUM_SEQS` 控制引擎调度序列上限，DP8 则表示服务端 8 个 TP2 推理组；三者含义不同。设备数须等于 TP×DP×PP，实际通信配置仍须符合所在主机环境。

生成器先验证数据集、checkpoint 和已提交路由；没有待生成样例时直接结束，不启动服务。有待生成样例时检查端口空闲，检测服务提前退出和启动超时，再等待 HTTP 就绪。它仅管理自身启动的进程组，正常结束、异常或收到中断信号时清理该组。

`main_generation_server.py` 内部启动原生 vLLM 服务，通过 `/v1/chat/completions` 推理，不使用 verl/Ray rollout 或 Hydra 生成参数。请求按 `--selection` 指定的行位置顺序发起；并发大于 1 时，单个写入者按完成顺序逐题保存，因此 JSONL 行序可能与选择顺序不同，记录中的 `extra_info.index` 及对应结果 `id` 保持不变。每题固定 `n=1`、非流式，并请求 `routed_experts_prompt_start=0`。每题响应必须实际携带原生路由；仅服务成功启动或开关存在不算采集成功。

默认采集全部 train，temperature/top-p 为 1、max-tokens 为 512、seed 为 0。`PROMPT_LENGTH=512` 用于默认总长度预算，不截断输入；超长请求由服务拒绝，应先统一调整准备检查和采集预算。

专家采集和裁剪后测试默认关闭 thinking。`02`、`04` 均显式传入 `--disable-thinking`，HTTP 请求携带 `chat_template_kwargs: {"enable_thinking": false}`；仍使用 chat 接口和 `messages`，只关闭模型专门的 thinking 模式。Python 的 `--disable-thinking`（默认）与 `--enable-thinking` 互斥；需要 thinking 时应直接调用 Python 并显式选择，采集和测试须保持同一模式。实际模式写入日志和每条结果的 `_generation.sampling.chat_template_kwargs`。

每题完成后的保存顺序为：

1. 检查唯一答案、usage 和原生整数专家数组。
2. 将完整 HTTP 响应原子保存为 `$RUN_DIR/routed_experts/id_<id>_<sha256>.json.gz`，文件内保存 ID、数据集 SHA256 和原始响应。
3. 向 `$RUN_DIR/train_responses.jsonl` 追加结果并 `flush/fsync`，保存原始样例、`id`、`dataset_sha256`、`responses: ["唯一答案"]`、生成配置，以及路由文件的绝对路径、SHA256、shape 和 token 数。

先保存响应、再提交 JSONL；并发不会降低逐题 `fsync` 的提交要求。请求、校验或保存出现异常时停止补位并取消、等待其余在途任务，保留已成功提交的记录，未提交样例续跑时重新生成。提交前失败产生的孤立响应不计入频次。统计只跟随 JSONL 引用，不扫描目录；无需手动清除 dummy-run/warmup 日志，也不合并历史 rank 文本。

仅调整客户端并发，不改变本例的采样参数、prompt/response 长度或总长度预算。固定 seed 也不保证不同并发与动态批处理下回答逐字一致。底层 vLLM-Ascend 0.30 的 token 与专家行对齐限制仍然存在；并发、响应 shape 或文件校验通过不能证明该问题已解决。

服务就绪后自动显示 `Generating` 进度条，展示完成比例、完成数/总数、耗时、预计剩余时间、处理速度和当前原始样例 ID。总数是本次选择并排除 checkpoint 已完成记录后的 `pending` 数量，从 0 开始；仅在该题回答、采集模式下的路由及 JSONL 均保存成功后增加完成数，异常退出时保留实际完成数。采集和普通答案生成均无需额外参数；该进度表示样例保存进度，不表示模型加载或 token 生成进度。

### 2.2 数据选择与中断续跑

| 环境变量 | 新生成 CLI 参数 | 默认值 |
| --- | --- | --- |
| `COLLECTION_SELECTION` | `--selection` | `null`，全部数据；支持按输入行位置的 Python 切片与索引列表 |
| `COLLECTION_RESULTS` | `--output` | `$RUN_DIR/train_responses.jsonl`，已有文件经模式和身份校验后续跑 |
| `RESUME_PATH` | `--resume-path` | `null`，可额外导入另一份 checkpoint |
| `ROUTES_DIR` | `--routes-dir` | `$RUN_DIR/routed_experts`，完整响应存放位置 |
| `REQUEST_CONCURRENCY` | `--request-concurrency` | `02`、`04` 默认值 `1024`；Python CLI 默认 `1`，设为 `1` 恢复严格串行 |

```bash
# 选择行位置 0、3、10，结果 ID 取各行 extra_info.index；标准 GSM8K 中恰好也是 0、3、10。
COLLECTION_SELECTION='[0,3,10]' bash "$PROJECT_ROOT/script/02_collect_experts.sh"

# 选择行位置 1、3、5、7、9；其对应 index ID 已提交时会跳过。
COLLECTION_SELECTION='1:10:2' bash "$PROJECT_ROOT/script/02_collect_experts.sh"

# 模式和身份一致时，重跑原命令即可续跑；不再运行 01。
bash "$PROJECT_ROOT/script/02_collect_experts.sh"

# 按相同采样与长度设置恢复严格串行。
REQUEST_CONCURRENCY=1 bash "$PROJECT_ROOT/script/02_collect_experts.sh"
```

从模式和其他配置一致的 checkpoint 导入后重新选择：

```bash
RESUME_PATH="$RUN_DIR/train_responses.jsonl" \
COLLECTION_RESULTS="$RUN_DIR/train_responses_next.jsonl" \
COLLECTION_SELECTION='[1,3,4,5,8]' \
  bash "$PROJECT_ROOT/script/02_collect_experts.sh"
```

`--selection` 始终按所有输入依参数顺序拼接后的 Python 行位置选择，再将选中行转换为其 `extra_info.index` ID，并按已提交 ID 集合排除完成记录。例如标准 GSM8K 的 index 等于行位置，已有 ID `{4,7}`，本次选择位置 `[1,3,4,5,8]`，则依次请求 ID `[1,3,5,8]`，导入的 ID7 仍保留。若输入的 index 为 `[10,3,42]`，选择位置 `[2,0]` 对应 ID `[42,10]`；checkpoint 已有 ID42 时，只生成 ID10。并发时按完成顺序提交，与 JSONL 行序无关。后续 `03` 须使用相同 `COLLECTION_RESULTS` 和 `COLLECTION_SELECTION`；统计仅计选中位置对应的 ID，每个 ID 一次。

生成前检查完整输入中每行的 `extra_info.index`：必须存在且为非负整数，不接受 bool、负数、非整数或重复值；检查在 selection 之前执行。GSM8K train/test 各自从 0 编号，拼接两个 split 会产生重复 index，必须分开运行。不修改 `gsm8k.py` 或 Parquet，也不为切换 ID 来源而改写或重新编号历史结果。

续跑先检查完整原始数据集的 SHA256、输入内容、模型路径和采样配置（包括 thinking 模式），采集模式还检查原生元数据及所有已提交响应文件。结果顶层 `id` 必须等于该条记录的 `extra_info.index`，并属于当前完整数据集的 index 集合；不一致的旧结果拒绝续跑，不自动迁移或重编号。标准单 split 的 index 与原行位置相同，已有 checkpoint 只要通过这些检查及原有校验，仍可继续使用。缺少模式元数据或模式不一致的旧结果不能续跑；生成器在修改原文件和启动服务前退出，不为旧结果补填模式。数据 SHA 不同、响应丢失/篡改、数组不合法或配置不匹配时，同样在写入 checkpoint 和发送新请求前报错。单文件的指纹就是其文件 SHA256；重复 `--dataset` 时按参数顺序拼接并计算组合指纹。

已有 thinking 采集产物时，应使用新的 `RUN_DIR`，或在外层导出新的 `COLLECTION_RESULTS`、`ROUTES_DIR`、`FREQUENCY_DIR` 和 `OUTPUT_MODEL`，并让 `02`、`03`、`04` 使用对应路径；不要导入旧 thinking checkpoint。只关闭测试阶段 thinking 不会改变已选出的专家，要按非 thinking 模式重选专家需重新采集和裁剪。旧结果仍可由 `main_eval.py` 单独评分。

旧 `TOPK_SAVE_PATH` 方法生成的 checkpoint 缺少原生路由文件，**不能作为新采集的已完成结果续用**。它仍可用于文本评分；原生采集应使用新的 `RUN_DIR`。迁移 checkpoint 时必须保留其引用的路由文件及绝对路径，仅复制 JSONL 不够。生成器在身份检查通过后才启动服务；身份检查失败时不会启动 vLLM。

### 2.3 准确率与采集检查

生成器返回前停止自身启动的服务；`02` 随后检查所选 ID 是否全部完成、路由引用是否有效，再运行评分：

```bash
python3 "$PROJECT_ROOT/util/main_eval.py" \
  data.path="$RUN_DIR/train_responses.jsonl" \
  +data.details_path="$RUN_DIR/train_eval.details.jsonl" \
  +data.summary_path="$RUN_DIR/train_eval.summary.json"
```

评分仍使用 verl Hydra 形式，并按 `data_source` 调用规则评分。它默认评分结果文件里的所有记录；例如导入的 7 虽不在本次选择中，也会进入该文件的准确率。裁剪统计则严格限定 `COLLECTION_SELECTION`。准确率总结中的路由引用数量不代表评分器验证了原生路由；路由完整性由 `check_pruning_artifacts.py generation --require-routes` 和频次工具检查。

评分汇总的 `ids` 按升序合并为闭区间，例如 `[1,2,3,4,6,8,9,10]` 输出 `[[1,4],[6,6],[8,10]]`，两端均包含，单个 ID 表示为 `[id,id]`，空结果为 `[]`。控制台和 summary JSON 使用相同格式；逐题 details 中的 `id` 和记录顺序保持不变。

## 3. 频次统计与专家裁剪

```bash
TOP_N=16 bash "$PROJECT_ROOT/script/03_prune_model.sh"
```

脚本先验证所选样例全部完成，再调用保留旧文件名的 `merge_topk_logs.py`。该工具现在**只统计 checkpoint 引用的原生响应**，不再读取 rank TXT：

```bash
python3 "$PROJECT_ROOT/util/merge_topk_logs.py" \
  --results "$RUN_DIR/train_responses.jsonl" \
  --dataset "$RUN_DIR/data/train.parquet" --selection null \
  --output "$RUN_DIR/frequencies_example" \
  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3
```

`--output` 必须是新目录。`03` 默认创建带时间戳的 `frequencies_*`，产出：

- `expert_frequencies.json`：逐层、逐逻辑专家的 prefill/decode/total 次数，选中 ID、真实样例和 route token 数。
- `frequency_manifest.json`：数据、结果文件、原始响应与频次文件的来源及 SHA256。

返回数组要求 `(P+G-1, 43, 6)`，其中 P 为 prompt token 数，G 为 completion token 数；前 P 行为 prefill，后 G−1 行为 decode，最后采样 token 尚未 forward，没有对应路由行。**默认按 total（prefill + decode）选专家**，不把补齐缓冲区、物理专家编号或 warmup 当作有效观测。逻辑专家 0 是合法值；学习型层每 token 的 Top6 必须互异，不能把全零无效缓冲区直接计数。hash 层允许重复且不裁剪。

`rebuild_model.py` 通过 `--top-k` 支持 Top n，默认保留 16 个专家。它读取频次文件与配套 manifest，并在写权重前重新验证来源、回放原始响应统计，与频次逐项比较。按总频次降序选每层 Top n；频次相同按原专家 ID 升序决定。保留专家按原 ID 升序重新编号，同时用相同映射处理专家 `w1/w2/w3`、`gate.weight` 和 `gate.bias`。前三个 hash 层、MTP 及其他未裁剪权重保留；复制 tokenizer/chat template，重写配置、索引并输出 `pruning_manifest.json`。

若任一学习型层实际观测到的不同专家数少于 Top n，裁剪会拒绝执行；应扩大采集范围。MTP 权重虽保留，但未校准其路由，当前产物面向普通解码，未验证 MTP speculative decoding。

输出模型目录必须是新目录或空目录。源模型要求已经是受支持结构的 BF16，本流程不执行反量化。结构检查成功只证明 manifest、配置和权重分片存在，仍须做实际加载和生成测试。

## 4. 裁剪模型测试与结果总结

`04` 先检查模型产物，再为已核对 SHA256 的 0.30 模型源码应用 [异构专家补丁](patches/vllm_ascend030_heterogeneous_experts.patch)。首次应用会保留原始源码备份，重复运行只校验已安装状态；未知源码会直接停止，不强行修改。适配保持前三层 256、其余层 Top n 的权重布局，不必重新裁剪。要求每层专家数能被 EP（本例 TP×DP=16）整除，且使用 PP1、普通解码，不启用 EPLB、冗余专家或共享专家混放；MTP 推测解码尚不支持。

已在 130 的参考镜像容器中完成 Top16 的 16 NPU、TP2/DP8/EP16/PP1 单题验证：全部 16 个 worker 的 43 层专家布局正确，权重加载、服务就绪、真实生成、结果完整性检查及评分均完成，脚本退出码为 0。测试仅选取原始 ID 0，该题得分 0/1；这不是完整 GSM8K 准确率，也不验证并发 1024 的吞吐。源码 SHA256、配置、日志和结果路径见 [验收记录](loader_validation130_20261226.json)。124 本机、全量测试及路由行与 token 对齐仍未验收。

```bash
# 默认使用完整 train 数据进行测试。
TOP_N=16 bash "$PROJECT_ROOT/script/04_test_pruned.sh"
```

`04` 调用同一个 `main_generation_server.py`，由 Python 默认在 8001 端口启动裁剪模型，不开启路由返回。`SMOKE_SELECTION` 默认 `null`，选择完整 `train.parquet`（标准 GSM8K train 为 7473 题）。生成器逐题增量保存，返回前清理自身服务，脚本随后评分，保留完整 train 的 SHA256 和 `extra_info.index` ID。测试回答默认保存到 `prune_train_responses.jsonl`，评分前缀为 `prune_train_eval`，与源模型采集结果及旧 test 结果分开。已有同一 train 文件、同一生成配置的部分结果可以续跑，仅补全尚未完成的题目；旧 test 结果保留，但不能作为 train 的 checkpoint，显式覆盖 `SMOKE_RESULTS` 时也须使用匹配的数据集。

服务、生成和评分日志分别命名为 `vllm_prune_<时间戳>.log`、`prune_<时间戳>.log`、`prune_eval_<时间戳>.log`。文件名调整后仍保留 `SMOKE_RESULTS`、`SMOKE_SELECTION` 和 `TEST_EVAL_PREFIX` 环境变量接口。旧产物不会自动重命名。只有已记录相同非 thinking 模式、数据与生成配置均匹配的训练集结果才能续跑；旧 thinking 或未记录模式的测试结果应保留，另设新的 `SMOKE_RESULTS` 和 `TEST_EVAL_PREFIX`，避免混用回答或覆盖评分产物。

`04` 的客户端 HTTP 并发由 `REQUEST_CONCURRENCY` 控制，默认 `1024`，可用 `REQUEST_CONCURRENCY=1 bash "$PROJECT_ROOT/script/04_test_pruned.sh"` 恢复严格串行。它与默认 `MAX_NUM_SEQS=48` 的引擎调度序列上限、DP8 的服务端推理组数含义不同。请求按 selection 指定的行位置顺序发起，单个写入者按完成顺序提交结果；并发不改变选中行的 index ID、每题 `n=1` 或按已提交 ID 跳过的续跑规则。默认并发 `1024` 的实际吞吐收益需按部署测量。

调整 Top n 时须重新匹配专家并行：例如 Top8 不应沿用 EP16，可在 `04` 配置 `NPU_COUNT=8 TP_SIZE=2 DP_SIZE=4 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`。这不改变源模型采集阶段的 16 设备配置。具体布局仍须满足所用 Ascend 内核约束。

若只需前 8 题做冒烟测试，可显式限制范围并使用独立结果文件；该分数不代表完整 GSM8K 准确率：

```bash
TOP_N=16 \
SMOKE_SELECTION=:8 \
SMOKE_RESULTS="$RUN_DIR/prune_train8_responses.jsonl" \
TEST_EVAL_PREFIX="$RUN_DIR/prune_train8_eval" \
  bash "$PROJECT_ROOT/script/04_test_pruned.sh"
```

完成后汇总实际运行结果：源/输出模型路径、Top n 与各层专家数量、数据 SHA256、所选和完成样例数、采样与并行配置、prefill/decode/total 计数、原模型 train 准确率、裁剪模型 train 测试范围及准确率、输出权重大小与验证范围。比较裁剪前后分数时须保持样例集合及采样配置一致；当前 train 也用于选择专家，所得分数不代表独立 test 集上的泛化能力。

主要产物位于 `$RUN_DIR`：`train_responses.jsonl`、`routed_experts/`、`train_eval.*`、`frequencies_*/`、`model-top16/`、`prune_train_responses.jsonl` 和 `prune_train_eval.*`；服务、生成、评分与裁剪日志分别保留。

## 5. 一步执行与文件说明

准备好匹配镜像和源模型后，可依次运行相同阶段：

```bash
bash "$PROJECT_ROOT/script/01_prepare_gsm8k.sh" &&
bash "$PROJECT_ROOT/script/02_collect_experts.sh" &&
bash "$PROJECT_ROOT/script/03_prune_model.sh" &&
bash "$PROJECT_ROOT/script/04_test_pruned.sh"
```

续跑只重跑 `02` 及后续需要的阶段，避免 `01` 覆盖数据。某阶段失败时，后续阶段不执行。

详见 [脚本逐行说明](script/README_scripts_zh.md)、[Python 工具说明](util/README_zh.md)、[增量生成与续跑](util/README_incremental_generation.md)、[补丁说明](patches/README_zh.md)。生成和评分的 v0.10.0 补丁保留本次 index ID 变更前的快照，本次变更另存为 `patches/gsm8k_index_ids.patch`，适用基线见补丁说明。正常运行直接使用当前 `util/` 文件，不需要修改已安装的 verl；没有自动修改 vLLM 或 vllm-ascend 的采集补丁。
