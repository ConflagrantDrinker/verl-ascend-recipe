# 模型裁剪 Python 工具：功能与使用方法

本说明对应当前目录的六个工具。采集方式为 `vllm serve --enable-return-routed-experts` 原生 HTTP 返回，流程为：数据检查 → 单次生成与请求级路由归档 → 结果和路由检查 → 答案评分 → 专家频次统计 → 权重裁剪 → 结构检查与后端适配 → 真实模型测试。

不再读取 rank TXT，不依赖 `TOPK_SAVE_PATH`、recipe TXT 采集补丁或私有 `capture_patch.py`。生成器自行启动并管理本地 `vllm serve` 子进程，通过原生 HTTP 逐题推理，不使用 verl/Ray rollout；`main_eval.py` 保留 verl 的 Hydra 配置和评分接口。完整服务启动和阶段流程见 [上级 README](../README_zh.md)、[脚本说明](../script/README_scripts_zh.md)，数据身份和恢复细节见 [增量生成说明](README_incremental_generation.md)。

| 工具 | 主要输入 | 主要输出 |
| --- | --- | --- |
| `check_pruning_artifacts.py` | 数据集、JSONL 或裁剪模型 | 数据/结果/路由/模型结构检查 |
| `main_generation_server.py` | 完整 Parquet、模型、本地服务配置、可选 checkpoint | 逐题结果 JSONL、原始 HTTP 响应 gzip |
| `main_eval.py` | 已完成回答 JSONL/Parquet | 逐题评分与汇总 |
| `merge_topk_logs.py` | 完整 Parquet、已提交 JSONL 及其 artifact | 每层 prefill/decode/total 频次及来源清单 |
| `rebuild_model.py` | BF16 原模型、原生频次与来源产物 | 每层保留 Top n 的模型及裁剪清单 |
| `patch_vllm_ascend030.py` | 裁剪模型配置、实际 EP 规模、已知 0.30 后端源码 | 受控适配的模型源码及原文件备份 |

## 运行前提与公共变量

示例命令在 Linux 容器中执行。模型必须受当前代码的 DeepSeek-V4-Flash 结构支持：43 个 MoE 层，每层原始 256 专家、每 token 6 专家，前 3 层为 hash routing，其余为 learned routing。BF16 权重、异构 `num_experts_per_layer`、gate bias 等还须得到实际推理后端支持。

本流程默认使用 130 上已实查的镜像 `quay.io/ascend/verl:v0.10.0-cann9.2.1-torch_npu2.10.0.post7-a3-ubuntu22.04-py3.12-vllm`，镜像 ID 与 RepoDigest 见 [上级 README 第 1.1 节](../README_zh.md#11-容器与接口要求)。实际库版本如下：

| 库 | 安装版本 | 源码 commit |
| --- | --- | --- |
| vLLM | `0.30.0+empty` | `ced6857afa0ea7b2e3f0846a62e1394e90f15607` |
| vllm-ascend | `0.30.0.post3.dev16+g7ca06f1da` | `7ca06f1da8f95e3870e9b6d26e6218c000894e66` |
| verl | `0.10.0` | `05d6f0be60126be5237e008369abd837b676bdc2` |

项目内 `gsm8k.py` 的官方来源基线仍为 `769b3e600203af5257caad7b7cdb4588b75e4e2e`，与镜像中已安装 verl 的 commit 分开记录。

生成器自启服务时检查 vLLM 与 vllm-ascend 基础三元组均为 `0.30.0`，允许本表的 `+empty`、`post`、`dev` 等后缀，输出实际版本，并检查 CLI 开关。源码 commit 只作实查参考，不在运行期强校验。工具不升级依赖。

原生采集使用该 vLLM 0.30 的 [Chat Completions 协议](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/entrypoints/openai/chat_completion/protocol.py#L115)和[HTTP 返回实现](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/entrypoints/openai/chat_completion/serving.py#L1077)：非流式返回 base64 NPY，`routed_experts_prompt_start=0` 返回完整 prompt 路由，shape 为 `(P+G-1, layers, top-k)`。本流程选择开启 prefix caching，并使用 PP1、DCP1、PCP1；prefix caching 不是 0.30 路由接口的强制要求。

该 vllm-ascend 已有[官方内置路由采集 patch](https://github.com/vllm-project/vllm-ascend/blob/7ca06f1da8f95e3870e9b6d26e6218c000894e66/vllm_ascend/patch/worker/patch_routed_experts_capture.py)，包含部分布局修复，但未覆盖后续 row-restorer 对 MC2/SP shard 内 padding、ALLGATHER 保留 DP-SP padding 等布局的全部修复，与后续 0.35 实现不等价。本流程已在该镜像上完成小规模 NPU 生成与路由文件完整性检查，尚未验证 token 与路由行的对齐，也未验证全量裁剪质量；开关存在、接口返回和 shape 合法不能证明 token 对齐。后端未返回合法路由时工具停止，不降级到 TXT，也不另打旧 TXT 或私有采集补丁。

```bash
export PROJECT_ROOT=/mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
export SOURCE_MODEL=/path/to/DeepSeek-V4-Flash-BF16
export RUN_DIR=/path/to/pruning_run
source "$PROJECT_ROOT/script/00_config.sh"
mkdir -p "$RUN_DIR"
```

`SOURCE_MODEL`、`RUN_DIR` 必须主动设置；`00_config.sh` 只设置公共路径，包括 `UTIL_DIR` 和默认 `DATA_DIR="$RUN_DIR/data"`，阶段参数仍在各阶段脚本中设置。以下假定已有完整 `train.parquet` 和 `test.parquet`。

| 操作 | 主要 Python 依赖 |
| --- | --- |
| 数据检查 | pandas、Parquet 引擎、transformers tokenizer |
| HTTP 生成及原生 artifact | pandas、Parquet 引擎、aiohttp、NumPy；Linux `fcntl` 文件锁；自启服务还需可用的 `vllm` CLI |
| 结果/route 检查及频次统计 | pandas、Parquet 引擎、NumPy及同目录生成器公共函数 |
| 离线评测 | Hydra/OmegaConf、已安装 verl 及其 scorer；Parquet 输入还需 pandas |
| 权重重建 | PyTorch、safetensors；来源校验仍使用原生路由与频次工具 |

除 `main_eval.py` 使用 Hydra `key=value` 外，其他工具均使用 argparse `--option value`。可通过各工具 `--help` 查看完整参数。

## 1 check_pruning_artifacts.py

此工具只读检查产物，不启动推理、不改输入，三个子命令相互独立。

### dataset：完整 GSM8K 与提示长度

```bash
python3 "$UTIL_DIR/check_pruning_artifacts.py" dataset \
  --data-dir "$DATA_DIR" --model "$SOURCE_MODEL" \
  --max-prompt-tokens 512
```

要求 train 为 7473 行、test 为 1319 行，每条 prompt 为合法消息列表。通过 `trust_remote_code=True` 加载源模型 tokenizer，应用 chat template 并加 generation prompt 后检查 token 数；`--max-prompt-tokens` 默认 512。

此检查不验证题目确实来自官方 GSM8K，也不验证答案字段或后端完整运行条件。不要预先截短 Parquet 选择样例，应保留完整文件，生成时使用 `--selection`。

### generation：完成范围、数据身份与 route

```bash
python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \
  --dataset "$DATA_DIR/train.parquet" \
  --results "$RUN_DIR/train_responses.jsonl" \
  --selection '[0,3,10]' --require-routes \
  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3
```

`--dataset` 是选择前的完整 Parquet，一次检查一个文件；`--results` 只接受 JSONL。`--selection` 默认全部，也支持 Python 行位置、位置列表和切片（含负索引），与生成器使用相同规则。选择前先检查完整数据集的 `extra_info.index` 存在、为非负整数且不重复（bool 不算整数）；先按行位置选择，再取所选行的 index ID 进行结果核验。检查所有已提交记录的数据指纹与当前原始文件相同、顶层 `id` 等于其 `extra_info.index` 且属于数据集 index 集合、ID 不重复、每条恰好一个非空回答，并要求选中的 index ID 均有结果。ID 可以大于数据行数，不能以 `id < 行数` 判断归属。允许文件包含选择之外的完整结果，会单独报告数量；允许 0 个选中样例，不要求为空选择启动服务。

`--require-routes` 核验全部已提交记录的 artifact，不限此次 selection：绝对路径、压缩字节 hash、wrapper ID/数据指纹、响应与回答一致、NPY shape/dtype/ID 范围/learned 层唯一性等。路由维度默认 43/256/6/3。末尾残缺行可被读取器告警忽略，工具不修复文件。通过检查不等于正确率或可训练性验证。

### model：裁剪输出结构

```bash
python3 "$UTIL_DIR/check_pruning_artifacts.py" model \
  --model "$RUN_DIR/model-top16" --top-k 16
```

要求 `pruning_manifest.json` 的 `status=complete`，配置 `num_experts_per_layer=[256,256,256]+[16]*40`，权重索引非空，引用分片全部存在且不越出模型目录。`--top-k` 默认 16，范围 6 至 256。

此检查不读取每个 tensor 做数值验证，也不检查完整生成能力、精度或训练更新。

## 2 main_generation_server.py

### 功能与调用

生成器根据 `--model` 在内部启动本地 `vllm serve` 子进程，等待 HTTP `/health` 就绪后推理，并在返回前清理自身启动的服务进程组。`--request-concurrency` 控制有界 HTTP 请求窗口，Python CLI 默认 `1`，保持历史严格串行；配套 `02_collect_experts.sh`、`04_test_pruned.sh` 均通过 `REQUEST_CONCURRENCY` 传入默认值 `1024`，可设为 `1` 恢复严格串行。历史小规模实测采用并发 `32` 和本例 16 NPU、TP2/DP8 配置，证据范围限于当时配置；数据见 `native_routed_experts_verification.json` 的 `collection_concurrency_update`。当前默认并发 `1024` 的吞吐收益需按实际部署测量。脚本运行后续检查、评分，不另外托管服务。生成器不读取 rollout 的 Hydra 配置。

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
python3 "$UTIL_DIR/main_generation_server.py" \
  --dataset "$DATA_DIR/train.parquet" --model "$SOURCE_MODEL" \
  --served-model-name pruning-model --server-port 8000 \
  --server-log "$RUN_DIR/collection_vllm.log" --server-start-timeout 1800 \
  --npu-count 16 --tensor-parallel-size 2 --data-parallel-size 8 \
  --pipeline-parallel-size 1 --max-model-len 1024 \
  --max-num-batched-tokens 1024 --max-num-seqs 48 \
  --request-concurrency 1024 \
  --gpu-memory-utilization 0.8 \
  --output "$RUN_DIR/train_responses.jsonl" --selection null \
  --capture-routed-experts --routes-dir "$RUN_DIR/routed_experts" \
  --disable-thinking \
  --temperature 1.0 --top-p 1.0 --max-tokens 512 --seed 0 \
  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3
```

| 参数 | 默认或要求 | 作用 |
| --- | --- | --- |
| `--dataset` | 必填，可重复 | 按参数顺序拼接完整 Parquet |
| `--model` | 必填 | 自启服务使用的模型路径，同时记录绝对路径用于续跑核验 |
| `--served-model-name` | `pruning-model` | 请求使用的服务模型别名 |
| `--output` | 必填 | 增量 JSONL，已有文件经模式和身份校验后续跑 |
| `--selection` | `null` | Python 行位置、位置列表或切片，支持负索引 |
| `--resume-path` | 可选 | 导入既有结果及其绝对 artifact 引用 |
| `--request-concurrency` | `1`；`02`、`04` 默认值 `1024` | 最大在途 HTTP 请求数；大于 1 时按完成顺序逐题提交，`REQUEST_CONCURRENCY=1` 恢复脚本严格串行 |
| `--capture-routed-experts` | 默认关闭 | 保存原生路由，严格检查采集续跑 |
| `--routes-dir` | 采集时必填 | 原始 HTTP gzip JSON 归档目录 |
| `--temperature / --top-p` | `1.0 / 1.0` | 采样参数 |
| `--disable-thinking / --enable-thinking` | 默认 `--disable-thinking` | 互斥；明确关闭或开启专门的 thinking 模式 |
| `--max-tokens / --seed` | `512 / 0` | 最大生成长度和请求种子 |
| `--prompt-key` | `prompt` | 输入消息列 |
| `--layers / --experts / --experts-per-token / --hash-layers` | `43 / 256 / 6 / 3` | 路由维度与 hash 层数 |

自启服务参数如下；设备可见性仍通过外部 `ASCEND_RT_VISIBLE_DEVICES` 配置，`PYTORCH_NPU_ALLOC_CONF` 等运行环境变量原样由子进程继承。

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--npu-count` | `16` | 预期设备数，须等于 TP×DP×PP |
| `--tensor-parallel-size / --data-parallel-size / --pipeline-parallel-size` | `2 / 8 / 1` | 服务并行配置，本流程只支持 PP1 |
| `--server-port` | `8000` | 本机 `127.0.0.1` 的服务端口 |
| `--server-log` | output 邻近目录的时间戳日志 | vLLM 服务标准输出与错误日志 |
| `--server-start-timeout` | `1800` 秒 | 等待服务健康检查成功的最长时间 |
| `--max-model-len` | `1024` | 服务支持的总序列长度 |
| `--max-num-batched-tokens / --max-num-seqs` | `1024 / 48` | 服务调度上限 |
| `--gpu-memory-utilization` | `0.8` | vLLM 设备内存预算比例 |

自启服务固定开启 expert parallel、BF16、safetensors、`trust_remote_code`、eager 和 prefix caching。采集模式额外启用 `--enable-return-routed-experts`。当前镜像要求原生路由采集使用 V2 Model Runner：`02_collect_experts.sh` 固定导出 `VLLM_USE_V2_MODEL_RUNNER=1`；直接调用 Python 也须设置该变量，它会被 vLLM 子进程继承。先完成数据与 checkpoint 校验，再决定是否需要服务；所有选中 ID 已完成时不启动 vLLM。有待生成样例时先检查端口空闲，再启动独立进程组，检测启动超时和提前退出。正常结束、异常或 INT/TERM 均清理自身进程组。

采集与普通答案生成默认关闭 thinking，`02`、`04` 均显式传入 `--disable-thinking`，HTTP 请求携带 `chat_template_kwargs: {"enable_thinking": false}`。仍通过 chat 接口提交 `messages`，只关闭模型专门的 thinking 模式。Python 的 `--enable-thinking` 可显式开启，与 `--disable-thinking` 互斥。实际模式写入日志和 `_generation.sampling.chat_template_kwargs`，采集和测试应统一模式。

每题固定 `n=1, stream=false`。请求按 selection 得到的输入行位置顺序发起，最多保留 `--request-concurrency` 个请求或待提交响应；每保存一题再补充一个请求，HTTP session 与连接池在整次生成中复用。并发大于 1 时，由单个写入者按完成顺序先保存并验证路由，再追加 JSONL、`flush + fsync`，之后更新进度。默认并发为 1 时，保存当前题后才请求下一题。`--max-num-seqs` 是引擎调度上限，不能代替客户端请求并发。

请求、路由校验或持久化失败时停止补位，取消并等待所有自有在途任务；已成功提交的结果保留，未提交题目可在续跑中重做。并发设置不改变采样参数、输出或总长度上限。设置 seed 不保证不同批处理、并发、后端、拓扑和版本的逐位一致性，也不能据此证明底层专家行与 token 对齐。普通答案测试无需 route 时，省略 `--capture-routed-experts` 和 `--routes-dir`；`04` 通过 `--request-concurrency "$REQUEST_CONCURRENCY"` 显式传入默认并发 `1024`，与 `MAX_NUM_SEQS=48` 的引擎序列上限、DP8 的服务端推理组数含义不同。

服务就绪后自动显示 `Generating` 进度条，包含百分比、完成数/总数、耗时、预计剩余时间、处理速度和当前原始样例 ID。分母是本次排除 checkpoint 已完成记录后的 `pending` 数量，从 0 开始；回答、可选路由和 JSONL 保存成功后才计为完成，异常退出时进度条保留实际完成数。采集与普通答案生成共用，无需新增参数；模型加载和单题 token 生成不计入该进度。

### ID、指纹与恢复

结果顶层 `id` 严格复用 `gsm8k.py` 生成的 `extra_info.index`，不按行位置重新编号；输入原有顶层 `id` 不控制身份，不修改 `gsm8k.py` 或 Parquet，也不为切换 ID 来源而改写历史结果。`--selection` 按完整输入的 Python 行位置选择，位置从 0 开始，与 `extra_info.index` 的数值无关。`null`、`None`、空字符串或省略表示全选，保留输入顺序；单个整数或整数列表选择对应行，列表保留给定顺序，负数从末尾计数（`-1` 为最后一行）。显式整数或列表中的位置越界时报错，归一化后选中重复行也报错。切片 `start:stop[:step]` 使用 Python 列表切片规则：stop 不包含，支持负数边界、负步长和省略边界，越界边界自动裁到有效范围，step 不能为 0；`::-1` 按输入行倒序选择。选中行的结果 `id` 仍复用 `extra_info.index`，不按位置重新编号。多文件按参数顺序拼接后，selection 对拼接后的完整输入按行位置选择，不重新分配 ID。生成前检查整份输入（选择前）的 index 必须存在、为非负整数且唯一；拒绝 bool、负数、非整数及重复值。GSM8K train/test 各自从 0 编号，合并输入会冲突，须分开运行。`dataset_sha256` 覆盖选择前全部文件；单文件等于原始字节 SHA256，多文件是有序 hash/size 清单的规范 JSON 摘要。选择改变不改变指纹，重写 Parquet 可能改变指纹。

再次执行同一命令跳过完成 ID；也可加 `--resume-path /path/old.jsonl`。例如完整输入行的 index 依次为 `[10,3,42]`：`[2,0]` 选中行位置 2、0，结果 ID 为 `[42,10]`；`-1` 选中 ID42，`::-1` 得到 ID `[42,3,10]`，`[3]` 越界报错。若 checkpoint 已有 ID42，选择 `[2,0]` 后只生成 ID10；先按行位置选择，再排除已提交 ID，与 JSONL 行序无关。标准 GSM8K 中，旧结果含 ID `{4,7}`、选择 `[1,3,4,5,8]` 时，依次请求 ID `[1,3,5,8]`，导入的 ID7 仍保留。请求按 selection 得到的输入行位置顺序发起；并发按完成顺序保存，index ID 不变。

选择为空或所选 ID 均已完成时不启动 vLLM；完整性检查允许 0 个选中样例。频次统计仍拒绝空集合，因此空选择不能用于裁剪。

续跑检查全部现有/导入记录的文件指纹、ID、回答，以及 `_generation` 中的输入摘要、模型路径和采样参数（包括明确一致的 thinking 模式）。结果顶层 `id` 与记录内 `extra_info.index` 不一致，或 ID 不属于当前数据集 index 集合时拒绝续跑，不迁移或自动重编号。标准单 split 的旧 checkpoint 在 ID、SHA256、模型、采样和明确 thinking 模式等检查全部通过后仍可使用。缺少模式元数据或模式不一致的旧结果，在修改原文件和启动服务前拒绝；普通答案生成也遵循此规则。原生采集进一步要求后端 `vllm-http`、采集开关、服务模型别名与 routing dimensions 一致，且每条 artifact 可验证。旧无 route 的 TXT checkpoint 不能继续原生采集，不要补填元数据绕过，应使用新目录重采。

已有 thinking 产物时，使用新的 `RUN_DIR`，或在外层设置新的 `COLLECTION_RESULTS`、`ROUTES_DIR`、`FREQUENCY_DIR` 和 `OUTPUT_MODEL`；测试另设新的 `PRUNE_TEST_RESULTS` 与 `TEST_EVAL_PREFIX`。原始数据可以复用，旧结果仍可仅评分。要按非 thinking 模式重选专家，应重新采集再裁剪，不能只改变测试模式。

校验在创建或修复输出前执行，独占锁内再次核验，并在启动本地服务前完成。仅未换行的残缺末尾可备份后修复；中间损坏、重复 ID、冲突或身份变化直接退出。模型绝对路径不是权重内容 hash，不能证明路径下的权重内容保持不变。

### 原生响应与路由计数

采集请求传入 `routed_experts_prompt_start=0`，从 `choices[0].routed_experts` 解码 base64 NPY，拒绝早期 list 格式、浮点、尾随数据、越界 ID 或错误 shape。设 prompt token 数 P、completion token 数 G，路由必须为 `(P+G-1,43,6)`：前 P 行 prefill，后 G-1 行 decode，最后一个生成 token 没有下一次 forward 路由。

learned 层每行 6 个 ID 必须互异；前 3 个 hash 层允许重复，真实 ID0 保留。该检查能拦截部分空或未写 buffer，但不能代替后端真实正确性验证。

原始响应和 ID/数据指纹 wrapper 用 `vllm-http-routed-experts-v1` schema 保存为 gzip JSON，文件名包含压缩字节 SHA256。JSONL 引用保存绝对路径、hash、shape、P/G 和 offset。先提交 artifact，再提交 JSONL；中断产生的未引用孤立文件不计频次，未提交题目续跑重新请求。

保留 artifact 的原绝对路径：`--resume-path` 只复制引用，不复制 gzip，只移动 JSONL 或删除/移动 gzip 都使严格校验失败。频次与重建还检查原始数据、JSONL 和来源响应，完成整个流程前不要修改这些产物。更多字段和指纹规则见 [增量生成说明](README_incremental_generation.md)。

## 3 main_eval.py

```bash
python3 "$UTIL_DIR/main_eval.py" \
  data.path="$RUN_DIR/train_responses.jsonl" \
  +data.details_path="$RUN_DIR/train_eval.details.jsonl" \
  +data.summary_path="$RUN_DIR/train_eval.summary.json"
```

该入口保留 Hydra `evaluation` 配置，默认使用已安装 verl 的 `default_compute_score`，也可配置自定义 reward。支持同步/异步 scorer，串行评分，不初始化 Ray。`data.path` 必填，输出默认分别为输入路径加 `.eval.details.jsonl`、`.eval.summary.json`；配置已定义输出字段时用不带 `+` 的覆盖写法。

评分覆盖文件中全部完整结果，不接受 `data.selection`。每行须有唯一 ID、一个非空回答及评分字段；分母为实际记录数，不推断全量覆盖率。仅分数全为 0/1 时输出 correct/accuracy，非二值为 null。训练集采集准确率不能作为 test 成绩。

当前 `04_test_pruned.sh` 默认在完整 `train.parquet` 上生成并评分，结果为 `prune_train_responses.jsonl`，评分产物为 `prune_train_eval.details.jsonl` 和 `prune_train_eval.summary.json`；可用 `PRUNE_TEST_SELECTION` 选择部分训练样例。训练集结果使用独立文件名，与旧 test 结果分开；续跑须通过数据集 SHA256、明确的 thinking 模式及其他身份检查。`PRUNE_TEST_RESULTS` 指向目标结果，存在时自动从已有完成记录续跑；`PRUNE_TEST_RESUME_PATH` 默认 `null`，非空且不为 `null` 时传入 `--resume-path`，从指定结果文件导入全部完成记录后再补全 `PRUNE_TEST_SELECTION` 选中的行。selection 按完整 train 的 Python 行位置选择，结果 ID 仍为所选行的 index。导入及目标文件已有的完成记录全部保留，包括本次 selection 之外的记录；评测覆盖整个目标结果文件。`TEST_EVAL_PREFIX` 设置独立评分产物前缀；旧产物不重命名或删除。只有记录了相同非 thinking 模式的同配置结果才能续跑，旧 thinking 或未记录模式的结果应保留并改用新输出路径。

| 产物或字段 | 内容与边界 |
| --- | --- |
| `*.details.jsonl` | 原 ID、数据指纹、回答、ground truth、score、reward_result、`_generation` 及 route 引用；逐条 `id` 和输入顺序不变 |
| `*.summary.json` | 数量、排序合并后的 ID 闭区间、均分、二值 accuracy、逐数据源指标、route 引用数和身份状态 |
| `evaluation_id` | 两份输出的共享批次 ID；summary 最后写出，中断后确认 ID 一致 |

summary 的 `ids` 将 ID 升序排序，并把相邻 ID 合并为包含首尾的 `[起点,终点]`。例如 `{1,2,3,4}` 输出 `[[1,4]]`，`{1,2,3,4,6,8,9,10}` 输出 `[[1,4],[6,6],[8,10]]`；空结果输出 `[]`，单个 ID 输出 `[[id,id]]`。这只改变汇总字段的表示，`count` 仍是实际评分样例数，不改变逐题评分顺序或 details 中的 ID。

声明了数据指纹时要求每条合法且完全一致，但不读取原 Parquet，也不校验 route gzip，summary 标记 `dataset_sha256_verified_against_input_files=false`、`routed_experts_verified_by_evaluator=false`。`input_records_sha256` 是本次评分记录的规范快照摘要，不是原始数据文件指纹。

旧 JSONL/Parquet 全无指纹仍可仅评分，身份为 `unverified`；旧 Parquet 全无 ID 时仅为评测按结果行位置补 ID，标记 `id_source=result_row_position`。这些兼容不建立采集续跑身份。残缺末行告警忽略，不改原文件；采集来源和路由应另用 `generation --require-routes` 核验。

## 4 merge_topk_logs.py

文件名兼容保留，功能改为从已提交请求的原生响应统计频次，不读取 rank TXT、`previous_capture` 或 warmup 目录。

```bash
python3 "$UTIL_DIR/merge_topk_logs.py" \
  --results "$RUN_DIR/train_responses.jsonl" \
  --dataset "$DATA_DIR/train.parquet" \
  --selection null --output "$RUN_DIR/native_frequencies" \
  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3
```

`--results`、`--dataset`、`--output` 必填。数据是选择前完整的单文件 Parquet，结果只接受已提交 JSONL。`--selection` 默认全量，使用与生成器相同的 Python 行位置及切片规则；每个所选行对应的 index ID 都必须完成。空选择报错，不能据此统计频次或裁剪。输出目录必须不存在，重复统计使用新目录。

统计前停止继续生成，期间再次核验输入与 JSONL 字节 hash 未变化。每个选中 ID 计一次，要求同模型路径和采样参数，逐条核验 artifact；选择外结果不计入本次频次。目录内没有被已提交 JSONL 引用的 gzip 不参与统计，warmup 和失败请求不因扫描混入。

| 统计项 | 含义 |
| --- | --- |
| `prefill[e]` | 所有选中样例前 P 行中原始专家 e 的出现次数 |
| `decode[e]` | 后 G-1 行中的出现次数 |
| `total[e]` | prefill+decode，用于 Top n 排名 |
| `frequency_ranking_original_expert_ids` | total 降序、同频原始 ID 升序 |
| `coverage_by_top_n` | Top8/16/32 路由观测覆盖率，不是准确率或能力比例 |

每层 prefill 总观测数为 `sum(P)×6`，decode 为 `sum(G-1)×6`。hash 层同样统计并标记，后续不剪。输出的 `selected_ids` 是本次按行位置选中的各行的 `extra_info.index`，顺序来自 selection；同时保存样例数、P/G 总量、数据/结果 hash、模型与采样声明、逐条 artifact 引用/hash。

`expert_frequencies.json` 使用 `native-routed-expert-frequencies-v1` schema；最终发布 `frequency_manifest.json`，schema 为 `native-routed-expert-frequency-manifest-v1`，保存频次 hash 和来源。重建会回放原始响应核对频次，不能仅改 JSON 数字当作可信采集。

## 5 rebuild_model.py

通过 `--top-k` 支持 Top n，默认保留 16 个专家，以下示例 Top16：

```bash
python3 "$UTIL_DIR/rebuild_model.py" \
  --model "$SOURCE_MODEL" \
  --frequencies "$RUN_DIR/native_frequencies/expert_frequencies.json" \
  --output "$RUN_DIR/model-top16" \
  --top-k 16 --workers 8 --layers 43 --experts 256 --hash-layers 3

python3 "$UTIL_DIR/check_pruning_artifacts.py" model \
  --model "$RUN_DIR/model-top16" --top-k 16
```

| 参数 | 默认或要求 | 含义 |
| --- | --- | --- |
| `--model` | 建议显式设置 | 源 BF16 模型，绝对路径须匹配采集声明 |
| `--frequencies` | 裁剪必填 | 原生频次 JSON，同目录须有最终 manifest，不接受 TXT |
| `--output` | 裁剪必填 | 不存在或为空，不能位于源模型目录内 |
| `--top-k` | 默认 16 | learned 层保留数，至少为每 token 专家数 |
| `--workers` | 默认 8 | 保留的兼容参数，原生频次已汇总，不再分 rank 计数 |
| `--layers / --experts / --hash-layers` | `43 / 256 / 3` | 须与模型及频次一致 |
| `--self-test` | 默认关闭 | 仅小规模规划自检，不加载真实模型 |

重建先检查频次和 manifest 的 schema、完成状态、hash、维度、ID、模型路径与采样元数据，确认原数据和 JSONL hash 仍匹配，然后核验来源 artifact 并重放频次。原始数据集、结果 JSONL、gzip 与所记录的绝对路径须持续可访问。

每个 learned 层先按 total 选 Top n，同频优先原始 ID 较小者；选中集合再按原始 ID 升序排序，重编号为 `0..n-1`。例如原始 `[2,5,9]` 映射新 `[0,1,2]`。专家 `w1/w2/w3`、`gate.weight` 和 `gate.bias` 使用同一映射，避免门控与权重错位。

前 3 个 hash 层、`tid2eid`、共享专家和 MTP 保留，不套用 learned 层裁剪映射。写出 `n_routed_experts=n`、`num_experts_per_layer=[256]*3+[n]*40`，重写 safetensors 分片与索引，复制 tokenizer/模板等资产，保存 `pruning_manifest.json` 的选中专家、映射和来源。

失败可能留下部分产物，该目录不能视为完整模型；保留现场后换新空目录重做。manifest 完成并通过结构检查，只表示产物与结构门槛通过。应继续用 `04_test_pruned.sh` 部署裁剪模型，在 train 数据上生成评分，再按实际需求运行训练组件；该训练集准确率不能作为独立 test 成绩，高频与观测覆盖率不保证任务能力。

裁剪前还要求每个学习型层实际观测到的不同专家数不少于 TOP_N；不足时应扩大采集范围，而不是用零频专家补齐。MTP 权重原样保留，但未校准其路由；当前产物面向普通解码，不能据此声称支持或通过了 MTP speculative 验证。

## 6 patch_vllm_ascend030.py

此工具为参考镜像中的已知 vLLM-Ascend 0.30 DeepSeek-V4 模型源码适配异构专家布局。Top16 产物的前三个 hash 层仍有 256 个专家，其余层为 16 个；原后端未读取 `num_experts_per_layer`，按全局 `n_routed_experts=16` 构造所有层，加载前三层的专家 100 等权重时会因专家映射不存在而出现 `KeyError`，随后表现为 vLLM 在 HTTP 就绪前退出。适配后按配置中的每层专家数构造相应模块。

`04_test_pruned.sh` 在检查裁剪模型后、启动 vLLM 前调用此工具。手动使用时，先设置与待测服务一致的 `OUTPUT_MODEL`、`TP_SIZE`、`DP_SIZE`，再执行：

```bash
python3 "$UTIL_DIR/patch_vllm_ascend030.py" \
  --model "$OUTPUT_MODEL" \
  --ep-size "$((TP_SIZE * DP_SIZE))"
```

`--model` 指向裁剪模型目录，用于读取专家布局；`--ep-size` 是该服务实际使用的专家并行规模，本流程为 TP×DP，默认 TP2/DP8 对应 EP16。该参数与 HTTP 请求并发无关。

工具只接受内置 SHA256 白名单所对应的原始 0.30 源码，修改前保存原文件备份；检测到已完成的适配时可重复执行，不叠加修改。未知源码拒绝修改。该工具会修改容器中安装的后端模型源码，需要相应文件写权限；它不修改裁剪权重、数据集或 checkpoint，也不负责原生路由采集。

异构模型适配只覆盖未启用 EPLB、mix、MTP 的普通解码路径。源码校验或补丁应用成功只说明匹配了受支持的源码并完成适配，不能据此声称 NPU 已成功加载模型、完成全量 GSM8K 测试或验证了 token 与专家路由行对齐。仍需依据实际服务日志和生成、评分结果判断测试是否通过。
