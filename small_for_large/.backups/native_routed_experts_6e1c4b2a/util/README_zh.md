# 模型裁剪 Python 工具：功能与使用方法

本说明对应同目录的 `check_pruning_artifacts.py`、`main_generation_server.py`、`main_eval.py`、`merge_topk_logs.py`、`rebuild_top8.py`，以这五个文件的当前实现为准。它们用于 GSM8K 单次生成、答案评测、热点专家日志整理及 DeepSeek-V4-Flash 的频次裁剪。

生成和评测入口由 verl v0.10.0 的 `769b3e600203af5257caad7b7cdb4588b75e4e2e` 版本适配而来；实际 Hydra 配置仍从容器安装的 verl 中读取。这里直接运行 `util` 下的文件，不使用安装包里的同名原始入口，也不需要额外封装 `generate_once`。

## 阅读入口与工具关系

| 文件 | 负责什么 | 主要输入 | 主要输出 |
| --- | --- | --- | --- |
| [check_pruning_artifacts.py](check_pruning_artifacts.py) | 检查数据、结果覆盖或裁剪模型文件结构 | Parquet、结果 JSONL、模型目录 | 标准输出中的检查结果；失败时非零退出 |
| [main_generation_server.py](main_generation_server.py) | 每题生成一个回答，逐题保存并支持续跑 | 原始模型、Parquet、可选结果 checkpoint | 结果 JSONL；配合路由 hook 产生专家日志 |
| [main_eval.py](main_eval.py) | 离线评分已完成的回答 | 结果 JSONL 或 Parquet | 逐题评测 JSONL、汇总 JSON 和控制台指标 |
| [merge_topk_logs.py](merge_topk_logs.py) | 合并当前及中断历史中的有效路由日志 | 每层、每 rank 的采集目录 | 新的合并目录及合并清单 |
| [rebuild_top8.py](rebuild_top8.py) | 每层汇总频次、选 Top n，并重写裁剪权重 | BF16 原模型、合并日志 | 裁剪模型、配置、权重索引及裁剪清单 |

通常按“数据检查 → 单次生成 → 结果覆盖检查 → 答案评测 → 日志合并 → 权重裁剪 → 模型结构检查 → 实际推理评测”的顺序使用。生成结果与专家日志是两条不同的产物链：JSONL checkpoint 解决答案续跑，日志合并保留已记录的路由观察。

## 运行前提与公共变量

示例均为 **Linux 容器中的 Bash 命令**。生成需要已配置匹配的 verl、vLLM-Ascend、DeepSeek-V4 模型适配及热点专家采集 hook；设置 `TOPK_SAVE_PATH` 本身不会安装 hook。环境、镜像、模型和数据集准备见 [上级 README](../README_zh.md)。

先将下面两个 `/path/...` 替换为实际路径。`SOURCE_MODEL` 和 `RUN_DIR` 必须主动设置；`00_config.sh` 不为它们提供默认值。

```bash
export PROJECT_ROOT=/mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
export SOURCE_MODEL=/path/to/DeepSeek-V4-Flash-BF16
export RUN_DIR=/path/to/pruning_run
source "$PROJECT_ROOT/script/00_config.sh"
mkdir -p "$RUN_DIR"
```

`00_config.sh` 设置 `UTIL_DIR="$PROJECT_ROOT/util"`，并将未设置的 `DATA_DIR` 设为 `"$RUN_DIR/data"`。它只设置公共路径，不替代后续脚本中的推理参数或 NPU 环境设置。以下示例假定已有 `"$DATA_DIR/train.parquet"` 和 `"$DATA_DIR/test.parquet"`。

| 工具/操作 | 主要依赖 |
| --- | --- |
| `check_pruning_artifacts.py dataset` | pandas、Parquet 引擎、transformers tokenizer |
| `check_pruning_artifacts.py generation` | pandas、Parquet 引擎，以及同目录生成器中的公共读取函数 |
| `check_pruning_artifacts.py model` | Python 标准库 |
| `main_generation_server.py` 实际生成 | pandas、Parquet 引擎、Hydra/OmegaConf、匹配的 verl/Ray/推理后端及 HTTP 客户端 |
| `main_eval.py` 实际评分 | Hydra/OmegaConf、verl 评分函数；读取 Parquet 时还需 pandas 和 Parquet 引擎 |
| `merge_topk_logs.py` | Python 标准库 |
| `rebuild_top8.py` 实际裁剪 | NumPy、PyTorch、safetensors |
| `rebuild_top8.py --self-test` | NumPy；不要求加载真实模型或推理后端 |

两个生成/评测入口使用 Hydra 的 `key=value` 参数；其他三个工具使用 argparse 的 `--option value` 参数，不能混用。Hydra 中，`+data.output_path=...` 等前缀 `+` 表示向配置中添加新字段；若匹配环境已经定义该字段，应使用 `data.output_path=...`，也可按需要用 `++` 添加或覆盖。本文命令遵循当前配套脚本的写法。

完整阶段命令也可参考 [脚本逐行说明](../script/README_scripts_zh.md)；JSONL checkpoint 的进一步说明见 [增量生成说明](README_incremental_generation.md)。

## 1 check_pruning_artifacts.py

### 功能与调用时机

这个工具检查裁剪流程中的三类产物：预处理后的完整 GSM8K 数据集、增量生成结果，以及裁剪模型的配置和分片文件。它不会启动推理，也不会修改被检查的数据集、结果或模型。

三个子命令相互独立：

| 子命令 | 建议调用时机 | 核心目的 |
| --- | --- | --- |
| `dataset` | GSM8K 下载、预处理后，专家采集前 | 检查完整 train/test 的行数、消息结构和实际提示 token 长度 |
| `generation` | 专家采集结束后、裁剪前 | 检查指定样例全部有结果，且结果属于当前完整数据集 |
| `model` | 裁剪结束后 | 检查完成标记、43 层专家数配置以及索引引用的分片是否存在 |

`script/03_prune_model.sh` 在合并路由日志前运行 `generation`，在裁剪结束后运行 `model`。因此，指定了采集子集时，传给检查器的 `--selection` 必须与采集时一致。

### 参数

查看帮助：

```bash
python3 "$UTIL_DIR/check_pruning_artifacts.py" --help
python3 "$UTIL_DIR/check_pruning_artifacts.py" dataset --help
python3 "$UTIL_DIR/check_pruning_artifacts.py" generation --help
python3 "$UTIL_DIR/check_pruning_artifacts.py" model --help
```

| 子命令 | 参数 | 必填/默认值 | 含义 |
| --- | --- | --- | --- |
| `dataset` | `--data-dir` | 必填 | 包含 `train.parquet` 和 `test.parquet` 的本地目录 |
| `dataset` | `--model` | 必填 | 用于加载 tokenizer 的本地源模型目录 |
| `dataset` | `--max-prompt-tokens` | 默认 `512` | 应用 chat template 后允许的最大提示 token 数，必须为正整数 |
| `generation` | `--dataset` | 必填 | 选择子集之前的完整原始 Parquet 文件；当前子命令一次检查一个文件 |
| `generation` | `--results` | 必填 | 要检查的增量 `.jsonl` 结果文件；此子命令不接受 `.parquet` 结果 |
| `generation` | `--selection` | 默认不设置 | Python 切片或位置索引列表；不设置、`null`、`None` 均表示全部行 |
| `model` | `--model` | 必填 | 裁剪模型目录 |
| `model` | `--top-k` | 默认 `32` | 后 40 层应保留的专家数，允许范围为 `6` 到 `256` |

### dataset：检查完整 GSM8K 和提示长度

```bash
python3 "$UTIL_DIR/check_pruning_artifacts.py" dataset \
  --data-dir "$DATA_DIR" \
  --model "$SOURCE_MODEL" \
  --max-prompt-tokens 512
```

检查过程如下：

1. 加载源模型 tokenizer，参数为 `trust_remote_code=True`。
2. 读取两个 Parquet，要求 `train.parquet` 恰好 7473 行、`test.parquet` 恰好 1319 行。
3. 要求每行都有 `prompt`，其值为非空消息列表；每条消息的 `role` 必须为非空字符串，`content` 必须为字符串。
4. 对每行执行 `tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)`，要求 token 数不超过预算。
5. 向标准输出打印一个 JSON 对象，包含 `dataset_checks: "passed"`，以及每个 split 的行数和最大提示 token 数。

这里的长度是套用 tokenizer 默认聊天模板后的长度，不是问题字符串的字符数。这个命令针对完整 GSM8K；如果自行提前截取了 100 行另存为 Parquet，会因行数不符而失败。需要选择采集子集时，应保留完整 Parquet，使用生成工具的 `data.selection`。

检查器不会验证题目内容是否来自官方 GSM8K，也不检查答案、`reward_model`、`data_source` 等评测字段。它不模拟所有后端运行条件，也不负责截断或修复超长提示。没有可用 chat template 时，长度检查本身也可能失败。

### generation：检查样例完成情况和数据集身份

检查完整训练集的生成结果：

```bash
python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \
  --dataset "$DATA_DIR/train.parquet" \
  --results "$RUN_DIR/train_responses.jsonl"
```

只要求某个选择范围已经完成：

```bash
python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \
  --dataset "$DATA_DIR/train.parquet" \
  --results "$RUN_DIR/train_responses.jsonl" \
  --selection '[1,3,4,5,8]'

python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \
  --dataset "$DATA_DIR/train.parquet" \
  --results "$RUN_DIR/train_responses.jsonl" \
  --selection '0:100'
```

此检查复用同目录 `main_generation_server.py` 中的结果读取、选择解析和 SHA256 函数，依次执行：

1. 对完整 Parquet 的文件字节计算 SHA256；读取 `prompt` 列确认总行数后，再次计算并比对，检测读取期间文件是否发生变化。
2. 将 `--selection` 转成完整数据集中的位置 ID。ID 从 0 开始；切片终点不包含在内，负索引按 Python 规则转换，重复位置和越界列表索引会失败。
3. 读取 JSONL 中已完成的记录，要求 `id` 为非负整数且不重复，`responses` 是只含一个非空字符串的列表。
4. 要求所有已保存记录的 `dataset_sha256` 都等于当前完整数据集 SHA256，包括本次选择范围以外的记录。
5. 要求所有结果 ID 均在完整数据集范围内，且本次选择的每个 ID 都有已完成结果。

结果文件可以包含本次选择之外的合法记录，不要求“结果 ID 集合等于选择集合”。例如结果已有 ID `4,7`，本次检查选择 `[4]` 可以通过，输出中的 `completed_outside_selection` 为 `1`；如果选择 `[1,4]`，则会因为缺少 ID `1` 而失败。选择为空时只检查文件中已有记录的合法性与数据集身份，不会证明生成过任何样例。

成功时输出一个 JSON 对象，字段包括：

| 字段 | 含义 |
| --- | --- |
| `generation_checks` | 成功时为 `passed` |
| `dataset_rows` | 完整数据集总行数 |
| `selected_rows` / `selected_completed` | 本次选择的行数及已完成数；检查通过时两者相等 |
| `total_completed_records` | 整个结果文件中已完成记录数 |
| `completed_outside_selection` | 已保存、但不在本次选择内的记录数 |
| `dataset_sha256` | 当前完整数据集身份 |
| `scope` | 明确本命令只检查完成性和数据集身份，不计算准确率 |

JSONL 最后一行如果因中断而不完整、且没有换行，读取函数会发出警告并忽略该尾部，不修改原文件；中间的坏行或带换行的坏 JSON 行会失败。被忽略的半条记录不算完成。

此命令不核对 `_generation` 中的模型路径和采样参数，不逐条比对保存的 prompt，也不检查专家路由日志。结果具有相同数据集 SHA256，只表示数据集身份匹配，不证明这些回答一定由当前模型生成。准确率由 `main_eval.py` 统计；路由日志覆盖由 `merge_topk_logs.py` 和裁剪工具检查。

### model：检查裁剪产物的外部结构

例如检查已经生成的 Top32 模型，先指定其实际输出目录：

```bash
OUTPUT_MODEL="$RUN_DIR/model-top32"
python3 "$UTIL_DIR/check_pruning_artifacts.py" model \
  --model "$OUTPUT_MODEL" \
  --top-k 32
```

如果实际裁剪的是 Top64，应把 `--top-k` 同步改为 `64`。此子命令读取模型目录中的：

- `pruning_manifest.json`：必须是 JSON 对象，且 `status` 为 `complete`。
- `config.json`：`num_experts_per_layer` 必须严格等于前三层 `256`、后四十层 `--top-k` 的列表。
- `model.safetensors.index.json`：`weight_map` 必须为非空字典，每个分片文件名必须为非空字符串；所有被引用的分片必须位于模型目录内部且实际存在。

成功时向标准输出打印 `model_structure_checks: "passed"`、解析后的模型目录、Top k、逐层专家数和被引用的分片数量。

这是文件外部结构检查。它不会打开 safetensors 读取张量，不检查张量名是否真实存在于分片中，不检查权重 dtype、形状、值、专家重编号或 gate 切片是否正确，也不重新计算分片哈希和索引 `total_size`。它只检查 manifest 的完成状态，没有核对 manifest 中所有专家映射及来源记录。它也不检查 tokenizer 或 chat template 是否齐全，不会验证模型能否加载、推理、训练或达到某个准确率。

### 返回状态与依赖

检查通过返回 `0`；执行检查时发生异常，向标准错误输出 `<子命令> check failed: ...` 并返回 `1`。缺少必填参数、子命令或参数类型错误由 `argparse` 处理，通常返回 `2`。本工具不会自动保存检查报告；需要保留时可重定向标准输出，例如：

```bash
python3 "$UTIL_DIR/check_pruning_artifacts.py" model \
  --model "$OUTPUT_MODEL" --top-k 32 \
  > "$RUN_DIR/model_structure_check.json"
```

`dataset` 需要 pandas、Parquet 读取引擎及 Transformers，并使用模型 tokenizer；`generation` 需要 pandas、Parquet 读取引擎及同目录 `main_generation_server.py`；`model` 本身只使用 Python 标准库。这些命令应在已准备好的项目环境或容器中运行。

## 2 main_generation_server.py

### 2.1 功能与执行顺序

该文件是基于 verl v0.10.0、提交 `769b3e600203af5257caad7b7cdb4588b75e4e2e` 修改的单次生成入口。它使用安装环境中的 verl `ppo_trainer` 配置启动推理服务，不执行 PPO 训练。应直接运行当前目录中的文件；运行容器内未经修改的同名模块，不一定具备这里的增量保存和续跑功能。

执行顺序如下：

1. 计算配置中全部输入 Parquet 文件的 SHA256 指纹，按配置顺序读入并拼接数据，再次计算指纹，拒绝读入期间发生变化的输入。
2. 在选择子集之前，按拼接后的完整数据位置赋予 `id=0,1,2,...`。输入已有的顶层 `id` 不控制结果身份，源 Parquet 不会被修改。
3. 检查已有输出和可选导入结果的数据集身份、样例内容、模型路径及采样参数，得到本次尚未完成的样例。
4. 保存原有专家采集日志，启动 Ray 和推理服务，将启动阶段日志单独归档。
5. 按选择得到的顺序逐题请求，每题只生成一个结果。每题成功后立即写入 JSONL，执行 `flush` 和 `fsync`，完成后才请求下一题。

如果本次选择的样例已经全部完成，会在整理 checkpoint 后直接返回，不启动 Ray 或推理服务，也不归档专家日志。

即使服务地址有多个，生成循环也只保持一个在途样例，通过轮询使用服务地址。配置为 async 不代表本脚本会并发提交题目。一次请求失败、返回多个 choice 或返回空文本时，当前题不会作为成功结果保存，程序报错退出；此前成功提交到 JSONL 的题目可继续使用。

### 2.2 输入、参数与输出

输入为一个或多个 Parquet 文件。`prompt` 默认应为非空聊天消息列表，每条消息有 `role` 和 `content`。若后续要用 `main_eval.py` 评分，还应保留 `data_source`、`reward_model.ground_truth`，以及所需的 `extra_info`。

本入口通过 Hydra 读取安装环境的 `verl/trainer/config/ppo_trainer.yaml`。下表中的“回退值”指当前 Python 代码的回退行为；模型、拓扑和推理预算等配置继承安装环境，示例会显式设置，不能把示例值当作所有环境的默认值。

| 配置或环境变量 | 回退值或约束 | 含义 |
| --- | --- | --- |
| `data.train_files` | 必须提供可读输入 | 单个 Parquet 路径或路径列表；列表顺序决定拼接顺序和全局 ID |
| `data.prompt_key` | 从安装环境配置读取；配套脚本设为 `prompt` | 聊天消息字段名 |
| `+data.output_path` | 必须设置，后缀必须为 `.jsonl` | 增量输出；文件已存在时自动检查并续跑 |
| `+data.selection` | `null`，全部样例 | 原始完整数据的位置列表、整数或 Python 切片字符串 |
| `+data.resume_path` | `null`，不额外导入 | 从另一份 JSONL 或合规 Parquet 导入已有结果 |
| `actor_rollout_ref.model.path` | 从安装环境配置读取，应显式设置 | 推理模型路径，同时记录到结果元数据中 |
| `actor_rollout_ref.rollout.name` | 从安装环境配置读取；示例为 `vllm` | 选择 rollout 后端 |
| `actor_rollout_ref.rollout.n` | 强制设为 `1` | 调用者传入其他值也会覆盖；HTTP 请求也固定 `n=1` |
| `actor_rollout_ref.rollout.temperature` | 从安装环境配置读取 | 传给请求，并参与续跑一致性检查 |
| `actor_rollout_ref.rollout.top_p` | 从安装环境配置读取 | 传给请求，并参与续跑一致性检查 |
| `actor_rollout_ref.rollout.response_length` | 从安装环境配置读取 | 作为 HTTP 请求的 `max_tokens`，参与续跑一致性检查 |
| `actor_rollout_ref.rollout.prompt_length`、`max_model_len` 等 | 从安装环境配置读取 | 交给 rollout 服务配置；本入口不自行截断聊天消息 |
| `tensor_model_parallel_size`、`data_parallel_size`、`pipeline_model_parallel_size` | 位于 `actor_rollout_ref.rollout` 下 | 共同决定一个外层 rollout 副本占用的设备数 |
| `trainer.n_gpus_per_node`、`trainer.nnodes` | 从安装环境配置读取 | 总设备数为两者乘积；NPU 场景仍使用这一配置名 |
| 环境变量 `TOPK_SAVE_PATH` | 未设置则不执行专家日志归档 | 配合已安装的路由采集 hook 保存热点专家日志 |

每条输出记录保留原样例字段，同时写入或覆盖以下字段：

| 字段 | 内容 |
| --- | --- |
| `id` | 选择前的完整数据位置，例如选择 `[0,3,10]` 时仍保存 `0,3,10` |
| `dataset_sha256` | 全部输入文件的指纹，选择子集前计算 |
| `responses` | 只含一个非空字符串的列表，例如 `["...最终答案..."]` |
| `_generation.upstream_commit` | 修改所基于的上游提交 |
| `_generation.input_sha256` | 当前完整样例记录的规范 JSON 内容摘要 |
| `_generation.model_path` | 本次配置的模型路径字符串 |
| `_generation.sampling` | `temperature`、`top_p` 和 `max_tokens` |

单个数据集文件的 `dataset_sha256` 等于其原始字节的 `sha256sum`。多个文件时，先按配置顺序构造由各文件 SHA256 和字节数组成的规范清单，再对清单求 SHA256；它不是简单拼接文件字节后的摘要。文件路径不参与指纹，文件内容和文件顺序参与。即使表中样例内容看起来相同，重新写出的 Parquet 字节变化也可能使已有 checkpoint 无法续跑。

### 2.3 单机采集示例

在已准备好匹配 verl、vLLM-Ascend、DeepSeek-V4 支持及路由采集补丁的环境中运行。下面显式沿用配套 `02_collect_experts.sh` 的单机 16 设备配置；提示和回复预算需要根据实际输入调整。

```bash
export TOPK_SAVE_PATH="$RUN_DIR/topk_ids_by_layer"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
mkdir -p "$RUN_DIR"

python3 "$UTIL_DIR/main_generation_server.py" \
  data.train_files="$DATA_DIR/train.parquet" \
  data.prompt_key=prompt \
  +data.output_path="$RUN_DIR/train_responses.jsonl" \
  +data.selection=null \
  +data.resume_path=null \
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

外层 rollout 副本数按 `总设备数 / (TP × DP × PP)` 计算，本例为 `16 / (2 × 8 × 1) = 1`。它不表示 DP 内部只有一个执行进程；DP 的内部组织由 rollout 后端处理。总设备数必须是 `TP × DP × PP` 的正整数倍。

### 2.4 选择样例与续跑

需要子集时，将上面命令的 `+data.selection=null` 替换为下面任意一行。这里展示的是参数片段，需放在完整生成命令中：

```bash
'+data.selection=[0,3,10]'   # 按顺序生成原始位置 0、3、10
'+data.selection=1:10:2'     # Python 切片，位置 1、3、5、7、9，stop 不包含
'+data.selection=::-1'       # 反序选择全部位置
'+data.selection=[-1,0]'     # 先最后一条，再第 0 条
```

切片支持 Python 的负下标、缺省边界和步长；显式位置列表保留传入顺序，越界或重复位置会报错，切片步长不能为零。它选择的是位置，不按 Parquet 中原有 `id` 或 `extra_info.index` 查找。

原地续跑时直接重新运行相同命令，已有 `data.output_path` 会自动成为 checkpoint，不必再次设置 `resume_path`。如需导入另一份结果，将完整命令中的输出、导入和选择三行替换为：

```bash
+data.output_path="$RUN_DIR/resumed_responses.jsonl" \
+data.resume_path="$RUN_DIR/train_responses.jsonl" \
'+data.selection=[1,3,4,5,8]' \
```

例如旧结果已有 ID `{4,7}`，选择 `[1,3,4,5,8]` 后实际依次请求 `[1,3,5,8]`。导入时会保留旧文件的全部合规结果，包含本次选择之外的 ID 7；输出行不保证按 ID 升序。新输出中已有的记录与导入记录若同 ID、不同回答，会报错。

续跑前，每一条已有记录都必须有合法的 `dataset_sha256`，且与当前全部输入一致。带 `_generation` 的结果还会核对样例内容、模型路径字符串以及上述三个采样参数；缺少 `_generation` 但指纹合规时会警告模型身份未验证。模型路径字符串相同不证明该目录权重内容未变，这里也没有检查所有后端配置的一致性。

结果文件使用单写者独占锁，拒绝两个进程同时写同一 JSONL。未换行的残缺末条可先备份到 `*.incomplete.*.bak` 再修复；中间坏行、重复 ID 或无效结果会报错。若请求已经完成，但进程在 JSONL 成功持久化前退出，该题仍会在下次重新生成。JSONL 的提交点决定能否跳过，日志中出现回答不等于已形成 checkpoint。

### 2.5 热点专家日志的边界

设置 `TOPK_SAVE_PATH` 后，脚本启动服务前会把现有顶层 `*.txt` 移入同级 `<采集目录名>_previous_capture*` 目录；服务初始化后将启动阶段日志移入同级 `<采集目录名>_warmup*` 目录，再开始真实样例。归档重名会另建带时间后缀的目录。

脚本本身不安装专家采集 hook，也没有把 `TOPK_SAVE_PATH` 显式加入 Ray 的 `runtime_env.env_vars`。应在启动前设置外层变量，并检查实际 worker 的继承和日志产物；已经运行或远端的 Ray worker 不一定得到后来设置的变量。归档机制还要求 hook 每次写入时重新打开输出路径，且初始化结束时启动日志已写完。

后续用 `merge_topk_logs.py` 合并当前目录和历史 `previous_capture*`，排除 `warmup*`。结果续跑按 ID 去重，但专家日志没有逐样例提交或去重机制：失败、重试或尚未持久化的请求可能再次贡献路由观察。因此，回答 checkpoint 可续跑不等于专家统计具有逐 token 的精确续跑保证。

## 3 main_eval.py

### 3.1 功能与输入要求

该文件读取已经保存的结果并离线评分，不启动 Ray，也不重新调用模型生成回答。它依赖同目录的适配版 `main_generation_server.py` 读取和检查 JSONL，并使用安装环境中的 verl `evaluation` 配置和 reward loader。

默认 scorer 是 `verl.utils.reward_score.default_compute_score`，会按 `data_source` 选择评分规则；配置了 custom reward 时使用该函数，加载失败会直接报错。评分逐条串行执行，支持同步或异步 scorer；函数接受 `extra_info` 时会传入该字段。不能把任何 custom reward 的均值都解释为正确率。

每条记录需要有唯一的非负整数 `id`、单个非空回答、非空字符串 `data_source` 和 `reward_model.ground_truth`。JSONL 使用前节生成的标准字段。旧 Parquet 可使用配置指定的列名；若整表没有 `id`，只为离线评测按结果行位置补 ID，并标记 `id_source=result_row_position`，这不能建立原始数据集身份，也不能作为生成续跑的依据。

### 3.2 参数

| 配置 | 代码回退值或约束 | 含义 |
| --- | --- | --- |
| `data.path` | 必须设置 | 要评分的 `.jsonl` 或 `.parquet` 结果文件 |
| `+data.details_path` | 本地输入路径后加 `.eval.details.jsonl` | 每题评分明细 |
| `+data.summary_path` | 本地输入路径后加 `.eval.summary.json` | 汇总结果 |
| `data.response_key` | `responses` | 回答列；JSONL 读取仍要求标准 `responses`，自定义列主要用于旧 Parquet |
| `data.data_source_key` | `data_source` | 数据源列名 |
| `data.reward_model_key` | `reward_model` | 包含 `ground_truth` 的列名 |
| `data.use_shm` | 代码回退为 `false` | 传给 verl 的 `copy_to_local`；默认输出会跟随本地化后的输入路径 |
| `data.selection` | 只允许不存在或为 `null` | 本脚本评分文件中全部已完成记录，不提供样例子集筛选 |
| `custom_reward_function` 或 `reward.custom_reward_function` | 未配置有效 `path` 时用默认 scorer | 支持旧顶层和新嵌套配置；两边都配置且冲突时拒绝执行 |

以上回退值可能被安装环境中的 `evaluation.yaml` 覆盖。配套环境中已有的键用普通 `key=value` 覆盖；新增键使用 `+key=value`。不应把生成阶段的 `data.selection` 传给评测入口。

### 3.3 使用方法

```bash
python3 "$UTIL_DIR/main_eval.py" \
  data.path="$RUN_DIR/train_responses.jsonl" \
  +data.details_path="$RUN_DIR/train_eval.details.jsonl" \
  +data.summary_path="$RUN_DIR/train_eval.summary.json"
```

它会评分文件中所有完整有效记录，包含从 checkpoint 导入、但不属于最后一次生成选择范围的历史记录。只想评分某一批样例时，应让该批生成结果使用独立输出文件。

自定义 reward 应配置到安装环境支持的 `custom_reward_function.path`、`name` 及可选 `reward_kwargs` 中，或使用对应的 `reward.custom_reward_function` 配置；函数接收数据源、回答和标准答案，返回有限数值，或包含数值 `score` 的字典。评分失败或返回 NaN/Inf 时不会把这一题悄悄当零分跳过。

### 3.4 输出和指标解释

明细文件每行记录 `evaluation_id`、`id`、`dataset_sha256`、`data_source`、`response`、`ground_truth`、`score`、`reward_result` 和原 `_generation` 元数据。汇总文件包括：

| 字段 | 含义 |
| --- | --- |
| `count`、`ids` | 本次实际评分的完整记录数量和 ID 列表 |
| `score_mean` | 所有已评记录的分数均值 |
| `accuracy`、`correct` | 仅当所有分数均为 0 或 1 时输出正确率和正确数；否则为 `null` |
| `by_data_source` | 按数据源分组的数量、均分和可用的正确率 |
| `metrics` | 各数据源的 `test_score/<source>` 均分 |
| `scope` | 固定为 `completed_results_only` |
| `full_dataset_size`、`full_dataset_coverage` | 均为 `null`，脚本不推断全量覆盖率 |
| `dataset_sha256`、`dataset_identity_status` | 结果文件声明的数据集指纹及其一致性状态 |
| `dataset_sha256_verified_against_input_files` | 固定为 `false`，此处没有重新读取原始数据集 |
| `input_records_sha256` | 实际评分记录的规范 JSON 快照摘要，不是原数据集文件 SHA256 |
| `evaluation_id`、`scorer` | 本次评测标识和评分器来源 |

例如输入只有 100 道已完成题，其中 80 题得到 1、20 题得到 0，则 `count=100`、`correct=80`、`accuracy=0.8`。即使原数据集有 7473 题，分母仍是 100；该结果不能称为全量 GSM8K 正确率。非空文件的 `status=complete` 表示本次文件评分完成，不表示原数据集全部生成完成。空文件为 `count=0`、`accuracy=null`、`status=no_completed_results`。

JSONL 末尾未换行的残缺记录会告警并忽略，不修改输入；中间损坏记录、重复 ID、无效回答或不完整标准答案会报错。数据集指纹可以整份都缺失，以兼容旧结果，但会告警并标记 `unverified`；只缺部分、格式不合法或声明多个不同指纹都会报错。合法且一致的声明标记为 `consistent_declared_sha256`，仍不能代替与原始 Parquet 的比较，需另用 `check_pruning_artifacts.py generation` 检查。

评分全部完成后才写明细和汇总，不提供逐题评测 checkpoint。两个输出分别使用临时文件和原子替换，已有同名评测文件会被替换；明细、汇总和输入路径必须互不相同。两份输出不是一个跨文件事务，读取时可检查 `evaluation_id` 是否相同，识别写入中断导致的新旧文件混配。

## 4 merge_topk_logs.py：合并正式采集日志

### 4.1 功能与输入输出

该工具将当前采集目录与历次中断采集的归档目录合并，生成一份供 `rebuild_top8.py` 统计的日志快照。它只读取输入，不移动、删除或改写原始日志；合并前应先等待所有生成 worker 停止写入。

输入日志按“层号、rank 号”分文件，名称必须为 `layer_<layer>_<rank>.txt`。默认要求层号为 0～42、rank 为 0～15。这里的 rank 是采集日志中的进程编号，不能直接替换成 DP 实例数。每个文件保存该层该 rank 记录的专家 ID，例如：

```text
12,45,78,91,130,205
7,45,80,91,132,207
```

假设 `--capture "$RUN_DIR/topk_ids_by_layer"`，工具识别以下同级目录：

```text
$RUN_DIR/
├── topk_ids_by_layer/                         # 当前采集
├── topk_ids_by_layer_previous_capture/        # 纳入合并
├── topk_ids_by_layer_previous_capture_1/      # 纳入合并
├── topk_ids_by_layer_previous_capture_12/     # 纳入合并
├── topk_ids_by_layer_previous_capture_backup/ # 不纳入：后缀不是数字
└── topk_ids_by_layer_warmup/                  # 不纳入
```

它不递归查找任意历史目录，只识别当前目录，以及同级精确匹配 `<当前目录名>_previous_capture`、`<当前目录名>_previous_capture_<数字>` 的目录。warmup 目录不在匹配范围内。

输出为一个新目录：

```text
topk_merged_<时间戳>/
├── layer_0_0.txt
├── ...
├── layer_42_15.txt
└── merge_manifest.json
```

默认生成 `43 × 16 = 688` 份合并日志。对于每个 layer/rank，按“当前目录优先，再按归档目录名的字典序”连接对应文件；每个输入文件后额外追加一个换行，避免前一个文件末尾的 ID 与后一个文件开头的 ID 粘连。原文件已有字节保持不变。该顺序是合并顺序，不表示样例或 token 的时间顺序。

日志合并与全部复查通过后，工具才开始写入 `merge_manifest.json`，其中包含完成状态、输入目录和顺序、每份输入及输出的路径、字节数、SHA256，以及“不去重、排除 warmup”的策略说明。清单写入并非原子替换，写入途中中断仍可能留下不完整文件。

### 4.2 参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--capture` | 必填 | 当前正式采集目录，即本次使用的 `TOPK_SAVE_PATH`。 |
| `--output` | 必填 | 合并后的新目录；必须尚不存在，不能是输入目录或位于任何输入目录内部，也不能命名为同级 `<当前采集目录名>_previous_capture` 或 `<当前采集目录名>_previous_capture_<数字>`。 |
| `--layers` | `43` | 预期层数，要求为正数。 |
| `--ranks` | `16` | 每层预期的 rank 数，要求为正数。 |
| `-h` / `--help` | — | 打印帮助并退出。 |

### 4.3 使用方法

```bash
# 必须先结束对应采集任务，保证日志不再增长。
TOPK_SAVE_PATH="$RUN_DIR/topk_ids_by_layer"
MERGED_LOG_DIR="$RUN_DIR/topk_merged_$(date -u +%Y%m%dT%H%M%S_%N)"

python3 "$UTIL_DIR/merge_topk_logs.py" \
  --capture "$TOPK_SAVE_PATH" \
  --output "$MERGED_LOG_DIR" \
  --layers 43 \
  --ranks 16
```

成功时，终端打印包含 `status: complete`、输出目录、源目录数量、合并文件数量和 manifest 路径的 JSON。后续将同一个 `MERGED_LOG_DIR` 传给裁剪工具的 `--logs`。

### 4.4 检查与限制

- 覆盖检查针对全部输入目录的并集：某次中断目录可以缺少一些 layer/rank，只要合起来每一组都有非空记录即可。合并后还要求各输出文件含有非空白内容。
- 检查日志名、层号、rank 范围及重复编号。输入目录中的所有 `.txt` 都必须符合命名规则；`layer_03_0.txt` 与 `layer_3_0.txt` 会被视为同一编号而报重复。
- 拒绝以符号链接作为采集目录或日志文件；读前、读中、读后和整次合并结束时检查文件身份、大小和时间等信息，并检查文件集合及归档目录集合是否变化。
- 此工具负责稳定复制与覆盖检查，不解析 ID 内容是否有效。非数字、越界 ID、空字段等内容由后续 `rebuild_top8.py` 检查。
- **不去重。** 当前和历史目录中记录过的每一次专家选择都会保留；重复采集或中断后重算产生的观测也会累加。合并工具不能按样例 ID 识别这些重复，因为专家日志里没有相应的样例身份信息。
- 参数、文件或稳定性检查失败时以非零状态退出。覆盖检查失败发生在创建输出目录前；后续失败可能留下部分输出，但不会生成完整的 `merge_manifest.json`。应保留现场核查并换用新的输出目录重试，不能把部分目录当作成功快照。

## 5 rebuild_top8.py：按专家频次重建 Top n 模型

### 5.1 功能与适用范围

该工具读取逐层逐 rank 的专家 ID 日志，汇总频次，按每层 Top n 选择专家，并从已有模型权重中重建一个裁剪后的 checkpoint。文件名中的 `top8` 是历史名称；实际保留数量由 `--top-k` 决定，支持 Top8、Top16、Top32、Top64 等。

它面向当前 DeepSeek-V4 的权重布局：

```text
...layers.<层号>.ffn.experts.<专家号>.w1.weight
...layers.<层号>.ffn.experts.<专家号>.w2.weight
...layers.<层号>.ffn.experts.<专家号>.w3.weight
...layers.<层号>.ffn.gate.weight
...layers.<层号>.ffn.gate.bias
```

输入模型目录须包含 `config.json`、`model.safetensors.index.json` 及索引引用的 safetensors 分片。`config.json` 至少需要当前代码读取的 `num_hidden_layers`、`n_routed_experts`、`num_hash_layers`、`num_experts_per_tok` 和 `hidden_size` 等字段。该工具不是适用于任意 MoE 权重命名的通用转换器。

本流程应传入事先准备好的 BF16 模型。工具不执行反量化，不自动删除 `quantization_config`，也不凭 `--model` 参数保证输入权重已经完成 BF16 转换。

### 5.2 裁剪流程

1. 核对模型目录、配置、预期层数、原专家数、hash 层数和日志覆盖。`--top-k` 不能小于模型的 `num_experts_per_tok`，也不能大于原专家数。
2. 对每层，累加所有 rank 日志中每个原专家 ID 出现的次数。以“次数从高到低，同频时原 ID 从小到大”排序，选择前 n 个。后续待裁剪层至少需要观察到 n 个不同专家，否则退出。
3. 前 `num_hash_layers` 层保留全部专家、完整 gate 和 `tid2eid` hash 路由表；默认即第 0、1、2 层各保留 256 个专家。工具仍要求这些层的日志覆盖完整。
4. 对其余层，删除未入选专家的 `w1/w2/w3`；将保留专家按**原 ID 升序**重新编号为 `0..n-1`，并用同一组原 ID 切片 `gate.weight` 和 `gate.bias` 的第 0 维。
5. 逐分片读取和写出权重，重建配置、索引和裁剪记录。源模型不被改写。

例如频次排名前 3 个专家为 `[17, 9, 100]`，实际重编号使用升序列表 `[9, 17, 100]`：原专家 9→新专家 0、17→1、100→2，gate 的行也按 `[9, 17, 100]` 同步选择。这样专家权重和路由器的对应关系保持一致。

共享专家、注意力、归一化等其他权重原样保留。**所有 `mtp.*` 张量及原 MTP 配置字段也保持不变，没有做 MTP 路由校准或 MTP 专家裁剪；该产物按当前工具声明用于普通解码，不应据此认为已验证 MTP 推测解码。**

### 5.3 参数

| 参数 | Python 工具默认值 | 说明 |
| --- | --- | --- |
| `--model` | `/mnt/share/DeepSeek-V4-Flash-Bf16` | 源模型目录；建议始终显式传入 `"$SOURCE_MODEL"`。 |
| `--logs` | `/mnt/share/m00955517/project/scripts/logs/topk_ids_by_layer` | 已合并日志目录；该默认值是历史路径，实际使用应显式指定。 |
| `--output` | 无 | 裁剪时必填。必须为新目录或已有空目录，且不能等于源模型目录或位于源模型目录内部。 |
| `--top-k` | `8` | 后续非 hash 层保留的专家数。**`03_prune_model.sh` 会显式传入 `TOP_N`，其 shell 默认值为 32，与此 Python 默认值不同。** |
| `--workers` | `8` | 统计各层频次的 CPU 子进程数，必须为正数；不是 NPU 数，也不是权重写出的并行分片数。 |
| `--layers` | `43` | 期望模型层数，必须与模型配置一致。 |
| `--ranks` | `16` | 每层期望日志 rank 数，必须为正数且与采集一致。 |
| `--experts` | `256` | 期望原路由专家数，必须与配置中的 `n_routed_experts` 一致。 |
| `--hash-layers` | `3` | 期望 hash 层数，必须与配置中的 `num_hash_layers` 一致。 |
| `--self-test` | 不启用 | 仅运行内置小样例自检，成功后退出，不裁剪模型。 |
| `-h` / `--help` | — | 打印帮助并退出。 |

### 5.4 使用方法

先运行自检：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 "$UTIL_DIR/rebuild_top8.py" --self-test
```

自检验证 Top n 选择、同频排序、专家重编号、hash 层保持、gate bias 对应关系、MTP 权重保留、日志计数、坏日志拒绝和层覆盖等小样例。它使用临时目录，不读取真实模型，也不验证真实模型的加载、推理或准确率。

接着使用上一节得到的合并日志裁剪 Top32：

```bash
TOP_N=32
OUTPUT_MODEL="$RUN_DIR/model-top${TOP_N}"

TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 "$UTIL_DIR/rebuild_top8.py" \
  --model "$SOURCE_MODEL" \
  --logs "$MERGED_LOG_DIR" \
  --output "$OUTPUT_MODEL" \
  --top-k "$TOP_N" \
  --workers 8 \
  --layers 43 \
  --ranks 16 \
  --experts 256 \
  --hash-layers 3

python3 "$UTIL_DIR/check_pruning_artifacts.py" model \
  --model "$OUTPUT_MODEL" \
  --top-k "$TOP_N"
```

`TORCH_DEVICE_BACKEND_AUTOLOAD=0` 仅对对应命令生效，用于避免 PyTorch 自动加载设备后端；该重建过程在 CPU 上读取、切片和写出权重，不启动模型推理。需要 NumPy、PyTorch 和 safetensors；应为原模型、输出模型及日志留足磁盘空间，并为单分片加载与重写提供足够内存。

通过项目配套脚本调用时，可使用：

```bash
TOP_N=32 OUTPUT_MODEL="$RUN_DIR/model-top32" \
  bash "$PROJECT_ROOT/script/03_prune_model.sh"
```

该 shell 会先检查生成结果覆盖，再合并日志、执行自检、裁剪和产物检查。它默认按 43 层、256 专家、3 个 hash 层工作；`NPU_COUNT` 用于传入日志 rank 数，覆盖默认值时应与采集阶段保持一致。

### 5.5 输出文件与状态

| 产物 | 内容 |
| --- | --- |
| `*.safetensors` | 保留的专家、切片后的 gate 及其余保留权重；按源索引分片组织重写。 |
| `config.json` | 全局 `n_routed_experts` 更新为 n；另写入 `num_experts_per_layer`，例如 `[256,256,256,32,...,32]`。每 token 激活数等未被该工具调整。 |
| `model.safetensors.index.json` | 更新后的 tensor→分片映射，重新计算 tensor 字节总量 `metadata.total_size`。 |
| `pruning_manifest.json` | 源配置和索引的 SHA256、校准日志及其 SHA256/字节数、逐层频次与频次排名、实际保留的原专家 ID、选择和 MTP 策略、已写分片、完成状态等。保留 ID 的升序下标就是该层的新专家 ID。 |
| tokenizer、模板及其他资源 | 复制源目录中的非权重资源，跳过 `.git`、`.cache`、`__pycache__` 和原配置、原索引等。 |

`pruning_manifest.json` 开始写出时的状态为 `building`；只有分片、配置和索引全部完成后才更新为 `complete`。中断或异常时可能保留部分目录，工具不提供从中间分片继续重建的接口，也不会覆盖非空输出目录；应先检查失败原因，再使用新的输出路径重新执行。

### 5.6 统计和验证边界

- 计数单位是**日志中的一次专家 ID 出现**，不是样例数，也不自动等于去重后的真实 token 数。一个 token 选择 6 个专家时，完整日志中相应有 6 次专家 ID 观测。
- 工具对全部 rank 求和，不推断或消除 TP 等并行机制可能造成的重复观测。历史采集日志中的重复也不会被去除。
- 日志中记录为 `0` 的 ID 一律计为专家 0；工具没有 padding 掩码，不能区分真实专家 0 与其他机制写入的零值。不能因为零值看起来可疑就擅自删除，否则会改变既定统计口径。
- 拒绝缺层/缺 rank、无有效观测、越界 ID、非数字字节、空 ID 字段、将一个整数用空格拆开的记录等；还会检查读取期间日志大小和修改时间是否变化。日志应已停止写入。
- 重建时检查原专家张量是否齐全、gate 形状、重编号后键名是否重复、输出 tensor 集合是否与裁剪计划一致。这些检查和后续 `check_pruning_artifacts.py model` 是结构检查，不代替真实加载与生成，也不证明准确率或训练能力保留。
- 写入逐层专家数不会自动使任意推理或训练后端支持该布局。后端仍需支持前三层 256、后续层 n 的异构专家结构，并正确加载 gate bias；完成后的模型应继续按项目测试阶段进行验证。

## 6 常见问题与结果判读

| 现象或问题 | 应如何处理 |
| --- | --- |
| 只是想采集前 100 题 | 保留完整 Parquet，生成时用 `'+data.selection=0:100'`；之后 `generation --selection '0:100'`。通过 `03` 裁剪时同时设置 `COLLECTION_SELECTION='0:100'`。 |
| 同一个结果文件追加了多批选择 | 生成器跳过已保存 ID；评测会评分文件中的全部完整记录，不能把最后一批选择当作评测分母。 |
| 重写了数据集，续跑提示指纹不一致 | 文件身份已变化。确认使用正确的数据集与对应结果；不要手动补改 SHA256 来绕过检查。 |
| 合并日志报告缺层或缺 rank | 核对路由 hook 的日志命名、实际 rank 范围及归档目录；不能只把 `--ranks` 改小来掩盖采集缺失。 |
| 更换了 `TOPK_SAVE_PATH` 的目录名 | 合并工具只搜索与当前目录同名的 `previous_capture` 归档，不会自动关联原名字的历史。 |
| 裁剪输出已有文件 | `rebuild_top8.py` 不覆盖非空目录，也不从部分产物继续；确认旧目录的用途后，指定新的输出目录。 |
| `model` 检查通过，是否能直接认定裁剪成功 | 仅能认定该检查覆盖的外部结构条件通过；还应执行真实模型加载、相同条件下的生成与评分，训练验证则需要实际训练。 |
| 想更换模型架构或裁剪 MTP | 当前脚本针对特定 DeepSeek-V4 布局；不能只改 `--layers` 或 `--experts` 就视为已完成其他架构适配。 |

本文编写时核对的源码 SHA256 如下，便于识别后续代码是否发生变化。可以在 `util` 目录执行 `sha256sum check_pruning_artifacts.py main_generation_server.py main_eval.py merge_topk_logs.py rebuild_top8.py` 对照。

| 源码文件 | SHA256 |
| --- | --- |
| `check_pruning_artifacts.py` | `5a7c14c81b4a4d0c3f2bc40acc9218eedc67ae37e5915a554e9788358195bfeb` |
| `main_generation_server.py` | `8ed66b65737d8eb0288abcce48b2cc2331ac5bd3d56bafb929ae8c780299198f` |
| `main_eval.py` | `1ce360ce1343828166e0300dc78a8c7e0acafd714739be16288d4c82f915462c` |
| `merge_topk_logs.py` | `93eda41683b83f18eb0d73a2e5a5b7fa41593183ca86b6070297032f66d7e16e` |
| `rebuild_top8.py` | `280eafc5077af3e02afb6fd2aab662020ced0020da35fa34be5eb302286fa4a7` |
