# small_for_large/script 脚本使用与命令讲解

本文依据服务器 `80.5.25.130` 上 `/mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large/script` 的本次文件快照编写。每个实际脚本独立成章，每章只有“用法”和“命令讲解”两部分；后者完整保留该脚本的实质命令，按原有语义段落拆分代码块并补充中文注释。现有 README 保留，本文是新增说明。历史 `.bak_concurrency` 文件也单独讲解，推荐运行入口仍是 00—04 的当前文件。

顺序为 00 配置共享路径 → 01 准备数据 → 02 采集原模型回答和原生路由 → 03 统计及重建 → 04 测试裁剪模型。00 通常由 01—04 自动 source。01 产生 train/test Parquet；02 和 04 当前都固定读取 train.parquet。03 的默认目标是 Top16；测试结果反映当前 train 条件，不能当作独立 test split 分数。

示例用于说明调用方式，不表示本次已运行原脚本。全部示例在 Linux Bash 和具备对应依赖的 Ascend 环境中执行；文档编写没有启动模型、下载模型或运行这条采集／裁剪流程。`/absolute/path/to/...` 为需要替换的示例路径，项目路径则为本次服务器实际路径。单机默认使用 16 个可见逻辑设备、TP2／DP8／PP1，EP 覆盖 TP×DP=16 个设备；EP 不再额外乘入设备总数。具体可用性须由当前环境验证。

Bash 中 `${变量:-默认值}` 保留外层非空值，`${变量:?提示}` 要求非空；`export` 使子进程可继承；`source` 在当前 Shell 加载；数组用 `"${数组[@]}"` 展开，避免路径被空格拆开；行末 `\` 连接下一物理行。本文把中文解释放在完整续行命令前，避免在 `\` 后添加字符破坏命令。示例中的不同方案通常是互相独立的选择，不要求逐个顺序运行。

`--selection` 选择完整输入的 Python 行位置，结果 `id` 取被选行的 `extra_info.index`，两者不要混用。02／03 用 `COLLECTION_SELECTION`；04 用 `PRUNE_TEST_SELECTION`。02 额外导入断点用 `RESUME_PATH`；04 用 `PRUNE_TEST_RESUME_PATH`。已有目标结果本身支持自动续跑，数据文件字节、模型身份、采样与 thinking 模式必须兼容；不要为续跑重跑会覆盖 Parquet 的 01。

目录内现有 Markdown 是既有说明文档，不作为可执行脚本章节；本次范围为五个当前 `.sh` 和一个历史 Bash 备份。

## 00_config.sh：共享路径与必填环境变量

它是其余四个阶段共同加载的配置入口。只声明路径，不创建目录、不处理数据、不启动模型。PROJECT_ROOT 与 UTIL_DIR 始终按脚本自身位置重算；SOURCE_MODEL 与 RUN_DIR 必须非空，DATA_DIR 可覆盖。

### 1. 用法

**用法一：在父 Shell 中设置必填变量，再加载共享配置。** 以下路径中的 `/absolute/path/to/...` 都是需要替换的示例路径。`SOURCE_MODEL` 应指向已有、适合本流程的本地 BF16 模型；不由脚本下载。

```bash
# 进入服务器上的项目根目录；后续命令均以 Bash 执行。
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large

# 必填：源模型目录与本次运行的产物目录。
export SOURCE_MODEL="/absolute/path/to/DeepSeek-V4-Flash-Bf16"
export RUN_DIR="/absolute/path/to/new_pruning_run"

# source 在当前 Shell 中执行配置，后续命令才能直接使用这些变量。
source script/00_config.sh

# 查看实际推导的路径；这只是显示值，不会创建目录。
printf 'PROJECT_ROOT=%s\nUTIL_DIR=%s\nDATA_DIR=%s\n' "$PROJECT_ROOT" "$UTIL_DIR" "$DATA_DIR"
```

**用法二：复用已有 Parquet 数据，或用绝对路径从任意目录加载。** `DATA_DIR` 必须是包含 `train.parquet`、`test.parquet` 的目录；复用既有数据时跳过 01。`PROJECT_ROOT`、`UTIL_DIR` 的外层预设值不会覆盖配置中的重新计算。

```bash
# 复用已有数据目录；原始 Parquet 字节应与续跑 checkpoint 一致。
export DATA_DIR="/absolute/path/to/existing_gsm8k_parquet"
source /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large/script/00_config.sh

# 也可以仅给某次阶段调用指定参数，不污染后续父 Shell 环境。
# 本例只展示形式；RUN_DIR 与 SOURCE_MODEL 仍必须已正确导出。
DATA_DIR="/absolute/path/to/existing_gsm8k_parquet" bash "$PROJECT_ROOT/script/02_collect_experts.sh"
```

**用法三：把覆盖值导出给多个阶段。** `bash script/02...` 会创建子 Shell，其内部 `export` 不会回写父 Shell；同一套采集子集、模型输出等应在父 Shell 中统一导出。

```bash
# 02 与 03 必须使用同一份采集结果和同一子集定义。
export COLLECTION_SELECTION=":100"
export COLLECTION_RESULTS="$RUN_DIR/train_first100.jsonl"

# 03 与 04 必须指向同一个裁剪目标。
export TOP_N=16
export OUTPUT_MODEL="$RUN_DIR/model-top16"

# 00 只检查必要路径变量非空，不会自动创建这些目录。
source script/00_config.sh
```

单独运行 `bash script/00_config.sh` 只能在该子进程里设置变量；需要让当前 Shell 取得 `PROJECT_ROOT` 等值时使用 `source`。单次命令前的 `VAR=值 bash ...` 与 `export VAR=值` 的作用范围不同，前者仅影响该次子进程及其后代。

### 2. 命令讲解

以下各代码块按源文件原顺序排列，包含全部实质命令；中文注释是本文补充。完整续行命令内部不插入解释行，以保持 Bash 语法。

**1）共享路径、必填变量与默认数据目录**

```bash
#!/usr/bin/env bash
# Shebang：直接执行文件时，通过当前 PATH 中的 env 寻找并使用 Bash。通过 source 加载时，这一行仅作为注释。
# 本文件集中设置共享路径，采集、裁剪和测试等阶段参数由 01—04 各自设置。
# Shared paths only; stage settings live in scripts 01-04.
# 运行任何阶段前，调用者必须先 export SOURCE_MODEL=... 和 export RUN_DIR=...。仅给普通 Shell 变量赋值而不导出，子脚本无法继承。
# Export SOURCE_MODEL and RUN_DIR in the calling shell before running a stage.
# 可在外层指定采用默认值机制的共享设置，例如 DATA_DIR。下面的 PROJECT_ROOT、UTIL_DIR 则会按脚本位置重新计算。
# Other shared settings may be overridden in the calling shell.
# ${BASH_SOURCE[0]} 是当前被执行或加载的 00_config.sh 路径；dirname 取其所在的 script 目录，再拼接 /.. 指向项目目录。
# cd -- 进入该目录，成功后 && pwd 输出绝对路径，外层 $() 捕获输出并赋给 PROJECT_ROOT，export 将其导出。两个 -- 用于结束选项解析。
# cd 在命令替换的子 Shell 内执行，不改变调用者的工作目录；该行会覆盖外层同名变量。
export PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# 将项目内 util 目录作为 Python 工具目录并导出；会覆盖外层同名 UTIL_DIR。
export UTIL_DIR="$PROJECT_ROOT/util"
# SOURCE_MODEL 为源模型目录，必须在调用者环境中设置且非空；${变量:?消息} 在未设置或为空时打印该消息，并使此处的非交互 Bash 退出。没有默认模型路径。已设置时保留其值并导出。
export SOURCE_MODEL="${SOURCE_MODEL:?Please export SOURCE_MODEL to the source model directory}"
# RUN_DIR 为本次流程的输出根目录，必须设置且非空；检查机制与上一行相同。该行仅设置变量，不创建目录。
export RUN_DIR="${RUN_DIR:?Please export RUN_DIR to the run output directory}"
# 若外层 DATA_DIR 已设置且非空，则保留其值；否则默认使用 $RUN_DIR/data。:- 同时处理“未设置”和“空字符串”，最后将结果导出。
export DATA_DIR="${DATA_DIR:-$RUN_DIR/data}"
```

## 01_prepare_gsm8k.sh：准备、校验并记录 GSM8K 数据

把 GSM8K 原始数据转换为本流程使用的 Parquet，随后检查数据结构和 prompt token 预算，并记录两份文件的 SHA256。每次运行都重新预处理并覆盖目标中的同名 train/test Parquet；它不是“仅当缺文件才准备”的增量脚本。

### 1. 用法

**用法一：按默认来源生成标准数据。** 必须先按上一章导出 `SOURCE_MODEL`、`RUN_DIR`。未给自定义原始来源时，`gsm8k.py` 调用 `datasets.load_dataset("openai/gsm8k", "main")`，可利用已配置的 datasets 缓存，也可能访问网络。

```bash
# 默认 DATA_DIR 为 RUN_DIR/data；默认 PROMPT_LENGTH 为 512 个 token。
bash script/01_prepare_gsm8k.sh

# 输出：DATA_DIR/train.parquet、DATA_DIR/test.parquet。
# 输出：RUN_DIR/data.sha256，记录完整文件的字节哈希。
```

**用法二：通过位置参数或环境变量指定原始数据来源。** 来源必须能被 `datasets.load_dataset(来源, "main")` 加载，具有 train/test split 及 question/answer 字段；这里不是任意 Parquet 路径接口。非空位置参数优先于环境变量。

```bash
# 位置参数指定 datasets 可加载的本地原始数据来源。
bash script/01_prepare_gsm8k.sh "/absolute/path/to/raw_gsm8k_dataset"

# 或者仅通过环境变量指定；本次调用生效。
GSM8K_DATASET_PATH="/absolute/path/to/raw_gsm8k_dataset" \
  bash script/01_prepare_gsm8k.sh

# 同时指定时，非空位置参数覆盖环境变量。
GSM8K_DATASET_PATH="/absolute/path/to/raw_source_A" \
  bash script/01_prepare_gsm8k.sh "/absolute/path/to/raw_source_B"
```

**用法三：为一次新的数据准备选择独立输出目录和 token 上限。** 自定义原始来源并不改变标准行数检查：当前检查器仍要求 train 7473 行、test 1319 行。已有采集或测试 checkpoint 时不要为了续跑重新生成同名输入；即使内容看起来相同，重新序列化也可能改变 SHA256。

```bash
# 为新的准备任务使用独立数据目录；1024 是新的校验预算示例。
DATA_DIR="$RUN_DIR/data_new" PROMPT_LENGTH=1024 \
  bash script/01_prepare_gsm8k.sh "/absolute/path/to/raw_gsm8k_dataset"

# 如果这些数据将供后续阶段使用，应在父 Shell 中明确导出目录。
export DATA_DIR="$RUN_DIR/data_new"

# 如需同时提高 02/04 的总上下文长度，要另行设置它们的预算；
# 01 的 PROMPT_LENGTH 仅检查当前数据，不自动改变其他阶段的默认值。
```

输出每行的结果来源字段为 `data_source`，消息列表放在 `prompt`，标准答案放在 `reward_model.ground_truth`，原始样例编号放在 `extra_info.index`。预处理仍会在问题后附加文字 `Let's think step by step ... ####`；02/04 的 `--disable-thinking` 关闭的是 chat 模板的专门 thinking 模式，不会删除这段提示文字。数据检查使用 HF tokenizer/chat template 计算长度；不能把它直接视为运行中 vLLM 架构专用编码器的实测 token 数。

### 2. 命令讲解

以下各代码块按源文件原顺序排列，包含全部实质命令；中文注释是本文补充。完整续行命令内部不插入解释行，以保持 Bash 语法。

**1）解释器、错误处理与公共配置**

```bash
#!/usr/bin/env bash
# 指定使用 Bash 执行脚本。通过 bash 文件名 运行时，由调用命令中的 Bash 解释文件。
# 启用严格错误处理：-e 通常在未处理的失败命令后退出；-u 在展开未设置变量时报错；pipefail 让管道返回最右侧失败命令的状态，避免成功的 tee 掩盖上游失败。
# if 条件等语境存在 Bash 的例外。
set -euo pipefail
# 按当前脚本所在目录加载 00_config.sh，在当前 Shell 中取得共享路径，并要求 SOURCE_MODEL、RUN_DIR 已设置且非空。双引号保留路径中的空格。
source "$(dirname -- "${BASH_SOURCE[0]}")/00_config.sh"
```

**2）数据校验的提示长度预算**

```bash
# 下面的提示 token 预算只用于当前数据准备阶段的校验，采集和测试阶段仍有各自的设置。
# Token budget used only by the dataset validation in this stage.
# 保留外层非空的 PROMPT_LENGTH，否则默认 512；限制源模型聊天模板编码后的输入 token 数，不是字符数。
export PROMPT_LENGTH="${PROMPT_LENGTH:-512}"
```

**3）原始数据来源优先级与参数数量检查**

```bash
# 新增可选原始数据来源，可从第一个位置参数或环境变量读取；非空位置参数优先。
# Optional raw dataset source: positional argument overrides the environment.
# 检查调用脚本时提供的位置参数数量；$# 是参数个数，-gt 1 表示大于 1。只允许传入零个或一个原始数据来源。
if [[ $# -gt 1 ]]; then
# 把用法提示输出到标准错误。${BASH_SOURCE[0]} 展开为脚本路径；方括号表示该参数可省略，不是要输入的字符。
  echo "Usage: bash ${BASH_SOURCE[0]} [GSM8K_DATASET_PATH]" >&2
# 以状态码 2 退出，表示调用参数数量有误，不继续检查、下载或处理数据。
  exit 2
# 结束参数数量检查的条件分支。
fi
# 将最终原始数据来源导出为 GSM8K_DATASET_PATH。${1:-...} 优先使用非空的第一个位置参数；否则取环境变量的非空值；两者均未设置或为空时得到空字符串，后面沿用官方源。
# 未提供 $1 时也不会因 -u 报错。
export GSM8K_DATASET_PATH="${1:-${GSM8K_DATASET_PATH:-}}"
```

**4）源模型和工具存在性检查、目录准备**

```bash
# 检查源模型目录中存在普通文件 config.json。这里只检查文件类型，不解析内容；失败时停止脚本。
test -f "$SOURCE_MODEL/config.json"
# 检查 safetensors 权重索引文件存在，尚不验证索引内容或所有权重分片是否完整。
test -f "$SOURCE_MODEL/model.safetensors.index.json"
# 检查项目内已有的 GSM8K 下载、预处理 Python 文件存在，不重新下载或改写该文件。
test -f "$UTIL_DIR/gsm8k.py"
# 创建运行目录和数据目录；-p 可创建缺少的父目录，目录已存在时不报错，也不会清空内容。
mkdir -p "$RUN_DIR" "$DATA_DIR"
```

**5）构造预处理参数并生成两份 Parquet**

```bash
# 每次都预处理当前选定的原始来源，并覆盖目标目录中的同名 Parquet。
# Always preprocess the selected source and overwrite existing Parquet files.
# 创建 Bash 参数数组 preprocess_args，初始包含 --local_save_dir 和目标目录两个独立参数。数组保留目录中的空格，避免拼接成命令字符串。
preprocess_args=(--local_save_dir "$DATA_DIR")
# 检查原始数据来源是否非空；有自定义来源时才追加输入参数，为空时保留官方默认来源。
if [[ -n "$GSM8K_DATASET_PATH" ]]; then
# 向参数数组追加 --local_dataset_path 及来源地址。
# 官方脚本将执行 datasets.load_dataset(来源, "main")，因此来源必须能按该调用加载，而不是任意文件链接。
  preprocess_args+=(--local_dataset_path "$GSM8K_DATASET_PATH")
# 结束自定义原始数据来源参数的追加判断。
fi
# 运行项目内官方 gsm8k.py，"${preprocess_args[@]}" 把数组各元素作为独立参数传给 Python。未指定来源时加载 openai/gsm8k 的 main 配置；
# 指定时改用该来源。每次执行都会重新读取原始数据、预处理并写入 $DATA_DIR/train.parquet、$DATA_DIR/test.parquet，覆盖已有同名文件。
# 处理会读取 question、answer，追加推理及 #### 答案提示、提取数值答案，输出 prompt、reward_model、extra_info 等字段；
# 为每个 split 依次生成 extra_info.index，不新增输入顶层 id；后续生成器复用该 index 作为结果顶层 ID。
python3 "$UTIL_DIR/gsm8k.py" "${preprocess_args[@]}"
```

**6）校验数据并保存完整文件 SHA256**

```bash
# 调用产物检查器的 dataset 子命令；行尾反斜杠将后面的物理行连接到同一条命令。检查失败返回非零并停止脚本。
# --data-dir 指定两份输出 Parquet 所在目录；--model 指定加载 tokenizer 和聊天模板的源模型目录。
# 检查器使用 AutoTokenizer.from_pretrained(..., trust_remote_code=True)。
# 设置正整数 prompt token 上限。当前仍要求 train 为 7473 行、test 为 1319 行；
# 每行 prompt 为非空消息列表，消息含非空字符串 role 和字符串 content。
# 用 apply_chat_template(..., tokenize=True, add_generation_prompt=True) 逐条计数并检查预算。自定义来源不会放宽这些要求。
python3 "$UTIL_DIR/check_pruning_artifacts.py" dataset \
  --data-dir "$DATA_DIR" --model "$SOURCE_MODEL" \
  --max-prompt-tokens "$PROMPT_LENGTH"
# 计算完整 train/test Parquet 原始文件字节的 SHA256，输出“哈希值 文件路径”。哈希涵盖整份文件，不仅是后续选中的题目；行尾反斜杠连接下一行的管道。
# 将校验值同时显示并写入 $RUN_DIR/data.sha256。未加 -a，会覆盖同名清单文件，但不改写 Parquet。该清单供人工核对，生成入口会自行重算完整输入文件的 SHA256。
sha256sum "$DATA_DIR/train.parquet" "$DATA_DIR/test.parquet" \
  | tee "$RUN_DIR/data.sha256"
```

## 02_collect_experts.sh：采集原模型回答与原生专家路由

从完整 train.parquet 选择样例，由 Python 入口校验数据／断点，按需启动和托管原模型 vLLM HTTP 服务，保存回答及原生路由，随后离线检查并评分。默认关闭 thinking，客户端最大在途请求为 1024，默认 TP2×DP8×PP1 使用 16 个可见逻辑设备。

### 1. 用法

**用法一：全量采集，或从同一路径自动续跑。** `null` 表示完整输入的所有行；目标 JSONL 已存在时先验证身份与路由，再跳过已提交 ID，不会覆盖已完成记录。无需额外设置 `RESUME_PATH` 才能续跑同一个结果文件。

```bash
# 全量采集；默认输入为 DATA_DIR/train.parquet。
export COLLECTION_SELECTION="null"
export COLLECTION_RESULTS="$RUN_DIR/train_responses.jsonl"
export ROUTES_DIR="$RUN_DIR/routed_experts"
bash script/02_collect_experts.sh

# 任务曾中断时，保留原 Parquet、结果 JSONL 和被引用的路由文件，
# 使用相同的模型路径、采样参数、thinking 模式与输出路径再执行。
bash script/02_collect_experts.sh
```

**用法二：按完整输入的 Python 行位置选择子集。** 下面各条是互相独立的用法示例，实际选择一种；生产运行应给不同实验使用对应输出路径。选择值不是结果 ID；在完整输入上先选择，再按已完成 ID 排除。

```bash
# 前 100 行：切片右边界 100 不包含。
COLLECTION_SELECTION=":100" bash script/02_collect_experts.sh

# 第 5 行：位置从 0 起算，4 对应第五行。
COLLECTION_SELECTION="4" bash script/02_collect_experts.sh

# 按给定顺序选择位置 2、0、5；并发完成后 JSONL 行序可以变化。
COLLECTION_SELECTION="[2,0,5]" bash script/02_collect_experts.sh

# 最后一行；支持 Python 负位置。
COLLECTION_SELECTION="-1" bash script/02_collect_experts.sh

# 每隔一行选择前 10 行中的位置 0、2、4、6、8。
COLLECTION_SELECTION="0:10:2" bash script/02_collect_experts.sh

# 倒序选择全文件；不会改写原 Parquet。
COLLECTION_SELECTION="::-1" bash script/02_collect_experts.sh
```

**用法三：导入另一份兼容 checkpoint 后继续采集。** 02 使用 `RESUME_PATH`，不是 04 的 `PRUNE_TEST_RESUME_PATH`。导入保留全部合法完成记录，包含当前 selection 之外的记录；采集恢复还要求其绝对路由引用仍可读且校验通过。

```bash
# 完整数据 SHA256、模型身份、prompt、采样参数和 thinking 元数据须兼容。
export RESUME_PATH="/absolute/path/to/previous_collection.jsonl"

# 使用新的目标结果；未完成的选中行会继续生成。
export COLLECTION_RESULTS="$RUN_DIR/collection_imported.jsonl"
export COLLECTION_SELECTION=":100"
bash script/02_collect_experts.sh

# 取消额外导入；目标 COLLECTION_RESULTS 自身仍支持自动续跑。
unset RESUME_PATH
```

**用法四：调整客户端并发、设备拓扑、长度或服务超时。** `REQUEST_CONCURRENCY` 是 HTTP 窗口，`MAX_NUM_SEQS` 是 vLLM 调度上限，`DP_SIZE` 是模型服务的并行配置。它们不能互相等同。长度／采样变化应使用新的结果位置，不能把不兼容记录混入同一 checkpoint。

```bash
# 严格串行请求，便于观察单题行为；不改变 DP/TP 拓扑。
REQUEST_CONCURRENCY=1 bash script/02_collect_experts.sh

# 并发 32 的显式覆盖示例；仍运行当前主脚本。
REQUEST_CONCURRENCY=32 bash script/02_collect_experts.sh

# 更长回答预算的独立实验；示例上下文 512+1024=1536。
# 这是单次调用的覆盖，不会写回父 Shell。
RESPONSE_LENGTH=1024 MAX_MODEL_LEN=1536 MAX_NUM_BATCHED_TOKENS=1536 \
  COLLECTION_RESULTS="$RUN_DIR/train_long_responses.jsonl" \
  ROUTES_DIR="$RUN_DIR/routed_experts_long" \
  bash script/02_collect_experts.sh

# 服务端口或启动等待可按当前可用资源覆盖。
VLLM_PORT=8010 VLLM_ENGINE_READY_TIMEOUT_S=2400 SERVER_START_TIMEOUT=3000 \
  bash script/02_collect_experts.sh

# 仅在明确具备对应设备与后端支持时改变拓扑。
# NPU_COUNT 必须等于 TP_SIZE×DP_SIZE×PP_SIZE，并匹配可见设备数。
NPU_COUNT=8 TP_SIZE=2 DP_SIZE=4 PP_SIZE=1 \
  ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  COLLECTION_RESULTS="$RUN_DIR/train_ep8.jsonl" ROUTES_DIR="$RUN_DIR/routes_ep8" \
  bash script/02_collect_experts.sh
```

对完整输入 `extra_info.index=[10,3,42]`，`COLLECTION_SELECTION="[2,0]"` 选中结果 ID `[42,10]`；若 ID42 已提交，则只生成 ID10。显式位置越界、归一化后重复位置及切片 step=0 会报错。切片遵循 Python 边界裁切；空 selection 或全完成不会启动模型服务，但 03 的频次统计不接受空集合。

服务端口默认 8000；Python 不接管已有服务，端口被占用会失败。`VLLM_ENGINE_READY_TIMEOUT_S=1800` 是传给 vLLM 的内部等待，`SERVER_START_TIMEOUT=2400` 是 Python 外层等 HTTP 就绪的期限。结果先以不可变 gzip 文件保存 HTTP 响应／路由，再提交 JSONL 引用；采集不再读取旧 rank TXT 日志。`--require-routes` 会检查路由文件、形状和专家 ID；这些检查不能单独证明 token 与路由行的对应正确，也不能替代 NPU 实测。

默认模型几何为 43 层、原始每层 256 专家、每 token 6 专家、前三层 hash。它是当前校验与重建契约，不是能自动适配任意 MoE 的通用参数。02 固定 `VLLM_USE_V2_MODEL_RUNNER=1`，显式传 `--disable-thinking`；没有用于打开 thinking 的阶段环境变量。要改变该模式需修改调用或使用 Python CLI，同时给相关实验使用独立产物。最后的 `main_eval.py` 对整个目标 JSONL 评分，实际评分 count 可能大于本次 selection 的数量。

### 2. 命令讲解

以下各代码块按源文件原顺序排列，包含全部实质命令；中文注释是本文补充。完整续行命令内部不插入解释行，以保持 Bash 语法。

**1）解释器、严格错误处理与共享路径**

```bash
#!/usr/bin/env bash
# 直接执行时通过 PATH 寻找 Bash；显式 bash 调用时由该解释器执行。
# 开启严格错误处理和管道失败传播，避免 tee 掩盖 Python 错误。
set -euo pipefail
# 加载共用路径并检查 SOURCE_MODEL、RUN_DIR 必填。
source "$(dirname -- "${BASH_SOURCE[0]}")/00_config.sh"
```

**2）原生路由开关、采集结果、选择和恢复入口**

```bash
# 通过 HTTP 原生返回路由，替代原先在前向中打补丁写文本的方式。
# Native HTTP routes replace the old patched forward-pass text logger.
# 固定启用当前镜像原生路由采集所要求的 V2 Model Runner；Python 与其启动的 vLLM 子进程继承该环境变量。
export VLLM_USE_V2_MODEL_RUNNER=1
# 设置增量结果 JSONL 路径，默认 RUN_DIR/train_responses.jsonl；相同路径重跑按已完成 ID 续跑；非空外层值优先。
export COLLECTION_RESULTS="${COLLECTION_RESULTS:-$RUN_DIR/train_responses.jsonl}"
# 设置完整 train 文件的 Python 行位置选择，可用整数、位置列表或切片，支持负索引；null 为全量并保留输入顺序；需在 02/03 使用同一值；非空外层值优先。
export COLLECTION_SELECTION="${COLLECTION_SELECTION:-null}"
# 设置可选导入其他已有结果文件，null 表示不额外导入；非空外层值优先。
export RESUME_PATH="${RESUME_PATH:-null}"
# 设置逐题原始 HTTP 路由响应 gzip 目录，默认 RUN_DIR/routed_experts；非空外层值优先。
export ROUTES_DIR="${ROUTES_DIR:-$RUN_DIR/routed_experts}"
```

**3）并行拓扑、token、并发、内存及采样默认值**

```bash
# 本例启动一个使用 16 个设备的服务，内部拓扑为 TP2、DP8、EP16、PP1。
# This example uses one 16-device server with TP2 / DP8 / EP16 / PP1.
# 设置本次服务的逻辑 NPU 总数，默认 16，必须等于 TP×DP×PP 和可见设备数；非空外层值优先。
export NPU_COUNT="${NPU_COUNT:-16}"
# 设置每个推理实例的张量并行度，默认 2；非空外层值优先。
export TP_SIZE="${TP_SIZE:-2}"
# 设置数据并行推理实例数，默认 8，即 8 个 TP2 推理实例；非空外层值优先。
export DP_SIZE="${DP_SIZE:-8}"
# 设置流水线并行度，限定为 1；非空外层值优先。
export PP_SIZE="${PP_SIZE:-1}"
# 设置提示 token 预算，默认 512，与回答预算一起决定总长度；非空外层值优先。
export PROMPT_LENGTH="${PROMPT_LENGTH:-512}"
# 设置每题最大生成 token 数，默认 512；非空外层值优先。
export RESPONSE_LENGTH="${RESPONSE_LENGTH:-512}"
# 设置提示加回答的总 token 长度上限，默认两项预算之和；非空外层值优先。
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-$((PROMPT_LENGTH + RESPONSE_LENGTH))}"
# 设置引擎每次调度的 token 预算，默认 MAX_MODEL_LEN；非空外层值优先。
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-$MAX_MODEL_LEN}"
# 设置引擎并发序列上限，默认 48；客户端实际在途请求由 REQUEST_CONCURRENCY 控制，二者含义不同；非空外层值优先。
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-48}"
# 设置客户端最大在途 HTTP 请求数，默认 1024；非空外层值优先，设为 1 恢复严格串行。窗口包含生成中及等待单个写入者保存的响应，不会为全部样例一次创建任务。
export REQUEST_CONCURRENCY="${REQUEST_CONCURRENCY:-1024}"
# 设置 vLLM 设备内存利用率，默认 0.8；Ascend 后端沿用该参数名；非空外层值优先。
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"
# 设置当前进程可见的逻辑 NPU，默认 0 到 15；拓扑变化时应同步设置；非空外层值优先。
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
# 设置 torch-npu 内存分配策略，默认 expandable_segments:True；非空外层值优先。
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
# 设置本地服务端口，02 默认 8000、04 默认 8001；非空外层值优先。
export VLLM_PORT="${VLLM_PORT:-8000}"
# 设置 vLLM 内部等待引擎就绪的超时，默认 1800 秒；通过环境变量传给 Python 及其 vLLM 子进程；非空外层值优先。
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"
# 设置 Python 外层等待 HTTP 服务就绪的超时，默认 2400 秒；与 vLLM 内部引擎等待的 1800 秒超时分别生效；非空外层值优先。
export SERVER_START_TIMEOUT="${SERVER_START_TIMEOUT:-2400}"
# 设置 HTTP API 模型名，默认 pruning-model；与权重目录路径分开；非空外层值优先。
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-pruning-model}"
# 设置采样温度，默认 1.0；续跑应保持相同；非空外层值优先。
export TEMPERATURE="${TEMPERATURE:-1.0}"
# 设置 top-p 采样阈值，默认 1.0；续跑应保持相同；非空外层值优先。
export TOP_P="${TOP_P:-1.0}"
# 设置服务与请求种子，默认 0；不保证跨版本数值完全一致；非空外层值优先。
export SEED="${SEED:-0}"
```

**4）输入检查与时间戳**

```bash
# 检查所需输入文件存在；缺失时结束阶段。
test -f "$DATA_DIR/train.parquet"
# 检查所需输入文件存在；缺失时结束阶段。
test -f "$SOURCE_MODEL/config.json"
# 创建输出目录，已存在时保留内容。
mkdir -p "$RUN_DIR"
# 生成 UTC 时间戳和纳秒后缀，区分本次日志及默认频次目录。
stamp="$(date -u +%Y%m%dT%H%M%S_%N)"
```

**5）构造生成参数、按条件导入断点并托管服务**

```bash
# 服务由 Python 入口启动和清理，本阶段采集时自动开启 vLLM 原生路由返回。
# Python owns the server and enables native routed experts for this collection.
# 开始构造生成入口参数数组，分别传入服务启动和逐题生成参数，保持各个路径和值为独立参数。
generation_args=(
# 指定完整 Parquet，保留完整文件指纹，结果 ID 取所选行的 extra_info.index。
  --dataset "$DATA_DIR/train.parquet"
# 指定源模型路径，Python 用它启动 vLLM，并记录结果中的模型身份以校验续跑。
  --model "$SOURCE_MODEL"
# 设置 HTTP 请求/服务的模型名，二者必须一致。
  --served-model-name "$SERVED_MODEL_NAME"
# 传入本次托管服务的逻辑 NPU 总数；Python 要求它等于 TP×DP×PP，并与可见设备数一致。
  --npu-count "$NPU_COUNT"
# 传入张量并行度，默认每个推理实例使用 2 个设备。
  --tensor-parallel-size "$TP_SIZE"
# 传入数据并行度，默认 8 个 TP2 推理组；实际 HTTP 请求并发由 REQUEST_CONCURRENCY 控制。
  --data-parallel-size "$DP_SIZE"
# 传入流水线并行度；当前采集流程要求为 1。
  --pipeline-parallel-size "$PP_SIZE"
# 传入 Python 启动的本地 HTTP 服务端口；端口占用时失败，不接管已有服务。
  --server-port "$VLLM_PORT"
# 把本次托管 vLLM 服务的标准输出和错误写入独立服务日志，使用时间戳区分运行。
  --server-log "$RUN_DIR/vllm_collect_${stamp}.log"
# 传入服务最长就绪等待秒数；提前退出或超时均报错，并清理本次服务进程组。
  --server-start-timeout "$SERVER_START_TIMEOUT"
# 传入提示加回答的总 token 长度上限，默认 1024。
  --max-model-len "$MAX_MODEL_LEN"
# 传入 vLLM 每次调度的 token 预算，默认与 MAX_MODEL_LEN 相同。
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
# 传入 vLLM 引擎并发序列上限，默认 48；客户端请求并发由单独的 --request-concurrency 控制。
  --max-num-seqs "$MAX_NUM_SEQS"
# 将客户端有界请求并发传给生成器；CLI 自身默认 1，02 默认传入 1024。按选择顺序发起、按完成顺序逐题保存，与服务端调度上限和 DP 数不同。
  --request-concurrency "$REQUEST_CONCURRENCY"
# 传入 vLLM 设备内存利用率，默认 0.8；Ascend 后端沿用该参数名。
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
# 指定增量结果 JSONL；文件已存在时先严格校验，再跳过已有的原始样例 ID，不覆盖已完成记录。
  --output "$COLLECTION_RESULTS"
# 按 Python 行位置选择样例，支持负索引及切片；null 全选且保留输入顺序，列表按给定位置顺序，显式位置越界或归一化后重复行时报错；结果 ID 保留所选行的 index。
  --selection "$COLLECTION_SELECTION"
# 要求采集原生路由；Python 为托管服务加入 --enable-return-routed-experts，并严格校验每题响应中的路由后才提交结果。
  --capture-routed-experts
# 指定原始 HTTP 响应 gzip 保存目录。
  --routes-dir "$ROUTES_DIR"
# 显式关闭专门的 thinking 模式；请求发送 chat_template_kwargs.enable_thinking=false，并将模式写入结果元数据以检查续跑。
  --disable-thinking
# 设置采样温度，默认 1.0；续跑时须保持一致。
  --temperature "$TEMPERATURE"
# 传入 top-p 采样阈值。
  --top-p "$TOP_P"
# 限制每题最大输出 token 数，默认 512；不修改输入 Parquet。
  --max-tokens "$RESPONSE_LENGTH"
# 传入请求种子。
  --seed "$SEED"
# 指定原生路由校验契约：43 层、原始逻辑专家 ID 范围 0—255、每 token 返回 6 个专家、前三层为 hash 路由；其余层同时检查 top-k 专家不重复。
  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3
# 结束参数数组。
)
# 仅当 RESUME_PATH 非空且不为 null 时进入分支。
if [[ "$RESUME_PATH" != null && -n "$RESUME_PATH" ]]; then
# 追加已有结果文件路径；先校验身份和路由，随后导入并跳过已完成 ID。
  generation_args+=(--resume-path "$RESUME_PATH")
# 结束条件分支。
fi
# 运行生成入口：先校验数据和 checkpoint，按需启动并等待自有服务，按 selection 得到的输入行位置顺序发起 n=1 非流式请求，以有界窗口持续补位；
# 单个写入者按完成顺序先保存路由，再逐题 fsync 提交 JSONL 并更新进度。失败保留已提交结果，取消并等待在途任务，再清理自有服务。
# 合并标准错误与输出，同时显示并写日志；pipefail 保留客户端/评测失败。
python3 "$UTIL_DIR/main_generation_server.py" "${generation_args[@]}" \
  2>&1 | tee "$RUN_DIR/generation_${stamp}.log"
```

**6）检查所选结果与路由，然后评测整个结果文件**

```bash
# 离线检查刚保存的生成结果，不启动推理。
# 指定完整输入 Parquet 及对应 JSONL，用于核对数据集 SHA256、样例 ID 和结果覆盖范围。
# 要求选中 ID 全部已有结果；--require-routes 还会校验整个结果 JSONL 的全部记录（含 selection 外记录）的原生路由文件、哈希、形状和样例关联，缺失时失败。
python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \
  --dataset "$DATA_DIR/train.parquet" --results "$COLLECTION_RESULTS" \
  --selection "$COLLECTION_SELECTION" --require-routes
# 执行原有 verl GSM8K 规则评测，仍使用 Hydra 参数。
# 指定评分结果 JSONL，实际题数以成功保存记录为准。
# 新增 Hydra 逐题评分明细 JSONL 输出路径。
# 新增 Hydra 评分汇总 JSON 输出路径，包含实际 count、correct、accuracy 等。
# 合并标准错误与输出，同时显示并写日志；pipefail 保留客户端/评测失败。
python3 "$UTIL_DIR/main_eval.py" \
  data.path="$COLLECTION_RESULTS" \
  +data.details_path="$RUN_DIR/train_eval.details.jsonl" \
  +data.summary_path="$RUN_DIR/train_eval.summary.json" \
  2>&1 | tee "$RUN_DIR/train_eval_${stamp}.log"
```

## 03_prune_model.sh：汇总已提交路由并重建裁剪模型

校验采集 checkpoint，按所选已提交样例引用汇总专家频次，运行重建器 CPU 自检，再从已有源模型重写裁剪权重，最后检查模型结构。默认仅将后 40 个学习型层裁剪为 Top16，前三个 hash 层保留 256 专家。

### 1. 用法

**用法一：使用默认 Top16 输出。** 01/02 已完成，且 `COLLECTION_RESULTS`、`COLLECTION_SELECTION` 与采集时一致时运行。频次目录和模型目录必须是新位置；03 没有自动断点恢复重建功能。

```bash
# 读取默认 RUN_DIR/train_responses.jsonl，汇总全量选择并裁剪 Top16。
# 默认输出模型为 RUN_DIR/model-top16；输出目录必须尚不存在。
bash script/03_prune_model.sh

# 输出包含 frequencies_UTC时间戳/expert_frequencies.json、
# frequency_manifest.json 以及裁剪目录中的 pruning_manifest.json。
# 已有相同输出目录时，改用一个新 OUTPUT_MODEL，不要覆盖原产物。
```

**用法二：使用采集子集，并固定统计目录以便审阅。** 选择的是完整 Parquet 的行位置，汇总时会转为原始 ID；只统计 selection 中已提交的样例，每个 ID 一次，不扫描目录里的孤立路由。

```bash
# 将共用输入显式导出；这些值应与 02 的实际采集一致。
export COLLECTION_RESULTS="$RUN_DIR/train_first100.jsonl"
export COLLECTION_SELECTION=":100"

# 两个目录都使用本次全新的位置。
FREQUENCY_DIR="$RUN_DIR/frequencies_first100_top16" \
  OUTPUT_MODEL="$RUN_DIR/model-top16-first100" \
  bash script/03_prune_model.sh
```

**用法三：改变学习型层保留的专家数，并让 04 对准同一目标。** `TOP_N` 不是每个 token 的激活专家数；每 token 仍为 6。选择的 TopN 还应满足测试阶段的 EP 分片约束，例如默认 EP16 需要各层专家数能被 16 整除。

```bash
# 新的 Top32 方案；不覆盖已生成的 Top16。
export TOP_N=32
export OUTPUT_MODEL="$RUN_DIR/model-top32"
bash script/03_prune_model.sh

# 后续阶段通过父 Shell 中的同一组导出值测试这个模型。
bash script/04_test_pruned.sh

# 如果只想运行重建器的 CPU 自检，可直接调用工具；
# 这不汇总频次、不重建模型、不启动 NPU 推理。
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 util/rebuild_model.py --self-test
```

当前 `--workers 8` 是兼容保留参数；原生路由已在汇总阶段池化，它不表示“读取 8 个 rank”或“8 路并行写权重”。`TORCH_DEVICE_BACKEND_AUTOLOAD=0` 只影响紧随其后的 Python 命令，用于禁止设备后端自动加载，不修改权重 dtype。

重建不仅删除专家权重，还要用相同原始专家 ID 集合重排行为相关的 gate weight／bias，并保留 hash 层与 MTP 等非目标结构，写出配置、权重索引与裁剪清单。`pruning_manifest.json` 的 complete、模型结构检查通过均不能替代实际启动、推理正确性或任务得分验证；评测在 04。不能用缺失路由当作零频次继续裁剪。变更模型架构时，需同步适配脚本硬编码的 43／256／3 及相关 util 逻辑。

### 2. 命令讲解

以下各代码块按源文件原顺序排列，包含全部实质命令；中文注释是本文补充。完整续行命令内部不插入解释行，以保持 Bash 语法。

**1）解释器、严格错误处理与共享路径**

```bash
#!/usr/bin/env bash
# 直接执行时通过 PATH 寻找 Bash；显式 bash 调用时由该解释器执行。
# 开启严格错误处理和管道失败传播，避免 tee 掩盖 Python 错误。
set -euo pipefail
# 加载共用路径并检查 SOURCE_MODEL、RUN_DIR 必填。
source "$(dirname -- "${BASH_SOURCE[0]}")/00_config.sh"
```

**2）裁剪专家数、模型输出与采集输入**

```bash
# 若覆盖下面的裁剪目标，04 测试阶段也须传入相同目标。
# Match the pruning target in stage 04 when overriding these defaults.
# 设置学习型 MoE 层保留的专家数，默认 16；前三层 hash 专家全部保留；非空外层值优先。
export TOP_N="${TOP_N:-16}"
# 设置裁剪模型目录，默认 RUN_DIR/model-topN；03 与 04 应使用相同值；非空外层值优先。
export OUTPUT_MODEL="${OUTPUT_MODEL:-$RUN_DIR/model-top${TOP_N}}"
# 指定 02 已保存的结果 JSONL，必须与实际采集结果一致；本阶段只读取它，不生成或续跑回答。
export COLLECTION_RESULTS="${COLLECTION_RESULTS:-$RUN_DIR/train_responses.jsonl}"
# 设置完整 train 文件的 Python 行位置选择，可用整数、位置列表或切片，支持负索引；null 为全量并保留输入顺序；需在 02/03 使用同一值；非空外层值优先。
export COLLECTION_SELECTION="${COLLECTION_SELECTION:-null}"
```

**3）裁剪前再次检查完整选择与原生路由**

```bash
# 裁剪前再次检查采集产物，失败则不继续统计或写模型。
# 指定采集使用的完整 Parquet 及结果 JSONL，用于核对数据集身份和 extra_info.index ID。
# 要求所选 ID 全部完成；--require-routes 严格校验整个结果 JSONL 的全部记录（含 selection 外记录）的原生路由文件，不会把缺失路由当作零频次。
python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \
  --dataset "$DATA_DIR/train.parquet" --results "$COLLECTION_RESULTS" \
  --selection "$COLLECTION_SELECTION" --require-routes
```

**4）生成新频次目录并汇总所选已提交样例**

```bash
# 生成 UTC 时间戳和纳秒后缀，区分本次日志及默认频次目录。
stamp="$(date -u +%Y%m%dT%H%M%S_%N)"
# 设置新频次目录，可用 FREQUENCY_DIR 覆盖，默认按时间戳创建。
frequency_dir="${FREQUENCY_DIR:-$RUN_DIR/frequencies_${stamp}}"
# 只统计已提交且本次选中的样例，每个原始 ID 只计算一次。
# Only committed, selected sample IDs contribute, once per sample.
# 汇总选中且已提交的原生路由，每个样例一次；沿用旧文件名，但不再合并 rank 文本。
# 只统计该结果文件引用的已提交路由，将频次数组和带输入哈希的清单写入新的频次目录；不扫描孤立响应文件。
# 使用完整数据集校验 SHA256，并只对本次按行位置选中的 index ID 统计；空集合报错，不能用于裁剪；结果中已导入但本次未选中的 ID 不计入频次。
# 要求路由对应本例的 43 层、256 原始专家和 top-6 结构；前三层按 hash 层处理，后续层检查 top-k 专家不重复。
python3 "$UTIL_DIR/merge_topk_logs.py" \
  --results "$COLLECTION_RESULTS" --output "$frequency_dir" \
  --dataset "$DATA_DIR/train.parquet" --selection "$COLLECTION_SELECTION" \
  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3
```

**5）CPU 自检与权重重建**

```bash
# 仅当前 Python 禁用设备后端自动加载，运行重建器 CPU 自检。
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 "$UTIL_DIR/rebuild_model.py" --self-test
# 仅当前 Python 禁用设备后端自动加载，启动按频次重建权重，不运行 NPU 推理。
# 指定参与采集的完整 BF16 源模型，从其中读取并重写选中专家的权重、gate 和 bias；不下载模型。
# 读取原生路由汇总的 expert_frequencies.json，使用逐层 total 频次选专家。
# 指定本次输出；频次目录及模型目录要求使用新位置，避免覆盖既有产物。
# 指定学习型 MoE 层保留的专家数。
# 保留的兼容参数，当前原生频次已提前汇总；它既不代表采集 rank 数，也不启用 8 路权重写入并发。
# 指定 43 层、原始每层 256 专家，前三层 hash 专家全部保留；其余层按 --top-k 裁剪。
# 合并标准错误与输出，同时显示并写日志；pipefail 保留客户端/评测失败。
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 "$UTIL_DIR/rebuild_model.py" \
  --model "$SOURCE_MODEL" \
  --frequencies "$frequency_dir/expert_frequencies.json" \
  --output "$OUTPUT_MODEL" \
  --top-k "$TOP_N" \
  --workers 8 \
  --layers 43 --experts 256 --hash-layers 3 \
  2>&1 | tee "$RUN_DIR/pruning_${stamp}.log"
```

**6）核对输出模型的配置、索引及结构**

```bash
# 检查裁剪后配置、专家布局、权重索引及被引用分片；结构通过不代表实际推理或任务质量已验证。
# 指定刚写出的模型目录和预期学习型层专家数，核对是否与裁剪目标一致。
python3 "$UTIL_DIR/check_pruning_artifacts.py" model \
  --model "$OUTPUT_MODEL" --top-k "$TOP_N"
```

## 04_test_pruned.sh：适配运行库并在 train 上测试裁剪模型

先检查裁剪模型，再调用已知 vLLM-Ascend 0.30 源码适配器，按需托管裁剪模型服务，保存回答并离线评测。默认数据始终为 `$DATA_DIR/train.parquet`，不是 test split；默认结果名与评分前缀中的 prune_train 也反映这一点。

### 1. 用法

**用法一：测试 03 的默认 Top16 模型。** `SOURCE_MODEL` 虽不是本阶段服务加载的权重，仍由共享配置要求非空；实际加载的是 `OUTPUT_MODEL`。该阶段会调用补丁安装工具，首次可能修改环境中已安装的 vllm_ascend 源码并保留备份。

```bash
# 默认：OUTPUT_MODEL=RUN_DIR/model-top16，选择 train 全文件，
# 结果 RUN_DIR/prune_train_responses.jsonl，评分 RUN_DIR/prune_train_eval.*。
bash script/04_test_pruned.sh

# 测试自定义目标时，同时给出实际 TopN 与模型路径。
TOP_N=32 OUTPUT_MODEL="$RUN_DIR/model-top32" \
  PRUNE_TEST_RESULTS="$RUN_DIR/prune_top32_train.jsonl" \
  TEST_EVAL_PREFIX="$RUN_DIR/prune_top32_train_eval" \
  bash script/04_test_pruned.sh
```

**用法二：选择 train 的部分行进行小规模检查。** 本阶段没有 `TEST_DATASET`／split 环境变量，也没有用于切换到 test.parquet 的位置参数；`PRUNE_TEST_SELECTION` 只选择完整 train 文件中的行。下面使用新的结果路径，便于评分范围与选择相符。

```bash
# 只选择 train 前 8 行，结果中仍保存各行 extra_info.index 作为 ID。
PRUNE_TEST_SELECTION=":8" \
  PRUNE_TEST_RESULTS="$RUN_DIR/prune_train_first8.jsonl" \
  TEST_EVAL_PREFIX="$RUN_DIR/prune_train_first8_eval" \
  bash script/04_test_pruned.sh

# 与 02 相同：可传单个位置、位置列表、负位置或 Python 切片。
# 本例按位置 5、1、3 选择；在途请求可并发完成。
PRUNE_TEST_SELECTION="[5,1,3]" \
  PRUNE_TEST_RESULTS="$RUN_DIR/prune_train_selected.jsonl" \
  TEST_EVAL_PREFIX="$RUN_DIR/prune_train_selected_eval" \
  bash script/04_test_pruned.sh
```

**用法三：恢复当前结果或导入另一份测试 checkpoint。** 测试使用 `PRUNE_TEST_RESUME_PATH`；02 的 `RESUME_PATH` 不控制本阶段。只改变输出文件名不会把采集模型的结果变成裁剪模型结果，模型身份不符会被拒绝。

```bash
# 对同一个目标 JSONL 自动续跑；保留原数据文件和采样设置。
export PRUNE_TEST_RESULTS="$RUN_DIR/prune_train_first8.jsonl"
export PRUNE_TEST_SELECTION=":8"
export TEST_EVAL_PREFIX="$RUN_DIR/prune_train_first8_eval"
bash script/04_test_pruned.sh

# 导入另一份兼容的裁剪模型结果，写入新的目标文件后继续生成。
PRUNE_TEST_RESUME_PATH="/absolute/path/to/previous_pruned_results.jsonl" \
  PRUNE_TEST_RESULTS="$RUN_DIR/prune_train_imported.jsonl" \
  TEST_EVAL_PREFIX="$RUN_DIR/prune_train_imported_eval" \
  bash script/04_test_pruned.sh

# 目标及导入记录中本次 selection 之外的合法记录也会保留；
# 最后评分整个目标 JSONL，核对 summary 的 count 与 ID 覆盖范围。
```

**用法四：覆盖并发、等待期限和适合目标专家数的拓扑。** 默认端口为 8001，客户端并发 1024，PP 仅支持 1。首次补丁适配前可直接调用同一个 util 的 `--check` 做只读检查；这与随后执行 04 的真实补丁安装是两个动作。

```bash
# 只检查模型／源码是否满足补丁前提；此命令不会安装补丁。
python3 util/patch_vllm_ascend030.py \
  --model "$RUN_DIR/model-top16" --ep-size 16 --pipeline-parallel-size 1 --check

# 使用较小客户端窗口；不改变 MAX_NUM_SEQS 或 DP 配置。
REQUEST_CONCURRENCY=32 VLLM_PORT=8011 SERVER_START_TIMEOUT=2400 \
  bash script/04_test_pruned.sh

# 如 03 生成的是 Top8，不能沿用 EP16；以下是拓扑一致性的示例。
# 真实可用性还应由该硬件／后端上的启动与推理验证。
TOP_N=8 OUTPUT_MODEL="$RUN_DIR/model-top8" \
  NPU_COUNT=8 TP_SIZE=2 DP_SIZE=4 PP_SIZE=1 \
  ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  PRUNE_TEST_RESULTS="$RUN_DIR/prune_top8_train.jsonl" \
  TEST_EVAL_PREFIX="$RUN_DIR/prune_top8_train_eval" \
  bash script/04_test_pruned.sh
```

`unset TOPK_SAVE_PATH` 取消旧文本采集开关，本阶段不传 `--capture-routed-experts`，因此检查生成结果时也不要求路由。`PRUNE_TEST_SELECTION` 默认 `null`，独立于 02 的 `COLLECTION_SELECTION`，不会自动沿用采集子集。`PRUNE_TEST_RESULTS` 默认支持同文件自动续跑；`PRUNE_TEST_RESUME_PATH` 仅控制额外导入。

补丁工具检查模型 43 层、前三层 256 专家、后 40 层 TopN、top-6、PP1 和每层专家数与 EP 的整除关系，同时只接受已知的运行库源码 SHA256；未知源码停止，已适配源码复核后跳过重复安装。此工具不会修改模型权重，但首次运行会修改安装目录下的 `vllm_ascend/models/deepseek_v4/model.py`，并保存原始备份。依赖的 patch 文件位于项目 `patches`，应与 util 一并存在。

生成仍显式 `--disable-thinking`，`RESPONSE_LENGTH=512` 是最大输出预算；达到长度上限本身不能精确证明某题已被截断。实际得分取决于 `main_eval.py` 的规则、响应内容与评分范围，应看 details 和 summary；完整性通过、服务启动或命令退出 0 不是准确率或数值一致性的证明。

04 默认 `SERVER_START_TIMEOUT=1800`，不会像 02 那样设置 `VLLM_ENGINE_READY_TIMEOUT_S`；若父 Shell 已导出后者，会由环境继承。其余非空环境覆盖也同样会跨阶段继承，所以更换实验前应明确核对已导出的同名值。

### 2. 命令讲解

以下各代码块按源文件原顺序排列，包含全部实质命令；中文注释是本文补充。完整续行命令内部不插入解释行，以保持 Bash 语法。

**1）解释器、共享配置与清除旧 TXT 采集开关**

```bash
#!/usr/bin/env bash
# 直接执行时通过 PATH 寻找 Bash；显式 bash 调用时由该解释器执行。
# 开启严格错误处理和管道失败传播，避免 tee 掩盖 Python 错误。
set -euo pipefail
# 加载共用路径并检查 SOURCE_MODEL、RUN_DIR 必填。
source "$(dirname -- "${BASH_SOURCE[0]}")/00_config.sh"
# 取消继承的旧文本日志开关；本阶段也不请求原生路由，仅测试回答。
unset TOPK_SAVE_PATH
```

**2）裁剪目标、测试子集、结果与独立恢复入口**

```bash
# 下面的模型路径和 Top n 应与 03 实际产物相同。
# Match the target produced by stage 03.
# 设置学习型 MoE 层保留的专家数，默认 16；前三层 hash 专家全部保留；非空外层值优先。
export TOP_N="${TOP_N:-16}"
# 设置裁剪模型目录，默认 RUN_DIR/model-topN；03 与 04 应使用相同值；非空外层值优先。
export OUTPUT_MODEL="${OUTPUT_MODEL:-$RUN_DIR/model-top${TOP_N}}"
# 设置完整 train 文件的 Python 行位置选择，默认 null 全选（标准 GSM8K train 为 7473 题）；支持负索引与切片，可设 :8 选择前 8 行；
# 结果 ID 保留各行 index；非空外层值优先。
export PRUNE_TEST_SELECTION="${PRUNE_TEST_SELECTION:-null}"
# 设置目标测试结果 JSONL，默认 RUN_DIR/prune_train_responses.jsonl；已有文件先通过身份检查，再自动跳过已完成 ID 续跑；原有完整记录保留；非空外层值优先。
export PRUNE_TEST_RESULTS="${PRUNE_TEST_RESULTS:-$RUN_DIR/prune_train_responses.jsonl}"
# 设置可选导入 checkpoint 路径，默认 null；后面的条件分支仅在非空且不为 null 时传 --resume-path。与目标结果自动续跑可同时使用；
# 完整数据集、模型、采样和 thinking 模式等身份校验仍须一致。
export PRUNE_TEST_RESUME_PATH="${PRUNE_TEST_RESUME_PATH:-null}"
# 设置测试评分明细与汇总文件前缀，默认 RUN_DIR/prune_train_eval；非空外层值优先。
export TEST_EVAL_PREFIX="${TEST_EVAL_PREFIX:-$RUN_DIR/prune_train_eval}"
```

**3）测试服务的并行、调度、端口和采样默认值**

```bash
# 测试阶段单独设置推理默认值，不会从先前用另一个 Bash 进程运行的 02 自动继承内部变量。
# These defaults are independent of the source-model collection process.
# 设置本次服务的逻辑 NPU 总数，默认 16，必须等于 TP×DP×PP 和可见设备数；非空外层值优先。
export NPU_COUNT="${NPU_COUNT:-16}"
# 设置每个推理实例的张量并行度，默认 2；非空外层值优先。
export TP_SIZE="${TP_SIZE:-2}"
# 设置数据并行推理实例数，默认 8，即 8 个 TP2 推理实例；非空外层值优先。
export DP_SIZE="${DP_SIZE:-8}"
# 设置流水线并行度，限定为 1；非空外层值优先。
export PP_SIZE="${PP_SIZE:-1}"
# 设置提示 token 预算，默认 512，与回答预算一起决定总长度；非空外层值优先。
export PROMPT_LENGTH="${PROMPT_LENGTH:-512}"
# 设置每题最大生成 token 数，默认 512；非空外层值优先。
export RESPONSE_LENGTH="${RESPONSE_LENGTH:-512}"
# 设置提示加回答的总 token 长度上限，默认两项预算之和；非空外层值优先。
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-$((PROMPT_LENGTH + RESPONSE_LENGTH))}"
# 设置引擎每次调度的 token 预算，默认 MAX_MODEL_LEN；非空外层值优先。
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-$MAX_MODEL_LEN}"
# 设置引擎并发序列上限，默认 48；客户端在途 HTTP 请求数由 REQUEST_CONCURRENCY 控制，二者含义不同；非空外层值优先。
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-48}"
# 设置客户端最大在途 HTTP 请求数，默认 1024；非空外层值优先，设为 1 恢复严格串行。窗口有界，由单个写入者提交完成结果后补位。
export REQUEST_CONCURRENCY="${REQUEST_CONCURRENCY:-1024}"
# 设置 vLLM 设备内存利用率，默认 0.8；Ascend 后端沿用该参数名；非空外层值优先。
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"
# 设置当前进程可见的逻辑 NPU，默认 0 到 15；拓扑变化时应同步设置；非空外层值优先。
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
# 设置 torch-npu 内存分配策略，默认 expandable_segments:True；非空外层值优先。
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
# 设置本地服务端口，02 默认 8000、04 默认 8001；非空外层值优先。
export VLLM_PORT="${VLLM_PORT:-8001}"
# 设置最长服务就绪等待秒数，默认 1800；非空外层值优先。
export SERVER_START_TIMEOUT="${SERVER_START_TIMEOUT:-1800}"
# 设置 HTTP API 模型名，默认 pruning-model；与权重目录路径分开；非空外层值优先。
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-pruning-model}"
# 设置采样温度，默认 1.0；续跑应保持相同；非空外层值优先。
export TEMPERATURE="${TEMPERATURE:-1.0}"
# 设置 top-p 采样阈值，默认 1.0；续跑应保持相同；非空外层值优先。
export TOP_P="${TOP_P:-1.0}"
# 设置服务与请求种子，默认 0；不保证跨版本数值完全一致；非空外层值优先。
export SEED="${SEED:-0}"
```

**4）模型结构检查、已知运行库适配与日志时间戳**

```bash
# 检查所需训练集文件存在；缺失时结束阶段。
test -f "$DATA_DIR/train.parquet"
# 在启动推理前核对裁剪模型结构，避免对目标不符或分片不全的产物启动服务。
# 指定待检查的裁剪模型目录及预期学习型层专家数。此处只校验模型产物，不启动服务。
python3 "$UTIL_DIR/check_pruning_artifacts.py" model \
  --model "$OUTPUT_MODEL" --top-k "$TOP_N"
# 在启动 vLLM 前检查并适配已知 0.30 镜像的异构专家加载；首次修改备份原库文件，已安装时只校验，未知源码停止。
# 读取裁剪模型的每层专家数，校验每层专家数都能被本次 EP 大小整除；默认 EP 为 TP2×DP8=16。
# 传入实际 PP 配置，当前异构加载适配仅允许 PP1；不修改模型权重或数据。
python3 "$UTIL_DIR/patch_vllm_ascend030.py" \
  --model "$OUTPUT_MODEL" --ep-size "$((TP_SIZE * DP_SIZE))" \
  --pipeline-parallel-size "$PP_SIZE"
# 生成 UTC 时间戳和纳秒后缀，用于区分此次测试的服务、生成和评分日志。
stamp="$(date -u +%Y%m%dT%H%M%S_%N)"
```

**5）在完整 train 文件上选择、生成及按条件导入 checkpoint**

```bash
# 从完整 train 文件按 Python 行位置选择样例，结果 ID 保留各行的 index，指纹仍对应整份 train 文件。
# Select against the complete train file; preserve its IDs and full-file SHA256.
# 创建 Bash 参数数组，后续每项独立保存传给生成器，便于按条件追加 --resume-path，并正确保留路径中的空格。
generation_args=(
# 指定完整训练集 Parquet，保留完整文件指纹，结果 ID 取所选行的 extra_info.index。
  --dataset "$DATA_DIR/train.parquet"
# 指定裁剪模型路径，Python 用它启动待测服务，并记录结果中的模型身份以校验续跑。
  --model "$OUTPUT_MODEL"
# 设置 HTTP 请求/服务的模型名，二者必须一致。
  --served-model-name "$SERVED_MODEL_NAME"
# 传入本次托管服务的逻辑 NPU 总数；Python 要求它等于 TP×DP×PP，并与可见设备数一致。
  --npu-count "$NPU_COUNT"
# 传入张量并行度，默认每个推理实例使用 2 个设备。
  --tensor-parallel-size "$TP_SIZE"
# 传入数据并行度，默认 8 个 TP2 推理实例；客户端按 selection 得到的输入行位置顺序发起请求，在途请求数由 REQUEST_CONCURRENCY 控制。
  --data-parallel-size "$DP_SIZE"
# 传入流水线并行度；当前采集流程要求为 1。
  --pipeline-parallel-size "$PP_SIZE"
# 传入 Python 启动的本地 HTTP 服务端口；端口占用时失败，不接管已有服务。
  --server-port "$VLLM_PORT"
# 把本次托管 vLLM 服务的标准输出和错误写入独立服务日志，使用时间戳区分运行。
  --server-log "$RUN_DIR/vllm_prune_${stamp}.log"
# 传入服务最长就绪等待秒数；提前退出或超时均报错，并清理本次服务进程组。
  --server-start-timeout "$SERVER_START_TIMEOUT"
# 传入提示加回答的总 token 长度上限，默认 1024。
  --max-model-len "$MAX_MODEL_LEN"
# 传入 vLLM 每次调度的 token 预算，默认与 MAX_MODEL_LEN 相同。
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
# 传入 vLLM 引擎并发序列上限，默认 48；客户端 HTTP 窗口默认 1024，服务端仍按自身调度预算执行。
  --max-num-seqs "$MAX_NUM_SEQS"
# 将客户端有界请求并发传给生成器；CLI 自身默认 1，04 默认传入 1024。按选择顺序发起、按完成顺序逐题保存，记录中的原始 ID 保持不变。
  --request-concurrency "$REQUEST_CONCURRENCY"
# 传入 vLLM 设备内存利用率，默认 0.8；Ascend 后端沿用该参数名。
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
# 指定目标测试回答 JSONL；已存在时自动校验并续跑，保留已完成记录。显式导入的全部有效完成记录也追加到该目标，包括本次 selection 之外的记录。
  --output "$PRUNE_TEST_RESULTS"
# 按 Python 行位置选择样例，支持负索引及切片；null 全选且保留输入顺序，列表按给定位置顺序，显式位置越界或归一化后重复行时报错；结果 ID 保留所选行的 index。
  --selection "$PRUNE_TEST_SELECTION"
# 显式关闭专门的 thinking 模式；请求发送 chat_template_kwargs.enable_thinking=false，与采集保持一致，并保存模式用于续跑核验。
  --disable-thinking
# 设置测试采样温度和 top-p 阈值；与参考结果比较时应保持一致。
  --temperature "$TEMPERATURE" --top-p "$TOP_P"
# 设置每题最大输出 token 数及请求种子；续跑时与已有测试记录核对。
  --max-tokens "$RESPONSE_LENGTH" --seed "$SEED"
# 结束基础生成参数数组；此时尚未启动 Python 或模型服务。
)
# 检查可选 checkpoint 路径既不等于字面值 null，也不是空字符串；只有满足两项条件才进入追加参数分支。
if [[ "$PRUNE_TEST_RESUME_PATH" != null && -n "$PRUNE_TEST_RESUME_PATH" ]]; then
# 把 --resume-path 与指定源结果路径追加到数组。生成器先校验并导入源文件全部完成记录，再按完整 train 的行位置选择并排除已完成 index ID；不会只导入本次选中的记录。
  generation_args+=(--resume-path "$PRUNE_TEST_RESUME_PATH")
# 结束可选导入分支；未指定有效导入路径时仍可从目标结果文件已有记录自动续跑。
fi
# 展开参数数组并运行生成入口：先校验完整数据集、目标结果及可选导入 checkpoint，再为尚未完成的所选行启动裁剪模型服务，固定 n=1 非流式生成并逐题 fsync 保存。已有与导入记录保留；
# 没有待生成行时不启动服务；退出时清理自身服务。
# 合并标准错误与输出，同时显示并写日志；pipefail 保留客户端/评测失败。
python3 "$UTIL_DIR/main_generation_server.py" "${generation_args[@]}" \
  2>&1 | tee "$RUN_DIR/prune_${stamp}.log"
```

**6）检查所选回答完整性，并评分整个目标 JSONL**

```bash
# 离线检查测试回答是否完整覆盖所选样例，不启动推理。
# 指定完整 train 文件和测试结果，用于核对数据集 SHA256、ID 与回答结构。
# 要求按行位置选中的各行的 index ID 均已有结果；允许 0 个选中样例；本阶段没有 --require-routes，不要求专家路由文件。
python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \
  --dataset "$DATA_DIR/train.parquet" --results "$PRUNE_TEST_RESULTS" \
  --selection "$PRUNE_TEST_SELECTION"
# 执行原有 verl GSM8K 规则评测，仍使用 Hydra 参数；评分范围为整个目标结果文件，包括导入和原有记录中本次 selection 之外的样例。
# 指定评分目标 JSONL，实际题数以文件中的有效完整记录为准，不按 PRUNE_TEST_SELECTION 再过滤。
# 新增 Hydra 逐题评分明细 JSONL 输出路径。
# 新增 Hydra 评分汇总 JSON 输出路径，包含实际 count、correct、accuracy 等；ids 按升序合并为闭区间，如 [[1,4],[6,6],[8,10]]。
# details 的逐条 id 和顺序不变。
# 合并标准错误与输出，同时显示并写日志；pipefail 保留客户端/评测失败。
python3 "$UTIL_DIR/main_eval.py" \
  data.path="$PRUNE_TEST_RESULTS" \
  +data.details_path="$TEST_EVAL_PREFIX.details.jsonl" \
  +data.summary_path="$TEST_EVAL_PREFIX.summary.json" \
  2>&1 | tee "$RUN_DIR/prune_eval_${stamp}.log"
```

## 02_collect_experts.sh.bak_concurrency_20261226T014640_604031Z：历史采集脚本备份

这是同目录中的历史备份文件，因此单独列章讲解；用于比较和理解变更，不推荐作为新的采集入口。它保留了旧的请求窗口默认值 32，并且没有在 Bash 参数数组中显式传入 --disable-thinking。

### 1. 用法

**用法一：只读比较备份与当前脚本。** `diff` 在发现差异时通常返回状态码 1，表示“文件不同”；不应把它解释为采集失败。

```bash
# 查看历史备份完整内容，不运行脚本。
sed -n '1,220p' script/02_collect_experts.sh.bak_concurrency_20261226T014640_604031Z

# 比较当前文件和历史备份；本次快照可见并发默认值与 thinking 显式参数差异。
diff -u \
  script/02_collect_experts.sh.bak_concurrency_20261226T014640_604031Z \
  script/02_collect_experts.sh
```

**用法二：如需旧的并发窗口，使用当前主脚本的环境覆盖。** 这样仍保留当前主脚本显式 thinking 设置，不需要执行备份。

```bash
# 推荐入口仍是当前 02；把 HTTP 最大在途请求改为 32。
REQUEST_CONCURRENCY=32 bash script/02_collect_experts.sh

# 后续的子集、目标结果、额外恢复等仍使用 02 的变量。
COLLECTION_SELECTION=":8" REQUEST_CONCURRENCY=32 \
  COLLECTION_RESULTS="$RUN_DIR/current02_concurrency32.jsonl" \
  ROUTES_DIR="$RUN_DIR/routes_current02_concurrency32" \
  bash script/02_collect_experts.sh
```

下面为该历史文件的完整命令解释，不是建议重新执行。备份调用的是当前磁盘上的 `util/main_generation_server.py`；文件名里的时间戳不固定 Python 依赖版本。当前 Python CLI 默认关闭 thinking，所以这份备份在当前 util 下未必启用 thinking；但不能据此推断当年已生成结果的模式。续跑仍以 checkpoint 中显式保存的元数据为准。备份默认 `REQUEST_CONCURRENCY=32`；当前主脚本默认 1024，且显式传 `--disable-thinking`。除这两处外，仍需按真实源文件比较，不将文件名当作行为证据。

### 2. 命令讲解

以下各代码块按源文件原顺序排列，包含全部实质命令；中文注释是本文补充。完整续行命令内部不插入解释行，以保持 Bash 语法。

**1）历史入口与共享配置**

```bash
#!/usr/bin/env bash
# 直接执行时通过 PATH 寻找 Bash；显式 bash 调用时由该解释器执行。
# 开启严格错误处理和管道失败传播，避免 tee 掩盖 Python 错误。
set -euo pipefail
# 加载共用路径并检查 SOURCE_MODEL、RUN_DIR 必填。
source "$(dirname -- "${BASH_SOURCE[0]}")/00_config.sh"
```

**2）历史路由采集和 checkpoint 路径**

```bash
# 通过 HTTP 原生返回路由，替代原先在前向中打补丁写文本的方式。
# Native HTTP routes replace the old patched forward-pass text logger.
# 固定启用当前镜像原生路由采集所要求的 V2 Model Runner；Python 与其启动的 vLLM 子进程继承该环境变量。
export VLLM_USE_V2_MODEL_RUNNER=1
# 设置增量结果 JSONL 路径，默认 RUN_DIR/train_responses.jsonl；相同路径重跑按已完成 ID 续跑；非空外层值优先。
export COLLECTION_RESULTS="${COLLECTION_RESULTS:-$RUN_DIR/train_responses.jsonl}"
# 设置完整 train 文件的 Python 行位置选择，可用整数、位置列表或切片，支持负索引；null 为全量并保留输入顺序；需在 02/03 使用同一值；非空外层值优先。
export COLLECTION_SELECTION="${COLLECTION_SELECTION:-null}"
# 设置可选导入其他已有结果文件，null 表示不额外导入；非空外层值优先。
export RESUME_PATH="${RESUME_PATH:-null}"
# 设置逐题原始 HTTP 路由响应 gzip 目录，默认 RUN_DIR/routed_experts；非空外层值优先。
export ROUTES_DIR="${ROUTES_DIR:-$RUN_DIR/routed_experts}"
```

**3）历史默认并发 32 与其余服务设置**

```bash
# 本例启动一个使用 16 个设备的服务，内部拓扑为 TP2、DP8、EP16、PP1。
# This example uses one 16-device server with TP2 / DP8 / EP16 / PP1.
# 设置本次服务的逻辑 NPU 总数，默认 16，必须等于 TP×DP×PP 和可见设备数；非空外层值优先。
export NPU_COUNT="${NPU_COUNT:-16}"
# 设置每个推理实例的张量并行度，默认 2；非空外层值优先。
export TP_SIZE="${TP_SIZE:-2}"
# 设置数据并行推理实例数，默认 8，即 8 个 TP2 推理实例；非空外层值优先。
export DP_SIZE="${DP_SIZE:-8}"
# 设置流水线并行度，限定为 1；非空外层值优先。
export PP_SIZE="${PP_SIZE:-1}"
# 设置提示 token 预算，默认 512，与回答预算一起决定总长度；非空外层值优先。
export PROMPT_LENGTH="${PROMPT_LENGTH:-512}"
# 设置每题最大生成 token 数，默认 512；非空外层值优先。
export RESPONSE_LENGTH="${RESPONSE_LENGTH:-512}"
# 设置提示加回答的总 token 长度上限，默认两项预算之和；非空外层值优先。
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-$((PROMPT_LENGTH + RESPONSE_LENGTH))}"
# 设置引擎每次调度的 token 预算，默认 MAX_MODEL_LEN；非空外层值优先。
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-$MAX_MODEL_LEN}"
# 设置引擎并发序列上限，默认 48；客户端实际在途请求由 REQUEST_CONCURRENCY 控制，二者含义不同；非空外层值优先。
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-48}"
# 历史文件的 HTTP 客户端最大在途请求默认 32；当前主脚本默认 1024。外层非空同名值仍可覆盖。
export REQUEST_CONCURRENCY="${REQUEST_CONCURRENCY:-32}"
# 设置 vLLM 设备内存利用率，默认 0.8；Ascend 后端沿用该参数名；非空外层值优先。
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"
# 设置当前进程可见的逻辑 NPU，默认 0 到 15；拓扑变化时应同步设置；非空外层值优先。
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
# 设置 torch-npu 内存分配策略，默认 expandable_segments:True；非空外层值优先。
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
# 设置本地服务端口，02 默认 8000、04 默认 8001；非空外层值优先。
export VLLM_PORT="${VLLM_PORT:-8000}"
# 设置 vLLM 内部等待引擎就绪的超时，默认 1800 秒；通过环境变量传给 Python 及其 vLLM 子进程；非空外层值优先。
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"
# 设置 Python 外层等待 HTTP 服务就绪的超时，默认 2400 秒；与 vLLM 内部引擎等待的 1800 秒超时分别生效；非空外层值优先。
export SERVER_START_TIMEOUT="${SERVER_START_TIMEOUT:-2400}"
# 设置 HTTP API 模型名，默认 pruning-model；与权重目录路径分开；非空外层值优先。
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-pruning-model}"
# 设置采样温度，默认 1.0；续跑应保持相同；非空外层值优先。
export TEMPERATURE="${TEMPERATURE:-1.0}"
# 设置 top-p 采样阈值，默认 1.0；续跑应保持相同；非空外层值优先。
export TOP_P="${TOP_P:-1.0}"
# 设置服务与请求种子，默认 0；不保证跨版本数值完全一致；非空外层值优先。
export SEED="${SEED:-0}"
```

**4）输入检查与日志时间戳**

```bash
# 检查所需输入文件存在；缺失时结束阶段。
test -f "$DATA_DIR/train.parquet"
# 检查所需输入文件存在；缺失时结束阶段。
test -f "$SOURCE_MODEL/config.json"
# 创建输出目录，已存在时保留内容。
mkdir -p "$RUN_DIR"
# 生成 UTC 时间戳和纳秒后缀，区分本次日志及默认频次目录。
stamp="$(date -u +%Y%m%dT%H%M%S_%N)"
```

**5）历史生成参数与恢复调用**

```bash
# 服务由 Python 入口启动和清理，本阶段采集时自动开启 vLLM 原生路由返回。
# Python owns the server and enables native routed experts for this collection.
# 开始构造生成入口参数数组，分别传入服务启动和逐题生成参数，保持各个路径和值为独立参数。
generation_args=(
# 指定完整 Parquet，保留完整文件指纹，结果 ID 取所选行的 extra_info.index。
  --dataset "$DATA_DIR/train.parquet"
# 指定源模型路径，Python 用它启动 vLLM，并记录结果中的模型身份以校验续跑。
  --model "$SOURCE_MODEL"
# 设置 HTTP 请求/服务的模型名，二者必须一致。
  --served-model-name "$SERVED_MODEL_NAME"
# 传入本次托管服务的逻辑 NPU 总数；Python 要求它等于 TP×DP×PP，并与可见设备数一致。
  --npu-count "$NPU_COUNT"
# 传入张量并行度，默认每个推理实例使用 2 个设备。
  --tensor-parallel-size "$TP_SIZE"
# 传入数据并行度，默认 8 个 TP2 推理组；实际 HTTP 请求并发由 REQUEST_CONCURRENCY 控制。
  --data-parallel-size "$DP_SIZE"
# 传入流水线并行度；当前采集流程要求为 1。
  --pipeline-parallel-size "$PP_SIZE"
# 传入 Python 启动的本地 HTTP 服务端口；端口占用时失败，不接管已有服务。
  --server-port "$VLLM_PORT"
# 把本次托管 vLLM 服务的标准输出和错误写入独立服务日志，使用时间戳区分运行。
  --server-log "$RUN_DIR/vllm_collect_${stamp}.log"
# 传入服务最长就绪等待秒数；提前退出或超时均报错，并清理本次服务进程组。
  --server-start-timeout "$SERVER_START_TIMEOUT"
# 传入提示加回答的总 token 长度上限，默认 1024。
  --max-model-len "$MAX_MODEL_LEN"
# 传入 vLLM 每次调度的 token 预算，默认与 MAX_MODEL_LEN 相同。
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
# 传入 vLLM 引擎并发序列上限，默认 48；客户端请求并发由单独的 --request-concurrency 控制。
  --max-num-seqs "$MAX_NUM_SEQS"
# 将历史脚本的请求窗口传给生成器，默认 32；Python CLI 自身默认 1。按选择顺序发起、按完成顺序逐题保存，与服务端调度上限和 DP 数不同。
  --request-concurrency "$REQUEST_CONCURRENCY"
# 传入 vLLM 设备内存利用率，默认 0.8；Ascend 后端沿用该参数名。
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
# 指定增量结果 JSONL；文件已存在时先严格校验，再跳过已有的原始样例 ID，不覆盖已完成记录。
  --output "$COLLECTION_RESULTS"
# 按 Python 行位置选择样例，支持负索引及切片；null 全选且保留输入顺序，列表按给定位置顺序，显式位置越界或归一化后重复行时报错；结果 ID 保留所选行的 index。
  --selection "$COLLECTION_SELECTION"
# 要求采集原生路由；Python 为托管服务加入 --enable-return-routed-experts，并严格校验每题响应中的路由后才提交结果。
  --capture-routed-experts
# 指定原始 HTTP 响应 gzip 保存目录。
  --routes-dir "$ROUTES_DIR"
# 设置采样温度，默认 1.0；续跑时须保持一致。
  --temperature "$TEMPERATURE"
# 传入 top-p 采样阈值。
  --top-p "$TOP_P"
# 限制每题最大输出 token 数，默认 512；不修改输入 Parquet。
  --max-tokens "$RESPONSE_LENGTH"
# 传入请求种子。
  --seed "$SEED"
# 指定原生路由校验契约：43 层、原始逻辑专家 ID 范围 0—255、每 token 返回 6 个专家、前三层为 hash 路由；其余层同时检查 top-k 专家不重复。
  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3
# 结束参数数组。
)
# 仅当 RESUME_PATH 非空且不为 null 时进入分支。
if [[ "$RESUME_PATH" != null && -n "$RESUME_PATH" ]]; then
# 追加已有结果文件路径；先校验身份和路由，随后导入并跳过已完成 ID。
  generation_args+=(--resume-path "$RESUME_PATH")
# 结束条件分支。
fi
# 运行生成入口：先校验数据和 checkpoint，按需启动并等待自有服务，按 selection 得到的输入行位置顺序发起 n=1 非流式请求，以有界窗口持续补位；
# 单个写入者按完成顺序先保存路由，再逐题 fsync 提交 JSONL 并更新进度。失败保留已提交结果，取消并等待在途任务，再清理自有服务。
# 合并标准错误与输出，同时显示并写日志；pipefail 保留客户端/评测失败。
python3 "$UTIL_DIR/main_generation_server.py" "${generation_args[@]}" \
  2>&1 | tee "$RUN_DIR/generation_${stamp}.log"
```

**6）历史完整性检查与离线评分**

```bash
# 离线检查刚保存的生成结果，不启动推理。
# 指定完整输入 Parquet 及对应 JSONL，用于核对数据集 SHA256、样例 ID 和结果覆盖范围。
# 要求选中 ID 全部已有结果；--require-routes 还会校验整个结果 JSONL 的全部记录（含 selection 外记录）的原生路由文件、哈希、形状和样例关联，缺失时失败。
python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \
  --dataset "$DATA_DIR/train.parquet" --results "$COLLECTION_RESULTS" \
  --selection "$COLLECTION_SELECTION" --require-routes
# 执行原有 verl GSM8K 规则评测，仍使用 Hydra 参数。
# 指定评分结果 JSONL，实际题数以成功保存记录为准。
# 新增 Hydra 逐题评分明细 JSONL 输出路径。
# 新增 Hydra 评分汇总 JSON 输出路径，包含实际 count、correct、accuracy 等。
# 合并标准错误与输出，同时显示并写日志；pipefail 保留客户端/评测失败。
python3 "$UTIL_DIR/main_eval.py" \
  data.path="$COLLECTION_RESULTS" \
  +data.details_path="$RUN_DIR/train_eval.details.jsonl" \
  +data.summary_path="$RUN_DIR/train_eval.summary.json" \
  2>&1 | tee "$RUN_DIR/train_eval_${stamp}.log"
```
