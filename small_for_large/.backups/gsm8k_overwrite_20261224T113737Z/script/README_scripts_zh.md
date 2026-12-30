# 模型裁剪脚本逐行说明

本文对应本目录当前的五个 Bash 脚本：`00_config.sh` 至 `04_test_pruned.sh`。表格中的行号与脚本原始物理行号一致；空行省略，注释、条件分支、每个续行参数均单独说明。若以后修改脚本，应同步更新本说明。下文的默认路径均以实际导出的 `RUN_DIR` 为基础。

项目目录为 `/mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large`。运行方式与容器要求见[主 README](../README_zh.md)；本说明解释现有脚本，不包含环境安装步骤。

## 执行顺序与数据流

| 顺序 | 脚本 | 作用 | 主要产物 |
| --- | --- | --- | --- |
| 公共配置 | [00_config.sh](00_config.sh) | 由其他脚本加载，设置共享路径并检查必填变量 | 当前阶段可用的环境变量 |
| 1 | [01_prepare_gsm8k.sh](01_prepare_gsm8k.sh) | 从官方或指定原始来源预处理 GSM8K，或复用成套 Parquet，再检查 train/test | 两份 Parquet、`data.sha256` |
| 2 | [02_collect_experts.sh](02_collect_experts.sh) | 原模型逐题生成、记录路由、检查结果并评分 | 专家日志、`train_responses.jsonl`、`train_eval.*` |
| 3 | [03_prune_model.sh](03_prune_model.sh) | 合并有效路由日志、统计专家频次、重建权重 | 合并日志、裁剪模型、`pruning_manifest.json` |
| 4 | [04_test_pruned.sh](04_test_pruned.sh) | 裁剪模型测试、结果检查与评分 | 默认前 8 题结果、`smoke_eval.*` |

`Top N` 指每个学习型 MoE 层保留 N 个路由专家；一次执行 03 生成一个裁剪模型。本例针对 DeepSeek-V4 Flash BF16：主模型 43 层，原始每层 256 个路由专家，前三层 hash 专家全部保留，后 40 层逐层选择 Top N。43/256/3 是脚本内固定的模型结构参数，换用其他结构需要对应修改及适配。

以下命令展示调用关系，不会由本文自动执行。`SOURCE_MODEL` 请替换为实际完整源模型目录，`RUN_DIR` 请使用本次实验的绝对路径；两者都必须设置，脚本不提供默认值。首次实验使用新的运行目录，续跑沿用原来的数据、模型、采样参数及运行目录。

```bash
export PROJECT_ROOT=/mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
export SOURCE_MODEL=/mnt/share/m00955517/models/DeepSeek-V4-Flash-BF16
export RUN_DIR=/mnt/share/m00955517/outputs/model-pruning/gsm8k-top32-run01
export TOP_N=32

bash "$PROJECT_ROOT/script/01_prepare_gsm8k.sh"
bash "$PROJECT_ROOT/script/02_collect_experts.sh"
bash "$PROJECT_ROOT/script/03_prune_model.sh"
bash "$PROJECT_ROOT/script/04_test_pruned.sh"
```

这四条 `bash` 命令各自启动子 Shell。某阶段内部的 `export` 会传给其子进程，不会传回调用者或自动传给下一阶段。需要跨阶段保持一致的自定义设置，应提前在外层 `export`：例如 02/03 的 `COLLECTION_SELECTION`、`COLLECTION_RESULTS`、`TOPK_SAVE_PATH`、采集 rank 数，以及 03/04 的 `TOP_N`、`OUTPUT_MODEL`。`NPU_COUNT` 在 03 表示原采集日志的 rank 数，在 04 表示测试设备数；若二者不同，分别设置。不要通过 `source` 执行 01—04 来代替上述调用方式，它们会在当前 Shell 开启严格模式，且 04 会取消该 Shell 的 `TOPK_SAVE_PATH`。

每个阶段成功后再继续下一阶段，尤其要等 02 退出、路由日志停止写入后再运行 03。推理配置默认单机 16 NPU、TP2/DP8/EP16/PP1；改变设备数不会自动修改其他并行参数或可见设备列表。

## 阅读脚本所需的 Shell 与 Hydra 语法

| 写法 | 含义 |
| --- | --- |
| `#!/usr/bin/env bash` | 直接执行脚本时，用 `env` 在 `PATH` 中寻找 Bash。显式运行 `bash 文件名` 时，解释器已由调用命令指定。 |
| `export NAME=value` | 在当前 Shell 赋值，并使随后启动的子进程继承；不永久修改系统环境。等号两侧不能加空格。 |
| `${NAME:-default}` | 变量未设置或为空时取默认值，否则保留原值。不是每次强制覆盖外层配置。 |
| `${NAME:?message}` | 变量未设置或为空时报错；本例非交互 Shell 退出。用于要求用户提供必填路径。 |
| `"$NAME"` | 展开变量，并保留路径中空格等字符，防止按空白拆成多个参数或发生通配符展开。 |
| `$(command)` | 捕获命令的标准输出作为字符串，去掉末尾换行；其中的 `cd` 不改变外层 Shell 的工作目录。 |
| `$((expression))` | 做 Shell 整数算术；此处用于相加 prompt 与 response 的 token 预算。 |
| `${BASH_SOURCE[0]}` / `dirname` / `--` | 分别取得当前脚本路径、提取父目录、终止选项解析；让脚本从不同工作目录调用时仍能定位配置文件。 |
| `source 文件` | 在当前 Shell 中执行文件；00 的变量因此可供调用它的阶段脚本继续使用。 |
| `$#` / `$1` | 分别表示传入脚本的位置参数个数和第一个参数。01 只接受可选的一个原始数据来源；`${1:-...}` 在未传参或参数为空时安全回退。 |
| `args=(...)` / `args+=(...)` / `"${args[@]}"` | 创建参数数组、追加元素、逐元素传参；用双引号展开整个数组，可保留各参数中的空格。01 用它按需添加 `--local_dataset_path`。 |
| `[[ -n "$NAME" ]]` | 判断变量展开后的字符串非空。01 用它决定是否启用指定原始来源或显示复用提示。 |
| `set -euo pipefail` | `-e` 通常使未处理的失败命令触发退出；`-u` 在展开未设置变量时失败；`pipefail` 让管道返回最右侧非零命令的状态，全部成功才为 0。`-e` 对 `if` 条件及部分逻辑组合等有例外，不是所有非零状态都会退出。 |
| 行尾 `\` | 将下一物理行接到同一条命令；反斜杠必须紧邻换行，后面不能跟空格。下面的逐行表格仍按物理行号解释。 |
| <code>&amp;&amp;</code> / <code>&#124;&#124;</code> | 在条件或命令组合中分别表达“且”与“或”；单独的 <code>&#124;</code> 是管道，把左侧标准输出交给右侧命令。 |
| <code>2&gt;&amp;1 &#124; tee 路径</code> | 把标准错误合并到标准输出，再同时显示和写文件；`tee` 未加 `-a` 会覆盖同名文件。此处 `pipefail` 防止成功的 `tee` 掩盖上游 Python 失败。 |
| `NAME=value python3 ...` | 只给这一条命令及其子进程设置环境变量；与脚本前面的持久于当前 Shell 的 `export` 不同。 |
| `key=value` | Hydra 命令行配置覆盖，点号表示配置层级，例如 `trainer.nnodes=1`。它是传给 Python 的参数，不是 Shell 环境变量。 |
| `+key=value` | 向 Hydra 配置添加当前配置中没有的键。本项目新增 `data.output_path`、`data.selection`、`data.resume_path` 等。 |
| `null` | 在本例 Hydra 参数中表示空值 `None`。Shell 环境变量里先保存文本 `null`，传入 Hydra 后才转换；检查器的 `--selection` 也显式把该文本解释为全量。 |

`stamp` 使用 `date -u` 产生 UTC 时间戳，仅用于日志和默认合并目录命名。它不会改变固定 JSONL 输出文件名；重复运行同一结果路径会触发续跑检查，而不是自动开始独立实验。

## 00_config.sh：设置共享路径

输入是调用者事先导出的 `SOURCE_MODEL` 和 `RUN_DIR`，以及可选的 `DATA_DIR`。输出是当前 Shell 及其后续子进程可使用的项目路径和数据路径。该脚本由 01—04 脚本通过 `source` 加载；单独执行 `bash 00_config.sh` 时，变量只属于它及其子进程，无法写回调用者的 Shell。

| 行号 | 原始行 | 说明 |
| --- | --- | --- |
| 1 | <code>#!/usr/bin/env bash</code> | Shebang：直接执行文件时，通过当前 `PATH` 中的 `env` 寻找并使用 Bash。通过 `source` 加载时，这一行仅作为注释。 |
| 2 | <code># Shared paths only; stage settings live in scripts 01-04.</code> | 注释：本文件集中设置共享路径，采集、裁剪和测试等阶段参数由 01—04 各自设置。 |
| 3 | <code># Export SOURCE_MODEL and RUN_DIR in the calling shell before running a stage.</code> | 注释：运行任何阶段前，调用者必须先 `export SOURCE_MODEL=...` 和 `export RUN_DIR=...`。仅给普通 Shell 变量赋值而不导出，子脚本无法继承。 |
| 4 | <code># Other shared settings may be overridden in the calling shell.</code> | 注释：可在外层指定采用默认值机制的共享设置，例如 `DATA_DIR`。第 5、6 行的 `PROJECT_ROOT`、`UTIL_DIR` 则会按脚本位置重新计算。 |
| 5 | <code>export PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." &amp;&amp; pwd)"</code> | `${BASH_SOURCE[0]}` 是当前被执行或加载的 `00_config.sh` 路径；`dirname` 取其所在的 `script` 目录，再拼接 `/..` 指向项目目录。`cd --` 进入该目录，成功后 `&& pwd` 输出绝对路径，外层 `$()` 捕获输出并赋给 `PROJECT_ROOT`，`export` 将其导出。两个 `--` 用于结束选项解析。`cd` 在命令替换的子 Shell 内执行，不改变调用者的工作目录；该行会覆盖外层同名变量。 |
| 6 | <code>export UTIL_DIR="$PROJECT_ROOT/util"</code> | 将项目内 `util` 目录作为 Python 工具目录并导出；会覆盖外层同名 `UTIL_DIR`。 |
| 7 | <code>export SOURCE_MODEL="${SOURCE_MODEL:?Please export SOURCE_MODEL to the source model directory}"</code> | `SOURCE_MODEL` 为源模型目录，必须在调用者环境中设置且非空；`${变量:?消息}` 在未设置或为空时打印该消息，并使此处的非交互 Bash 退出。没有默认模型路径。已设置时保留其值并导出。 |
| 8 | <code>export RUN_DIR="${RUN_DIR:?Please export RUN_DIR to the run output directory}"</code> | `RUN_DIR` 为本次流程的输出根目录，必须设置且非空；检查机制与上一行相同。该行仅设置变量，不创建目录。 |
| 9 | <code>export DATA_DIR="${DATA_DIR:-$RUN_DIR/data}"</code> | 若外层 `DATA_DIR` 已设置且非空，则保留其值；否则默认使用 `$RUN_DIR/data`。`:-` 同时处理“未设置”和“空字符串”，最后将结果导出。 |

## 01_prepare_gsm8k.sh：选择原始来源、预处理并检查数据

输入是源模型目录、可选原始 GSM8K 来源及共享路径。可选的一个位置参数优先于环境变量 `GSM8K_DATASET_PATH`，两者未设置或为空时继续使用官方 `openai/gsm8k`。输出是 `$DATA_DIR/train.parquet`、`$DATA_DIR/test.parquet` 和 `$RUN_DIR/data.sha256`。已有成套 Parquet 始终优先复用，此时即使指定原始来源也不会重新读取。本阶段不运行模型推理。

| 行号 | 原始行 | 说明 |
| --- | --- | --- |
| 1 | <code>#!/usr/bin/env bash</code> | 指定使用 Bash 执行脚本。通过 `bash 文件名` 运行时，由调用命令中的 Bash 解释文件。 |
| 2 | <code>set -euo pipefail</code> | 启用严格错误处理：`-e` 通常在未处理的失败命令后退出；`-u` 在展开未设置变量时报错；`pipefail` 让管道返回最右侧失败命令的状态，避免成功的 `tee` 掩盖上游失败。`if` 条件等语境存在 Bash 的例外。 |
| 3 | <code>source &quot;$(dirname -- &quot;${BASH_SOURCE[0]}&quot;)/00_config.sh&quot;</code> | 按当前脚本所在目录加载 `00_config.sh`，在当前 Shell 中取得共享路径，并要求 `SOURCE_MODEL`、`RUN_DIR` 已设置且非空。双引号保留路径中的空格。 |
| 5 | <code># Token budget used only by the dataset validation in this stage.</code> | 注释：下面的提示 token 预算只用于当前数据准备阶段的校验，采集和测试阶段仍有各自的设置。 |
| 6 | <code>export PROMPT_LENGTH=&quot;${PROMPT_LENGTH:-512}&quot;</code> | 保留外层非空的 `PROMPT_LENGTH`，否则默认 512；限制源模型聊天模板编码后的输入 token 数，不是字符数。 |
| 8 | <code># Optional raw dataset source: positional argument overrides the environment.</code> | 注释：新增可选原始数据来源，可从第一个位置参数或环境变量读取；非空位置参数优先。 |
| 9 | <code>if [[ $# -gt 1 ]]; then</code> | 检查调用脚本时提供的位置参数数量；`$#` 是参数个数，`-gt 1` 表示大于 1。只允许传入零个或一个原始数据来源。 |
| 10 | <code>  echo &quot;Usage: bash ${BASH_SOURCE[0]} [GSM8K_DATASET_PATH]&quot; &gt;&amp;2</code> | 把用法提示输出到标准错误。`${BASH_SOURCE[0]}` 展开为脚本路径；方括号表示该参数可省略，不是要输入的字符。 |
| 11 | <code>  exit 2</code> | 以状态码 2 退出，表示调用参数数量有误，不继续检查、下载或处理数据。 |
| 12 | <code>fi</code> | 结束参数数量检查的条件分支。 |
| 13 | <code>export GSM8K_DATASET_PATH=&quot;${1:-${GSM8K_DATASET_PATH:-}}&quot;</code> | 将最终原始数据来源导出为 `GSM8K_DATASET_PATH`。`${1:-...}` 优先使用非空的第一个位置参数；否则取环境变量的非空值；两者均未设置或为空时得到空字符串，后面沿用官方源。未提供 `$1` 时也不会因 `-u` 报错。 |
| 15 | <code>test -f &quot;$SOURCE_MODEL/config.json&quot;</code> | 检查源模型目录中存在普通文件 `config.json`。这里只检查文件类型，不解析内容；失败时停止脚本。 |
| 16 | <code>test -f &quot;$SOURCE_MODEL/model.safetensors.index.json&quot;</code> | 检查 safetensors 权重索引文件存在，尚不验证索引内容或所有权重分片是否完整。 |
| 17 | <code>test -f &quot;$UTIL_DIR/gsm8k.py&quot;</code> | 检查项目内已有的 GSM8K 下载、预处理 Python 文件存在，不重新下载或改写该文件。 |
| 18 | <code>mkdir -p &quot;$RUN_DIR&quot; &quot;$DATA_DIR&quot;</code> | 创建运行目录和数据目录；`-p` 可创建缺少的父目录，目录已存在时不报错，也不会清空内容。 |
| 20 | <code># Keep existing Parquet bytes unchanged so checkpoint SHA256 remains valid.</code> | 注释：保留已有 Parquet 的原始字节，避免重写改变 SHA256，使已有生成结果无法通过完整数据集身份检查。 |
| 21 | <code>if [[ -f &quot;$DATA_DIR/train.parquet&quot; &amp;&amp; -f &quot;$DATA_DIR/test.parquet&quot; ]]; then</code> | 若训练集和测试集两个路径都为普通文件，优先进入复用分支，不论是否指定了新的原始数据来源。`&&` 表示两项条件都成立。 |
| 22 | <code>  echo &quot;Reusing existing GSM8K Parquet files: $DATA_DIR&quot;</code> | 打印已有数据将被复用的提示，不重新运行预处理；后面的数据检查仍会执行。 |
| 23 | <code>  if [[ -n &quot;$GSM8K_DATASET_PATH&quot; ]]; then</code> | 检查最终原始数据来源是否非空；`-n` 判断字符串长度是否大于零，用来决定是否额外提示来源未被读取。 |
| 24 | <code>    echo &quot;Existing Parquet files take precedence; raw source will not be read: $GSM8K_DATASET_PATH (use a new DATA_DIR to prepare it).&quot;</code> | 明确提示已有成套 Parquet 优先，本次不会读取指定原始数据来源。若确实要从该来源重新准备，必须改用新的 `DATA_DIR`，避免覆盖已有数据。 |
| 25 | <code>  fi</code> | 结束复用分支内的原始来源提示判断。 |
| 26 | <code>elif [[ -e &quot;$DATA_DIR/train.parquet&quot; &#124;&#124; -e &quot;$DATA_DIR/test.parquet&quot; ]]; then</code> | 若不满足两个普通文件齐全，但任一目标路径存在，则进入不完整数据分支。`-e` 判断路径是否存在，<code>&#124;&#124;</code> 表示任一条件成立，也会拦截同名目录等异常路径。 |
| 27 | <code>  echo &quot;Incomplete GSM8K preparation; use a new DATA_DIR instead of overwriting files.&quot; &gt;&amp;2</code> | 把不完整数据错误写到标准错误，提示使用新的 `DATA_DIR`；`>&2` 将当前命令的输出重定向至文件描述符 2。 |
| 28 | <code>  exit 1</code> | 以非零状态码 1 退出，拒绝覆盖或混合已有的不完整数据。 |
| 29 | <code>else</code> | 当前述条件均不成立，即两个目标路径都不存在时，进入首次预处理分支。 |
| 30 | <code>  preprocess_args=(--local_save_dir &quot;$DATA_DIR&quot;)</code> | 创建 Bash 参数数组 `preprocess_args`，初始包含 `--local_save_dir` 和目标目录两个独立参数。数组保留目录中的空格，避免拼接成命令字符串。 |
| 31 | <code>  if [[ -n &quot;$GSM8K_DATASET_PATH&quot; ]]; then</code> | 检查原始数据来源是否非空；有自定义来源时才追加输入参数，为空时保留官方默认来源。 |
| 32 | <code>    preprocess_args+=(--local_dataset_path &quot;$GSM8K_DATASET_PATH&quot;)</code> | 向参数数组追加 `--local_dataset_path` 及来源地址。官方脚本将执行 `datasets.load_dataset(来源, "main")`，因此来源必须能按该调用加载，而不是任意文件链接。 |
| 33 | <code>  fi</code> | 结束自定义原始数据来源参数的追加判断。 |
| 34 | <code>  python3 &quot;$UTIL_DIR/gsm8k.py&quot; &quot;${preprocess_args[@]}&quot;</code> | 运行项目内官方 `gsm8k.py`，`"${preprocess_args[@]}"` 把数组各元素作为独立参数传给 Python。未指定来源时加载 `openai/gsm8k` 的 `main` 配置；指定时改用该来源。脚本读取 train/test 的 `question`、`answer`，追加推理及 `####` 答案提示、提取数值答案，输出 `prompt`、`reward_model`、`extra_info` 等字段，再写成两份 Parquet；保留 `extra_info.index`，不新增输入顶层 `id`。 |
| 35 | <code>fi</code> | 结束数据复用、不完整拒绝或首次预处理的条件分支，随后统一检查输出数据。 |
| 37 | <code>python3 &quot;$UTIL_DIR/check_pruning_artifacts.py&quot; dataset &#92;</code> | 调用产物检查器的 `dataset` 子命令；行尾反斜杠将后面的物理行连接到同一条命令。检查失败返回非零并停止脚本。 |
| 38 | <code>  --data-dir &quot;$DATA_DIR&quot; --model &quot;$SOURCE_MODEL&quot; &#92;</code> | `--data-dir` 指定两份输出 Parquet 所在目录；`--model` 指定加载 tokenizer 和聊天模板的源模型目录。检查器使用 `AutoTokenizer.from_pretrained(..., trust_remote_code=True)`。 |
| 39 | <code>  --max-prompt-tokens &quot;$PROMPT_LENGTH&quot;</code> | 设置正整数 prompt token 上限。当前仍要求 train 为 7473 行、test 为 1319 行；每行 `prompt` 为非空消息列表，消息含非空字符串 `role` 和字符串 `content`。用 `apply_chat_template(..., tokenize=True, add_generation_prompt=True)` 逐条计数并检查预算。自定义来源不会放宽这些要求。 |
| 40 | <code>sha256sum &quot;$DATA_DIR/train.parquet&quot; &quot;$DATA_DIR/test.parquet&quot; &#92;</code> | 计算完整 train/test Parquet 原始文件字节的 SHA256，输出“哈希值 文件路径”。哈希涵盖整份文件，不仅是后续选中的题目；行尾反斜杠连接下一行的管道。 |
| 41 | <code>  &#124; tee &quot;$RUN_DIR/data.sha256&quot;</code> | 将校验值同时显示并写入 `$RUN_DIR/data.sha256`。未加 `-a`，会覆盖同名清单文件，但不改写 Parquet。该清单供人工核对，生成入口会自行重算完整输入文件的 SHA256。 |

## 02_collect_experts.sh：采集原模型热点专家并评分

输入：完整的 `train.parquet`、原模型、已有结果或可选额外 checkpoint。输出：专家路由日志、逐题回答 JSONL、生成完整性检查、训练集评分详情和汇总。当前入口将选择前的完整数据行位置作为 id；先按完整输入 SHA256 校验历史，再按指定范围移除已完成 id。还会校验已有生成元数据中的模型路径、采样参数及样例内容。TOPK_SAVE_PATH 只通过父进程环境设置，没有显式加入 Ray runtime_env；新建本机 Ray 通常继承，已有或远程 Ray 环境应实际核对。

| 行号 | 原始行 | 说明 |
| ---: | --- | --- |
| 1 | <code>#!/usr/bin/env bash</code> | 指定由 PATH 中找到的 bash 执行；通过 bash 显式运行时该行仅作为脚本标识。 |
| 2 | <code>set -euo pipefail</code> | 启用常见失败即停、未定义变量报错，以及管道内失败传播；if 条件等上下文仍有 Bash 的例外规则。 |
| 3 | <code>source &quot;$(dirname -- &quot;${BASH_SOURCE[0]}&quot;)/00_config.sh&quot;</code> | 按当前脚本所在目录加载 00_config.sh，在本 Shell 中取得公共路径，并要求 SOURCE_MODEL、RUN_DIR 已设置且非空。 |
| 5 | <code># Collection output, sample selection, and checkpoint import.</code> | 注释：下面这组设置管理采集文件、样例选择和额外 checkpoint 的导入。 |
| 6 | <code>export TOPK_SAVE_PATH=&quot;${TOPK_SAVE_PATH:-$RUN_DIR/topk_ids_by_layer}&quot;</code> | 导出路由热点日志目录；未设置或为空时使用 RUN_DIR/topk_ids_by_layer。需要路由记录实现读取它并写入专家 ID 日志。 |
| 7 | <code>export COLLECTION_RESULTS=&quot;${COLLECTION_RESULTS:-$RUN_DIR/train_responses.jsonl}&quot;</code> | 导出逐题 JSONL 结果文件路径；默认 RUN_DIR/train_responses.jsonl。文件同时是增量 checkpoint，已有合格记录会被自动读取。 |
| 8 | <code>export COLLECTION_SELECTION=&quot;${COLLECTION_SELECTION:-null}&quot;</code> | 导出采集样例范围，默认字符串 null 经 Hydra 解析为全量。可传 Python 切片 1:10:2 或位置列表 [0,3,10]；选择基于完整 train.parquet 的零基行位置。 |
| 9 | <code>export RESUME_PATH=&quot;${RESUME_PATH:-null}&quot;</code> | 导出额外历史结果文件路径，默认 null 表示不额外导入。它不关闭 COLLECTION_RESULTS 已有内容的自动续跑。 |
| 11 | <code># Inference topology, token budgets, and NPU runtime settings for collection.</code> | 注释：下面这组设置只配置当前采集阶段的并行、长度预算和 NPU 运行参数。 |
| 12 | <code>export NPU_COUNT=&quot;${NPU_COUNT:-16}&quot;</code> | 本次单机向 verl 声明使用的 NPU 数量，默认 16；不是自动探测得到的数量。 |
| 13 | <code>export TP_SIZE=&quot;${TP_SIZE:-2}&quot;</code> | 张量并行度默认 2，即一个 TP 推理组由 2 张设备协同处理模型张量。 |
| 14 | <code>export DP_SIZE=&quot;${DP_SIZE:-8}&quot;</code> | 数据并行度默认 8，表示内部有 8 个 TP 推理组；是否能充分利用这些组取决于实际请求并发。 |
| 15 | <code>export EP_SIZE=&quot;${EP_SIZE:-16}&quot;</code> | 专家并行度默认 16，用于配置 MoE 专家在设备间的分布；本例覆盖 16 设备的专家并行域。 |
| 16 | <code>export PP_SIZE=&quot;${PP_SIZE:-1}&quot;</code> | 流水线并行度默认 1，表示不把模型层再分成多个流水线阶段。 |
| 17 | <code>export PROMPT_LENGTH=&quot;${PROMPT_LENGTH:-512}&quot;</code> | 提示 token 预算默认 512；该值传给 rollout 的 prompt_length，须与数据准备阶段校验的长度相匹配。 |
| 18 | <code>export RESPONSE_LENGTH=&quot;${RESPONSE_LENGTH:-512}&quot;</code> | 单条回答的最大生成 token 数默认 512；定制入口同时把它用于请求的 max_tokens。 |
| 19 | <code>export MAX_MODEL_LEN=&quot;${MAX_MODEL_LEN:-$((PROMPT_LENGTH + RESPONSE_LENGTH))}&quot;</code> | 模型上下文上限默认等于 PROMPT_LENGTH 加 RESPONSE_LENGTH，即 1024；$((...)) 执行整数算术，外层已有值则保留。 |
| 20 | <code>export MAX_NUM_BATCHED_TOKENS=&quot;${MAX_NUM_BATCHED_TOKENS:-$MAX_MODEL_LEN}&quot;</code> | 引擎每调度轮最多处理的 token 预算默认取 MAX_MODEL_LEN；它不是整个数据集的 token 总量，也不是单条回答长度。 |
| 21 | <code>export ASCEND_RT_VISIBLE_DEVICES=&quot;${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}&quot;</code> | 默认使设备编号 0 到 15 对当前进程及继承其环境的子进程可见；调整数量时还应一起核对并行度与本机设备情况。 |
| 22 | <code>export PYTORCH_NPU_ALLOC_CONF=&quot;${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}&quot;</code> | 默认启用 torch_npu 分配器的 expandable_segments 选项，允许可扩展内存段以缓解部分内存碎片问题；保留外层已有设置。 |
| 24 | <code>test -f &quot;$DATA_DIR/train.parquet&quot;</code> | 检查训练 Parquet 是存在的普通文件；失败会使当前脚本停止，避免在缺少输入时启动推理。 |
| 25 | <code>test -f &quot;$SOURCE_MODEL/config.json&quot;</code> | 检查原模型目录中存在 config.json；它仅是存在性检查，不能替代模型权重或运行兼容性验证。 |
| 26 | <code>mkdir -p &quot;$RUN_DIR&quot;</code> | 递归创建 RUN_DIR；目录已经存在时不报错，不会清空其中内容。 |
| 27 | <code>stamp=&quot;$(date -u +%Y%m%dT%H%M%S_%N)&quot;</code> | 生成 UTC 时间戳，例如 YYYYMMDDTHHMMSS_纳秒字段，保存为本 Shell 的 stamp 变量，用来区分日志文件名。 |
| 29 | <code># This is the customized entry itself, not the installed upstream module.</code> | 注释：下一条命令直接执行 util 中修改过的 Python 文件，而不是已安装的官方模块入口。 |
| 30 | <code># Export TOPK_SAVE_PATH before creating local Ray processes.</code> | 注释：在创建本机 Ray 进程之前导出 TOPK_SAVE_PATH。当前入口没有把此变量显式放入 Ray runtime_env，已有或远程 Ray 的 worker 不能仅凭外层 export 保证继承。 |
| 31 | <code>python3 &quot;$UTIL_DIR/main_generation_server.py&quot; &#92;</code> | 用 Python 3 执行定制的单推理入口；行末反斜杠把后面各物理行连接成同一条命令。该入口逐题发送请求，每题成功后立即追加并 flush/fsync JSONL。 |
| 32 | <code>  data.train_files=&quot;$DATA_DIR/train.parquet&quot; &#92;</code> | 把完整 train.parquet 作为输入文件；train_files 是配置字段名，定制入口不会因此执行训练。输入 SHA256 在样例选择前按完整文件字节计算。 |
| 33 | <code>  data.prompt_key=prompt &#92;</code> | 指定读取每行的 prompt 字段作为消息列表，而不是把其他列当作模型输入。 |
| 34 | <code>  +data.output_path=&quot;$COLLECTION_RESULTS&quot; &#92;</code> | 新增 Hydra 配置项 data.output_path，设置结果及 checkpoint 的 JSONL 路径；加号用于添加原配置中没有的键。 |
| 35 | <code>  &quot;+data.selection=$COLLECTION_SELECTION&quot; &#92;</code> | 新增样例选择参数。整段双引号使切片或列表作为一个 Shell 参数传入，变量仍会展开；结果 id 保留完整输入中的原始行位置。 |
| 36 | <code>  &quot;+data.resume_path=$RESUME_PATH&quot; &#92;</code> | 新增额外 checkpoint 导入路径。入口先校验完整数据集 SHA256，再导入历史，并在本次选择中跳过已有 id；缺失或不一致的 SHA256 会失败退出。 |
| 37 | <code>  actor_rollout_ref.model.path=&quot;$SOURCE_MODEL&quot; &#92;</code> | 指定加载 SOURCE_MODEL 所指向的原模型，不是裁剪后的 OUTPUT_MODEL。 |
| 38 | <code>  actor_rollout_ref.rollout.name=vllm &#92;</code> | 选择 vLLM 作为 rollout 推理后端。 |
| 39 | <code>  actor_rollout_ref.rollout.mode=async &#92;</code> | 选择 verl 的 async rollout 服务接口；它与逐题串行发送请求、vLLM 内部的异步调度开关属于不同层次。 |
| 40 | <code>  actor_rollout_ref.rollout.dtype=bfloat16 &#92;</code> | 要求推理使用 bfloat16 数据类型；模型和当前后端需支持这种加载及计算方式。 |
| 41 | <code>  actor_rollout_ref.rollout.load_format=safetensors &#92;</code> | 指定从 safetensors 格式加载模型权重。 |
| 42 | <code>  actor_rollout_ref.rollout.tensor_model_parallel_size=&quot;$TP_SIZE&quot; &#92;</code> | 将 TP_SIZE 传给张量并行配置，默认每个 TP 推理组使用 2 张设备。 |
| 43 | <code>  actor_rollout_ref.rollout.data_parallel_size=&quot;$DP_SIZE&quot; &#92;</code> | 将 DP_SIZE 传给数据并行配置，默认在一个外层 rollout 副本内部配置 8 个 TP 推理组。 |
| 44 | <code>  actor_rollout_ref.rollout.expert_parallel_size=&quot;$EP_SIZE&quot; &#92;</code> | 将 EP_SIZE 传给专家并行配置，默认使用 16 设备的专家并行域；它不再额外乘入外层副本数量公式。 |
| 45 | <code>  actor_rollout_ref.rollout.pipeline_model_parallel_size=&quot;$PP_SIZE&quot; &#92;</code> | 将 PP_SIZE 传给流水线并行配置，默认 1。当前定制入口按 NPU_COUNT/(TP_SIZE×DP_SIZE×PP_SIZE) 创建外层副本，本例得到 1 个占 16 设备的副本。 |
| 46 | <code>  actor_rollout_ref.rollout.n=1 &#92;</code> | 每题只请求 1 个回答；定制入口也固定每条记录的 responses 只保存一个字符串。 |
| 47 | <code>  actor_rollout_ref.rollout.temperature=1.0 &#92;</code> | 设置采样温度为 1.0，即按该温度采样；此处并不是温度为零的贪心解码。 |
| 48 | <code>  actor_rollout_ref.rollout.top_p=1.0 &#92;</code> | 设置 top_p 为 1.0，即不通过更小的累计概率阈值裁掉候选词；它本身不保证结果确定性。 |
| 49 | <code>  actor_rollout_ref.rollout.prompt_length=&quot;$PROMPT_LENGTH&quot; &#92;</code> | 传入提示 token 预算，默认 512；不是选择多少道题。 |
| 50 | <code>  actor_rollout_ref.rollout.response_length=&quot;$RESPONSE_LENGTH&quot; &#92;</code> | 传入回答 token 上限，默认 512；回答遇到终止条件时可以更短。 |
| 51 | <code>  actor_rollout_ref.rollout.max_model_len=&quot;$MAX_MODEL_LEN&quot; &#92;</code> | 设置引擎模型上下文长度上限，默认 1024，需容纳提示和生成的回答。 |
| 52 | <code>  actor_rollout_ref.rollout.max_num_seqs=48 &#92;</code> | 设置引擎可调度的最大序列数为 48；当前入口仍是一题完成后再发送下一题，不会因此同时发出 48 道题。 |
| 53 | <code>  actor_rollout_ref.rollout.max_num_batched_tokens=&quot;$MAX_NUM_BATCHED_TOKENS&quot; &#92;</code> | 设置引擎单调度轮的 token 预算；该预算与 max_num_seqs、上下文长度共同约束引擎调度。 |
| 54 | <code>  actor_rollout_ref.rollout.gpu_memory_utilization=0.8 &#92;</code> | 设置 vLLM 设备内存利用率目标为 0.8；配置名虽然包含 gpu，本脚本实际选择的是 NPU 设备。 |
| 55 | <code>  actor_rollout_ref.rollout.enforce_eager=true &#92;</code> | 启用 eager 执行路径，关闭相应图执行优化；有助于观测实际 forward 的路由，但还需确认模型适配和热点记录代码有效。 |
| 56 | <code>  actor_rollout_ref.rollout.enable_chunked_prefill=false &#92;</code> | 关闭 chunked prefill，不把预填充阶段按该机制拆成多块执行。 |
| 57 | <code>  actor_rollout_ref.rollout.enable_prefix_caching=false &#92;</code> | 关闭前缀缓存，避免复用已有前缀的计算；它不等同于关闭正常生成过程中的 KV cache。 |
| 58 | <code>  +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=false &#92;</code> | 新增传给 vLLM 的 async_scheduling=false，关闭引擎内部的异步调度；不会把 verl rollout.mode=async 改成其他接口。 |
| 59 | <code>  trainer.device=npu &#92;</code> | 选择 trainer 使用的设备类型为 npu。 |
| 60 | <code>  trainer.n_gpus_per_node=&quot;$NPU_COUNT&quot; &#92;</code> | 声明本节点设备数为 NPU_COUNT；字段沿用 n_gpus_per_node 名字，但此处设备类型已设为 NPU。 |
| 61 | <code>  trainer.nnodes=1 &#92;</code> | 声明仅使用 1 个节点；这份脚本按单机设置资源。 |
| 62 | <code>  2&gt;&amp;1 &#124; tee &quot;$RUN_DIR/generation_${stamp}.log&quot;</code> | 把 Python 的标准错误合并到标准输出，再交给 tee 同时显示并写入带时间戳的生成日志。tee 默认覆盖同名文件；pipefail 让 Python 失败不被 tee 成功掩盖。 |
| 64 | <code>python3 &quot;$UTIL_DIR/check_pruning_artifacts.py&quot; generation &#92;</code> | 运行产物检查器的 generation 子命令，在评分及后续裁剪前验证本次选择的样例是否全部有完成结果。 |
| 65 | <code>  --dataset &quot;$DATA_DIR/train.parquet&quot; --results &quot;$COLLECTION_RESULTS&quot; &#92;</code> | 分别传入完整原始训练文件和结果 JSONL；检查器重算完整输入 SHA256、检查记录 id 合法且不重复，并要求每条记录恰有一个非空回答。 |
| 66 | <code>  --selection &quot;$COLLECTION_SELECTION&quot;</code> | 按采集时相同的选择范围检查结果覆盖情况；允许文件还包含范围外的历史结果，并报告它们的数量。此检查不计算准确率。 |
| 68 | <code># Score all completed records in this result file, including imported history.</code> | 注释：评分覆盖结果文件中全部已完成记录，包含额外导入或以往完成而不在本次选择范围内的记录。 |
| 69 | <code>python3 &quot;$UTIL_DIR/main_eval.py&quot; &#92;</code> | 执行定制离线评分入口；它读取已有回答和标准答案评分，不再次启动模型生成。 |
| 70 | <code>  data.path=&quot;$COLLECTION_RESULTS&quot; &#92;</code> | 指定待评分的完整结果 JSONL 文件；main_eval 不会自动按 COLLECTION_SELECTION 再筛选一遍。 |
| 71 | <code>  +data.details_path=&quot;$RUN_DIR/train_eval.details.jsonl&quot; &#92;</code> | 新增逐题评分详情的输出路径，保存各 id 的分数等信息，便于核对错误样例。 |
| 72 | <code>  +data.summary_path=&quot;$RUN_DIR/train_eval.summary.json&quot; &#92;</code> | 新增评分汇总 JSON 路径；对于 GSM8K 的二值分数，accuracy 为 correct/count，分母以此文件的 count 为准。 |
| 73 | <code>  2&gt;&amp;1 &#124; tee &quot;$RUN_DIR/train_eval_${stamp}.log&quot;</code> | 把评分标准输出和错误同时显示并写入带时间戳的训练集评分日志；这项训练集采集得分不能直接当作测试集基准准确率。 |

## 03_prune_model.sh：合并专家观测并重建裁剪模型

输入为原模型 `SOURCE_MODEL`、训练集 `DATA_DIR/train.parquet`、采集结果 JSONL 和专家路由日志。默认每个非 hash 层保留 32 个专家。输出为合并日志目录、`OUTPUT_MODEL` 中的新权重和裁剪清单，以及带时间戳的裁剪日志。

本脚本的模型结构参数针对当前 DeepSeek-V4 示例：43 层、每层原始 256 个路由专家、前 3 层为 hash 层。它不自动探测并适配其他结构；参数与源模型不符会报错。

| 行号 | 原始行 | 说明 |
| --- | --- | --- |
| 1 | <code>#!/usr/bin/env bash</code> | 直接执行文件时，通过当前 `PATH` 找到 Bash 解释器。用 `bash 03_prune_model.sh` 执行时，由命令中的 Bash 解释脚本。 |
| 2 | <code>set -euo pipefail</code> | 启用错误处理：通常在未处理的命令失败时退出，引用未定义变量时报错，并让管道返回其中最右侧失败命令的状态，避免 Python 失败被成功的 `tee` 掩盖。`-e` 在 `if` 条件、部分 `&&`/<code>&#124;&#124;</code> 场景等有例外。 |
| 3 | <code>source "$(dirname -- "${BASH_SOURCE[0]}")/00_config.sh"</code> | 在当前脚本的 Shell 中加载同目录的公共配置，计算 `PROJECT_ROOT`、`UTIL_DIR`，检查必填的 `SOURCE_MODEL`、`RUN_DIR`，并设置 `DATA_DIR`。`dirname` 根据当前脚本位置定位配置文件。 |
| 5 | <code># Pruning target; pass the same values to stage 04 when overriding defaults.</code> | 注释：本段设置裁剪目标。若使用非默认值，执行 04 测试时也要提供相同的 `TOP_N`、`OUTPUT_MODEL`。 |
| 6 | <code>export TOP_N="${TOP_N:-32}"</code> | 未设置或为空时，令 `TOP_N=32`；否则保留调用者给定的值，并向子进程导出。此值指每个非 hash 层保留的专家数，不是生成多个模型。 |
| 7 | <code>export OUTPUT_MODEL="${OUTPUT_MODEL:-$RUN_DIR/model-top${TOP_N}}"</code> | 指定裁剪模型输出目录，默认随 `TOP_N` 形成例如 `$RUN_DIR/model-top32` 的路径。重建程序要求目录不存在或为空，且不能等于源模型目录或位于源模型目录内部。 |
| 9 | <code># Match these inputs to the collection stage being pruned.</code> | 注释：后续结果文件、样例选择和路由日志必须与准备裁剪的采集过程对应。 |
| 10 | <code>export TOPK_SAVE_PATH="${TOPK_SAVE_PATH:-$RUN_DIR/topk_ids_by_layer}"</code> | 设置当前专家路由日志目录，默认与 02 采集脚本相同。此处作为日志合并工具的输入使用；本脚本不启动模型采集。 |
| 11 | <code>export COLLECTION_RESULTS="${COLLECTION_RESULTS:-$RUN_DIR/train_responses.jsonl}"</code> | 指定采集阶段保存的逐题结果 JSONL，用于在裁剪前检查生成是否完成及数据集身份是否一致。 |
| 12 | <code>export COLLECTION_SELECTION="${COLLECTION_SELECTION:-null}"</code> | 设置需要验证已完成的样例范围。`null` 表示训练集全部原始行，也可沿用采集时的切片或索引列表。此值不会过滤专家日志中的观测。 |
| 13 | <code>export NPU_COUNT="${NPU_COUNT:-16}"</code> | 设置采集日志的预期 rank 数，默认 16。此处用于日志完整性检查，不会申请或运行 16 张 NPU。 |
| 15 | <code>python3 "$UTIL_DIR/check_pruning_artifacts.py" generation &#92;</code> | 启动结果完整性检查子命令；末尾反斜杠把下面两行继续作为同一条 Python 命令的参数。 |
| 16 | <code>  --dataset "$DATA_DIR/train.parquet" --results "$COLLECTION_RESULTS" &#92;</code> | 指定完整训练集和结果文件。检查器计算输入文件字节 SHA256、验证每条结果的 SHA256 和合法且不重复的原始行 ID，并检查每题恰有一个非空字符串回答。 |
| 17 | <code>  --selection "$COLLECTION_SELECTION"</code> | 检查所选样例 ID 都有已完成结果；允许结果文件保留本次选择之外的历史结果。检查结果完整性和数据集身份，不评分，也不证明每条结果均有对应热点日志。 |
| 19 | <code>stamp="$(date -u +%Y%m%dT%H%M%S_%N)"</code> | 调用 `date` 生成 UTC 时间戳，例如日期、`T`、时分秒、下划线和纳秒字段，赋给当前 Shell 变量，用于区分合并目录和日志名。 |
| 20 | <code>merged_logs="${MERGED_LOG_DIR:-$RUN_DIR/topk_merged_${stamp}}"</code> | 设置本次合并日志输出目录。可由 `MERGED_LOG_DIR` 指定，否则创建带时间戳的路径；合并工具要求该目录此前不存在。 |
| 21 | <code># Include history from interrupted runs; exclude every warmup directory.</code> | 注释：合并当前日志及中断历史日志，排除预热目录。实际历史目录匹配规则见本节后面的说明。 |
| 22 | <code>python3 "$UTIL_DIR/merge_topk_logs.py" &#92;</code> | 启动日志合并工具，保留原始输入文件，把各次采集的同层同 rank 日志合并到新目录。应在采集进程停止写日志后执行。 |
| 23 | <code>  --capture "$TOPK_SAVE_PATH" --output "$merged_logs" &#92;</code> | 指定当前采集目录和新合并目录。工具还会读取符合命名规则的同级历史目录，记录输入与输出的 SHA256，并检查合并期间输入文件未变。 |
| 24 | <code>  --layers 43 --ranks "$NPU_COUNT"</code> | 要求层号为 0–42、rank 为 0 到 `NPU_COUNT-1`。默认检查合并后 43×16=688 个层/rank 组合均有非空观测；缺失或非法文件名会失败。 |
| 26 | <code>TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 "$UTIL_DIR/rebuild_top8.py" --self-test</code> | 仅为这条命令设置环境变量，禁止 PyTorch 自动加载设备后端插件，并运行小型自检：频次选择、并列顺序、专家及 gate 映射、hash 层保留、计数、坏日志拒绝和层覆盖。它不读取真实模型推理，也不验证裁剪模型准确率。 |
| 27 | <code>TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 "$UTIL_DIR/rebuild_top8.py" &#92;</code> | 再次为本条 Python 命令禁用设备后端自动加载，启动实际统计和 CPU 权重重建。文件名中的 `top8` 是历史名称，实际保留数量由下面的 `--top-k` 决定。 |
| 28 | <code>  --model "$SOURCE_MODEL" &#92;</code> | 指定完整原模型目录，读取其配置、Safetensors 权重索引及权重分片，作为新模型的来源。 |
| 29 | <code>  --logs "$merged_logs" &#92;</code> | 使用刚合并的日志，逐层汇总全部 rank 中每次记录的专家 ID 出现次数。日志中的专家 0 正常计数，不被当作填充删除。 |
| 30 | <code>  --output "$OUTPUT_MODEL" &#92;</code> | 指定新模型输出位置，写入裁剪权重、更新后的配置和索引，以及记录统计、映射和完成状态的 `pruning_manifest.json`。中断可能留下状态未完成的目录，不应直接当成可用模型。 |
| 31 | <code>  --top-k "$TOP_N" &#92;</code> | 对每个非 hash 层，按频次降序、原始专家 ID 升序打破并列，选择 Top N；选中专家再按原始 ID 升序映射为新 ID 0 到 N−1。每层至少需观测到 N 个不同专家，且 N 不得小于模型每 token 选择的专家数。 |
| 32 | <code>  --workers 8 &#92;</code> | 使用最多 8 个 CPU 进程并行统计各层日志。它不是 8 个推理实例或 8 张 NPU；后面的权重分片写入按程序循环处理。 |
| 33 | <code>  --layers 43 &#92;</code> | 断言源模型含 43 个主模型层，并要求日志覆盖全部这些层；并非将模型深度裁成 43 层。 |
| 34 | <code>  --ranks "$NPU_COUNT" &#92;</code> | 要求每层提供全部预期 rank 的日志，再把这些 rank 的观测池化计数；默认是 rank 0–15。 |
| 35 | <code>  --experts 256 &#92;</code> | 断言源模型每层原始路由专家数为 256，并检查日志专家 ID 落在 0–255。 |
| 36 | <code>  --hash-layers 3 &#92;</code> | 断言前 3 层是 hash 层并完整保留其 256 个专家及 hash 路由信息；其余 40 层按 Top N 裁剪。专家 `w1/w2/w3` 和 gate 的 `weight/bias` 使用一致的新旧 ID 映射。 |
| 37 | <code>  2&gt;&amp;1 &#124; tee "$RUN_DIR/pruning_${stamp}.log"</code> | 把 Python 的标准错误合并到标准输出，再通过 `tee` 同时显示并写入带时间戳的日志；无 `-a` 时覆盖同名日志。`pipefail` 使 Python 失败能令脚本退出。 |
| 39 | <code>python3 "$UTIL_DIR/check_pruning_artifacts.py" model &#92;</code> | 对输出模型执行只读结构检查：裁剪清单完成状态、每层专家数配置，以及权重索引指向的分片文件存在性。 |
| 40 | <code>  --model "$OUTPUT_MODEL" --top-k "$TOP_N"</code> | 检查指定输出模型符合 `[256,256,256,N,…,N]` 的 43 层专家数量布局；同时要求 Top N 在 6–256 范围。此检查不逐个读取权重验证数值、执行模型加载或测准确率，真实运行由 04 脚本完成。 |

日志合并只纳入当前 `TOPK_SAVE_PATH`，以及同级的 `<目录名>_previous_capture`、`<目录名>_previous_capture_<数字>` 目录；按当前目录在前、历史目录名的字典序在后合并。不匹配的目录（包括 warmup）不会加入。每个源日志原始字节保留并补一个分隔换行，且记录来源清单 `merge_manifest.json`。它不按样例去重：中断后重试的路由观测也可能贡献频次，因此这些计数表示实际记录的路由观测次数。

前三层保留全部专家意味着最终模型并非每层都恰有 N 个专家；其余非专家张量和 MTP 权重按当前重建实现保留，MTP 没有参与采集或裁剪，该输出用于普通解码。`TOP_N` 和 `OUTPUT_MODEL` 在本脚本内部导出后不会传回父 Shell；使用非默认目标时，应在调用 03、04 之前统一在外层 `export`。

## 04_test_pruned.sh：测试裁剪模型并评分

输入：03 阶段的裁剪模型、完整 `test.parquet`。输出：测试回答 JSONL、完整性检查、逐题评分详情及汇总。默认只测试前 8 题，用于验证模型是否能够完成推理；若需要完整测试，应将 SMOKE_SELECTION 设为 null，并以结果及汇总的实际覆盖范围为准。改换模型或采样配置时应使用相应的新结果文件，避免与已有 checkpoint 混用。

| 行号 | 原始行 | 说明 |
| ---: | --- | --- |
| 1 | <code>#!/usr/bin/env bash</code> | 指定由 PATH 中找到的 bash 执行；通过 bash 显式运行时该行仅作为脚本标识。 |
| 2 | <code>set -euo pipefail</code> | 启用常见失败即停、未定义变量报错和管道失败传播，使生成或检查失败时不继续完成后续步骤；Bash 条件判断等语境仍有例外。 |
| 3 | <code>source &quot;$(dirname -- &quot;${BASH_SOURCE[0]}&quot;)/00_config.sh&quot;</code> | 在当前 Shell 中加载公共配置，取得 PROJECT_ROOT、UTIL_DIR、SOURCE_MODEL、RUN_DIR 和 DATA_DIR；SOURCE_MODEL、RUN_DIR 必须事先设置且非空。 |
| 4 | <code>unset TOPK_SAVE_PATH</code> | 从当前 Shell 环境删除 TOPK_SAVE_PATH，使本阶段不继续向原模型采集目录追加热点；它不会删除已经采集的任何文件。 |
| 6 | <code># Match the pruning target from stage 03; each stage runs in its own shell.</code> | 注释：本阶段必须指向 03 阶段实际生成的模型；单独用 bash 启动的阶段具有各自的 Shell，03 的内部 export 不会传回父 Shell。 |
| 7 | <code>export TOP_N=&quot;${TOP_N:-32}&quot;</code> | 测试目标的 top n，默认 32。若裁剪时覆盖了 TOP_N，应在外层 export 或在 03、04 两阶段一致传入。 |
| 8 | <code>export OUTPUT_MODEL=&quot;${OUTPUT_MODEL:-$RUN_DIR/model-top${TOP_N}}&quot;</code> | 裁剪后模型目录默认 RUN_DIR/model-top${TOP_N}；外层已设置且非空的 OUTPUT_MODEL 会被保留，应与 03 的输出目录一致。 |
| 10 | <code># Pruned-model test selection, results, and evaluation outputs.</code> | 注释：下面配置测试题选择、回答结果文件和离线评分输出位置。 |
| 11 | <code>export SMOKE_SELECTION=&quot;${SMOKE_SELECTION:-:8}&quot;</code> | 默认选择完整测试文件的 :8，即零基位置 0 到 7。它只筛选推理样例，不新建一个 8 行数据集；设为 null 可选择完整测试集。 |
| 12 | <code>export SMOKE_RESULTS=&quot;${SMOKE_RESULTS:-$RUN_DIR/smoke_responses.jsonl}&quot;</code> | 测试回答及 checkpoint 的 JSONL 路径，默认 RUN_DIR/smoke_responses.jsonl；已有匹配记录会自动续跑，复用文件前需注意其对应模型和采样设置。 |
| 13 | <code>export TEST_EVAL_PREFIX=&quot;${TEST_EVAL_PREFIX:-$RUN_DIR/smoke_eval}&quot;</code> | 测试评分文件的公共路径前缀，默认 RUN_DIR/smoke_eval；后面分别追加 .details.jsonl 和 .summary.json。 |
| 15 | <code># Inference settings for the pruned model, independent of collection defaults.</code> | 注释：下面的推理参数在测试阶段独立设置；外层已有的非空环境变量仍可覆盖这些默认值。 |
| 16 | <code>export NPU_COUNT=&quot;${NPU_COUNT:-16}&quot;</code> | 向 verl 声明测试使用的 NPU 数量，默认 16，不会自动查询空闲设备数量。 |
| 17 | <code>export TP_SIZE=&quot;${TP_SIZE:-2}&quot;</code> | 张量并行度默认 2，由两张设备组成一个 TP 推理组。 |
| 18 | <code>export DP_SIZE=&quot;${DP_SIZE:-8}&quot;</code> | 数据并行度默认 8，即在外层 rollout 副本内配置 8 个 TP 推理组；逐题请求不会自动变成 8 题同时推理。 |
| 19 | <code>export EP_SIZE=&quot;${EP_SIZE:-16}&quot;</code> | 专家并行度默认 16，用于 MoE 专家的跨设备分布；需要当前裁剪模型和后端支持该配置。 |
| 20 | <code>export PP_SIZE=&quot;${PP_SIZE:-1}&quot;</code> | 流水线并行度默认 1，不额外分割流水线阶段。 |
| 21 | <code>export PROMPT_LENGTH=&quot;${PROMPT_LENGTH:-512}&quot;</code> | 测试提示 token 预算默认 512；与采集阶段变量同名，但由本脚本自行设置默认值。 |
| 22 | <code>export RESPONSE_LENGTH=&quot;${RESPONSE_LENGTH:-512}&quot;</code> | 测试每条回答生成 token 上限默认 512。 |
| 23 | <code>export MAX_MODEL_LEN=&quot;${MAX_MODEL_LEN:-$((PROMPT_LENGTH + RESPONSE_LENGTH))}&quot;</code> | 默认将模型上下文上限设置为提示预算加回答预算，即 1024；$((...)) 是 Shell 整数算术。 |
| 24 | <code>export MAX_NUM_BATCHED_TOKENS=&quot;${MAX_NUM_BATCHED_TOKENS:-$MAX_MODEL_LEN}&quot;</code> | 默认把引擎每轮调度的 token 预算设为 MAX_MODEL_LEN；它不是本次所有测试题的 token 配额。 |
| 25 | <code>export ASCEND_RT_VISIBLE_DEVICES=&quot;${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}&quot;</code> | 默认暴露设备编号 0 到 15 给本进程及继承环境的子进程；需要与 NPU_COUNT 及并行配置保持一致。 |
| 26 | <code>export PYTORCH_NPU_ALLOC_CONF=&quot;${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}&quot;</code> | 设置 torch_npu 分配器的 expandable_segments 选项，允许可扩展内存段以缓解部分内存碎片；外层已有非空设置优先。 |
| 28 | <code>test -f &quot;$DATA_DIR/test.parquet&quot;</code> | 检查完整 test.parquet 文件存在；缺失时停止，不启动模型测试。 |
| 29 | <code>python3 &quot;$UTIL_DIR/check_pruning_artifacts.py&quot; model &#92;</code> | 运行产物检查器的 model 子命令，先验证待测试模型的配置、权重索引和目标专家数量等结构条件。 |
| 30 | <code>  --model &quot;$OUTPUT_MODEL&quot; --top-k &quot;$TOP_N&quot;</code> | 指定检查 OUTPUT_MODEL，并按 TOP_N 核对专家配置；结构通过尚不能说明模型有正确输出或保留了原模型能力。 |
| 31 | <code>stamp=&quot;$(date -u +%Y%m%dT%H%M%S_%N)&quot;</code> | 生成用于本次测试和评分日志文件名的 UTC 时间戳，包含 %N 输出的纳秒字段。 |
| 33 | <code># Select from the complete test file so IDs and its full-file SHA256 are kept.</code> | 注释：直接读取完整测试文件后再选择样例，使结果 id 及完整文件 SHA256 保持与原始测试输入一致。 |
| 34 | <code>python3 &quot;$UTIL_DIR/main_generation_server.py&quot; &#92;</code> | 用 Python 3 运行定制生成入口；逐题发送请求，每题成功就将一条结果追加并 flush/fsync 到 JSONL，然后发送下一题。 |
| 35 | <code>  data.train_files=&quot;$DATA_DIR/test.parquet&quot; &#92;</code> | 输入完整 test.parquet；尽管字段名为 train_files，这个定制入口执行的是推理，不进行训练。 |
| 36 | <code>  data.prompt_key=prompt &#92;</code> | 从每条数据的 prompt 字段读取聊天消息列表作为模型输入。 |
| 37 | <code>  +data.output_path=&quot;$SMOKE_RESULTS&quot; &#92;</code> | 新增 data.output_path，指定 SMOKE_RESULTS 作为结果及 checkpoint 文件；原始数据、原始行位置 id 和完整文件 SHA256 会随结果保存。 |
| 38 | <code>  &quot;+data.selection=$SMOKE_SELECTION&quot; &#92;</code> | 传入测试样例选择范围。整段双引号保证参数不被 Shell 分词；默认 :8，对应完整测试文件中的 id 0 到 7。 |
| 39 | <code>  +data.resume_path=null &#92;</code> | 不导入另一个 checkpoint 文件；null 不会清空 SMOKE_RESULTS，现存输出中的合格结果仍会自动加载并跳过。 |
| 40 | <code>  actor_rollout_ref.model.path=&quot;$OUTPUT_MODEL&quot; &#92;</code> | 指定加载裁剪后的 OUTPUT_MODEL 目录，这也是本阶段实际验证的模型。 |
| 41 | <code>  actor_rollout_ref.rollout.name=vllm &#92;</code> | 选择 vLLM 作为测试推理后端。 |
| 42 | <code>  actor_rollout_ref.rollout.mode=async &#92;</code> | 使用 verl 的 async rollout 服务接口；当前定制入口发送样例的方式仍是逐题串行。 |
| 43 | <code>  actor_rollout_ref.rollout.dtype=bfloat16 &#92;</code> | 指定使用 bfloat16 数据类型加载及执行推理。 |
| 44 | <code>  actor_rollout_ref.rollout.load_format=safetensors &#92;</code> | 指定从 safetensors 格式加载权重。 |
| 45 | <code>  actor_rollout_ref.rollout.tensor_model_parallel_size=&quot;$TP_SIZE&quot; &#92;</code> | 把 TP_SIZE 传给张量并行配置，默认每组用 2 张设备。 |
| 46 | <code>  actor_rollout_ref.rollout.data_parallel_size=&quot;$DP_SIZE&quot; &#92;</code> | 把 DP_SIZE 传给数据并行配置，默认配置 8 个内部 TP 推理组。 |
| 47 | <code>  actor_rollout_ref.rollout.expert_parallel_size=&quot;$EP_SIZE&quot; &#92;</code> | 把 EP_SIZE 传给专家并行配置，默认使用 16 设备的专家并行域，不在外层副本数公式中额外相乘。 |
| 48 | <code>  actor_rollout_ref.rollout.pipeline_model_parallel_size=&quot;$PP_SIZE&quot; &#92;</code> | 把 PP_SIZE 传给流水线并行配置。定制入口的外层副本数为 NPU_COUNT/(TP_SIZE×DP_SIZE×PP_SIZE)，默认是 16/(2×8×1)=1。 |
| 49 | <code>  actor_rollout_ref.rollout.n=1 &#92;</code> | 为每道测试题生成一个回答；入口固定每个保存记录的 responses 长度为 1。 |
| 50 | <code>  actor_rollout_ref.rollout.temperature=1.0 &#92;</code> | 设置采样温度为 1.0；该测试采用采样，不是温度为零的贪心解码。 |
| 51 | <code>  actor_rollout_ref.rollout.top_p=1.0 &#92;</code> | 设置 top_p=1.0，不使用更小累计概率阈值进行候选词截断；不保证多次运行得到相同回答。 |
| 52 | <code>  actor_rollout_ref.rollout.prompt_length=&quot;$PROMPT_LENGTH&quot; &#92;</code> | 传入提示 token 预算，默认 512。 |
| 53 | <code>  actor_rollout_ref.rollout.response_length=&quot;$RESPONSE_LENGTH&quot; &#92;</code> | 设置单条回答的最大生成 token 数，默认 512，入口将其作为请求的 max_tokens。 |
| 54 | <code>  actor_rollout_ref.rollout.max_model_len=&quot;$MAX_MODEL_LEN&quot; &#92;</code> | 设置推理引擎的最大上下文长度，默认 1024；它与提示及生成长度限制要相容。 |
| 55 | <code>  actor_rollout_ref.rollout.max_num_seqs=48 &#92;</code> | 设置引擎最多调度 48 个序列；它是容量上限，不表示本脚本将同时提交 48 题。 |
| 56 | <code>  actor_rollout_ref.rollout.max_num_batched_tokens=&quot;$MAX_NUM_BATCHED_TOKENS&quot; &#92;</code> | 传入引擎每调度轮的最大 token 预算；它与单条回答最大长度是不同约束。 |
| 57 | <code>  actor_rollout_ref.rollout.gpu_memory_utilization=0.8 &#92;</code> | 设置 vLLM 设备内存利用率目标为 0.8；字段名中的 gpu 沿用上游名称，本例运行设备仍为 NPU。 |
| 58 | <code>  actor_rollout_ref.rollout.enforce_eager=true &#92;</code> | 启用 eager 执行，关闭对应图执行优化；这会影响执行路径和性能，不是准确率开关。 |
| 59 | <code>  actor_rollout_ref.rollout.enable_chunked_prefill=false &#92;</code> | 关闭 chunked prefill，不用该机制分块执行预填充。 |
| 60 | <code>  actor_rollout_ref.rollout.enable_prefix_caching=false &#92;</code> | 关闭前缀缓存，不复用相同提示前缀的计算；正常生成所需的 KV cache 仍可使用。 |
| 61 | <code>  +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=false &#92;</code> | 新增底层 vLLM 的 async_scheduling=false，关闭引擎内部异步调度；与 verl 的 async rollout 服务接口是不同配置。 |
| 62 | <code>  trainer.device=npu &#92;</code> | 选择 NPU 作为运行设备类型。 |
| 63 | <code>  trainer.n_gpus_per_node=&quot;$NPU_COUNT&quot; &#92;</code> | 声明本节点使用的设备数为 NPU_COUNT；沿用上游的 n_gpus_per_node 配置名。 |
| 64 | <code>  trainer.nnodes=1 &#92;</code> | 声明单节点运行，使总设备数等于 NPU_COUNT。 |
| 65 | <code>  2&gt;&amp;1 &#124; tee &quot;$RUN_DIR/smoke_${stamp}.log&quot;</code> | 将生成标准输出和错误合并，显示并写入带 UTC 时间戳的 smoke 日志；tee 默认覆盖同名日志，pipefail 保留生成失败的管道状态。 |
| 67 | <code>python3 &quot;$UTIL_DIR/check_pruning_artifacts.py&quot; generation &#92;</code> | 执行 generation 产物检查，在评分之前确认本次选择的题目都有合法完成结果。 |
| 68 | <code>  --dataset &quot;$DATA_DIR/test.parquet&quot; --results &quot;$SMOKE_RESULTS&quot; &#92;</code> | 传入完整测试 Parquet 和测试结果 JSONL；检查器重算完整文件 SHA256，核对记录的 SHA256、唯一且合法的 id，以及每题单个非空回答。 |
| 69 | <code>  --selection &quot;$SMOKE_SELECTION&quot;</code> | 以 SMOKE_SELECTION 定义要求完成的题目集合；结果文件中的其他历史记录允许存在并会计数，不在这里过滤或删除。 |
| 70 | <code>python3 &quot;$UTIL_DIR/main_eval.py&quot; &#92;</code> | 执行定制 main_eval 离线评分，读取现有回答和标准答案，不再次调用模型生成。 |
| 71 | <code>  data.path=&quot;$SMOKE_RESULTS&quot; &#92;</code> | 评分 SMOKE_RESULTS 中的全部完成记录，包含本次选择范围外的历史；main_eval 本身不重新读取原始测试 Parquet 验证 SHA256，前面的检查器负责输入比对。 |
| 72 | <code>  +data.details_path=&quot;$TEST_EVAL_PREFIX.details.jsonl&quot; &#92;</code> | 指定逐题评分详情文件为 TEST_EVAL_PREFIX.details.jsonl，保存每个 id 的评分信息。 |
| 73 | <code>  +data.summary_path=&quot;$TEST_EVAL_PREFIX.summary.json&quot; &#92;</code> | 指定汇总文件为 TEST_EVAL_PREFIX.summary.json；二值评分的 accuracy 为 correct/count。默认只测 8 题时，不能把该值表述为完整 GSM8K 测试准确率。 |
| 74 | <code>  2&gt;&amp;1 &#124; tee &quot;$RUN_DIR/smoke_eval_${stamp}.log&quot;</code> | 将评分标准输出和错误同时显示并写入带时间戳的 smoke_eval 日志；汇总和详情文件名本身不含时间戳，会按指定路径更新。 |

## 常见配置与续跑行为

### 指定原始 GSM8K 地址或复用已处理数据

`GSM8K_DATASET_PATH` 表示原始数据来源，`DATA_DIR` 表示预处理 Parquet 的输出或复用目录，两者不能混为一谈。01 接受零个或一个位置参数：非空位置参数优先于环境变量，位置参数为空或未提供时回退到环境变量，两者都为空时使用官方 `openai/gsm8k`。传入多于一个参数会打印用法并以状态码 2 退出。

可选下面任一种方式指定原始来源，示例路径请替换为容器内可见的实际数据目录：

```bash
# 方式一：传入一个原始来源，优先级最高。
bash "$PROJECT_ROOT/script/01_prepare_gsm8k.sh" "/mnt/share/datasets/gsm8k"

# 方式二：通过环境变量指定，仅作用于本条命令。
GSM8K_DATASET_PATH="/mnt/share/datasets/gsm8k" \
  bash "$PROJECT_ROOT/script/01_prepare_gsm8k.sh"
```

该参数最终传给官方 `gsm8k.py --local_dataset_path`，实际加载方式是 `datasets.load_dataset(来源, "main")`。来源须兼容此调用，可以是兼容的本地原始数据目录或 Hugging Face 数据集标识；必须提供 `main` 配置和 `train`、`test`，原始记录含字符串 `question`、`answer`，其中答案须含 `#### 数值`。它不是任意 HTTP 链接、单个 JSONL 文件或 `save_to_disk` 目录的通用导入入口。当前检查仍固定要求完整 GSM8K：train 7473 题、test 1319 题，并检查源模型模板编码后的 prompt token 预算。

如果已有预处理好的 `train.parquet`、`test.parquet`，直接把它们所在目录作为 `DATA_DIR`，准备脚本会复用并检查，不再走原始数据加载：

```bash
export DATA_DIR="/mnt/share/datasets/gsm8k_prepared"
bash "$PROJECT_ROOT/script/01_prepare_gsm8k.sh"
```

已有成套输出始终优先于指定原始来源；两者同时提供时，脚本会明确提示原始来源不会被读取。要更换原始来源并重新处理，应先设定新的 `DATA_DIR`，使输出与原有 Parquet 分离，并为独立实验使用新的运行及结果路径。只有一个输出文件存在时仍拒绝覆盖。续跑要保留原数据文件字节：生成入口检查完整输入 SHA256，重新处理后即使题目内容相同，文件字节变化也会导致历史结果不能续用。

### 切片和原始样例 ID

`COLLECTION_SELECTION=null` 选择完整训练集，`SMOKE_SELECTION=:8` 默认选择完整测试集的前 8 行。切片按 Python 的 `start:stop:step` 规则处理，`stop` 不包含在结果中；如 `1:10:2` 对应 ID `1,3,5,7,9`。列表 `[0,3,10]` 对应这些原始位置，不会重新编号成 `0,1,2`。也支持负索引与反向切片，按列表或切片产生的顺序请求；重复索引、越界列表索引或无效切片会报错。

例如，只采集指定训练样例并据此裁剪时，在调用者 Shell 设置下列变量，使 02 和 03 接收到同一选择：

```bash
export COLLECTION_SELECTION='[1,3,4,5,8]'
bash "$PROJECT_ROOT/script/02_collect_experts.sh"
# 上一步完成后再执行；03 会核对同一组选中 ID 的完成情况。
bash "$PROJECT_ROOT/script/03_prune_model.sh"
```

选择参数只限定需要生成和检查完成的样例，不会自动删除结果文件中的其他记录，也不会按这个列表过滤已有热点日志。独立的采集实验应使用独立运行目录。

### 现有输出续跑和额外 checkpoint 导入

| 场景 | 当前实现 |
| --- | --- |
| 输出 JSONL 不存在，`RESUME_PATH=null` | 创建结果文件，对选中样例逐题生成。 |
| 输出 JSONL 已有结果，`RESUME_PATH=null` | 校验现有记录，跳过本次选择中已经完成的 ID；不会清空结果文件。 |
| `RESUME_PATH` 指向另一个结果文件 | 先校验并导入其中尚未存在的记录，再从本次选择中去掉所有已完成 ID。同一 ID 的已存回答冲突时失败。 |
| 当前完整输入文件 SHA256 与历史不一致或历史缺少有效 SHA256 | 失败退出，不继续模型生成。选择相同题目也不能绕过完整数据集身份检查。 |
| 历史带有 `_generation` 元数据 | 还会比较样例内容摘要、模型路径及采样参数；模型路径相同本身不证明权重字节未变化。 |
| 输出 JSONL 最后一条因中断只写了一部分 | 生成入口可备份并修复不完整尾部，再续跑；其他损坏和无效记录会拒绝，不会任意忽略。 |

例如，checkpoint 中已有 ID `4,7`，本次选择 `[1,3,4,5,8]`，则只生成 `1,3,5,8`。ID `7` 也会作为历史记录保留在输出中；随后 `main_eval.py` 对该结果文件的全部完成记录评分，分母可能大于本次选择数量。对应参数可以这样设置，路径请替换为实际文件：

```bash
export COLLECTION_SELECTION='[1,3,4,5,8]'
export RESUME_PATH="$RUN_DIR/earlier_responses.jsonl"
export COLLECTION_RESULTS="$RUN_DIR/selected_responses.jsonl"
bash "$PROJECT_ROOT/script/02_collect_experts.sh"
```

额外导入的回答不会凭空生成对应路由日志。03 要使用覆盖该采集过程的当前及历史热点日志；结果完整性通过不等于热点覆盖已由样例逐个证明。重试产生的重复路由观测也无法通过结果 ID 精确去重。

### 自定义裁剪目标和完整测试

03、04 的 `TOP_N`、`OUTPUT_MODEL` 默认值分别在各自脚本中定义。要裁剪并测试同一个非默认目标，应在两阶段之前统一导出，例如：

```bash
export TOP_N=16
export OUTPUT_MODEL="$RUN_DIR/model-top16"
bash "$PROJECT_ROOT/script/03_prune_model.sh"
# 裁剪成功后，用与该模型匹配的设备及并行配置运行测试。
bash "$PROJECT_ROOT/script/04_test_pruned.sh"
```

测试完整 GSM8K test 时，可以只给 04 覆盖选择和结果路径，避免与默认 smoke 文件混淆：

```bash
SMOKE_SELECTION=null SMOKE_RESULTS="$RUN_DIR/test_responses.jsonl" \
TEST_EVAL_PREFIX="$RUN_DIR/test_eval" \
  bash "$PROJECT_ROOT/script/04_test_pruned.sh"
```

这里保留完整 `test.parquet`，结果 ID 与该完整文件的 SHA256 不变。评分范围以汇总中的 `input_path`、`count` 以及详情 ID 为准；对于官方 GSM8K 的二值评分，`accuracy=correct/count`。满量测试应完成 1319 题，默认 8 题测试只能验证这几个样例的加载、生成和评分过程。01 的数据检查、03 的算法自检及模型结构检查均不替代真实模型推理，也不能证明能力保留率。

上述逐行解释已对照同项目的 [gsm8k.py](../util/gsm8k.py)、[main_generation_server.py](../util/main_generation_server.py)、[main_eval.py](../util/main_eval.py)、[check_pruning_artifacts.py](../util/check_pruning_artifacts.py)、[merge_topk_logs.py](../util/merge_topk_logs.py) 和 [rebuild_top8.py](../util/rebuild_top8.py)。生成和评分入口基于固定 verl v0.10.0 提交 `769b3e600203af5257caad7b7cdb4588b75e4e2e`，仍会读取已安装 verl 的配置和推理后端。热点记录、逐层异构专家数及 gate bias 加载需要实际模型适配支持，具体要求见[主 README](../README_zh.md)。
