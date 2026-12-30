# 模型裁剪脚本逐行说明

本文解释 00—04 和共用服务函数 _vllm_service.sh 中每条非空行。表格行号与当前文件物理行号一致；空行只分隔代码。脚本必须在具有兼容 vLLM / vLLM-Ascend 的 Ascend 容器内执行。共享配置与数据预处理保持原有行为；02—04 改为原生 HTTP 路由采集与裁剪。

执行顺序：01 准备 GSM8K → 02 启动原模型服务、逐题保存回答及原生路由 → 03 统计已提交样例并裁剪 → 04 启动裁剪模型并测试。默认是单机 16 个逻辑 NPU、TP2/DP8/EP16/PP1；EP 由 vLLM 在 TP×DP 设备上组成，不再传入旧 verl 的 EP_SIZE。客户端逐题提交请求，并不同时发送 8 题。

SOURCE_MODEL 和 RUN_DIR 必须在父 Shell 中导出且非空；DATA_DIR 默认 RUN_DIR/data。00 只设置共用路径，阶段参数留在各自脚本。不同阶段通过 bash 启动时，内部 export 不会传回父 Shell；需要跨阶段共享的 COLLECTION_RESULTS、COLLECTION_SELECTION、TOP_N、OUTPUT_MODEL 请先在外层导出。

| 阶段 | 主要产物 |
| --- | --- |
| 01 | 每次覆盖 train/test Parquet，记录 data.sha256 |
| 02 | train_responses.jsonl、routed_experts/ 下逐题原始 HTTP 响应 gzip、train_eval.* |
| 03 | frequencies_时间戳/expert_frequencies.json、frequency_manifest.json、裁剪模型及 pruning_manifest.json |
| 04 | 默认完整 test 中前 8 题的 smoke_responses.jsonl、smoke_eval.* |

02 实际执行 vllm serve 时加入 --enable-return-routed-experts；原生路由由 choices[0].routed_experts 返回。02/04 均取消继承的 TOPK_SAVE_PATH，03 不读取 rank 文本日志或历史 warmup 目录。路由文件先落盘，JSONL 后提交；统计仅使用选中且已提交的样例引用，每个原始样例 ID 计一次。

02 默认 VLLM_PORT=8000，04 默认 8001；服务只监听 127.0.0.1。共用函数要求端口空闲，通过 setsid 创建本次服务专属进程组；退出只清理本次进程组，不停止已有任务。SERVER_START_TIMEOUT 默认 1800 秒。

环境预检要求 vLLM 至少 0.22.0 且 help 中存在原生路由开关。这只是 base64 NPY HTTP 格式的最低条件，不证明 Ascend、DeepSeek-V4 和并行布局适配已验证。首题缺少路由、shape 不符或专家 ID 越界会失败，不会提交该题。当前方法保持 prefix caching 开启；不要沿用旧方法关闭它的设置。PP 限定为 1，PCP/DCP 使用默认 1；不能在容器外另行打开本方法未支持的上下文并行。模型的 43 层、256 专家、每 token 6 专家、前三层 hash 是本例的校验契约，换模型时须同步修改结构参数和重建适配。

EP 不是额外再乘一次的设备维度：默认 TP2×DP8 使用 16 个设备，专家并行组覆盖这 16 个设备。裁剪后的学习型层专家数必须适合目标后端的 EP 分片。比如 Top8 通常应将测试拓扑同步改为 `NPU_COUNT=8 TP_SIZE=2 DP_SIZE=4 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`，不能沿用 EP16。这里只说明本例布局；实际支持仍取决于模型实现和目标 vLLM-Ascend 版本。

断点续跑须保留原始 Parquet 字节和 SHA256；不要重跑 01。只有回答而无原生路由文件的旧 checkpoint 无法作为本方法已完成的采集样例跳过。

Shell 常用语法：set -euo pipefail 使未处理错误和未设变量通常触发退出，并保留管道失败；变量:-默认值 保留外层非空覆盖值，变量:?提示 要求必填；双引号保留路径空格；数组通过整组双引号展开逐项传参；行尾反斜杠续行；2>&1 加 tee 同时显示并保存输出。生成入口使用 argparse 的 --选项 值；main_eval.py 继续使用原有 Hydra key=value / +key=value 语法。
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

## 01_prepare_gsm8k.sh：选择原始来源、每次预处理并覆盖数据

输入是源模型目录、可选原始 GSM8K 来源及共享路径。非空的第一个位置参数优先于环境变量 `GSM8K_DATASET_PATH`，两者未设置或为空时继续使用官方 `openai/gsm8k`。输出是 `$DATA_DIR/train.parquet`、`$DATA_DIR/test.parquet` 和 `$RUN_DIR/data.sha256`。前置检查通过后，每次运行都会调用 `gsm8k.py` 重新预处理并覆盖同名 Parquet，随后检查数据并记录 SHA256。`DATA_DIR` 在本阶段是输出目录；若只需直接使用已有 Parquet，应跳过 01，在 02 指定 `DATA_DIR`。本阶段不运行模型推理。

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
| 20 | <code># Always preprocess the selected source and overwrite existing Parquet files.</code> | 注释：每次都预处理当前选定的原始来源，并覆盖目标目录中的同名 Parquet。 |
| 21 | <code>preprocess_args=(--local_save_dir &quot;$DATA_DIR&quot;)</code> | 创建 Bash 参数数组 `preprocess_args`，初始包含 `--local_save_dir` 和目标目录两个独立参数。数组保留目录中的空格，避免拼接成命令字符串。 |
| 22 | <code>if [[ -n &quot;$GSM8K_DATASET_PATH&quot; ]]; then</code> | 检查原始数据来源是否非空；有自定义来源时才追加输入参数，为空时保留官方默认来源。 |
| 23 | <code>  preprocess_args+=(--local_dataset_path &quot;$GSM8K_DATASET_PATH&quot;)</code> | 向参数数组追加 `--local_dataset_path` 及来源地址。官方脚本将执行 `datasets.load_dataset(来源, "main")`，因此来源必须能按该调用加载，而不是任意文件链接。 |
| 24 | <code>fi</code> | 结束自定义原始数据来源参数的追加判断。 |
| 25 | <code>python3 &quot;$UTIL_DIR/gsm8k.py&quot; &quot;${preprocess_args[@]}&quot;</code> | 运行项目内官方 `gsm8k.py`，`"${preprocess_args[@]}"` 把数组各元素作为独立参数传给 Python。未指定来源时加载 `openai/gsm8k` 的 `main` 配置；指定时改用该来源。每次执行都会重新读取原始数据、预处理并写入 `$DATA_DIR/train.parquet`、`$DATA_DIR/test.parquet`，覆盖已有同名文件。处理会读取 `question`、`answer`，追加推理及 `####` 答案提示、提取数值答案，输出 `prompt`、`reward_model`、`extra_info` 等字段；保留 `extra_info.index`，不新增输入顶层 `id`。 |
| 27 | <code>python3 &quot;$UTIL_DIR/check_pruning_artifacts.py&quot; dataset &#92;</code> | 调用产物检查器的 `dataset` 子命令；行尾反斜杠将后面的物理行连接到同一条命令。检查失败返回非零并停止脚本。 |
| 28 | <code>  --data-dir &quot;$DATA_DIR&quot; --model &quot;$SOURCE_MODEL&quot; &#92;</code> | `--data-dir` 指定两份输出 Parquet 所在目录；`--model` 指定加载 tokenizer 和聊天模板的源模型目录。检查器使用 `AutoTokenizer.from_pretrained(..., trust_remote_code=True)`。 |
| 29 | <code>  --max-prompt-tokens &quot;$PROMPT_LENGTH&quot;</code> | 设置正整数 prompt token 上限。当前仍要求 train 为 7473 行、test 为 1319 行；每行 `prompt` 为非空消息列表，消息含非空字符串 `role` 和字符串 `content`。用 `apply_chat_template(..., tokenize=True, add_generation_prompt=True)` 逐条计数并检查预算。自定义来源不会放宽这些要求。 |
| 30 | <code>sha256sum &quot;$DATA_DIR/train.parquet&quot; &quot;$DATA_DIR/test.parquet&quot; &#92;</code> | 计算完整 train/test Parquet 原始文件字节的 SHA256，输出“哈希值 文件路径”。哈希涵盖整份文件，不仅是后续选中的题目；行尾反斜杠连接下一行的管道。 |
| 31 | <code>  &#124; tee &quot;$RUN_DIR/data.sha256&quot;</code> | 将校验值同时显示并写入 `$RUN_DIR/data.sha256`。未加 `-a`，会覆盖同名清单文件，但不改写 Parquet。该清单供人工核对，生成入口会自行重算完整输入文件的 SHA256。 |


## 02_collect_experts.sh

本阶段启动一个由当前脚本拥有的 vLLM HTTP 服务，客户端逐题向 `/v1/chat/completions` 发送 `n=1`、非流式请求，并要求完整路由从 prompt 位置 0 返回。每题路由的形状必须为 `(P+G-1,43,6)`，其中 P/G 分别为服务端报告的输入/输出 token 数；最后一个采样 token 没有下一次前向，因此不占路由行。路由原始响应先保存为 gzip 文件，随后结果记录携带其路径和 SHA256 增量提交。采集完毕后停止自有服务，再检查覆盖范围并统计已保存回答的准确率。

| 行号 | 原始行 | 说明 |
| --- | --- | --- |
| 1 | <code>#!/usr/bin/env bash</code> | 直接执行时通过 PATH 寻找 Bash；显式 bash 调用时由该解释器执行。 |
| 2 | <code>set -euo pipefail</code> | 开启严格错误处理和管道失败传播，避免 tee 掩盖 Python 错误。 |
| 3 | <code>source "$(dirname -- "${BASH_SOURCE[0]}")/00_config.sh"</code> | 加载共用路径并检查 SOURCE_MODEL、RUN_DIR 必填。 |
| 4 | <code>source "$PROJECT_ROOT/script/_vllm_service.sh"</code> | 加载服务预检、启动、等待和清理函数；此时尚未启动服务。 |
| 6 | <code># Native HTTP routes replace the old patched forward-pass text logger.</code> | 注释：通过 HTTP 原生返回路由，替代原先在前向中打补丁写文本的方式。 |
| 7 | <code>unset TOPK_SAVE_PATH</code> | 取消旧文本日志开关，避免已有旧 hook 写盘；本次仅采集原生响应。 |
| 8 | <code>export COLLECTION_RESULTS="${COLLECTION_RESULTS:-$RUN_DIR/train_responses.jsonl}"</code> | 设置增量结果 JSONL 路径，默认 RUN_DIR/train_responses.jsonl；相同路径重跑按已完成 ID 续跑；非空外层值优先。 |
| 9 | <code>export COLLECTION_SELECTION="${COLLECTION_SELECTION:-null}"</code> | 设置完整 train 文件的 Python 索引选择，null 为全量；需在 02/03 使用同一值；非空外层值优先。 |
| 10 | <code>export RESUME_PATH="${RESUME_PATH:-null}"</code> | 设置可选导入其他已有结果文件，null 表示不额外导入；非空外层值优先。 |
| 11 | <code>export ROUTES_DIR="${ROUTES_DIR:-$RUN_DIR/routed_experts}"</code> | 设置逐题原始 HTTP 路由响应 gzip 目录，默认 RUN_DIR/routed_experts；非空外层值优先。 |
| 13 | <code># This example uses one 16-device server with TP2 / DP8 / EP16 / PP1.</code> | 注释：本例启动一个使用 16 个设备的服务，内部拓扑为 TP2、DP8、EP16、PP1。 |
| 14 | <code>export NPU_COUNT="${NPU_COUNT:-16}"</code> | 设置本次服务的逻辑 NPU 总数，默认 16，必须等于 TP×DP×PP 和可见设备数；非空外层值优先。 |
| 15 | <code>export TP_SIZE="${TP_SIZE:-2}"</code> | 设置每个推理实例的张量并行度，默认 2；非空外层值优先。 |
| 16 | <code>export DP_SIZE="${DP_SIZE:-8}"</code> | 设置数据并行推理实例数，默认 8，即 8 个 TP2 推理实例；非空外层值优先。 |
| 17 | <code>export PP_SIZE="${PP_SIZE:-1}"</code> | 设置流水线并行度，限定为 1；非空外层值优先。 |
| 18 | <code>export PROMPT_LENGTH="${PROMPT_LENGTH:-512}"</code> | 设置提示 token 预算，默认 512，与回答预算一起决定总长度；非空外层值优先。 |
| 19 | <code>export RESPONSE_LENGTH="${RESPONSE_LENGTH:-512}"</code> | 设置每题最大生成 token 数，默认 512；非空外层值优先。 |
| 20 | <code>export MAX_MODEL_LEN="${MAX_MODEL_LEN:-$((PROMPT_LENGTH + RESPONSE_LENGTH))}"</code> | 设置提示加回答的总 token 长度上限，默认两项预算之和；非空外层值优先。 |
| 21 | <code>export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-$MAX_MODEL_LEN}"</code> | 设置引擎每次调度的 token 预算，默认 MAX_MODEL_LEN；非空外层值优先。 |
| 22 | <code>export MAX_NUM_SEQS="${MAX_NUM_SEQS:-48}"</code> | 设置引擎并发序列上限，默认 48，不改变客户端逐题提交方式；非空外层值优先。 |
| 23 | <code>export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"</code> | 设置 vLLM 设备内存利用率，默认 0.8；Ascend 后端沿用该参数名；非空外层值优先。 |
| 24 | <code>export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"</code> | 设置当前进程可见的逻辑 NPU，默认 0 到 15；拓扑变化时应同步设置；非空外层值优先。 |
| 25 | <code>export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"</code> | 设置 torch-npu 内存分配策略，默认 expandable_segments:True；非空外层值优先。 |
| 26 | <code>export VLLM_PORT="${VLLM_PORT:-8000}"</code> | 设置本地服务端口，02 默认 8000、04 默认 8001；非空外层值优先。 |
| 27 | <code>export SERVER_START_TIMEOUT="${SERVER_START_TIMEOUT:-1800}"</code> | 设置最长服务就绪等待秒数，默认 1800；非空外层值优先。 |
| 28 | <code>export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-pruning-model}"</code> | 设置 HTTP API 模型名，默认 pruning-model；与权重目录路径分开；非空外层值优先。 |
| 29 | <code>export TEMPERATURE="${TEMPERATURE:-1.0}"</code> | 设置采样温度，默认 1.0；续跑应保持相同；非空外层值优先。 |
| 30 | <code>export TOP_P="${TOP_P:-1.0}"</code> | 设置 top-p 采样阈值，默认 1.0；续跑应保持相同；非空外层值优先。 |
| 31 | <code>export SEED="${SEED:-0}"</code> | 设置服务与请求种子，默认 0；不保证跨版本数值完全一致；非空外层值优先。 |
| 33 | <code>test -f "$DATA_DIR/train.parquet"</code> | 检查所需输入文件存在；缺失时结束阶段。 |
| 34 | <code>test -f "$SOURCE_MODEL/config.json"</code> | 检查所需输入文件存在；缺失时结束阶段。 |
| 35 | <code>mkdir -p "$RUN_DIR"</code> | 创建输出目录，已存在时保留内容。 |
| 36 | <code>stamp="$(date -u +%Y%m%dT%H%M%S_%N)"</code> | 生成 UTC 时间戳和纳秒后缀，区分本次日志及默认频次目录。 |
| 37 | <code>start_vllm_service "$SOURCE_MODEL" true "$RUN_DIR/vllm_collect_${stamp}.log"</code> | 预检并启动原模型服务，开启原生路由返回，等待健康就绪。 |
| 39 | <code># The server command in _vllm_service.sh includes --enable-return-routed-experts.</code> | 注释：服务端路由开关由共用函数添加，下面的参数数组配置的是客户端。 |
| 40 | <code>generation_args=(</code> | 开始构造生成客户端参数数组，保持各个路径/值作为独立参数。 |
| 41 | <code>  --dataset "$DATA_DIR/train.parquet"</code> | 指定完整 Parquet，保留完整文件指纹和切片前原始行 ID。 |
| 42 | <code>  --model "$SOURCE_MODEL"</code> | 指定源模型路径，记录结果中的模型身份并用于续跑校验；实际权重由前面的服务加载。 |
| 43 | <code>  --server-url "$SERVER_URL"</code> | 连接本脚本启动并已就绪的本地 HTTP 服务。 |
| 44 | <code>  --served-model-name "$SERVED_MODEL_NAME"</code> | 设置 HTTP 请求/服务的模型名，二者必须一致。 |
| 45 | <code>  --output "$COLLECTION_RESULTS"</code> | 指定增量结果 JSONL；文件已存在时先严格校验，再跳过已有的原始样例 ID，不覆盖已完成记录。 |
| 46 | <code>  --selection "$COLLECTION_SELECTION"</code> | 按原始行位置选择样例；null 为全量，生成结果仍保留原始 ID。 |
| 47 | <code>  --capture-routed-experts</code> | 要求原生路由存在并通过严格校验，否则不提交该题结果。 |
| 48 | <code>  --routes-dir "$ROUTES_DIR"</code> | 指定原始 HTTP 响应 gzip 保存目录。 |
| 49 | <code>  --temperature "$TEMPERATURE"</code> | 设置采样温度，默认 1.0；续跑时须保持一致。 |
| 50 | <code>  --top-p "$TOP_P"</code> | 传入 top-p 采样阈值。 |
| 51 | <code>  --max-tokens "$RESPONSE_LENGTH"</code> | 限制每题最大输出 token 数，默认 512；不修改输入 Parquet。 |
| 52 | <code>  --seed "$SEED"</code> | 传入请求种子。 |
| 53 | <code>  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3</code> | 指定原生路由校验契约：43 层、原始逻辑专家 ID 范围 0—255、每 token 返回 6 个专家、前三层为 hash 路由；其余层同时检查 top-k 专家不重复。 |
| 54 | <code>)</code> | 结束参数数组。 |
| 55 | <code>if [[ "$RESUME_PATH" != null &amp;&amp; -n "$RESUME_PATH" ]]; then</code> | 仅当 RESUME_PATH 非空且不为 null 时进入分支。 |
| 56 | <code>  generation_args+=(--resume-path "$RESUME_PATH")</code> | 追加已有结果文件路径；先校验身份和路由，随后导入并跳过已完成 ID。 |
| 57 | <code>fi</code> | 结束条件分支。 |
| 58 | <code>python3 "$UTIL_DIR/main_generation_server.py" "${generation_args[@]}" \</code> | 运行逐题 HTTP 客户端，n=1、非流式，先保存路由文件再 fsync 提交 JSONL。 |
| 59 | <code>  2&gt;&amp;1 &#124; tee "$RUN_DIR/generation_${stamp}.log"</code> | 合并标准错误与输出，同时显示并写日志；pipefail 保留客户端/评测失败。 |
| 60 | <code>stop_vllm_service</code> | 结束本脚本启动的服务及其进程组，释放设备，不停止已有任务。 |
| 62 | <code>python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \</code> | 离线检查刚保存的生成结果，不启动推理。 |
| 63 | <code>  --dataset "$DATA_DIR/train.parquet" --results "$COLLECTION_RESULTS" \</code> | 指定完整输入 Parquet 及对应 JSONL，用于核对数据集 SHA256、样例 ID 和结果覆盖范围。 |
| 64 | <code>  --selection "$COLLECTION_SELECTION" --require-routes</code> | 要求选中 ID 全部已有结果；`--require-routes` 进一步验证原生路由文件、哈希、形状和样例关联，缺失时失败。 |
| 65 | <code>python3 "$UTIL_DIR/main_eval.py" \</code> | 执行原有 verl GSM8K 规则评测，仍使用 Hydra 参数。 |
| 66 | <code>  data.path="$COLLECTION_RESULTS" \</code> | 指定评分结果 JSONL，实际题数以成功保存记录为准。 |
| 67 | <code>  +data.details_path="$RUN_DIR/train_eval.details.jsonl" \</code> | 新增 Hydra 逐题评分明细 JSONL 输出路径。 |
| 68 | <code>  +data.summary_path="$RUN_DIR/train_eval.summary.json" \</code> | 新增 Hydra 评分汇总 JSON 输出路径，包含实际 count、correct、accuracy 等。 |
| 69 | <code>  2&gt;&amp;1 &#124; tee "$RUN_DIR/train_eval_${stamp}.log"</code> | 合并标准错误与输出，同时显示并写日志；pipefail 保留客户端/评测失败。 |

## 03_prune_model.sh

本阶段不启动模型服务。先检查采集结果覆盖所选 ID，读取每条已提交记录引用的原始路由，再按原始专家 ID 汇总逐层 prompt、decode 和 total 频次。裁剪器使用 total 频次排名，保留前三个 hash 层全部 256 个专家，后续 40 层各保留 Top n；权重、gate 及 gate bias 采用同一份专家映射。频次和模型输出应使用新目录，避免混入旧统计或覆盖旧模型。

| 行号 | 原始行 | 说明 |
| --- | --- | --- |
| 1 | <code>#!/usr/bin/env bash</code> | 直接执行时通过 PATH 寻找 Bash；显式 bash 调用时由该解释器执行。 |
| 2 | <code>set -euo pipefail</code> | 开启严格错误处理和管道失败传播，避免 tee 掩盖 Python 错误。 |
| 3 | <code>source "$(dirname -- "${BASH_SOURCE[0]}")/00_config.sh"</code> | 加载共用路径并检查 SOURCE_MODEL、RUN_DIR 必填。 |
| 5 | <code># Match the pruning target in stage 04 when overriding these defaults.</code> | 注释：若覆盖下面的裁剪目标，04 测试阶段也须传入相同目标。 |
| 6 | <code>export TOP_N="${TOP_N:-32}"</code> | 设置学习型 MoE 层保留的专家数，默认 32；前三层 hash 专家全部保留；非空外层值优先。 |
| 7 | <code>export OUTPUT_MODEL="${OUTPUT_MODEL:-$RUN_DIR/model-top${TOP_N}}"</code> | 设置裁剪模型目录，默认 RUN_DIR/model-topN；03 与 04 应使用相同值；非空外层值优先。 |
| 8 | <code>export COLLECTION_RESULTS="${COLLECTION_RESULTS:-$RUN_DIR/train_responses.jsonl}"</code> | 指定 02 已保存的结果 JSONL，必须与实际采集结果一致；本阶段只读取它，不生成或续跑回答。 |
| 9 | <code>export COLLECTION_SELECTION="${COLLECTION_SELECTION:-null}"</code> | 设置完整 train 文件的 Python 索引选择，null 为全量；需在 02/03 使用同一值；非空外层值优先。 |
| 11 | <code>python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \</code> | 裁剪前再次检查采集产物，失败则不继续统计或写模型。 |
| 12 | <code>  --dataset "$DATA_DIR/train.parquet" --results "$COLLECTION_RESULTS" \</code> | 指定采集使用的完整 Parquet 及结果 JSONL，用于核对数据集身份和原始行 ID。 |
| 13 | <code>  --selection "$COLLECTION_SELECTION" --require-routes</code> | 要求所选 ID 全部完成，并严格验证对应原生路由文件；不会把缺失路由当作零频次。 |
| 15 | <code>stamp="$(date -u +%Y%m%dT%H%M%S_%N)"</code> | 生成 UTC 时间戳和纳秒后缀，区分本次日志及默认频次目录。 |
| 16 | <code>frequency_dir="${FREQUENCY_DIR:-$RUN_DIR/frequencies_${stamp}}"</code> | 设置新频次目录，可用 FREQUENCY_DIR 覆盖，默认按时间戳创建。 |
| 17 | <code># Only committed, selected sample IDs contribute, once per sample.</code> | 注释：只统计已提交且本次选中的样例，每个原始 ID 只计算一次。 |
| 18 | <code>python3 "$UTIL_DIR/merge_topk_logs.py" \</code> | 汇总选中且已提交的原生路由，每个样例一次；沿用旧文件名，但不再合并 rank 文本。 |
| 19 | <code>  --results "$COLLECTION_RESULTS" --output "$frequency_dir" \</code> | 只统计该结果文件引用的已提交路由，将频次数组和带输入哈希的清单写入新的频次目录；不扫描孤立响应文件。 |
| 20 | <code>  --dataset "$DATA_DIR/train.parquet" --selection "$COLLECTION_SELECTION" \</code> | 使用完整数据集校验 SHA256，并只对本次选择的原始 ID 统计；结果中已导入但本次未选中的 ID 不计入频次。 |
| 21 | <code>  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3</code> | 要求路由对应本例的 43 层、256 原始专家和 top-6 结构；前三层按 hash 层处理，后续层检查 top-k 专家不重复。 |
| 23 | <code>TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 "$UTIL_DIR/rebuild_top8.py" --self-test</code> | 仅当前 Python 禁用设备后端自动加载，运行重建器 CPU 自检。 |
| 24 | <code>TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 "$UTIL_DIR/rebuild_top8.py" \</code> | 仅当前 Python 禁用设备后端自动加载，启动按频次重建权重，不运行 NPU 推理。 |
| 25 | <code>  --model "$SOURCE_MODEL" \</code> | 指定参与采集的完整 BF16 源模型，从其中读取并重写选中专家的权重、gate 和 bias；不下载模型。 |
| 26 | <code>  --frequencies "$frequency_dir/expert_frequencies.json" \</code> | 读取原生路由汇总的 expert_frequencies.json，使用逐层 total 频次选专家。 |
| 27 | <code>  --output "$OUTPUT_MODEL" \</code> | 指定本次输出；频次目录及模型目录要求使用新位置，避免覆盖既有产物。 |
| 28 | <code>  --top-k "$TOP_N" \</code> | 指定学习型 MoE 层保留的专家数。 |
| 29 | <code>  --workers 8 \</code> | 保留的兼容参数，当前原生频次已提前汇总；它既不代表采集 rank 数，也不启用 8 路权重写入并发。 |
| 30 | <code>  --layers 43 --experts 256 --hash-layers 3 \</code> | 指定 43 层、原始每层 256 专家，前三层 hash 专家全部保留；其余层按 `--top-k` 裁剪。 |
| 31 | <code>  2&gt;&amp;1 &#124; tee "$RUN_DIR/pruning_${stamp}.log"</code> | 合并标准错误与输出，同时显示并写日志；pipefail 保留客户端/评测失败。 |
| 33 | <code>python3 "$UTIL_DIR/check_pruning_artifacts.py" model \</code> | 检查裁剪后配置、专家布局、权重索引及被引用分片；结构通过不代表实际推理或任务质量已验证。 |
| 34 | <code>  --model "$OUTPUT_MODEL" --top-k "$TOP_N"</code> | 指定刚写出的模型目录和预期学习型层专家数，核对是否与裁剪目标一致。 |

## 04_test_pruned.sh

默认对完整 GSM8K test 的前 8 个原始 ID 进行生成和评分，用于验证裁剪模型能够加载并回答。本阶段关闭专家返回，不保存路由响应。结果仍携带完整 test 文件的 SHA256，并支持从同一 JSONL 续跑；8 题准确率不能当作完整 1,319 题成绩。完整评测可将 `SMOKE_SELECTION=null`，并为 `SMOKE_RESULTS`、`TEST_EVAL_PREFIX` 指定独立路径。

| 行号 | 原始行 | 说明 |
| --- | --- | --- |
| 1 | <code>#!/usr/bin/env bash</code> | 直接执行时通过 PATH 寻找 Bash；显式 bash 调用时由该解释器执行。 |
| 2 | <code>set -euo pipefail</code> | 开启严格错误处理和管道失败传播，避免 tee 掩盖 Python 错误。 |
| 3 | <code>source "$(dirname -- "${BASH_SOURCE[0]}")/00_config.sh"</code> | 加载共用路径并检查 SOURCE_MODEL、RUN_DIR 必填。 |
| 4 | <code>source "$PROJECT_ROOT/script/_vllm_service.sh"</code> | 加载服务预检、启动、等待和清理函数；此时尚未启动服务。 |
| 5 | <code>unset TOPK_SAVE_PATH</code> | 取消继承的旧文本日志开关；本阶段也不请求原生路由，仅测试回答。 |
| 7 | <code># Match the target produced by stage 03.</code> | 注释：下面的模型路径和 Top n 应与 03 实际产物相同。 |
| 8 | <code>export TOP_N="${TOP_N:-32}"</code> | 设置学习型 MoE 层保留的专家数，默认 32；前三层 hash 专家全部保留；非空外层值优先。 |
| 9 | <code>export OUTPUT_MODEL="${OUTPUT_MODEL:-$RUN_DIR/model-top${TOP_N}}"</code> | 设置裁剪模型目录，默认 RUN_DIR/model-topN；03 与 04 应使用相同值；非空外层值优先。 |
| 10 | <code>export SMOKE_SELECTION="${SMOKE_SELECTION:-:8}"</code> | 设置完整 test 文件的索引选择，默认 :8；null 表示完整 1319 题；非空外层值优先。 |
| 11 | <code>export SMOKE_RESULTS="${SMOKE_RESULTS:-$RUN_DIR/smoke_responses.jsonl}"</code> | 设置测试结果 JSONL 路径，默认 RUN_DIR/smoke_responses.jsonl；非空外层值优先。 |
| 12 | <code>export TEST_EVAL_PREFIX="${TEST_EVAL_PREFIX:-$RUN_DIR/smoke_eval}"</code> | 设置测试评分明细与汇总文件前缀，默认 RUN_DIR/smoke_eval；非空外层值优先。 |
| 14 | <code># These defaults are independent of the source-model collection process.</code> | 注释：测试阶段单独设置推理默认值，不会从先前用另一个 Bash 进程运行的 02 自动继承内部变量。 |
| 15 | <code>export NPU_COUNT="${NPU_COUNT:-16}"</code> | 设置本次服务的逻辑 NPU 总数，默认 16，必须等于 TP×DP×PP 和可见设备数；非空外层值优先。 |
| 16 | <code>export TP_SIZE="${TP_SIZE:-2}"</code> | 设置每个推理实例的张量并行度，默认 2；非空外层值优先。 |
| 17 | <code>export DP_SIZE="${DP_SIZE:-8}"</code> | 设置数据并行推理实例数，默认 8，即 8 个 TP2 推理实例；非空外层值优先。 |
| 18 | <code>export PP_SIZE="${PP_SIZE:-1}"</code> | 设置流水线并行度，限定为 1；非空外层值优先。 |
| 19 | <code>export PROMPT_LENGTH="${PROMPT_LENGTH:-512}"</code> | 设置提示 token 预算，默认 512，与回答预算一起决定总长度；非空外层值优先。 |
| 20 | <code>export RESPONSE_LENGTH="${RESPONSE_LENGTH:-512}"</code> | 设置每题最大生成 token 数，默认 512；非空外层值优先。 |
| 21 | <code>export MAX_MODEL_LEN="${MAX_MODEL_LEN:-$((PROMPT_LENGTH + RESPONSE_LENGTH))}"</code> | 设置提示加回答的总 token 长度上限，默认两项预算之和；非空外层值优先。 |
| 22 | <code>export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-$MAX_MODEL_LEN}"</code> | 设置引擎每次调度的 token 预算，默认 MAX_MODEL_LEN；非空外层值优先。 |
| 23 | <code>export MAX_NUM_SEQS="${MAX_NUM_SEQS:-48}"</code> | 设置引擎并发序列上限，默认 48，不改变客户端逐题提交方式；非空外层值优先。 |
| 24 | <code>export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"</code> | 设置 vLLM 设备内存利用率，默认 0.8；Ascend 后端沿用该参数名；非空外层值优先。 |
| 25 | <code>export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"</code> | 设置当前进程可见的逻辑 NPU，默认 0 到 15；拓扑变化时应同步设置；非空外层值优先。 |
| 26 | <code>export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"</code> | 设置 torch-npu 内存分配策略，默认 expandable_segments:True；非空外层值优先。 |
| 27 | <code>export VLLM_PORT="${VLLM_PORT:-8001}"</code> | 设置本地服务端口，02 默认 8000、04 默认 8001；非空外层值优先。 |
| 28 | <code>export SERVER_START_TIMEOUT="${SERVER_START_TIMEOUT:-1800}"</code> | 设置最长服务就绪等待秒数，默认 1800；非空外层值优先。 |
| 29 | <code>export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-pruning-model}"</code> | 设置 HTTP API 模型名，默认 pruning-model；与权重目录路径分开；非空外层值优先。 |
| 30 | <code>export TEMPERATURE="${TEMPERATURE:-1.0}"</code> | 设置采样温度，默认 1.0；续跑应保持相同；非空外层值优先。 |
| 31 | <code>export TOP_P="${TOP_P:-1.0}"</code> | 设置 top-p 采样阈值，默认 1.0；续跑应保持相同；非空外层值优先。 |
| 32 | <code>export SEED="${SEED:-0}"</code> | 设置服务与请求种子，默认 0；不保证跨版本数值完全一致；非空外层值优先。 |
| 34 | <code>test -f "$DATA_DIR/test.parquet"</code> | 检查所需输入文件存在；缺失时结束阶段。 |
| 35 | <code>python3 "$UTIL_DIR/check_pruning_artifacts.py" model \</code> | 在启动推理前核对裁剪模型结构，避免对目标不符或分片不全的产物启动服务。 |
| 36 | <code>  --model "$OUTPUT_MODEL" --top-k "$TOP_N"</code> | 指定待测裁剪模型目录及预期学习型层专家数。 |
| 37 | <code>stamp="$(date -u +%Y%m%dT%H%M%S_%N)"</code> | 生成 UTC 时间戳和纳秒后缀，区分本次日志及默认频次目录。 |
| 38 | <code>start_vllm_service "$OUTPUT_MODEL" false "$RUN_DIR/vllm_smoke_${stamp}.log"</code> | 预检并启动裁剪模型服务，不开启路由返回，等待健康就绪。 |
| 40 | <code># Select against the complete test file; preserve its IDs and full-file SHA256.</code> | 注释：从完整 test 文件选择样例，保留切片前原始 ID，指纹仍对应整份 test 文件。 |
| 41 | <code>python3 "$UTIL_DIR/main_generation_server.py" \</code> | 运行逐题 HTTP 客户端，每题只生成一个非流式回答；不采集路由，每题完成后直接增量提交并 fsync 保存 JSONL。 |
| 42 | <code>  --dataset "$DATA_DIR/test.parquet" \</code> | 指定完整 Parquet，保留完整文件指纹和切片前原始行 ID。 |
| 43 | <code>  --model "$OUTPUT_MODEL" \</code> | 记录待测裁剪模型的路径身份，供结果和续跑校验使用；实际模型加载由前面的服务完成。 |
| 44 | <code>  --server-url "$SERVER_URL" \</code> | 连接本脚本启动并已就绪的本地 HTTP 服务。 |
| 45 | <code>  --served-model-name "$SERVED_MODEL_NAME" \</code> | 设置 HTTP 请求/服务的模型名，二者必须一致。 |
| 46 | <code>  --output "$SMOKE_RESULTS" \</code> | 指定测试回答 JSONL；已有文件先校验，再跳过已完成 ID，不重复覆盖旧记录。 |
| 47 | <code>  --selection "$SMOKE_SELECTION" \</code> | 按原始行位置选择样例；null 为全量，生成结果仍保留原始 ID。 |
| 48 | <code>  --temperature "$TEMPERATURE" --top-p "$TOP_P" \</code> | 设置测试采样温度和 top-p 阈值；与参考结果比较时应保持一致。 |
| 49 | <code>  --max-tokens "$RESPONSE_LENGTH" --seed "$SEED" \</code> | 设置每题最大输出 token 数及请求种子；续跑时与已有测试记录核对。 |
| 50 | <code>  2&gt;&amp;1 &#124; tee "$RUN_DIR/smoke_${stamp}.log"</code> | 合并标准错误与输出，同时显示并写日志；pipefail 保留客户端/评测失败。 |
| 51 | <code>stop_vllm_service</code> | 结束本脚本启动的服务及其进程组，释放设备，不停止已有任务。 |
| 53 | <code>python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \</code> | 离线检查测试回答是否完整覆盖所选样例，不启动推理。 |
| 54 | <code>  --dataset "$DATA_DIR/test.parquet" --results "$SMOKE_RESULTS" \</code> | 指定完整 test 文件和测试结果，用于核对数据集 SHA256、ID 与回答结构。 |
| 55 | <code>  --selection "$SMOKE_SELECTION"</code> | 要求所选原始 ID 均已有结果；本阶段没有 `--require-routes`，不要求专家路由文件。 |
| 56 | <code>python3 "$UTIL_DIR/main_eval.py" \</code> | 执行原有 verl GSM8K 规则评测，仍使用 Hydra 参数。 |
| 57 | <code>  data.path="$SMOKE_RESULTS" \</code> | 指定评分结果 JSONL，实际题数以成功保存记录为准。 |
| 58 | <code>  +data.details_path="$TEST_EVAL_PREFIX.details.jsonl" \</code> | 新增 Hydra 逐题评分明细 JSONL 输出路径。 |
| 59 | <code>  +data.summary_path="$TEST_EVAL_PREFIX.summary.json" \</code> | 新增 Hydra 评分汇总 JSON 输出路径，包含实际 count、correct、accuracy 等。 |
| 60 | <code>  2&gt;&amp;1 &#124; tee "$RUN_DIR/smoke_eval_${stamp}.log"</code> | 合并标准错误与输出，同时显示并写日志；pipefail 保留客户端/评测失败。 |

## _vllm_service.sh

| 行号 | 原始行 | 说明 |
| --- | --- | --- |
| 1 | <code>#!/usr/bin/env bash</code> | 直接执行时通过 PATH 寻找 Bash；显式 bash 调用时由该解释器执行。 |
| 2 | <code># Sourced by stages 02 and 04; never attach to or stop an existing service.</code> | 注释：本文件由 02、04 加载，仅管理当前脚本创建的服务，不接管或停止已有服务。 |
| 4 | <code>stop_vllm_service() {</code> | 定义本次服务清理函数，供正常退出或 EXIT trap 调用。 |
| 5 | <code>  local service_pid="${_VLLM_SERVICE_PID:-}"</code> | 从本脚本保存的变量取得服务 PID；未启动时为空。 |
| 6 | <code>  [[ -n "$service_pid" ]] &#124;&#124; return 0</code> | 未保存本次服务 PID 时直接成功返回，允许重复清理。 |
| 7 | <code>  _VLLM_SERVICE_PID=</code> | 先清空记录的 PID，避免重复向旧进程组发信号。 |
| 8 | <code>  if kill -0 -- "-$service_pid" 2&gt;/dev/null; then</code> | 检查本次 setsid 进程组是否存在；负 ID 指向整个进程组。 |
| 9 | <code>    kill -TERM -- "-$service_pid" 2&gt;/dev/null &#124;&#124; true</code> | 仅向本次服务进程组发送 TERM，请求正常退出。 |
| 10 | <code>    for ((attempt = 0; attempt &lt; 30; attempt++)); do</code> | 最多进行 30 次退出检查。 |
| 11 | <code>      kill -0 -- "-$service_pid" 2&gt;/dev/null &#124;&#124; break</code> | 本次进程组已退出则提前结束循环。 |
| 12 | <code>      sleep 1</code> | 间隔一秒等待服务退出。 |
| 13 | <code>    done</code> | 结束退出等待循环。 |
| 14 | <code>    if kill -0 -- "-$service_pid" 2&gt;/dev/null; then</code> | 检查 TERM 等待后本次进程组是否仍存在。 |
| 15 | <code>      kill -KILL -- "-$service_pid" 2&gt;/dev/null &#124;&#124; true</code> | 仅强制结束仍未退出的本次服务进程组。 |
| 16 | <code>    fi</code> | 结束强制退出条件分支。 |
| 17 | <code>  fi</code> | 结束进程组存在性分支。 |
| 18 | <code>  wait "$service_pid" 2&gt;/dev/null &#124;&#124; true</code> | 回收本脚本启动的后台进程，清理返回值不覆盖原失败。 |
| 19 | <code>}</code> | 结束清理函数定义。 |
| 21 | <code>start_vllm_service() {</code> | 定义服务预检、启动和就绪等待函数。 |
| 22 | <code>  local model_path="$1" capture_routes="$2" service_log="$3"</code> | 保存调用方的模型路径、是否采集路由及服务日志路径。 |
| 23 | <code>  local topology=$((TP_SIZE * DP_SIZE * PP_SIZE))</code> | 计算 TP×DP×PP 使用的逻辑设备总数；EP 在 TP×DP 设备上组成。 |
| 24 | <code>  [[ "$PP_SIZE" == 1 &amp;&amp; "$NPU_COUNT" -gt 0 &amp;&amp; "$NPU_COUNT" -eq "$topology" ]] &#124;&#124; {</code> | 要求 PP=1、设备数为正且等于 TP×DP×PP，不符进入错误块。 |
| 25 | <code>    echo 'Require PP_SIZE=1 and NPU_COUNT=TP_SIZE*DP_SIZE*PP_SIZE.' &gt;&amp;2</code> | 向标准错误输出拓扑要求。 |
| 26 | <code>    return 2</code> | 预检失败，返回非零，调用方严格模式终止阶段。 |
| 27 | <code>  }</code> | 结束拓扑错误块。 |
| 28 | <code>  local visible="${ASCEND_RT_VISIBLE_DEVICES//[^,]/}"</code> | 删除设备列表中的非逗号字符，通过逗号数量计算设备数。 |
| 29 | <code>  [[ "$NPU_COUNT" -eq "$((${#visible} + 1))" ]] &#124;&#124; {</code> | 要求可见设备数量等于 NPU_COUNT。 |
| 30 | <code>    echo 'ASCEND_RT_VISIBLE_DEVICES count differs from NPU_COUNT.' &gt;&amp;2</code> | 向标准错误输出设备数不匹配。 |
| 31 | <code>    return 2</code> | 预检失败并返回非零。 |
| 32 | <code>  }</code> | 结束可见设备错误块。 |
| 33 | <code>  command -v vllm &gt;/dev/null</code> | 检查 vllm 命令可从 PATH 找到。 |
| 34 | <code>  command -v setsid &gt;/dev/null</code> | 检查用于创建独立会话的 setsid 命令存在。 |
| 35 | <code>  command -v curl &gt;/dev/null</code> | 检查用于健康探测的 curl 命令存在。 |
| 36 | <code>  python3 -c 'import importlib.metadata,re; v=importlib.metadata.version("vllm"); m=re.match(r"(\d+)\.(\d+)\.(\d+)",v); assert m and tuple(map(int,m.groups())) &gt;= (0,22,0), "Need vLLM &gt;=0.22.0 for base64 NPY HTTP routed_experts; found "+v; print("vllm="+v)'</code> | 读取实际安装 vLLM 版本，要求至少 0.22.0；这只是 base64 NPY HTTP 接口最低条件，不证明后端适配正确。 |
| 37 | <code>  local service_help</code> | 声明完整参数帮助文本的局部变量。 |
| 38 | <code>  service_help="$(vllm serve --help=all)"</code> | 获取实际 vLLM serve 的完整帮助，不启动推理。 |
| 39 | <code>  [[ "$service_help" == *--enable-return-routed-experts* &amp;&amp; "$service_help" == *--enable-prefix-caching* ]] &#124;&#124; {</code> | 确认实际程序暴露原生路由与 prefix caching 两个开关。 |
| 40 | <code>    echo 'Installed vLLM does not expose the required native route/prefix-cache flags.' &gt;&amp;2</code> | 缺失所需开关时向标准错误说明原因。 |
| 41 | <code>    return 2</code> | 返回非零并停止阶段。 |
| 42 | <code>  }</code> | 结束开关检查错误块。 |
| 43 | <code>  python3 -c 'import socket,sys; s=socket.socket(); s.bind(("127.0.0.1",int(sys.argv[1]))); s.close()' "$VLLM_PORT"</code> | 尝试绑定回环地址端口；端口被占用则失败，不接管已有服务。 |
| 44 | <code>  export SERVER_URL="http://127.0.0.1:$VLLM_PORT"</code> | 将回环地址及端口组成客户端 SERVER_URL。 |
| 45 | <code>  local -a service_args=(</code> | 开始建立服务参数数组。 |
| 46 | <code>    serve "$model_path" --host 127.0.0.1 --port "$VLLM_PORT"</code> | vllm serve 加真实模型路径，只监听本机回环地址和指定端口。 |
| 47 | <code>    --served-model-name "$SERVED_MODEL_NAME"</code> | 指定 API 暴露的模型名。 |
| 48 | <code>    --tensor-parallel-size "$TP_SIZE" --data-parallel-size "$DP_SIZE"</code> | 指定张量并行度和数据并行实例数，默认 TP2/DP8。 |
| 49 | <code>    --pipeline-parallel-size "$PP_SIZE" --enable-expert-parallel</code> | 指定 PP=1 并开启专家并行；默认 EP 覆盖 TP2×DP8 共 16 个设备。 |
| 50 | <code>    --dtype bfloat16 --load-format safetensors --trust-remote-code</code> | 使用 BF16 和真实 safetensors 权重，允许模型目录的自定义代码。 |
| 51 | <code>    --enforce-eager --enable-prefix-caching</code> | 使用 eager 执行并保持 prefix caching 开启，满足当前原生路由机制要求。 |
| 52 | <code>    --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS"</code> | 设置总序列长度上限和引擎并发序列上限。 |
| 53 | <code>    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"</code> | 设置每次调度 token 预算。 |
| 54 | <code>    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --seed "$SEED"</code> | 设置设备内存利用率及服务种子。 |
| 55 | <code>  )</code> | 结束服务参数数组。 |
| 56 | <code>  if [[ "$capture_routes" == true ]]; then</code> | 仅当调用方要求采集时追加路由开关，测试阶段跳过。 |
| 57 | <code>    service_args+=(--enable-return-routed-experts)</code> | 加入 --enable-return-routed-experts，让 HTTP 响应返回专家 ID。 |
| 58 | <code>  fi</code> | 结束采集开关条件分支。 |
| 59 | <code>  mkdir -p "$(dirname -- "$service_log")"</code> | 创建服务日志父目录，不删除既有内容。 |
| 60 | <code>  printf 'Starting:'</code> | 打印即将执行的命令前缀。 |
| 61 | <code>  printf ' %q' vllm "${service_args[@]}"</code> | 逐参数以 Shell 转义形式打印真实启动命令，便于审计。 |
| 62 | <code>  printf '\nServer log: %s\n' "$service_log"</code> | 打印本次服务日志位置。 |
| 63 | <code>  setsid vllm "${service_args[@]}" &gt;"$service_log" 2&gt;&amp;1 &amp;</code> | setsid 为本次服务建立独立会话/进程组，后台启动，输出写入专属服务日志。 |
| 64 | <code>  _VLLM_SERVICE_PID=$!</code> | 保存刚启动的后台 PID；该非交互 Shell 中 PID 也作为本次 setsid 进程组 ID。 |
| 65 | <code>  trap 'stop_vllm_service' EXIT</code> | 注册 EXIT 清理，只停止本脚本启动的服务，后续失败也会触发。 |
| 66 | <code>  trap 'exit 130' INT</code> | 收到 Ctrl+C 时以 130 退出并触发 EXIT 清理。 |
| 67 | <code>  trap 'exit 143' TERM</code> | 收到 TERM 时以 143 退出并触发 EXIT 清理。 |
| 68 | <code>  local deadline=$((SECONDS + SERVER_START_TIMEOUT))</code> | 以 Bash 运行秒数加超时预算计算就绪截止时间。 |
| 69 | <code>  until curl --noproxy '*' --silent --fail --max-time 2 "$SERVER_URL/health" &gt;/dev/null; do</code> | 绕过代理探测本机 /health，每次最长两秒；返回 HTTP 成功才结束等待。 |
| 70 | <code>    if ! kill -0 "$_VLLM_SERVICE_PID" 2&gt;/dev/null; then</code> | 服务尚未健康时检查本次主进程是否已经退出。 |
| 71 | <code>      echo "vLLM exited before readiness; inspect $service_log" &gt;&amp;2</code> | 提示服务提前退出及日志位置。 |
| 72 | <code>      return 1</code> | 启动失败返回非零，由 EXIT 清理本次进程组。 |
| 73 | <code>    fi</code> | 结束主进程退出检查。 |
| 74 | <code>    if (( SECONDS &gt;= deadline )); then</code> | 检查等待是否已超过启动截止时间。 |
| 75 | <code>      echo "vLLM readiness timeout; inspect $service_log" &gt;&amp;2</code> | 提示就绪超时及日志位置。 |
| 76 | <code>      return 1</code> | 超时返回非零，由 EXIT 清理本次进程组。 |
| 77 | <code>    fi</code> | 结束超时条件分支。 |
| 78 | <code>    sleep 1</code> | 等待一秒后再次健康探测。 |
| 79 | <code>  done</code> | 结束健康等待循环。 |
| 80 | <code>  kill -0 "$_VLLM_SERVICE_PID"</code> | 健康探测成功后再次确认本次服务主进程仍存在。 |
| 81 | <code>  printf 'vLLM ready at %s (owned process group %s)\n' "$SERVER_URL" "$_VLLM_SERVICE_PID"</code> | 打印服务就绪地址和自有进程组；就绪不代表已验证路由或模型质量。 |
| 82 | <code>}</code> | 结束启动函数定义。 |
