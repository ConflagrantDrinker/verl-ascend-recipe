# 模型裁剪脚本逐行说明

本文解释 00—04 脚本中每条非空行。表格行号与当前文件物理行号一致；空行只分隔代码。脚本必须在具有兼容 vLLM / vLLM-Ascend 的 Ascend 容器内执行。共享配置与数据预处理保持原有行为；02—04 改为原生 HTTP 路由采集与裁剪。

执行顺序：01 准备 GSM8K → 02 启动原模型服务、逐题保存回答及原生路由 → 03 统计已提交样例并裁剪 → 04 启动裁剪模型并测试。默认是单机 16 个逻辑 NPU、TP2/DP8/EP16/PP1；EP 由 vLLM 在 TP×DP 设备上组成，不再传入旧 verl 的 EP_SIZE。`02`、`04` 的客户端并发由 `REQUEST_CONCURRENCY` 控制，默认值均为 `1024`；DP8 不是 HTTP 请求数。Python CLI 的 `--request-concurrency` 默认仍为 `1`。

SOURCE_MODEL 和 RUN_DIR 必须在父 Shell 中导出且非空；DATA_DIR 默认 RUN_DIR/data。00 只设置共用路径，阶段参数留在各自脚本。不同阶段通过 bash 启动时，内部 export 不会传回父 Shell；需要跨阶段共享的 COLLECTION_RESULTS、COLLECTION_SELECTION、TOP_N、OUTPUT_MODEL 请先在外层导出。

| 阶段 | 主要产物 |
| --- | --- |
| 01 | 每次覆盖 train/test Parquet，记录 data.sha256 |
| 02 | train_responses.jsonl、routed_experts/ 下逐题原始 HTTP 响应 gzip、train_eval.* |
| 03 | frequencies_时间戳/expert_frequencies.json、frequency_manifest.json、裁剪模型及 pruning_manifest.json |
| 04 | 默认完整 train 的 prune_train_responses.jsonl、prune_train_eval.* |

02/04 调用 main_generation_server.py，由 Python 在校验数据集和 checkpoint 后启动并管理 vLLM 服务；没有待生成样例时不启动服务。02 传入 --capture-routed-experts，使 Python 启动命令加入 --enable-return-routed-experts；原生路由由 choices[0].routed_experts 返回。02 不修改 TOPK_SAVE_PATH，04 取消继承的 TOPK_SAVE_PATH；03 不读取 rank 文本日志或历史 warmup 目录。路由文件先落盘，JSONL 后提交；统计仅使用选中且已提交的样例引用，每个原始样例 ID 计一次。

02/04 均显式传入 `--disable-thinking`，默认通过 HTTP 请求的 `chat_template_kwargs: {"enable_thinking": false}` 关闭专门的 thinking 模式，仍使用 chat 接口。Python 支持互斥的 `--disable-thinking`（默认）与 `--enable-thinking`；采集和测试须统一模式。结果的 `_generation.sampling` 保存 `chat_template_kwargs`。缺少模式元数据或模式不一致的旧 checkpoint 会在启动服务和修改原文件前拒绝，不能补填字段绕过，旧结果仍可单独评分。

02 默认 VLLM_PORT=8000，04 默认 8001；服务只监听 127.0.0.1。Python 要求端口空闲，为本次服务创建专属进程组；正常完成、异常退出和 INT/TERM 均清理本次进程组。02 的 `VLLM_ENGINE_READY_TIMEOUT_S` 默认 1800 秒，用于 vLLM 内部等待引擎就绪；外层 `SERVER_START_TIMEOUT` 默认 2400 秒，用于 Python 等待 HTTP 服务就绪。04 的外层 `SERVER_START_TIMEOUT` 仍默认 1800 秒。这些默认值均可由外层非空的同名环境变量覆盖。

本流程以 `quay.io/ascend/verl:v0.10.0-cann9.2.1-torch_npu2.10.0.post7-a3-ubuntu22.04-py3.12-vllm` 为参考镜像。130 上实查的 vLLM 为 `0.30.0+empty`，vLLM-Ascend 为 `0.30.0.post3.dev16+g7ca06f1da`；精确提交和镜像身份见 [环境参考记录](../image_runtime_reference.json)。Python 自启服务前要求两库发行版本的基础三元组均为 `0.30.0`，允许本镜像的 local/post/dev 后缀，并检测 CLI 选项。该检查不核验源码提交，也不证明专家行与 token 的归属正确。

该 0.30 版本已自带官方 `patch_routed_experts_capture.py`，无需另打旧 TXT 采集补丁；它仍缺少后续针对 MC2/SP shard 内 padding 和保留 DP-SP padding 的 ALLGATHER 布局恢复。首题缺少路由、shape 不符或专家 ID 越界会失败，不会提交该题；这些校验通过也不足以排除 token 错位。本次未做 NPU 路由对齐验收，不能将上述配置视为 0.35 全部修复的替代。

prefix caching 在本流程中显式开启，是本流程选择，并非 0.30 原生采集强制要求。PP 限定为 1，PCP/DCP 使用默认 1；不能在容器外另行打开本方法未支持的上下文并行。模型的 43 层、256 专家、每 token 6 专家、前三层 hash 是本例的校验契约，换模型时须同步修改结构参数和重建适配。

EP 不是额外再乘一次的设备维度：默认 TP2×DP8 使用 16 个设备，专家并行组覆盖这 16 个设备。裁剪后的学习型层专家数必须适合目标后端的 EP 分片。比如 Top8 通常应将测试拓扑同步改为 `NPU_COUNT=8 TP_SIZE=2 DP_SIZE=4 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`，不能沿用 EP16。这里只说明本例布局；实际支持仍取决于模型实现和目标 vLLM-Ascend 版本。

断点续跑须保留原始 Parquet 字节和 SHA256；不要重跑 01。只有回答而无原生路由文件的旧 checkpoint 无法作为本方法已完成的采集样例跳过。

已有 thinking 产物时，请使用新的 `RUN_DIR`，或在外层导出新的 `COLLECTION_RESULTS`、`ROUTES_DIR`、`FREQUENCY_DIR` 和 `OUTPUT_MODEL`，让后续阶段读取对应产物；测试另设新的 `PRUNE_TEST_RESULTS`、`TEST_EVAL_PREFIX`。可以复用原 Parquet。仅关闭 04 的 thinking 不会改变现有模型的专家集合，按非 thinking 模式重选专家需要重新执行采集和裁剪。

Shell 常用语法：set -euo pipefail 使未处理错误和未设变量通常触发退出，并保留管道失败；变量:-默认值 保留外层非空覆盖值，变量:?提示 要求必填；双引号保留路径空格；数组通过整组双引号展开逐项传参；行尾反斜杠续行；2>&1 加 tee 同时显示并保存输出。生成入口使用 argparse 的 --选项 值；main_eval.py 继续使用原有 Hydra key=value / +key=value 语法。

`--selection` 按完整输入的 Python 行位置选择，位置从 0 开始，与 `extra_info.index` 的数值无关。`null`、`None`、空字符串或省略表示全选，保留输入顺序；单个整数或整数列表选择对应行，列表保留给定顺序，负数从末尾计数（`-1` 为最后一行）。显式整数或列表中的位置越界时报错，归一化后选中重复行也报错。切片 `start:stop[:step]` 使用 Python 列表切片规则：stop 不包含，支持负数边界、负步长和省略边界，越界边界自动裁到有效范围，step 不能为 0；`::-1` 按输入行倒序选择。选中行的结果 `id` 仍复用 `extra_info.index`，不按位置重新编号。

例如完整输入行的 index 依次为 `[10,3,42]`：`[2,0]` 选中行位置 2、0，结果 ID 为 `[42,10]`；`-1` 选中 ID42，`::-1` 得到 ID `[42,3,10]`，`[3]` 越界报错。若 checkpoint 已有 ID42，选择 `[2,0]` 后只生成 ID10；先按行位置选择，再排除已提交 ID，与 JSONL 行序无关。

选择为空或所选 ID 均已完成时不启动 vLLM；完整性检查允许 0 个选中样例。频次统计仍拒绝空集合，因此空选择不能用于裁剪。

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
| 25 | <code>python3 &quot;$UTIL_DIR/gsm8k.py&quot; &quot;${preprocess_args[@]}&quot;</code> | 运行项目内官方 `gsm8k.py`，`"${preprocess_args[@]}"` 把数组各元素作为独立参数传给 Python。未指定来源时加载 `openai/gsm8k` 的 `main` 配置；指定时改用该来源。每次执行都会重新读取原始数据、预处理并写入 `$DATA_DIR/train.parquet`、`$DATA_DIR/test.parquet`，覆盖已有同名文件。处理会读取 `question`、`answer`，追加推理及 `####` 答案提示、提取数值答案，输出 `prompt`、`reward_model`、`extra_info` 等字段；为每个 split 依次生成 `extra_info.index`，不新增输入顶层 `id`；后续生成器复用该 index 作为结果顶层 ID。 |
| 27 | <code>python3 &quot;$UTIL_DIR/check_pruning_artifacts.py&quot; dataset &#92;</code> | 调用产物检查器的 `dataset` 子命令；行尾反斜杠将后面的物理行连接到同一条命令。检查失败返回非零并停止脚本。 |
| 28 | <code>  --data-dir &quot;$DATA_DIR&quot; --model &quot;$SOURCE_MODEL&quot; &#92;</code> | `--data-dir` 指定两份输出 Parquet 所在目录；`--model` 指定加载 tokenizer 和聊天模板的源模型目录。检查器使用 `AutoTokenizer.from_pretrained(..., trust_remote_code=True)`。 |
| 29 | <code>  --max-prompt-tokens &quot;$PROMPT_LENGTH&quot;</code> | 设置正整数 prompt token 上限。当前仍要求 train 为 7473 行、test 为 1319 行；每行 `prompt` 为非空消息列表，消息含非空字符串 `role` 和字符串 `content`。用 `apply_chat_template(..., tokenize=True, add_generation_prompt=True)` 逐条计数并检查预算。自定义来源不会放宽这些要求。 |
| 30 | <code>sha256sum &quot;$DATA_DIR/train.parquet&quot; &quot;$DATA_DIR/test.parquet&quot; &#92;</code> | 计算完整 train/test Parquet 原始文件字节的 SHA256，输出“哈希值 文件路径”。哈希涵盖整份文件，不仅是后续选中的题目；行尾反斜杠连接下一行的管道。 |
| 31 | <code>  &#124; tee &quot;$RUN_DIR/data.sha256&quot;</code> | 将校验值同时显示并写入 `$RUN_DIR/data.sha256`。未加 `-a`，会覆盖同名清单文件，但不改写 Parquet。该清单供人工核对，生成入口会自行重算完整输入文件的 SHA256。 |

## 02_collect_experts.sh

本阶段由 main_generation_server.py 完成数据集与断点校验、启动原模型 vLLM 服务、等待就绪、采集和退出清理。当前镜像的原生路由采集要求 V2 Model Runner，本脚本固定导出 `VLLM_USE_V2_MODEL_RUNNER=1`，Python 及其 vLLM 子进程会继承该设置。没有待生成样例时跳过服务启动。采集结束并停止本次服务后，继续离线检查产物和统计准确率。

`REQUEST_CONCURRENCY` 默认值为 `1024`。历史小规模实测采用并发 `32` 和本例 16 NPU、TP2/DP8 配置，证据范围限于当时配置；数据见 `native_routed_experts_verification.json` 的 `collection_concurrency_update`。当前默认并发 `1024` 的吞吐收益需按实际部署测量。设置 `REQUEST_CONCURRENCY=1 bash "$PROJECT_ROOT/script/02_collect_experts.sh"` 可恢复严格串行。请求按 selection 得到的输入行位置顺序发起，维持有界窗口，完成并保存一题后补位；并发大于 1 时，由单个写入者按完成顺序逐题先保存路由、再追加 JSONL 并 `fsync`，最后更新进度。JSONL 行序可以不同于选择顺序，原始 ID 不变，续跑仍按已提交 ID 集合跳过。请求、校验或保存失败时停止补位，取消并等待其余在途任务，保留已提交记录，未提交样例可续跑重做。采样与长度设置保持原值；并发与文件校验通过不证明底层 token 与专家行对齐已解决。

| 行号 | 原始行 | 说明 |
| --- | --- | --- |
| 1 | <code>#!/usr/bin/env bash</code> | 直接执行时通过 PATH 寻找 Bash；显式 bash 调用时由该解释器执行。 |
| 2 | <code>set -euo pipefail</code> | 开启严格错误处理和管道失败传播，避免 tee 掩盖 Python 错误。 |
| 3 | <code>source &quot;$(dirname -- &quot;${BASH_SOURCE[0]}&quot;)/00_config.sh&quot;</code> | 加载共用路径并检查 SOURCE_MODEL、RUN_DIR 必填。 |
| 5 | <code># Native HTTP routes replace the old patched forward-pass text logger.</code> | 注释：通过 HTTP 原生返回路由，替代原先在前向中打补丁写文本的方式。 |
| 6 | <code>export VLLM_USE_V2_MODEL_RUNNER=1</code> | 固定启用当前镜像原生路由采集所要求的 V2 Model Runner；Python 与其启动的 vLLM 子进程继承该环境变量。 |
| 7 | <code>export COLLECTION_RESULTS=&quot;${COLLECTION_RESULTS:-$RUN_DIR/train_responses.jsonl}&quot;</code> | 设置增量结果 JSONL 路径，默认 RUN_DIR/train_responses.jsonl；相同路径重跑按已完成 ID 续跑；非空外层值优先。 |
| 8 | <code>export COLLECTION_SELECTION=&quot;${COLLECTION_SELECTION:-null}&quot;</code> | 设置完整 train 文件的 Python 行位置选择，可用整数、位置列表或切片，支持负索引；null 为全量并保留输入顺序；需在 02/03 使用同一值；非空外层值优先。 |
| 9 | <code>export RESUME_PATH=&quot;${RESUME_PATH:-null}&quot;</code> | 设置可选导入其他已有结果文件，null 表示不额外导入；非空外层值优先。 |
| 10 | <code>export ROUTES_DIR=&quot;${ROUTES_DIR:-$RUN_DIR/routed_experts}&quot;</code> | 设置逐题原始 HTTP 路由响应 gzip 目录，默认 RUN_DIR/routed_experts；非空外层值优先。 |
| 12 | <code># This example uses one 16-device server with TP2 / DP8 / EP16 / PP1.</code> | 注释：本例启动一个使用 16 个设备的服务，内部拓扑为 TP2、DP8、EP16、PP1。 |
| 13 | <code>export NPU_COUNT=&quot;${NPU_COUNT:-16}&quot;</code> | 设置本次服务的逻辑 NPU 总数，默认 16，必须等于 TP×DP×PP 和可见设备数；非空外层值优先。 |
| 14 | <code>export TP_SIZE=&quot;${TP_SIZE:-2}&quot;</code> | 设置每个推理实例的张量并行度，默认 2；非空外层值优先。 |
| 15 | <code>export DP_SIZE=&quot;${DP_SIZE:-8}&quot;</code> | 设置数据并行推理实例数，默认 8，即 8 个 TP2 推理实例；非空外层值优先。 |
| 16 | <code>export PP_SIZE=&quot;${PP_SIZE:-1}&quot;</code> | 设置流水线并行度，限定为 1；非空外层值优先。 |
| 17 | <code>export PROMPT_LENGTH=&quot;${PROMPT_LENGTH:-512}&quot;</code> | 设置提示 token 预算，默认 512，与回答预算一起决定总长度；非空外层值优先。 |
| 18 | <code>export RESPONSE_LENGTH=&quot;${RESPONSE_LENGTH:-512}&quot;</code> | 设置每题最大生成 token 数，默认 512；非空外层值优先。 |
| 19 | <code>export MAX_MODEL_LEN=&quot;${MAX_MODEL_LEN:-$((PROMPT_LENGTH + RESPONSE_LENGTH))}&quot;</code> | 设置提示加回答的总 token 长度上限，默认两项预算之和；非空外层值优先。 |
| 20 | <code>export MAX_NUM_BATCHED_TOKENS=&quot;${MAX_NUM_BATCHED_TOKENS:-$MAX_MODEL_LEN}&quot;</code> | 设置引擎每次调度的 token 预算，默认 MAX_MODEL_LEN；非空外层值优先。 |
| 21 | <code>export MAX_NUM_SEQS=&quot;${MAX_NUM_SEQS:-48}&quot;</code> | 设置引擎并发序列上限，默认 48；客户端实际在途请求由 REQUEST_CONCURRENCY 控制，二者含义不同；非空外层值优先。 |
| 22 | <code>export REQUEST_CONCURRENCY=&quot;${REQUEST_CONCURRENCY:-1024}&quot;</code> | 设置客户端最大在途 HTTP 请求数，默认 1024；非空外层值优先，设为 1 恢复严格串行。窗口包含生成中及等待单个写入者保存的响应，不会为全部样例一次创建任务。 |
| 23 | <code>export GPU_MEMORY_UTILIZATION=&quot;${GPU_MEMORY_UTILIZATION:-0.8}&quot;</code> | 设置 vLLM 设备内存利用率，默认 0.8；Ascend 后端沿用该参数名；非空外层值优先。 |
| 24 | <code>export ASCEND_RT_VISIBLE_DEVICES=&quot;${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}&quot;</code> | 设置当前进程可见的逻辑 NPU，默认 0 到 15；拓扑变化时应同步设置；非空外层值优先。 |
| 25 | <code>export PYTORCH_NPU_ALLOC_CONF=&quot;${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}&quot;</code> | 设置 torch-npu 内存分配策略，默认 expandable_segments:True；非空外层值优先。 |
| 26 | <code>export VLLM_PORT=&quot;${VLLM_PORT:-8000}&quot;</code> | 设置本地服务端口，02 默认 8000、04 默认 8001；非空外层值优先。 |
| 27 | <code>export VLLM_ENGINE_READY_TIMEOUT_S=&quot;${VLLM_ENGINE_READY_TIMEOUT_S:-1800}&quot;</code> | 设置 vLLM 内部等待引擎就绪的超时，默认 1800 秒；通过环境变量传给 Python 及其 vLLM 子进程；非空外层值优先。 |
| 28 | <code>export SERVER_START_TIMEOUT=&quot;${SERVER_START_TIMEOUT:-2400}&quot;</code> | 设置 Python 外层等待 HTTP 服务就绪的超时，默认 2400 秒；与 vLLM 内部引擎等待的 1800 秒超时分别生效；非空外层值优先。 |
| 29 | <code>export SERVED_MODEL_NAME=&quot;${SERVED_MODEL_NAME:-pruning-model}&quot;</code> | 设置 HTTP API 模型名，默认 pruning-model；与权重目录路径分开；非空外层值优先。 |
| 30 | <code>export TEMPERATURE=&quot;${TEMPERATURE:-1.0}&quot;</code> | 设置采样温度，默认 1.0；续跑应保持相同；非空外层值优先。 |
| 31 | <code>export TOP_P=&quot;${TOP_P:-1.0}&quot;</code> | 设置 top-p 采样阈值，默认 1.0；续跑应保持相同；非空外层值优先。 |
| 32 | <code>export SEED=&quot;${SEED:-0}&quot;</code> | 设置服务与请求种子，默认 0；不保证跨版本数值完全一致；非空外层值优先。 |
| 34 | <code>test -f &quot;$DATA_DIR/train.parquet&quot;</code> | 检查所需输入文件存在；缺失时结束阶段。 |
| 35 | <code>test -f &quot;$SOURCE_MODEL/config.json&quot;</code> | 检查所需输入文件存在；缺失时结束阶段。 |
| 36 | <code>mkdir -p &quot;$RUN_DIR&quot;</code> | 创建输出目录，已存在时保留内容。 |
| 37 | <code>stamp=&quot;$(date -u +%Y%m%dT%H%M%S_%N)&quot;</code> | 生成 UTC 时间戳和纳秒后缀，区分本次日志及默认频次目录。 |
| 39 | <code># Python owns the server and enables native routed experts for this collection.</code> | 注释：服务由 Python 入口启动和清理，本阶段采集时自动开启 vLLM 原生路由返回。 |
| 40 | <code>generation_args=(</code> | 开始构造生成入口参数数组，分别传入服务启动和逐题生成参数，保持各个路径和值为独立参数。 |
| 41 | <code>  --dataset &quot;$DATA_DIR/train.parquet&quot;</code> | 指定完整 Parquet，保留完整文件指纹，结果 ID 取所选行的 `extra_info.index`。 |
| 42 | <code>  --model &quot;$SOURCE_MODEL&quot;</code> | 指定源模型路径，Python 用它启动 vLLM，并记录结果中的模型身份以校验续跑。 |
| 43 | <code>  --served-model-name &quot;$SERVED_MODEL_NAME&quot;</code> | 设置 HTTP 请求/服务的模型名，二者必须一致。 |
| 44 | <code>  --npu-count &quot;$NPU_COUNT&quot;</code> | 传入本次托管服务的逻辑 NPU 总数；Python 要求它等于 TP×DP×PP，并与可见设备数一致。 |
| 45 | <code>  --tensor-parallel-size &quot;$TP_SIZE&quot;</code> | 传入张量并行度，默认每个推理实例使用 2 个设备。 |
| 46 | <code>  --data-parallel-size &quot;$DP_SIZE&quot;</code> | 传入数据并行度，默认 8 个 TP2 推理组；实际 HTTP 请求并发由 REQUEST_CONCURRENCY 控制。 |
| 47 | <code>  --pipeline-parallel-size &quot;$PP_SIZE&quot;</code> | 传入流水线并行度；当前采集流程要求为 1。 |
| 48 | <code>  --server-port &quot;$VLLM_PORT&quot;</code> | 传入 Python 启动的本地 HTTP 服务端口；端口占用时失败，不接管已有服务。 |
| 49 | <code>  --server-log &quot;$RUN_DIR/vllm_collect_${stamp}.log&quot;</code> | 把本次托管 vLLM 服务的标准输出和错误写入独立服务日志，使用时间戳区分运行。 |
| 50 | <code>  --server-start-timeout &quot;$SERVER_START_TIMEOUT&quot;</code> | 传入服务最长就绪等待秒数；提前退出或超时均报错，并清理本次服务进程组。 |
| 51 | <code>  --max-model-len &quot;$MAX_MODEL_LEN&quot;</code> | 传入提示加回答的总 token 长度上限，默认 1024。 |
| 52 | <code>  --max-num-batched-tokens &quot;$MAX_NUM_BATCHED_TOKENS&quot;</code> | 传入 vLLM 每次调度的 token 预算，默认与 MAX_MODEL_LEN 相同。 |
| 53 | <code>  --max-num-seqs &quot;$MAX_NUM_SEQS&quot;</code> | 传入 vLLM 引擎并发序列上限，默认 48；客户端请求并发由单独的 --request-concurrency 控制。 |
| 54 | <code>  --request-concurrency &quot;$REQUEST_CONCURRENCY&quot;</code> | 将客户端有界请求并发传给生成器；CLI 自身默认 1，02 默认传入 1024。按选择顺序发起、按完成顺序逐题保存，与服务端调度上限和 DP 数不同。 |
| 55 | <code>  --gpu-memory-utilization &quot;$GPU_MEMORY_UTILIZATION&quot;</code> | 传入 vLLM 设备内存利用率，默认 0.8；Ascend 后端沿用该参数名。 |
| 56 | <code>  --output &quot;$COLLECTION_RESULTS&quot;</code> | 指定增量结果 JSONL；文件已存在时先严格校验，再跳过已有的原始样例 ID，不覆盖已完成记录。 |
| 57 | <code>  --selection &quot;$COLLECTION_SELECTION&quot;</code> | 按 Python 行位置选择样例，支持负索引及切片；null 全选且保留输入顺序，列表按给定位置顺序，显式位置越界或归一化后重复行时报错；结果 ID 保留所选行的 index。 |
| 58 | <code>  --capture-routed-experts</code> | 要求采集原生路由；Python 为托管服务加入 --enable-return-routed-experts，并严格校验每题响应中的路由后才提交结果。 |
| 59 | <code>  --routes-dir &quot;$ROUTES_DIR&quot;</code> | 指定原始 HTTP 响应 gzip 保存目录。 |
| 60 | <code>  --disable-thinking</code> | 显式关闭专门的 thinking 模式；请求发送 `chat_template_kwargs.enable_thinking=false`，并将模式写入结果元数据以检查续跑。 |
| 61 | <code>  --temperature &quot;$TEMPERATURE&quot;</code> | 设置采样温度，默认 1.0；续跑时须保持一致。 |
| 62 | <code>  --top-p &quot;$TOP_P&quot;</code> | 传入 top-p 采样阈值。 |
| 63 | <code>  --max-tokens &quot;$RESPONSE_LENGTH&quot;</code> | 限制每题最大输出 token 数，默认 512；不修改输入 Parquet。 |
| 64 | <code>  --seed &quot;$SEED&quot;</code> | 传入请求种子。 |
| 65 | <code>  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3</code> | 指定原生路由校验契约：43 层、原始逻辑专家 ID 范围 0—255、每 token 返回 6 个专家、前三层为 hash 路由；其余层同时检查 top-k 专家不重复。 |
| 66 | <code>)</code> | 结束参数数组。 |
| 67 | <code>if [[ &quot;$RESUME_PATH&quot; != null &amp;&amp; -n &quot;$RESUME_PATH&quot; ]]; then</code> | 仅当 RESUME_PATH 非空且不为 null 时进入分支。 |
| 68 | <code>  generation_args+=(--resume-path &quot;$RESUME_PATH&quot;)</code> | 追加已有结果文件路径；先校验身份和路由，随后导入并跳过已完成 ID。 |
| 69 | <code>fi</code> | 结束条件分支。 |
| 70 | <code>python3 &quot;$UTIL_DIR/main_generation_server.py&quot; &quot;${generation_args[@]}&quot; &#92;</code> | 运行生成入口：先校验数据和 checkpoint，按需启动并等待自有服务，按 selection 得到的输入行位置顺序发起 n=1 非流式请求，以有界窗口持续补位；单个写入者按完成顺序先保存路由，再逐题 fsync 提交 JSONL 并更新进度。失败保留已提交结果，取消并等待在途任务，再清理自有服务。 |
| 71 | <code>  2&gt;&amp;1 &#124; tee &quot;$RUN_DIR/generation_${stamp}.log&quot;</code> | 合并标准错误与输出，同时显示并写日志；pipefail 保留客户端/评测失败。 |
| 73 | <code>python3 &quot;$UTIL_DIR/check_pruning_artifacts.py&quot; generation &#92;</code> | 离线检查刚保存的生成结果，不启动推理。 |
| 74 | <code>  --dataset &quot;$DATA_DIR/train.parquet&quot; --results &quot;$COLLECTION_RESULTS&quot; &#92;</code> | 指定完整输入 Parquet 及对应 JSONL，用于核对数据集 SHA256、样例 ID 和结果覆盖范围。 |
| 75 | <code>  --selection &quot;$COLLECTION_SELECTION&quot; --require-routes</code> | 要求选中 ID 全部已有结果；`--require-routes` 进一步验证原生路由文件、哈希、形状和样例关联，缺失时失败。 |
| 76 | <code>python3 &quot;$UTIL_DIR/main_eval.py&quot; &#92;</code> | 执行原有 verl GSM8K 规则评测，仍使用 Hydra 参数。 |
| 77 | <code>  data.path=&quot;$COLLECTION_RESULTS&quot; &#92;</code> | 指定评分结果 JSONL，实际题数以成功保存记录为准。 |
| 78 | <code>  +data.details_path=&quot;$RUN_DIR/train_eval.details.jsonl&quot; &#92;</code> | 新增 Hydra 逐题评分明细 JSONL 输出路径。 |
| 79 | <code>  +data.summary_path=&quot;$RUN_DIR/train_eval.summary.json&quot; &#92;</code> | 新增 Hydra 评分汇总 JSON 输出路径，包含实际 count、correct、accuracy 等。 |
| 80 | <code>  2&gt;&amp;1 &#124; tee &quot;$RUN_DIR/train_eval_${stamp}.log&quot;</code> | 合并标准错误与输出，同时显示并写日志；pipefail 保留客户端/评测失败。 |

## 03_prune_model.sh

本阶段不启动模型服务。先检查采集结果覆盖所选 ID，读取每条已提交记录引用的原始路由，再按原始专家 ID 汇总逐层 prompt、decode 和 total 频次。裁剪器使用 total 频次排名，保留前三个 hash 层全部 256 个专家，后续 40 层各保留 Top n；权重、gate 及 gate bias 采用同一份专家映射。频次和模型输出应使用新目录，避免混入旧统计或覆盖旧模型。

| 行号 | 原始行 | 说明 |
| --- | --- | --- |
| 1 | <code>#!/usr/bin/env bash</code> | 直接执行时通过 PATH 寻找 Bash；显式 bash 调用时由该解释器执行。 |
| 2 | <code>set -euo pipefail</code> | 开启严格错误处理和管道失败传播，避免 tee 掩盖 Python 错误。 |
| 3 | <code>source "$(dirname -- "${BASH_SOURCE[0]}")/00_config.sh"</code> | 加载共用路径并检查 SOURCE_MODEL、RUN_DIR 必填。 |
| 5 | <code># Match the pruning target in stage 04 when overriding these defaults.</code> | 注释：若覆盖下面的裁剪目标，04 测试阶段也须传入相同目标。 |
| 6 | <code>export TOP_N="${TOP_N:-16}"</code> | 设置学习型 MoE 层保留的专家数，默认 16；前三层 hash 专家全部保留；非空外层值优先。 |
| 7 | <code>export OUTPUT_MODEL="${OUTPUT_MODEL:-$RUN_DIR/model-top${TOP_N}}"</code> | 设置裁剪模型目录，默认 RUN_DIR/model-topN；03 与 04 应使用相同值；非空外层值优先。 |
| 8 | <code>export COLLECTION_RESULTS="${COLLECTION_RESULTS:-$RUN_DIR/train_responses.jsonl}"</code> | 指定 02 已保存的结果 JSONL，必须与实际采集结果一致；本阶段只读取它，不生成或续跑回答。 |
| 9 | <code>export COLLECTION_SELECTION="${COLLECTION_SELECTION:-null}"</code> | 设置完整 train 文件的 Python 行位置选择，可用整数、位置列表或切片，支持负索引；null 为全量并保留输入顺序；需在 02/03 使用同一值；非空外层值优先。 |
| 11 | <code>python3 "$UTIL_DIR/check_pruning_artifacts.py" generation \</code> | 裁剪前再次检查采集产物，失败则不继续统计或写模型。 |
| 12 | <code>  --dataset "$DATA_DIR/train.parquet" --results "$COLLECTION_RESULTS" \</code> | 指定采集使用的完整 Parquet 及结果 JSONL，用于核对数据集身份和 `extra_info.index` ID。 |
| 13 | <code>  --selection "$COLLECTION_SELECTION" --require-routes</code> | 要求所选 ID 全部完成，并严格验证对应原生路由文件；不会把缺失路由当作零频次。 |
| 15 | <code>stamp="$(date -u +%Y%m%dT%H%M%S_%N)"</code> | 生成 UTC 时间戳和纳秒后缀，区分本次日志及默认频次目录。 |
| 16 | <code>frequency_dir="${FREQUENCY_DIR:-$RUN_DIR/frequencies_${stamp}}"</code> | 设置新频次目录，可用 FREQUENCY_DIR 覆盖，默认按时间戳创建。 |
| 17 | <code># Only committed, selected sample IDs contribute, once per sample.</code> | 注释：只统计已提交且本次选中的样例，每个原始 ID 只计算一次。 |
| 18 | <code>python3 "$UTIL_DIR/merge_topk_logs.py" \</code> | 汇总选中且已提交的原生路由，每个样例一次；沿用旧文件名，但不再合并 rank 文本。 |
| 19 | <code>  --results "$COLLECTION_RESULTS" --output "$frequency_dir" \</code> | 只统计该结果文件引用的已提交路由，将频次数组和带输入哈希的清单写入新的频次目录；不扫描孤立响应文件。 |
| 20 | <code>  --dataset "$DATA_DIR/train.parquet" --selection "$COLLECTION_SELECTION" \</code> | 使用完整数据集校验 SHA256，并只对本次按行位置选中的 index ID 统计；空集合报错，不能用于裁剪；结果中已导入但本次未选中的 ID 不计入频次。 |
| 21 | <code>  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3</code> | 要求路由对应本例的 43 层、256 原始专家和 top-6 结构；前三层按 hash 层处理，后续层检查 top-k 专家不重复。 |
| 23 | <code>TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 "$UTIL_DIR/rebuild_model.py" --self-test</code> | 仅当前 Python 禁用设备后端自动加载，运行重建器 CPU 自检。 |
| 24 | <code>TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 "$UTIL_DIR/rebuild_model.py" \</code> | 仅当前 Python 禁用设备后端自动加载，启动按频次重建权重，不运行 NPU 推理。 |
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

本阶段先检查裁剪模型，再用 patch_vllm_ascend030.py 为已知镜像适配每层专家数；该工具校验源码 SHA256 并保留原文件备份。随后 main_generation_server.py 校验完整 train、目标结果及可选导入 checkpoint，按需启动裁剪模型服务并逐题测试。`PRUNE_TEST_RESULTS` 已存在时自动续跑；`PRUNE_TEST_RESUME_PATH` 非空且不为 `null` 时额外传 `--resume-path`，导入另一份结果文件。`PRUNE_TEST_SELECTION` 按完整 train 的 Python 行位置选择，结果 ID 仍取 index。全部有效导入及原有完成记录都保留，包括选择之外的记录；最后评分整个目标结果文件。没有 --capture-routed-experts，因此服务不开启路由返回；默认仍显式关闭 thinking，生成完成并清理服务后离线评测。

| 行号 | 指令 | 说明 |
| --- | --- | --- |
| 1 | <code>#!/usr/bin/env bash</code> | 直接执行时通过 PATH 寻找 Bash；显式 bash 调用时由该解释器执行。 |
| 2 | <code>set -euo pipefail</code> | 开启严格错误处理和管道失败传播，避免 tee 掩盖 Python 错误。 |
| 3 | <code>source &quot;$(dirname -- &quot;${BASH_SOURCE[0]}&quot;)/00_config.sh&quot;</code> | 加载共用路径并检查 SOURCE_MODEL、RUN_DIR 必填。 |
| 4 | <code>unset TOPK_SAVE_PATH</code> | 取消继承的旧文本日志开关；本阶段也不请求原生路由，仅测试回答。 |
| 6 | <code># Match the target produced by stage 03.</code> | 注释：下面的模型路径和 Top n 应与 03 实际产物相同。 |
| 7 | <code>export TOP_N=&quot;${TOP_N:-16}&quot;</code> | 设置学习型 MoE 层保留的专家数，默认 16；前三层 hash 专家全部保留；非空外层值优先。 |
| 8 | <code>export OUTPUT_MODEL=&quot;${OUTPUT_MODEL:-$RUN_DIR/model-top${TOP_N}}&quot;</code> | 设置裁剪模型目录，默认 RUN_DIR/model-topN；03 与 04 应使用相同值；非空外层值优先。 |
| 9 | <code>export PRUNE_TEST_SELECTION=&quot;${PRUNE_TEST_SELECTION:-null}&quot;</code> | 设置完整 train 文件的 Python 行位置选择，默认 null 全选（标准 GSM8K train 为 7473 题）；支持负索引与切片，可设 :8 选择前 8 行；结果 ID 保留各行 index；非空外层值优先。 |
| 10 | <code>export PRUNE_TEST_RESULTS=&quot;${PRUNE_TEST_RESULTS:-$RUN_DIR/prune_train_responses.jsonl}&quot;</code> | 设置目标测试结果 JSONL，默认 RUN_DIR/prune_train_responses.jsonl；已有文件先通过身份检查，再自动跳过已完成 ID 续跑；原有完整记录保留；非空外层值优先。 |
| 11 | <code>export PRUNE_TEST_RESUME_PATH=&quot;${PRUNE_TEST_RESUME_PATH:-null}&quot;</code> | 设置可选导入 checkpoint 路径，默认 null；第 66—68 行仅在非空且不为 null 时传 --resume-path。与目标结果自动续跑可同时使用；完整数据集、模型、采样和 thinking 模式等身份校验仍须一致。 |
| 12 | <code>export TEST_EVAL_PREFIX=&quot;${TEST_EVAL_PREFIX:-$RUN_DIR/prune_train_eval}&quot;</code> | 设置测试评分明细与汇总文件前缀，默认 RUN_DIR/prune_train_eval；非空外层值优先。 |
| 14 | <code># These defaults are independent of the source-model collection process.</code> | 注释：测试阶段单独设置推理默认值，不会从先前用另一个 Bash 进程运行的 02 自动继承内部变量。 |
| 15 | <code>export NPU_COUNT=&quot;${NPU_COUNT:-16}&quot;</code> | 设置本次服务的逻辑 NPU 总数，默认 16，必须等于 TP×DP×PP 和可见设备数；非空外层值优先。 |
| 16 | <code>export TP_SIZE=&quot;${TP_SIZE:-2}&quot;</code> | 设置每个推理实例的张量并行度，默认 2；非空外层值优先。 |
| 17 | <code>export DP_SIZE=&quot;${DP_SIZE:-8}&quot;</code> | 设置数据并行推理实例数，默认 8，即 8 个 TP2 推理实例；非空外层值优先。 |
| 18 | <code>export PP_SIZE=&quot;${PP_SIZE:-1}&quot;</code> | 设置流水线并行度，限定为 1；非空外层值优先。 |
| 19 | <code>export PROMPT_LENGTH=&quot;${PROMPT_LENGTH:-512}&quot;</code> | 设置提示 token 预算，默认 512，与回答预算一起决定总长度；非空外层值优先。 |
| 20 | <code>export RESPONSE_LENGTH=&quot;${RESPONSE_LENGTH:-512}&quot;</code> | 设置每题最大生成 token 数，默认 512；非空外层值优先。 |
| 21 | <code>export MAX_MODEL_LEN=&quot;${MAX_MODEL_LEN:-$((PROMPT_LENGTH + RESPONSE_LENGTH))}&quot;</code> | 设置提示加回答的总 token 长度上限，默认两项预算之和；非空外层值优先。 |
| 22 | <code>export MAX_NUM_BATCHED_TOKENS=&quot;${MAX_NUM_BATCHED_TOKENS:-$MAX_MODEL_LEN}&quot;</code> | 设置引擎每次调度的 token 预算，默认 MAX_MODEL_LEN；非空外层值优先。 |
| 23 | <code>export MAX_NUM_SEQS=&quot;${MAX_NUM_SEQS:-48}&quot;</code> | 设置引擎并发序列上限，默认 48；客户端在途 HTTP 请求数由 REQUEST_CONCURRENCY 控制，二者含义不同；非空外层值优先。 |
| 24 | <code>export REQUEST_CONCURRENCY=&quot;${REQUEST_CONCURRENCY:-1024}&quot;</code> | 设置客户端最大在途 HTTP 请求数，默认 1024；非空外层值优先，设为 1 恢复严格串行。窗口有界，由单个写入者提交完成结果后补位。 |
| 25 | <code>export GPU_MEMORY_UTILIZATION=&quot;${GPU_MEMORY_UTILIZATION:-0.8}&quot;</code> | 设置 vLLM 设备内存利用率，默认 0.8；Ascend 后端沿用该参数名；非空外层值优先。 |
| 26 | <code>export ASCEND_RT_VISIBLE_DEVICES=&quot;${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}&quot;</code> | 设置当前进程可见的逻辑 NPU，默认 0 到 15；拓扑变化时应同步设置；非空外层值优先。 |
| 27 | <code>export PYTORCH_NPU_ALLOC_CONF=&quot;${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}&quot;</code> | 设置 torch-npu 内存分配策略，默认 expandable_segments:True；非空外层值优先。 |
| 28 | <code>export VLLM_PORT=&quot;${VLLM_PORT:-8001}&quot;</code> | 设置本地服务端口，02 默认 8000、04 默认 8001；非空外层值优先。 |
| 29 | <code>export SERVER_START_TIMEOUT=&quot;${SERVER_START_TIMEOUT:-1800}&quot;</code> | 设置最长服务就绪等待秒数，默认 1800；非空外层值优先。 |
| 30 | <code>export SERVED_MODEL_NAME=&quot;${SERVED_MODEL_NAME:-pruning-model}&quot;</code> | 设置 HTTP API 模型名，默认 pruning-model；与权重目录路径分开；非空外层值优先。 |
| 31 | <code>export TEMPERATURE=&quot;${TEMPERATURE:-1.0}&quot;</code> | 设置采样温度，默认 1.0；续跑应保持相同；非空外层值优先。 |
| 32 | <code>export TOP_P=&quot;${TOP_P:-1.0}&quot;</code> | 设置 top-p 采样阈值，默认 1.0；续跑应保持相同；非空外层值优先。 |
| 33 | <code>export SEED=&quot;${SEED:-0}&quot;</code> | 设置服务与请求种子，默认 0；不保证跨版本数值完全一致；非空外层值优先。 |
| 35 | <code>test -f &quot;$DATA_DIR/train.parquet&quot;</code> | 检查所需训练集文件存在；缺失时结束阶段。 |
| 36 | <code>python3 &quot;$UTIL_DIR/check_pruning_artifacts.py&quot; model &#92;</code> | 在启动推理前核对裁剪模型结构，避免对目标不符或分片不全的产物启动服务。 |
| 37 | <code>  --model &quot;$OUTPUT_MODEL&quot; --top-k &quot;$TOP_N&quot;</code> | 指定待检查的裁剪模型目录及预期学习型层专家数。此处只校验模型产物，不启动服务。 |
| 38 | <code>python3 &quot;$UTIL_DIR/patch_vllm_ascend030.py&quot; &#92;</code> | 在启动 vLLM 前检查并适配已知 0.30 镜像的异构专家加载；首次修改备份原库文件，已安装时只校验，未知源码停止。 |
| 39 | <code>  --model &quot;$OUTPUT_MODEL&quot; --ep-size &quot;$((TP_SIZE * DP_SIZE))&quot; &#92;</code> | 读取裁剪模型的每层专家数，校验每层专家数都能被本次 EP 大小整除；默认 EP 为 TP2×DP8=16。 |
| 40 | <code>  --pipeline-parallel-size &quot;$PP_SIZE&quot;</code> | 传入实际 PP 配置，当前异构加载适配仅允许 PP1；不修改模型权重或数据。 |
| 41 | <code>stamp=&quot;$(date -u +%Y%m%dT%H%M%S_%N)&quot;</code> | 生成 UTC 时间戳和纳秒后缀，区分本次日志及默认频次目录。 |
| 43 | <code># Select against the complete train file; preserve its IDs and full-file SHA256.</code> | 注释：从完整 train 文件按 Python 行位置选择样例，结果 ID 保留各行的 index，指纹仍对应整份 train 文件。 |
| 44 | <code>generation_args=(</code> | 创建 Bash 参数数组，后续每项独立保存传给生成器，便于按条件追加 --resume-path，并正确保留路径中的空格。 |
| 45 | <code>  --dataset &quot;$DATA_DIR/train.parquet&quot;</code> | 指定完整训练集 Parquet，保留完整文件指纹，结果 ID 取所选行的 `extra_info.index`。 |
| 46 | <code>  --model &quot;$OUTPUT_MODEL&quot;</code> | 指定裁剪模型路径，Python 用它启动待测服务，并记录结果中的模型身份以校验续跑。 |
| 47 | <code>  --served-model-name &quot;$SERVED_MODEL_NAME&quot;</code> | 设置 HTTP 请求/服务的模型名，二者必须一致。 |
| 48 | <code>  --npu-count &quot;$NPU_COUNT&quot;</code> | 传入本次托管服务的逻辑 NPU 总数；Python 要求它等于 TP×DP×PP，并与可见设备数一致。 |
| 49 | <code>  --tensor-parallel-size &quot;$TP_SIZE&quot;</code> | 传入张量并行度，默认每个推理实例使用 2 个设备。 |
| 50 | <code>  --data-parallel-size &quot;$DP_SIZE&quot;</code> | 传入数据并行度，默认 8 个 TP2 推理实例；客户端按 selection 得到的输入行位置顺序发起请求，在途请求数由 REQUEST_CONCURRENCY 控制。 |
| 51 | <code>  --pipeline-parallel-size &quot;$PP_SIZE&quot;</code> | 传入流水线并行度；当前采集流程要求为 1。 |
| 52 | <code>  --server-port &quot;$VLLM_PORT&quot;</code> | 传入 Python 启动的本地 HTTP 服务端口；端口占用时失败，不接管已有服务。 |
| 53 | <code>  --server-log &quot;$RUN_DIR/vllm_prune_${stamp}.log&quot;</code> | 把本次托管 vLLM 服务的标准输出和错误写入独立服务日志，使用时间戳区分运行。 |
| 54 | <code>  --server-start-timeout &quot;$SERVER_START_TIMEOUT&quot;</code> | 传入服务最长就绪等待秒数；提前退出或超时均报错，并清理本次服务进程组。 |
| 55 | <code>  --max-model-len &quot;$MAX_MODEL_LEN&quot;</code> | 传入提示加回答的总 token 长度上限，默认 1024。 |
| 56 | <code>  --max-num-batched-tokens &quot;$MAX_NUM_BATCHED_TOKENS&quot;</code> | 传入 vLLM 每次调度的 token 预算，默认与 MAX_MODEL_LEN 相同。 |
| 57 | <code>  --max-num-seqs &quot;$MAX_NUM_SEQS&quot;</code> | 传入 vLLM 引擎并发序列上限，默认 48；客户端 HTTP 窗口默认 1024，服务端仍按自身调度预算执行。 |
| 58 | <code>  --request-concurrency &quot;$REQUEST_CONCURRENCY&quot;</code> | 将客户端有界请求并发传给生成器；CLI 自身默认 1，04 默认传入 1024。按选择顺序发起、按完成顺序逐题保存，记录中的原始 ID 保持不变。 |
| 59 | <code>  --gpu-memory-utilization &quot;$GPU_MEMORY_UTILIZATION&quot;</code> | 传入 vLLM 设备内存利用率，默认 0.8；Ascend 后端沿用该参数名。 |
| 60 | <code>  --output &quot;$PRUNE_TEST_RESULTS&quot;</code> | 指定目标测试回答 JSONL；已存在时自动校验并续跑，保留已完成记录。显式导入的全部有效完成记录也追加到该目标，包括本次 selection 之外的记录。 |
| 61 | <code>  --selection &quot;$PRUNE_TEST_SELECTION&quot;</code> | 按 Python 行位置选择样例，支持负索引及切片；null 全选且保留输入顺序，列表按给定位置顺序，显式位置越界或归一化后重复行时报错；结果 ID 保留所选行的 index。 |
| 62 | <code>  --disable-thinking</code> | 显式关闭专门的 thinking 模式；请求发送 `chat_template_kwargs.enable_thinking=false`，与采集保持一致，并保存模式用于续跑核验。 |
| 63 | <code>  --temperature &quot;$TEMPERATURE&quot; --top-p &quot;$TOP_P&quot;</code> | 设置测试采样温度和 top-p 阈值；与参考结果比较时应保持一致。 |
| 64 | <code>  --max-tokens &quot;$RESPONSE_LENGTH&quot; --seed &quot;$SEED&quot;</code> | 设置每题最大输出 token 数及请求种子；续跑时与已有测试记录核对。 |
| 65 | <code>)</code> | 结束基础生成参数数组；此时尚未启动 Python 或模型服务。 |
| 66 | <code>if [[ &quot;$PRUNE_TEST_RESUME_PATH&quot; != null &amp;&amp; -n &quot;$PRUNE_TEST_RESUME_PATH&quot; ]]; then</code> | 检查可选 checkpoint 路径既不等于字面值 null，也不是空字符串；只有满足两项条件才进入追加参数分支。 |
| 67 | <code>  generation_args+=(--resume-path &quot;$PRUNE_TEST_RESUME_PATH&quot;)</code> | 把 --resume-path 与指定源结果路径追加到数组。生成器先校验并导入源文件全部完成记录，再按完整 train 的行位置选择并排除已完成 index ID；不会只导入本次选中的记录。 |
| 68 | <code>fi</code> | 结束可选导入分支；未指定有效导入路径时仍可从目标结果文件已有记录自动续跑。 |
| 69 | <code>python3 &quot;$UTIL_DIR/main_generation_server.py&quot; &quot;${generation_args[@]}&quot; &#92;</code> | 展开参数数组并运行生成入口：先校验完整数据集、目标结果及可选导入 checkpoint，再为尚未完成的所选行启动裁剪模型服务，固定 n=1 非流式生成并逐题 fsync 保存。已有与导入记录保留；没有待生成行时不启动服务；退出时清理自身服务。 |
| 70 | <code>  2&gt;&amp;1 &#124; tee &quot;$RUN_DIR/prune_${stamp}.log&quot;</code> | 合并标准错误与输出，同时显示并写日志；pipefail 保留客户端/评测失败。 |
| 72 | <code>python3 &quot;$UTIL_DIR/check_pruning_artifacts.py&quot; generation &#92;</code> | 离线检查测试回答是否完整覆盖所选样例，不启动推理。 |
| 73 | <code>  --dataset &quot;$DATA_DIR/train.parquet&quot; --results &quot;$PRUNE_TEST_RESULTS&quot; &#92;</code> | 指定完整 train 文件和测试结果，用于核对数据集 SHA256、ID 与回答结构。 |
| 74 | <code>  --selection &quot;$PRUNE_TEST_SELECTION&quot;</code> | 要求按行位置选中的各行的 index ID 均已有结果；允许 0 个选中样例；本阶段没有 `--require-routes`，不要求专家路由文件。 |
| 75 | <code>python3 &quot;$UTIL_DIR/main_eval.py&quot; &#92;</code> | 执行原有 verl GSM8K 规则评测，仍使用 Hydra 参数；评分范围为整个目标结果文件，包括导入和原有记录中本次 selection 之外的样例。 |
| 76 | <code>  data.path=&quot;$PRUNE_TEST_RESULTS&quot; &#92;</code> | 指定评分目标 JSONL，实际题数以文件中的有效完整记录为准，不按 PRUNE_TEST_SELECTION 再过滤。 |
| 77 | <code>  +data.details_path=&quot;$TEST_EVAL_PREFIX.details.jsonl&quot; &#92;</code> | 新增 Hydra 逐题评分明细 JSONL 输出路径。 |
| 78 | <code>  +data.summary_path=&quot;$TEST_EVAL_PREFIX.summary.json&quot; &#92;</code> | 新增 Hydra 评分汇总 JSON 输出路径，包含实际 count、correct、accuracy 等；ids 按升序合并为闭区间，如 [[1,4],[6,6],[8,10]]。details 的逐条 id 和顺序不变。 |
| 79 | <code>  2&gt;&amp;1 &#124; tee &quot;$RUN_DIR/prune_eval_${stamp}.log&quot;</code> | 合并标准错误与输出，同时显示并写日志；pipefail 保留客户端/评测失败。 |
