# 单机 GSM8K 热点专家裁剪

开发大模型训练组件时，可以先裁剪出较小的模型，降低功能验证所需的资源。本文以 **DeepSeek-V4 Flash BF16 → Top32** 为例：用 GSM8K train 采集专家路由频次、统计原模型在采集数据上的准确率，再按频次保留每层 Top n 专家，最后测试裁剪模型。

Top n 表示每个学习型 MoE 层保留 n 个专家。原模型有 43 层，每层 256 个路由专家，每 token 选择 6 个；第 0–2 层保留全部 hash 专家，第 3–42 层各保留 n 个。本例使用 **单机 16 个逻辑 NPU，TP2 / DP8 / EP16 / PP1**。

## 1. 容器、模型、数据集的准备

### 1.1 容器与目录

在 Ascend 主机拉取 verl 提供的镜像：

```bash
docker pull quay.io/ascend/verl:v0.10.0-cann9.2.1-torch_npu2.10.0.post7-a3-ubuntu22.04-py3.12-vllm
```

使用该镜像启动容器，按主机现有方式透传 16 个逻辑 NPU、Ascend 驱动和共享内存，将 `/mnt/share` 按同一路径挂入容器。以下命令均在容器内执行，无须重新安装 verl、vLLM 或 torch-npu。

项目目录固定为：

```text
/mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large/
├── README_zh.md
├── script/
│   ├── 00_config.sh                  # 共用路径与源模型
│   ├── 01_prepare_gsm8k.sh           # 下载并预处理 GSM8K
│   ├── 02_collect_experts.sh         # 单次推理、采集、准确率统计
│   ├── 03_prune_model.sh             # 合并日志并裁剪
│   └── 04_test_pruned.sh             # 裁剪模型生成与评分
├── util/
│   ├── gsm8k.py                     # 官方原版数据预处理脚本
│   ├── main_generation_server.py    # 选择、单结果、增量保存、续跑
│   ├── main_eval.py                 # 适配 JSONL 的准确率统计
│   ├── check_pruning_artifacts.py   # 数据、结果、模型检查
│   ├── merge_topk_logs.py           # 合并正式采集与续跑历史
│   └── rebuild_top8.py              # 同时支持 Top8 / Top16 / Top32
└── patches/
    ├── prepare_gsm8k_custom_source.patch
    ├── prepare_gsm8k_overwrite.patch
    ├── main_generation_server_v0.10.0.patch
    ├── main_eval_v0.10.0.patch
    ├── incremental_generation_v0.10.0.patch
    └── deepseek_v4_gate_bias_reference.patch
```

三个 verl Python 文件基于 **v0.10.0 / `769b3e600203af5257caad7b7cdb4588b75e4e2e`**。`gsm8k.py` 保持官方原版；生成和评测的修改已直接写入 `util` 下的文件，运行时不再下载脚本或修改镜像中已安装的入口。两个单文件补丁和合并补丁是同一套改动的两种应用方式，不要重复应用。

容器运行时还需具备 DeepSeek-V4 模型适配：实际路由路径读取 `TOPK_SAVE_PATH` 并按 rank 输出原始专家 ID；支持前三层 256 专家、后四十层 n 专家的异构布局；正确将 `gate.bias` 加载到 `e_score_correction_bias`。官方镜像是否具备这些适配需核对；[bias 参考补丁](patches/deepseek_v4_gate_bias_reference.patch) 只覆盖 bias 加载，生成入口补丁也不包含完整模型适配。

### 1.2 模型与运行路径

准备源模型的完整 BF16 权重、safetensors 索引、配置、tokenizer 和匹配的 chat template；输出磁盘需容纳数据、专家日志及裁剪后的模型。`SOURCE_MODEL` 和 `RUN_DIR` 为必填环境变量，没有默认值；任一变量未设置或为空时，[00_config.sh](script/00_config.sh) 会报错退出。执行各阶段前，按实际路径设置：

```bash
export PROJECT_ROOT=/mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
export SOURCE_MODEL=/mnt/share/m00955517/models/DeepSeek-V4-Flash-BF16
export RUN_DIR=/mnt/share/m00955517/outputs/model-pruning/gsm8k-top32-run01
export TOP_N=32
```

首次运行使用新的 `RUN_DIR`。各脚本会自行读取 `00_config.sh` 并检查这两个必填变量；`TOP_N` 可选，默认值为 32。默认数据目录为 `$RUN_DIR/data`，热点日志目录为 `$RUN_DIR/topk_ids_by_layer`，裁剪模型为 `$RUN_DIR/model-top32`。续跑保留相同运行目录、源模型和采样参数；切换模型或独立实验应使用新目录。

`00_config.sh` 只保留共用配置：`PROJECT_ROOT`、`UTIL_DIR`、`SOURCE_MODEL`、`RUN_DIR` 和 `DATA_DIR`。阶段参数在各自脚本开头设置，也可在执行脚本时通过同名环境变量覆盖：

| 脚本 | 配置内容 |
| --- | --- |
| `01_prepare_gsm8k.sh` | 可选原始数据来源 `GSM8K_DATASET_PATH`、数据检查的 `PROMPT_LENGTH` |
| `02_collect_experts.sh` | `TOPK_SAVE_PATH`、采集结果、数据选择、续跑、推理并行、长度预算及 NPU 环境 |
| `03_prune_model.sh` | 裁剪目标 `TOP_N`、`OUTPUT_MODEL`，对应采集的热点目录、结果文件、数据选择及日志 rank 数 `NPU_COUNT` |
| `04_test_pruned.sh` | 待测裁剪模型的 `TOP_N`、`OUTPUT_MODEL`，测试选择、结果与评分路径、测试推理并行、长度预算及 NPU 环境；关闭 `TOPK_SAVE_PATH` |

采集和测试的推理默认值分别保存在 `02`、`04` 中。自定义采集路径、选择或设备数后，运行 `03` 时须传入相同配置；调整提示长度时，`01` 的检查预算与 `02`、`04` 的实际推理预算也须按需保持一致。可通过外层 `export` 将同一配置传给多个阶段。

`TOP_N` 和 `OUTPUT_MODEL` 的默认值分别在 `03`、`04` 中设置：`TOP_N=32`，`OUTPUT_MODEL=$RUN_DIR/model-top${TOP_N}`。用 `bash` 执行的阶段脚本无法将内部 `export` 的变量传回父 Shell；使用非默认裁剪目标时，应在外层导出这两个变量，或在执行 `03`、`04` 时分别传入相同值。

### 1.3 数据集下载与处理

```bash
bash "$PROJECT_ROOT/script/01_prepare_gsm8k.sh"
```

数据集下载和处理均由已有的 `util/gsm8k.py` 完成，准备脚本内的核心命令为：

```bash
python3 "$PROJECT_ROOT/util/gsm8k.py" --local_save_dir "${DATA_DIR:-$RUN_DIR/data}"
```

不指定来源时，该 Python 文件调用 `datasets.load_dataset("openai/gsm8k", "main")`，下载并输出 `train.parquet`（7,473 题）和 `test.parquet`（1,319 题），包含聊天消息 `prompt` 和规则评分答案。准备脚本还会用实际 tokenizer 检查消息格式与 512-token 提示预算，并记录 `data.sha256`。超出预算时，调整 `PROMPT_LENGTH` 和 `MAX_MODEL_LEN` 后再运行采集。

使用自有 GSM8K 原始数据地址时，将地址作为唯一位置参数传入，或设置 `GSM8K_DATASET_PATH` 环境变量；非空位置参数优先于环境变量，两者为空时使用官方来源：

```bash
# 方式一：直接传入原始数据目录。
bash "$PROJECT_ROOT/script/01_prepare_gsm8k.sh" "/path/to/raw/gsm8k"

# 方式二：通过本阶段环境变量指定。
GSM8K_DATASET_PATH="/path/to/raw/gsm8k" \
  bash "$PROJECT_ROOT/script/01_prepare_gsm8k.sh"
```

自定义地址会作为 `--local_dataset_path` 原样传给 `gsm8k.py`。它必须能由 `datasets.load_dataset(地址, "main")` 加载，可以是兼容的本地原始数据目录或 Hugging Face 数据集标识，包含 `train`/`test`，每条数据含 `question`、`answer`，答案含 `#### 数值`。这里不是任意 URL、单个 JSONL 或 `save_to_disk` 目录的通用导入器；现有检查仍要求完整 GSM8K 的 7,473/1,319 行。

`DATA_DIR` 指定预处理结果的输出目录。每次运行 `01` 都会重新加载所选原始来源，生成并覆盖该目录下的 `train.parquet` 和 `test.parquet`，不检查已有文件是否齐全，也不复用旧文件：

```bash
DATA_DIR="/path/to/output/gsm8k" \
  bash "$PROJECT_ROOT/script/01_prepare_gsm8k.sh"
```

若已有可用的 verl 格式 Parquet 并希望直接使用，可跳过 `01`，设置对应的 `DATA_DIR` 后执行 `02`。**断点续跑时不要重新运行 `01` 或改写 Parquet**：续跑核对的是整个原文件的 SHA256，重新预处理后即使题目内容相同，只要文件字节变化就会导致旧 checkpoint 校验失败。需要保留原数据时使用新的 `DATA_DIR`，独立实验使用新的 `RUN_DIR`。输入无须新增 ID，官方 `extra_info.index` 保留。

## 2. 专家频次采集与准确率统计

### 2.1 全量采集

在尚未启动本次 Ray 进程的容器环境中执行：

```bash
bash "$PROJECT_ROOT/script/02_collect_experts.sh"
```

[采集脚本](script/02_collect_experts.sh) 设置 `TOPK_SAVE_PATH` 后，直接执行 `python3 "$PROJECT_ROOT/util/main_generation_server.py"`，完整 rollout 和设备参数均在该脚本内。新增参数为 `+data.output_path`、`+data.selection` 和 `+data.resume_path`，用法见下一节。

默认用全部 train 数据，每题只生成一个结果，逐题串行请求，每题完成后写入 JSONL、flush、fsync，再请求下一题。文件保留原样例字段，并增加 `id`、`dataset_sha256`、`responses: ["唯一结果"]` 和生成元数据。`load_format=safetensors` 加载真实权重；eager 模式使路由记录随实际 forward 执行。

结果 ID 来自**完整数据集切片前的原始行位置**。选择 `[0,3,10]` 时，保存的 ID 就是 `0、3、10`，输入 Parquet 不会被修改。单输入文件的 `dataset_sha256` 等于该完整文件的 `sha256sum`；多文件时按配置顺序计算全部文件的组合指纹。

入口按 `总设备 / (TP × DP × PP)` 计算外层副本，本例为 `16 / (2 × 8 × 1) = 1`：一个外层 `RolloutReplica` 内部有 8 个 TP2 推理组。本脚本逐题请求，不以 DP8 表示 8 道题同时生成。

`TOPK_SAVE_PATH` 仅在外层导出，**没有额外加入 Ray 的 `runtime_env.env_vars`**。新建本机 Ray 通常继承父进程环境；复用已有或远端 Ray 时应核对实际 worker 环境和日志输出，不要只凭入口进程能读到变量认定采集已生效。

### 2.2 选择数据与断点续跑

新增参数通过环境变量传给脚本：

| 环境变量 | 对应生成参数 | 默认值与用途 |
| --- | --- | --- |
| `COLLECTION_SELECTION` | `+data.selection` | `null`：全量；支持 Python 切片和位置列表 |
| `COLLECTION_RESULTS` | `+data.output_path` | `$RUN_DIR/train_responses.jsonl`；已有文件自动续跑 |
| `RESUME_PATH` | `+data.resume_path` | `null`：不额外导入；可指定另一个结果文件 |

```bash
# 仅采集原始位置 0、3、10；结果 ID 仍为 0、3、10。
COLLECTION_SELECTION='[0,3,10]' bash "$PROJECT_ROOT/script/02_collect_experts.sh"

# Python 切片：位置 1、3、5、7、9。
COLLECTION_SELECTION='1:10:2' bash "$PROJECT_ROOT/script/02_collect_experts.sh"

# 中断后再次执行原命令：跳过相同结果文件中已完成的 ID。
bash "$PROJECT_ROOT/script/02_collect_experts.sh"
```

上述选择示例会累积写入同一个结果文件；独立采集请使用新的 `RUN_DIR`。不传选择参数时会补齐全量 train 中尚未完成的题。

如需将已有结果导入新文件，并在其基础上重新选择：

```bash
RESUME_PATH="$RUN_DIR/train_responses.jsonl" \
COLLECTION_RESULTS="$RUN_DIR/train_responses_next.jsonl" \
COLLECTION_SELECTION='[1,3,4,5,8]' \
  bash "$PROJECT_ROOT/script/02_collect_experts.sh"
```

例如旧结果已有 `{4,7}`，本次选择 `[1,3,4,5,8]`，只依次生成 `[1,3,5,8]`；新结果文件也保留导入的 ID 7。后续裁剪时应继续指定 `COLLECTION_RESULTS="$RUN_DIR/train_responses_next.jsonl"`，需要沿用的选择参数同样保留。

续跑会先核对结果中每条记录的完整数据集 SHA256；缺失、混合或与当前数据不匹配时直接报错，**不会开始推理，也不会修改结果文件**。无 SHA256 的旧 checkpoint 不能直接续跑。生成元数据存在时，还会检查单条输入、模型路径和采样参数。结果落盘前中断的题会重新生成。

有待生成样例时，入口先将已有热点 `.txt` 归档到同级 `topk_ids_by_layer_previous_capture*`，再将初始化日志归档到 `topk_ids_by_layer_warmup*`。裁剪必须合并所有正式采集历史，并排除 warmup。结果 checkpoint 可以跳过已完成题，路由日志无法按题精确去重，失败请求可能重复贡献频次。

### 2.3 采集后统计准确率

采集脚本完成所选样例的结果检查后，自动运行 `util/main_eval.py`。也可以单独执行：

```bash
python3 "$PROJECT_ROOT/util/main_eval.py" \
  data.path="$RUN_DIR/train_responses.jsonl" \
  +data.details_path="$RUN_DIR/train_eval.details.jsonl" \
  +data.summary_path="$RUN_DIR/train_eval.summary.json"
```

默认使用 verl 的 GSM8K 规则评分器。`train_eval.summary.json` 保存 `count`（实际评分题数）、`correct`、`accuracy`（0–1）、`score_mean`、已评分 ID 和 `dataset_sha256`；明细按原始 ID 保存答案与分数。训练集结果称为**采集数据准确率**，不作为 GSM8K test 成绩。

评分覆盖结果文件中的全部已完成题，包括导入而本次未选择的题；分母以 `count` 为准。非二元评分时 `accuracy` 为 `null`。评测器检查记录所声明的 SHA256 一致性，不重新读取原始数据文件；采集脚本前置的结果检查另行核对原始文件指纹。

## 3. 汇总热点并裁剪模型

确认采集已退出、路由日志停止写入后执行：

```bash
bash "$PROJECT_ROOT/script/03_prune_model.sh"
```

[裁剪脚本](script/03_prune_model.sh) 检查结果覆盖本次选择，使用 `util/merge_topk_logs.py` 将当前日志及所有 `previous_capture*` 中同名文件合并到新的 `$RUN_DIR/topk_merged_*`，排除 warmup，保留原日志。合并要求 43 层 × 16 rank 共 688 份非空日志，`merge_manifest.json` 记录来源与 SHA256。

随后调用 `util/rebuild_top8.py --top-k "$TOP_N"`，跨 rank 汇总每层原始专家 ID 的频次，以“频次降序、同频原始 ID 升序”选取 Top n，再按原始 ID 升序重编号。专家 `w1/w2/w3`、`gate.weight` 和 `gate.bias` 使用同一映射；前三层 hash 专家、`tid2eid`、共享专家、MTP 张量和 tokenizer 资产保留。MTP 未校准或裁剪，本例按普通解码测试。

输出模型目录必须不存在或为空，且不能位于源模型目录内。构建失败时保留失败目录，修复后使用新输出目录。构建完成会检查 `pruning_manifest.json` 状态、逐层专家数和索引引用的全部 shard 是否存在；这不等于全部张量逐字节比对验证。

路由频次是观测统计，不能可靠排除运行中的 dummy、padding 或通信重复记录，也不等于能力保留率。若只采集子集，记录实际题数，不能声称使用了全量 7,473 题。

## 4. 测试裁剪模型并记录结果

```bash
bash "$PROJECT_ROOT/script/04_test_pruned.sh"
```

[测试脚本](script/04_test_pruned.sh) 关闭 `TOPK_SAVE_PATH`，直接从完整 `test.parquet` 使用 `+data.selection=:8` 选前 8 题，保存 `smoke_responses.jsonl`，再用 `main_eval.py` 输出 `smoke_eval.details.jsonl` 和 `smoke_eval.summary.json`。不另存 8 行子集，因此保存的 ID 和 SHA256 仍对应完整 test 文件。8 题只用于加载、生成与评分检查，不能代表完整 test 成绩。

需要评测完整 1,319 题时，选择全量并使用新的结果路径：

```bash
SMOKE_SELECTION=null SMOKE_RESULTS="$RUN_DIR/test_responses.jsonl" \
TEST_EVAL_PREFIX="$RUN_DIR/test_eval" \
  bash "$PROJECT_ROOT/script/04_test_pruned.sh"
```

全量评分保存为 `test_eval.details.jsonl` 与 `test_eval.summary.json`。结合 summary 的 `input_path`、`count` 和 ID 确认评分范围，并确认所有 worker 完成真实权重加载，且没有专家布局、bias 加载或路由错误。

调整 Top n 时至少满足 `n >= 6`，并核对模型适配与 EP 分片要求。Top8 测试可将 `NPU_COUNT=8`、`DP_SIZE=4`、`EP_SIZE=8`，可见设备同步缩为 8 个，保持 TP2；不要把裁剪模型测试的拓扑变更混用到同一次原模型采集日志。

最终记录以下产物：

| 项目 | 记录内容 |
| --- | --- |
| 模型 | 源模型、输出模型绝对路径、Top n、逐层专家数 |
| 数据与结果 | Parquet SHA256、选择参数、实际完成数、JSONL 结果路径 |
| 准确率 | `train_eval.summary.json` 与 `smoke_eval.summary.json` 的 count、correct、accuracy 和评分范围 |
| 热点 | 当前与历史采集目录、合并目录、`merge_manifest.json`；排除 warmup |
| 裁剪 | `pruning_manifest.json` 中频次、原始专家 ID、映射与输入日志哈希 |
| 验证与运行 | 实际权重加载和生成情况、镜像标签、配置、补丁、各阶段日志 |

本文脚本以固定 v0.10.0 接口编写；文档整理和脚本检查不会下载模型、启动设备推理或产出新的准确率。
