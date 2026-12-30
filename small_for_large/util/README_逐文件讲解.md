# small_for_large/util 逐文件使用与代码讲解

本文依据服务器 `80.5.25.130` 的 `/mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large/util` 当前文件快照编写（服务器取证时间：2026-12-30 02:21 UTC）。每个 Python 文件和历史补丁各占一章，章内依次为“用法”和“代码讲解”；源码按语义分块完整展示，并在关键位置补充中文注释。原有 README、源码、历史备份均保留。

前 9 章是当前工具：GSM8K 预处理 → 服务生成与原生路由采集 → 已完成记录评分／产物校验 → 路由频次汇总 → 专家重建；数据类型转换、MX 量化与运行时补丁为配套工具。当前阶段脚本的说明见 [script 逐文件 README](../script/README_逐文件讲解.md)。后续章节对应 upstream_v0.10.0、.backups 与历史 patch，必须按各自身份和参数约定阅读，不应套用当前参数。历史测试是代码说明，不代表本次执行了这些测试。

本次只编写和检查文档，没有启动 vLLM、执行推理、转换或裁剪模型、安装运行时补丁，也没有下载数据或模型。章节中的命令是用法示例，不能视为当前环境已跑通的结果；转换器 MX 路径等源码可见限制在对应章节明确说明。

示例环境为 Linux Bash。先在已有配套依赖的 Python 环境内设置路径；带 `/absolute/path/to/` 或 `/path/to/` 的位置需替换成真实路径。`SOURCE_MODEL` 必须是已有源模型，`RUN_DIR` 是本次产物目录，`DATA_DIR` 是完整 Parquet 的目录。不同调用示例通常是独立方案；特别是写出新目录的转换和裁剪示例，不应对同一输出路径重复运行。

```bash
# 进入服务器实际项目目录。
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
# 设置实际输入和本次输出；这里只是导出路径，不会启动任何任务。
export SOURCE_MODEL="/absolute/path/to/source-bf16-model"
export RUN_DIR="/absolute/path/to/new-pruning-run"
export DATA_DIR="$RUN_DIR/data"
# 可选：已有 GSM8K 原始数据源，必须能被 datasets.load_dataset 加载。
export GSM8K_DATASET_PATH="/absolute/path/to/raw-gsm8k-dataset"
```

当前 `--selection` 指完整 Parquet 的 Python 行位置，提交结果的 `id` 则来自 `extra_info.index`；选择发生在跳过完成记录之前。01—04 脚本中的阶段默认值与 Python CLI 本身默认值可能不同，例如当前生成器 CLI 的 request-concurrency 默认 1，02/04 脚本默认传 1024。当前脚本 02 与 04 均读 train.parquet，04 的结果不是独立 test split 指标。

Python 代码覆盖 util 下全部 21 个 .py（含上游和历史测试）；另有 4 个 .patch 单独说明。JSON 清单、日志、已有 Markdown 和 __pycache__ 编译缓存不是独立源码，不设代码章。完整展示的来源许可证保留在各文件代码块中。

目录：

- 第 1 章：`gsm8k.py`
- 第 2 章：`main_generation_server.py`
- 第 3 章：`main_eval.py`
- 第 4 章：`check_pruning_artifacts.py`
- 第 5 章：`merge_topk_logs.py`
- 第 6 章：`rebuild_model.py`
- 第 7 章：`convert_model_deepseekV4_flash.py`
- 第 8 章：`mx_quantize.py`
- 第 9 章：`patch_vllm_ascend030.py`
- 第 10 章：`upstream_v0.10.0/gsm8k.py`
- 第 11 章：`.backups/gsm8k_incremental_20261224T015506Z_1798077306232718490/gsm8k.py`
- 第 12 章：`.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/gsm8k.py`
- 第 13 章：`upstream_v0.10.0/main_generation_server.py`
- 第 14 章：`upstream_v0.10.0/main_eval.py`
- 第 15 章：`.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/main_generation_server.py`
- 第 16 章：`.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/main_eval.py`
- 第 17 章：`.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/test_incremental_generation.py`
- 第 18 章：`.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/test_incremental_eval.py`
- 第 19 章：`.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/upstream_v0.10.0/gsm8k.py`
- 第 20 章：`.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/upstream_v0.10.0/main_generation_server.py`
- 第 21 章：`.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/upstream_v0.10.0/main_eval.py`
- 第 22 章：`.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/gsm8k_v0.10.0.patch`
- 第 23 章：`.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/main_generation_server_v0.10.0.patch`
- 第 24 章：`.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/main_eval_v0.10.0.patch`
- 第 25 章：`.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/incremental_generation_v0.10.0.patch`

## 1. gsm8k.py

把原始 GSM8K 的 train/test 两个 split 转成 verl 约定的 Parquet。当前版本是一次性预处理器：不会读取生成结果，不支持 selection、断点恢复或路由收集；重复写同名 train.parquet/test.parquet 会覆盖旧文件。

来源：[gsm8k.py](gsm8k.py)；105 行；SHA256 `b67a4b58eb97a1a8c5f4157072296798668af13d2db0958b921cfff1f4938975`。

### 1. 用法

依赖可导入的 `datasets`、`verl.utils.hdfs_io` 以及 Parquet 写入依赖。`--local_dataset_path` 传给 `datasets.load_dataset(path, "main")`，因此应当是该 API 能识别的数据集目录、加载脚本或数据集标识；它不是任意单个 CSV/Parquet 的通用转换入口。输出目录用绝对路径，并先创建；代码没有显式展开 `~`，也没有显式创建本地目录。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
export RUN_DIR=/absolute/path/to/new-run  # 示例占位路径：换成本次实验目录
mkdir -p "$RUN_DIR/data"                 # 创建本地输出目录
python3 util/gsm8k.py --help             # 查看四个实际 argparse 参数

# 用法一：通过 datasets 加载 openai/gsm8k 的 main 配置，生成 train/test
python3 util/gsm8k.py --local_save_dir "$RUN_DIR/data"

# 用法二：读取已准备的数据集；本地路径须被 datasets.load_dataset 正确识别
mkdir -p "$RUN_DIR/data-local"           # 源码不会创建本地输出目录
python3 util/gsm8k.py \
  --local_dataset_path /absolute/path/to/raw-gsm8k \
  --local_save_dir "$RUN_DIR/data-local"

# 用法三：写入本地后复制整个输出目录到 HDFS；需要可用的 HDFS 工具和权限
mkdir -p "$RUN_DIR/data-hdfs"            # 先准备本地中转目录
python3 util/gsm8k.py \
  --local_save_dir "$RUN_DIR/data-hdfs" \
  --hdfs_dir /user/your-name/gsm8k-preprocessed

# 兼容旧命令：--local_dir 若非空会优先于 --local_save_dir，且打印弃用警告
mkdir -p "$RUN_DIR/legacy-data"          # 为旧参数指定的目录建目录
python3 util/gsm8k.py --local_dir "$RUN_DIR/legacy-data"
```

每行写入 `data_source`、单条 user 消息组成的 `prompt`、`ability="math"`、`reward_model.ground_truth` 和 `extra_info`。`extra_info.index` 是该 split 内从零开始的行号；train/test 的 index 各自重新计数，直接合并两个 split 后交给当前生成器会触发 ID 重复检查。题目会附加原样的英文指令 `Let's think step by step and output the final answer after "####".`；这段文字与 HTTP 请求中的 `enable_thinking` 是两个独立设置。文件不自行检查 7473/1319 的行数，也不调用 tokenizer；这类检查由 `check_pruning_artifacts.py dataset` 完成。

### 2. 代码讲解

以下按源文件顺序覆盖全部 105 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**许可、用途和预处理依赖（原文件 1—25 行）**

保留上游许可证和模块说明；标准库负责参数、路径、正则，datasets 负责载入和逐行 map，verl 的 copy/makedirs 只用于最后的 HDFS 复制。这里没有导入模型或初始化 NPU。

```python
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Preprocess the GSM8k dataset to parquet format
"""

# 讲解：仅解析预处理命令行；没有推理采样参数。
import argparse
import os
import re

# 讲解：使用 Hugging Face datasets 提供的加载、map 和 Parquet 输出接口。
import datasets

# 讲解：HDFS 复制沿用当前 verl 环境的实现。
from verl.utils.hdfs_io import copy, makedirs

```

**从原始答案抽取最终数值（原文件 26—34 行）**

正则要求原答案中有“#### 空格 数字”格式，允许负号、小数点和千位逗号；找不到会 AssertionError。匹配后去掉前缀和逗号，返回字符串形式的 ground truth，不计算解题过程。

```python

def extract_solution(solution_str):
    # 讲解：只匹配 #### 后的数值片段，不把完整推导当作标准答案。
    solution = re.search("#### (\\-?[0-9\\.\\,]+)", solution_str)
    # 讲解：无匹配即停止预处理，不悄悄填空答案。
    assert solution is not None
    final_solution = solution.group(0)
    # 讲解：去除千位分隔逗号，保留数值字符串。
    final_solution = final_solution.split("#### ")[1].replace(",", "")
    return final_solution


```

**参数优先级、数据来源和固定提示语（原文件 35—58 行）**

参数默认本地保存目录为字面字符串 ~/data/gsm8k；建议调用方传绝对路径。设置 local_dataset_path 时仍加载 main 配置，否则加载 openai/gsm8k/main；随后取 train 和 test。英文逐步思考提示固定附加，不受后续推理端的 thinking 开关控制。

```python
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 讲解：旧参数仍支持；后面会给予它更高优先级。
    parser.add_argument("--local_dir", default=None, help="The save directory for the preprocessed dataset.")
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument("--local_dataset_path", default=None, help="The local path to the raw dataset, if it exists.")
    parser.add_argument(
        # 讲解：默认值包含 ~，本文件未调用 expanduser。
        "--local_save_dir", default="~/data/gsm8k", help="The save directory for the preprocessed dataset."
    )

    args = parser.parse_args()
    local_dataset_path = args.local_dataset_path

    data_source = "openai/gsm8k"

    # 讲解：提供本地来源后走这个分支；不是自动探测任意文件格式。
    if local_dataset_path is not None:
        dataset = datasets.load_dataset(local_dataset_path, "main")
    else:
        dataset = datasets.load_dataset(data_source, "main")

    # 讲解：原数据集必须同时包含 train 和 test 两个 split。
    train_dataset = dataset["train"]
    test_dataset = dataset["test"]

    # 讲解：这里写入题目文本；HTTP 的 enable_thinking 不会删除它。
    instruction_following = 'Let\'s think step by step and output the final answer after "####".'

```

**构造 verl 数据结构和稳定样本索引（原文件 59—88 行）**

make_map_fn(split) 生成闭包；process_fn 从原记录取出 question/answer，构造 chat 消息、数值 ground truth、数学任务标签和原始问题答案。idx 来自 with_indices=True，之后成为生成结果 id 的来源，但只在各自 split 内唯一。

```python
    # add a row to each data item that represents a unique id
    def make_map_fn(split):
        def process_fn(example, idx):
            # 讲解：从 example 中取出原题，输出另建 data 字典。
            question_raw = example.pop("question")

            # 讲解：拼接题目与固定答案格式要求。
            question = question_raw + " " + instruction_following

            answer_raw = example.pop("answer")
            # 讲解：ground_truth 是抽取后的字符串，不是 answer_raw 全文。
            solution = extract_solution(answer_raw)
            data = {
                "data_source": data_source,
                # 讲解：存结构化消息列表，实际服务如何渲染由 tokenizer/服务端决定。
                "prompt": [
                    {
                        "role": "user",
                        "content": question,
                    }
                ],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": solution},
                "extra_info": {
                    "split": split,
                    # 讲解：split 内行号；当前生成器用它作为结果 id。
                    "index": idx,
                    # 讲解：保留完整原答案供追溯，不发送为用户提问。
                    "answer": answer_raw,
                    "question": question_raw,
                },
            }
            return data

        return process_fn

```

**执行映射、写 Parquet 与可选 HDFS 复制（原文件 89—105 行）**

对两个 split 分别 map 并携带行号。local_dir 非空就覆盖 local_save_dir 选择并发出弃用提示；随后写固定文件名 train.parquet/test.parquet。hdfs_dir 非空时创建远端目录并复制整个本地保存目录。没有续写检查或结果合并。

```python
    # 讲解：train 的 idx 独立从零开始。
    train_dataset = train_dataset.map(function=make_map_fn("train"), with_indices=True)
    # 讲解：test 的 idx 也独立从零开始。
    test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True)

    hdfs_dir = args.hdfs_dir
    local_save_dir = args.local_dir
    # 讲解：旧参数优先；两个参数同时给时不是合并目录。
    if local_save_dir is not None:
        print("Warning: Argument 'local_dir' is deprecated. Please use 'local_save_dir' instead.")
    else:
        local_save_dir = args.local_save_dir

    # 讲解：固定文件名写入；重复调用可能覆盖已有数据。
    train_dataset.to_parquet(os.path.join(local_save_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(local_save_dir, "test.parquet"))

    # 讲解：只有显式指定 HDFS 目录才进入复制流程。
    if hdfs_dir is not None:
        makedirs(hdfs_dir)

        copy(src=local_save_dir, dst=hdfs_dir)
```


## 2. main_generation_server.py

当前裁剪链路的 HTTP 生成入口：校验完整 Parquet 和已有结果，自行启动本地 vLLM 服务，以有界并发提交单回答请求，并把完成样本持久化到追加 JSONL。可选保存原生路由响应供专家频次统计。它拥有自己创建的服务进程组，退出时负责清理。

来源：[main_generation_server.py](main_generation_server.py)；1125 行；SHA256 `f99b584e4b830a878ddea53ebfdedca0d947d2ef12148bda0d84a159fc337e7d`。

### 1. 用法

需在准备好的 Linux/Ascend 环境运行，安装 `pandas`、Parquet 引擎、`tqdm`、`aiohttp`；收集路由还需 `numpy`。服务启动会检查 `vllm` 和 `vllm-ascend` 的发行版主次补丁版本均为 `0.30.0`，并检查 CLI 暴露所需功能。匹配版本号和开关仅说明接口存在；不证明源码提交、并行布局的路由 token 对齐或模型质量。文件中没有 `.inprogress` 或 `.meta` 恢复旁文件：当前恢复依据就是 JSONL 内每条完成记录及其元数据，路由模式还依据记录引用的不可变 `.json.gz` 产物。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
export SOURCE_MODEL=/absolute/path/to/source-model  # 示例占位路径：换成真实模型
export RUN_DIR=/absolute/path/to/run               # 示例占位路径：换成真实实验目录
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
python3 util/main_generation_server.py --help       # 列出实际命令行参数

# 共用参数：16 NPU = TP2 × DP8 × PP1；PP 当前只支持 1
base_args=(
  --dataset "$RUN_DIR/data/train.parquet"            # 必须传完整原文件，selection 在加载后应用
  --model "$SOURCE_MODEL"
  --npu-count 16 --tensor-parallel-size 2 --data-parallel-size 8 --pipeline-parallel-size 1
  --server-port 8000 --server-start-timeout 1800
  --max-model-len 1024 --max-num-batched-tokens 1024 --max-num-seqs 48
  --gpu-memory-utilization 0.8
  --temperature 1.0 --top-p 1.0 --max-tokens 512 --seed 0 --disable-thinking
)

# 用法一：先对前 8 行做普通生成；默认 request-concurrency=1
python3 util/main_generation_server.py "${base_args[@]}" \
  --selection '0:8' --output "$RUN_DIR/plain.jsonl"

# 用法二：同一输出直接续跑；已提交样本会跳过，扩大 selection 可补齐更多样本
python3 util/main_generation_server.py "${base_args[@]}" \
  --selection '0:32' --output "$RUN_DIR/plain.jsonl"

# 用法三：索引列表/负索引；选的是完整数据中的行位置，不能重复
python3 util/main_generation_server.py "${base_args[@]}" \
  --selection '[1,3,7,-1]' --output "$RUN_DIR/sparse.jsonl"

# 用法四：采集原生专家路由；每个完成 JSONL 记录引用一个不可变 gzip HTTP 响应
python3 util/main_generation_server.py "${base_args[@]}" \
  --selection 'null' --request-concurrency 32 \
  --capture-routed-experts --routes-dir "$RUN_DIR/routed_experts" \
  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3 \
  --output "$RUN_DIR/train_responses.jsonl"

# 用法五：从另一结果文件导入完成记录，再将剩余样本写入新输出
# 两边完整数据 SHA256、样本内容、model_path、采样参数和 thinking 模式必须一致
python3 util/main_generation_server.py "${base_args[@]}" \
  --resume-path "$RUN_DIR/plain.jsonl" \
  --selection '0:64' --output "$RUN_DIR/continued.jsonl"

# 用法六：独立的 thinking 实验；使用全新结果，不能接着 non-thinking 结果续写
think_args=("${base_args[@]:0:${#base_args[@]}-1}")  # 上面的 base_args 最后一个元素是 --disable-thinking
python3 util/main_generation_server.py "${think_args[@]}" --enable-thinking \
  --selection '0:8' --output "$RUN_DIR/thinking.jsonl"

# 用法七：多个完整 Parquet 依次拼接；前提是 extra_info.index 在所有文件间全局唯一
# 普通 GSM8K train/test 各自从 0 编号，不能直接这样拼接；先建立正确的全局索引
python3 util/main_generation_server.py "${base_args[@]}" \
  --dataset /absolute/path/to/another-globally-indexed.parquet \
  --output "$RUN_DIR/multi_input.jsonl"
```

`--selection` 支持 Python 风格切片（如 `2:10:2`、`::-1`）、整数或整数列表；`null`、`None` 和空字符串选全部。先按完整数据的行位置选择，再按已提交的 `id` 排除完成项；`id` 取 `extra_info.index`，并不等于选择列表的序号。多个输入按传参顺序拼接；单输入指纹等于原始文件 `sha256sum`，多输入使用有序文件摘要/长度清单的摘要。

普通生成的默认请求并发是 1，阶段 02/04 的 Shell 包装器另行设置 1024；并发大于 1 时按选择顺序发起、按完成顺序落盘。`max-num-seqs=48` 是服务调度上限，`request-concurrency` 是客户端未完成请求窗口，两者不是同一个参数。默认每题只取一个非流式回答；没有自动重试或采样多答案。网络/服务错误会停止补发并取消仍在运行的任务，已提交记录保留。

恢复会严格检查完整数据指纹、行内容摘要、解析后的绝对模型路径、采样参数和明确的 `chat_template_kwargs.enable_thinking`；模型路径相同不代表权重内容已被哈希核验。收集模式还校验路由模式和几何、服务模型名及每个原始响应产物。仅原 JSONL 的最后一条无换行且无法解析时可备份到 `.incomplete.<时间戳>.bak` 后截断；中间坏行、重复 ID、空答案或身份冲突都会报错。只读 `read_results()` 会忽略这种末尾残片并警告，但不改源文件。

原生 `routed_experts` 是 HTTP `choices[0].routed_experts` 中的 base64 NPY 整数数组，形状必须是 `(P+G-1,43,6)`：前 P 行为 prefill，余下 G−1 行为 decode，最后一个输出 token 尚未被前向计算所以没有路由行。检查覆盖字节、身份、形状和范围，不能单凭它证明所有行与实际 token 严格对应。收集结果先持久化路由产物，再 append+fsync JSONL；崩溃可能留下未引用产物，频次统计应只跟随已提交 JSONL 引用。

服务绑定 `127.0.0.1`，端口被占用就拒绝启动，不附着到现有服务；仅当存在待生成样本时才启动。运行结束、异常或 SIGINT/SIGTERM 时只清理本对象创建的新进程组。CLI 没有“连接已运行外部服务”选项；`generate_samples()` 的 Python 辅助 API 可以接收服务地址列表用于已有集成，但命令行入口固定使用自己拥有的单一本地服务。

### 2. 代码讲解

以下按源文件顺序覆盖全部 1125 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**模块边界、依赖和格式标识（原文件 1—56 行）**

模块开头声明追加 JSONL、稳定 ID、原生 HTTP 路由与默认 non-thinking 约定。标准库承担进程、指纹、压缩、HTTP 健康检查等；tqdm 在导入时即需要，其余较重依赖在使用路径内延迟导入。UPSTREAM_COMMIT 是沿用上游的来源标记，不是安装环境的提交核验。

```python
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# 讲解：完成记录是恢复单元；不是一个每次重写的大 Parquet。
# 讲解：默认显式关闭 thinking；仍会发送数据集原有的题目文字。
"""Resumable, bounded-concurrency generation through the native vLLM HTTP API.

Upstream commit: 769b3e600203af5257caad7b7cdb4588b75e4e2e.
The checkpoint is an append-only JSONL file. Each result reuses the GSM8K
extra_info.index as id, with the full dataset SHA256, original metadata, and
exactly one response. With --capture-routed-experts, each committed result
references an immutable raw HTTP response containing the native base64 NPY
expert IDs. This entry point starts and stops its own local vLLM HTTP service.
The default request concurrency is one. With a higher concurrency, requests
start in selection order and results are committed in completion order.
Thinking is explicitly disabled by default for both collection and evaluation.
"""

import argparse
import ast
import asyncio
import base64
import gzip
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
import warnings
from collections.abc import Mapping
from contextlib import AsyncExitStack, contextmanager
from pathlib import Path

# 讲解：导入本模块就需要 tqdm；并非只依赖标准库。
from tqdm import tqdm

UPSTREAM_COMMIT = "769b3e600203af5257caad7b7cdb4588b75e4e2e"
# 讲解：此 schema 标记后续 gzip 路由响应及引用格式。
ARTIFACT_SCHEMA = "vllm-http-routed-experts-v1"

```

**服务对象保存启动参数与独立日志位置（原文件 57—80 行）**

LocalVllmService 拥有单个本地服务的生命周期。构造函数从 args 提取端口和超时，默认 30 秒停止等待；显式日志路径将追加打开，未给时在结果旁生成带秒和纳秒戳的独立日志名。此时尚未启动进程。

```python

class LocalVllmService:
    """Own one local vLLM process group, including startup and failure cleanup.

    This Linux/Ascend lifecycle never attaches to an occupied port and never
    sends signals to processes outside the session created by this object.
    """

    def __init__(self, args, model_path, *, stop_timeout=30.0):
        self.args = args
        self.model_path = str(model_path)
        # 讲解：HTTP 仅监听本机回环地址。
        self.port = getattr(args, "server_port", 8000)
        self.url = f"http://127.0.0.1:{self.port}"
        self.start_timeout = getattr(args, "server_start_timeout", 1800)
        self.stop_timeout = stop_timeout
        explicit_log = getattr(args, "server_log", None)
        # 讲解：将结果路径展开和绝对化，用于派生默认日志位置。
        output = Path(args.output).expanduser().resolve()
        self.log_path = Path(explicit_log).expanduser().resolve() if explicit_log else output.with_name(
            f"{output.stem}.vllm.{time.strftime('%Y%m%d_%H%M%S')}.{time.time_ns()}.log"
        )
        # 讲解：进程对象未创建；不会接管别人的现有监听器。
        self.process = None
        self.log_file = None
        # 讲解：后面临时替换信号处理器，清理后恢复。
        self.previous_handlers = {}

```

**校验并行拓扑、可见设备与端口（原文件 81—122 行）**

只允许 Linux/POSIX。所有设备/并行/序列限制须为正整数，PP 必须是 1，NPU 数必须等于 TP×DP×PP；可见设备变量若设置，必须列出数量相符且不重复的非负整数。检查内存比例和启动超时，然后试绑回环端口，冲突直接失败，不按端口寻找或清理其他进程。

```python
    def _validate(self):
        if os.name != "posix":
            raise RuntimeError("Local vLLM startup requires Linux/POSIX process groups")
        sizes = {
            "npu-count": getattr(self.args, "npu_count", 16),
            "tensor-parallel-size": getattr(self.args, "tensor_parallel_size", 2),
            "data-parallel-size": getattr(self.args, "data_parallel_size", 8),
            "pipeline-parallel-size": getattr(self.args, "pipeline_parallel_size", 1),
            "max-model-len": getattr(self.args, "max_model_len", 1024),
            "max-num-batched-tokens": getattr(self.args, "max_num_batched_tokens", 1024),
            "max-num-seqs": getattr(self.args, "max_num_seqs", 48),
        }
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in sizes.values()):
            raise ValueError("NPU counts, parallel sizes and server sequence/token limits must be positive integers")
        tp, dp, pp = (sizes[key] for key in (
            "tensor-parallel-size", "data-parallel-size", "pipeline-parallel-size"
        ))
        # 讲解：当前实现固定 PP1；npu-count 不是仅用于显示的参数。
        if pp != 1 or sizes["npu-count"] != tp * dp * pp:
            raise ValueError("Require pipeline-parallel-size=1 and npu-count=TP*DP*PP")
        # 讲解：只在环境变量已设置时核验列表；未设置不在这里推导设备列表。
        visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
        if visible is not None:
            devices = [value.strip() for value in visible.split(",")]
            if (not all(value.isdecimal() for value in devices)
                    or len(set(map(int, devices))) != len(devices)
                    or len(devices) != sizes["npu-count"]):
                raise ValueError("ASCEND_RT_VISIBLE_DEVICES must list npu-count distinct nonnegative device IDs")
        # 讲解：端口须落在 TCP 合法范围内。
        if isinstance(self.port, bool) or not isinstance(self.port, int) or not 1 <= self.port <= 65535:
            raise ValueError("server-port must be in [1, 65535]")
        memory = getattr(self.args, "gpu_memory_utilization", 0.8)
        if not 0 < memory <= 1 or not 0 < self.start_timeout < float("inf"):
            raise ValueError("gpu-memory-utilization must be in (0, 1] and server-start-timeout must be finite and positive")
        # Reject a foreign listener before inspecting or launching vLLM. The
        # port is never used as a process-ownership identifier during cleanup.
        # 讲解：试绑定只作冲突检查；关闭探针后由 vLLM 正式监听。
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            # A previous owned HTTP service may leave connections in TIME_WAIT;
            # an active listener still prevents this bind on Linux.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", self.port))
            except OSError as exc:
                # 讲解：占用端口不会被当成可复用服务。
                raise RuntimeError(f"Cannot bind {self.url}; refusing to attach to an existing service") from exc

```

**发现可执行文件、核对版本与原生路由功能开关（原文件 123—166 行）**

从 PATH 找 vllm；通过发行版元数据检查 vllm 与 vllm-ascend，正则提取前三段并要求等于 0.30.0，版本后缀可以存在。执行 serve --help=all 确认前缀缓存开关，收集模式额外确认 return-routed-experts 开关；明确输出检查范围和旧版 Ascend 行恢复对齐限制。

```python
    def _command(self):
        # 讲解：使用当前环境 PATH 中的 vllm，需与依赖环境一致。
        executable = shutil.which("vllm")
        if executable is None:
            raise RuntimeError("Cannot find vllm in PATH; run this entry point inside the prepared vLLM environment")
        versions = {}
        for distribution in ("vllm", "vllm-ascend"):
            try:
                versions[distribution] = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError as exc:
                raise RuntimeError(
                    f"Cannot identify the installed {distribution} distribution; "
                    "this workflow requires both vllm and vllm-ascend in the 0.30.0 series"
                ) from exc
        for distribution, version in versions.items():
            print(f"{distribution}={version}", flush=True)
        for distribution, version in versions.items():
            match = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
            # 讲解：校验的是发行版版本前三段，不是 git commit。
            if not match or tuple(map(int, match.groups())) != (0, 30, 0):
                raise RuntimeError(
                    f"Require {distribution} in the 0.30.0 distribution series; found {version}. "
                    "Use the prepared 130-image environment for this workflow"
                )
        # Distribution metadata identifies a release series, not a source
        # commit or correct row/token restoration in a parallel layout.
        result = subprocess.run(
            # 讲解：这里只读取 CLI 帮助，不启动推理服务。
            [executable, "serve", "--help=all"], stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=60, check=True,
        )
        # Prefix caching is a workflow choice, not a vLLM 0.30 requirement.
        flags = ["--enable-prefix-caching"]
        # 讲解：仅采集路由时要求原生返回路由开关。
        if self.args.capture_routed_experts:
            flags.append("--enable-return-routed-experts")
        missing = [flag for flag in flags if flag not in result.stdout]
        if missing:
            raise RuntimeError(f"Installed vLLM does not expose the required flags: {', '.join(missing)}")
        print(
            "Checks cover distribution version series and CLI flags only; "
            "they do not verify source commits or routed-row/token alignment.", flush=True,
        )
        if self.args.capture_routed_experts:
            print(
                # 讲解：成功解析路由仍不等于已验证 token 行对齐。
                "Capture limitation: 0.30 includes the official capture patch but not all later "
                "Ascend row-restorer fixes; response validation does not prove token alignment.", flush=True,
            )
```

**拼装 vLLM 命令并等待健康就绪（原文件 167—212 行）**

启动命令固定 expert parallel、BF16、safetensors、trust-remote-code、eager 与 prefix caching，其他容量参数取 CLI。捕获模式追加原生路由开关。信号处理转成 SystemExit，促使上下文回收；健康检查直连本机 /health，不走代理，并同时监视自有进程是否提前退出及总超时。

```python
        command = [
            executable, "serve", self.model_path,
            "--host", "127.0.0.1", "--port", str(self.port),
            "--served-model-name", self.args.served_model_name,
            "--tensor-parallel-size", str(getattr(self.args, "tensor_parallel_size", 2)),
            "--data-parallel-size", str(getattr(self.args, "data_parallel_size", 8)),
            "--pipeline-parallel-size", str(getattr(self.args, "pipeline_parallel_size", 1)),
            # 讲解：EP 在这里固定开启；设备并行数量来自前面的 TP/DP 参数。
            "--enable-expert-parallel", "--dtype", "bfloat16",
            "--load-format", "safetensors", "--trust-remote-code",
            # 讲解：使用 eager 执行和 prefix cache。
            "--enforce-eager", "--enable-prefix-caching",
            "--max-model-len", str(getattr(self.args, "max_model_len", 1024)),
            "--max-num-batched-tokens", str(getattr(self.args, "max_num_batched_tokens", 1024)),
            "--max-num-seqs", str(getattr(self.args, "max_num_seqs", 48)),
            "--gpu-memory-utilization", str(getattr(self.args, "gpu_memory_utilization", 0.8)),
            "--seed", str(self.args.seed),
        ]
        if self.args.capture_routed_experts:
            # 讲解：开启的是服务端返回路由；请求端还会设置 prompt_start=0。
            command.append("--enable-return-routed-experts")
        return command

    @staticmethod
    def _handle_signal(signum, _frame):
        # Raising unwinds both generation and startup into the owned cleanup.
        raise SystemExit(128 + signum)

    def _wait_ready(self):
        # 讲解：回环健康检查显式绕开代理配置。
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + self.start_timeout
        while True:
            code = self.process.poll()
            if code is not None:
                raise RuntimeError(f"vLLM exited before readiness (exit={code}); inspect {self.log_path}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"vLLM readiness timeout; inspect {self.log_path}")
            try:
                with opener.open(f"{self.url}/health", timeout=min(2.0, remaining)) as response:
                    healthy = response.status == 200
            except (urllib.error.URLError, OSError):
                healthy = False
            if healthy:
                if self.process.poll() is not None:
                    raise RuntimeError(f"vLLM exited during readiness; inspect {self.log_path}")
                # 讲解：health=200 且进程仍存活才宣布就绪；这并非模型质量验证。
                print(f"vLLM ready at {self.url} (owned process group {self.process.pid})", flush=True)
                return
            time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
```

**只停止自有服务进程组并恢复信号状态（原文件 213—258 行）**

先回收已退出的 leader，再用 killpg(pid,0) 查询新会话进程组。停止时发 TERM，等待最多 stop_timeout 后还存活才发 KILL，最后 wait。清理期间暂时忽略第二次 Ctrl-C/TERM，确保进程组清理和日志关闭完成，随后恢复原信号处理器。

```python

    def _group_alive(self):
        if self.process is None:
            return False
        self.process.poll()  # Reap an exited leader before checking its group.
        try:
            # 讲解：目标为本对象 Popen 的进程组，而不是端口对应的任意进程。
            os.killpg(self.process.pid, 0)
        except ProcessLookupError:
            return False
        return True

    def stop(self):
        if self.process is None:
            return
        try:
            if self._group_alive():
                try:
                    # 讲解：先尝试正常终止整个自有进程组。
                    os.killpg(self.process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + self.stop_timeout
                while self._group_alive() and time.monotonic() < deadline:
                    time.sleep(0.1)
                if self._group_alive():
                    try:
                        # 讲解：超过停止等待窗口后才强制结束。
                        os.killpg(self.process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            self.process.wait()
        finally:
            self.process = None

    def _cleanup(self):
        # A second Ctrl-C/TERM must not interrupt process-group cleanup.
        # 讲解：避免清理过程被第二次终止信号打断。
        for signum in self.previous_handlers:
            signal.signal(signum, signal.SIG_IGN)
        try:
            self.stop()
        finally:
            if self.log_file is not None:
                self.log_file.close()
                self.log_file = None
            # 讲解：释放完成后还原调用方原有的信号处理。
            for signum, handler in self.previous_handlers.items():
                signal.signal(signum, handler)
            self.previous_handlers.clear()

```

**上下文管理启动、异常回收和服务地址交付（原文件 259—287 行）**

进入上下文先校验和生成命令，追加打开日志，安装 SIGINT/SIGTERM 处理器，再 Popen(start_new_session=True) 创建可明确归属的新进程组。就绪后返回回环 URL；启动中任何 BaseException 都会清理。退出上下文无论正常还是异常都清理服务。generation_server 只包裹这个所有权明确的上下文。

```python
    def __enter__(self):
        self._validate()
        command = self._command()
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            # 讲解：显式复用同一日志路径时采用追加模式。
            self.log_file = self.log_path.open("ab")
            for signum in (signal.SIGINT, signal.SIGTERM):
                self.previous_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, self._handle_signal)
            print(f"Starting: {shlex.join(command)}\nServer log: {self.log_path}", flush=True)
            self.process = subprocess.Popen(
                # 讲解：新会话使后面的 killpg 只针对自有服务树。
                command, stdout=self.log_file, stderr=subprocess.STDOUT, start_new_session=True,
            )
            self._wait_ready()
            return self.url
        # 讲解：包含 KeyboardInterrupt/SystemExit 的失败也会回收。
        except BaseException:
            self._cleanup()
            raise

    def __exit__(self, *_):
        self._cleanup()


@contextmanager
def generation_server(args, model_path):
    """Start and clean up the local vLLM service used for generation."""
    # 讲解：调用方只获得 URL；生命周期由这个 with 负责。
    with LocalVllmService(args, model_path) as server_url:
        yield server_url

```

**把 Parquet/NumPy 容器转换成严格 JSON 值（原文件 288—307 行）**

递归处理字典、列表、元组及具有 tolist/item 的数组和标量。未知对象报错而不默认转字符串，避免保存不可比较的身份信息；_json 固定键排序、保留中文并拒绝 NaN，给后续摘要和结果编码提供确定序列化。

```python

def to_jsonable(value):
    """Convert parquet/numpy containers without silently stringifying objects."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Mapping):
        # 讲解：Mapping 的键转成字符串，值继续递归转换。
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        # 讲解：Parquet 中的 NumPy 数组先转 Python 容器。
        return to_jsonable(value.tolist())
    if hasattr(value, "item"):
        return to_jsonable(value.item())
    # 讲解：不以 str(value) 掩盖未知类型。
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def _json(value):
    # 讲解：统一排序和拒绝 NaN，便于身份比较和摘要复现。
    return json.dumps(to_jsonable(value), ensure_ascii=False, allow_nan=False, sort_keys=True)


```

**对完整输入文件建立内容指纹（原文件 308—334 行）**

在 selection 之前分块读取所有原始文件。单文件返回该文件原字节的 SHA256，因此可与 sha256sum 对照；多个文件按传参顺序记录摘要和字节数，对规范清单再计算摘要。路径名称不进入身份，输入顺序和字节变化会影响多文件身份。

```python
def dataset_fingerprint(files):
    """Hash ALL input files before selection; file paths are not identity.

    A single file uses its raw-byte SHA256 (the same as sha256sum). Multiple
    files use the SHA256 of a canonical ordered file-digest/size manifest.
    """
    if isinstance(files, (str, os.PathLike)):
        files = [files]
    signatures = []
    for filename in files:
        path = Path(filename).expanduser().resolve()
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as source:
            # 讲解：每次读 1 MiB，避免整份数据文件一次载入用于计算摘要。
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
                size += len(block)
        # 讲解：每个输入记录内容摘要和字节数。
        signatures.append({"sha256": digest.hexdigest(), "size_bytes": size})
    if not signatures:
        raise ValueError("At least one dataset file is required")
    # 讲解：单文件摘要与外部 sha256sum 口径相同。
    if len(signatures) == 1:
        return signatures[0]["sha256"]
    # 讲解：多文件清单保留输入顺序，不按文件名重排。
    manifest = {"schema": "verl-input-files-v1", "files": signatures}
    canonical = json.dumps(manifest, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


```

**从 extra_info.index 分配结果 ID（原文件 335—361 行）**

检查完整数据每行都有合法的非负整数 extra_info.index，所有行全局唯一，然后复制行并增加 id，不改源行。身份先于 selection 建立；不能通过只选不同部分绕过重复索引。普通 GSM8K 的 train/test 分别从零编号，直接拼接会在这里失败。

```python
def assign_sample_ids(rows):
    """Reuse GSM8K extra_info.index, validating the full input before selection.

    Selection uses Python row positions; checkpoint identity uses this index.
    Missing, invalid, or duplicate indices fail closed.
    The source parquet files and passed-in rows are never modified.
    """
    assigned, positions_by_id = [], {}
    for position, row in enumerate(rows):
        # 讲解：读取原预处理保存的索引字段。
        extra_info = row.get("extra_info")
        if not isinstance(extra_info, Mapping) or "index" not in extra_info:
            raise ValueError(f"Input row {position}: missing GSM8K extra_info.index")
        try:
            # 讲解：布尔值和负数不能冒充合法 ID。
            sample_id = _sample_id(extra_info["index"])
        except ValueError as error:
            raise ValueError(f"Input row {position}: invalid extra_info.index: {error}") from error
        # 讲解：对所有完整输入检查重复；不是只检查本次选择行。
        if sample_id in positions_by_id:
            raise ValueError(
                f"Duplicate extra_info.index={sample_id} at input rows "
                f"{positions_by_id[sample_id]} and {position}; "
                "use one split or globally unique preprocessing indices"
            )
        positions_by_id[sample_id] = position
        # 讲解：复制成新字典并写 id，原始 rows 和 Parquet 不会被改。
        assigned.append(dict(row, id=sample_id))
    return assigned


```

**校验数据指纹声明与 ID 基本类型（原文件 362—388 行）**

当前指纹和每条已完成记录的声明都必须是 64 位小写十六进制，并且逐条与当前输入一致；缺失或不同立即拒绝恢复。_sample_id 限制 ID 为非 bool 的非负 int。这里核验输入文件身份，不核验模型权重内容。

```python
def validate_dataset_sha256(records, expected):
    """Fail closed before resume if any completed result has a different hash."""
    if not isinstance(expected, str) or len(expected) != 64 or any(
        char not in "0123456789abcdef" for char in expected
    ):
        raise ValueError("Current dataset_sha256 must be a 64-character lowercase hex SHA256")
    # 讲解：检查每一条结果，不能只信任第一条。
    for record in records:
        saved = record.get("dataset_sha256")
        if not isinstance(saved, str) or len(saved) != 64 or any(
            char not in "0123456789abcdef" for char in saved
        ):
            raise ValueError(
                # 讲解：旧文件缺少指纹时拒绝生成续跑；离线评分另有兼容路径。
                f"id={record.get('id')}: checkpoint has no valid dataset_sha256; refusing to resume"
            )
        # 讲解：即使文件名相同，数据字节改变仍会拒绝。
        if saved != expected:
            raise ValueError(
                f"id={record.get('id')}: dataset SHA256 mismatch: current={expected}, checkpoint={saved}; "
                "refusing to resume"
            )


def _sample_id(value):
    # 讲解：Python 的 bool 是 int 子类，因此必须单独排除。
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Sample id must be a nonnegative integer, got {value!r}")
    return value


```

**解析 Python 行位置选择表达式（原文件 389—429 行）**

None、空字符串和 null/None 字符串选全部；冒号表达式用 Python slice 作用于 range(total)，支持负边界和负步长。其他表达式通过 literal_eval 解析整数或整数列表，归一化负索引，检查越界和重复。这里返回行位置列表，不返回 extra_info.index。

```python
def parse_selection(value, total):
    """Python positional indexing, applied BEFORE removing completed IDs.

    Examples: None, ':', '2:10:2', '::-1', '[1,3,4,5,8]', or [1, 3].
    Negative indices and slice bounds follow Python. Repeated positions fail.
    """
    if value is None:
        return list(range(total))
    if isinstance(value, str):
        text = value.strip()
        if text in ("", "null", "None"):
            return list(range(total))
        if text.startswith("[") and text.endswith("]") and ":" in text:
            text = text[1:-1]
        # 讲解：切片按完整数据的行数求值；停止边界遵循 Python 规则。
        if ":" in text:
            parts = text.split(":")
            if len(parts) not in (2, 3):
                raise ValueError("selection slice must be start:stop[:step]")
            bounds = [None if not part.strip() else int(part.strip()) for part in parts]
            return list(range(total))[slice(*bounds)]
        try:
            # 讲解：literal_eval 只解析字面量，不执行任意代码。
            value = ast.literal_eval(text)
        except (SyntaxError, ValueError) as exc:
            raise ValueError("selection must be a Python slice or an integer index list") from exc
    if isinstance(value, int) and not isinstance(value, bool):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise ValueError("selection must be a slice string or an integer index list")
    positions = []
    for index in value:
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError(f"Invalid selection index: {index!r}")
        # 讲解：负索引从完整数据尾部倒数。
        position = index + total if index < 0 else index
        if not 0 <= position < total:
            raise IndexError(f"selection index {index} outside dataset of {total} rows")
        positions.append(position)
    # 讲解：重复位置会导致重复提交风险，因此直接拒绝。
    if len(set(positions)) != len(positions):
        raise ValueError("selection contains duplicate positions")
    return positions


```

**读取与校验已提交结果和末尾残片（原文件 430—487 行）**

结果必须是带合法 id 的对象且 responses 恰好含一个非空字符串。整文件拒绝重复 ID。JSONL 解码只把最后一行“无换行且解析失败”视为可忽略残片，中间坏行或完整换行的坏行报错；read_results 是只读读取，不修复文件。旧 Parquet 可以读取，但仍要求这些基本结果字段。

```python
def validate_result(record):
    if not isinstance(record, dict) or "id" not in record:
        raise ValueError("Every checkpoint record must contain an integer id")
    _sample_id(record["id"])
    responses = record.get("responses")
    if (
        # 讲解：仅单回答，空文本或多个回答都不是完成记录。
        not isinstance(responses, list)
        or len(responses) != 1
        or not isinstance(responses[0], str)
        or not responses[0].strip()
    ):
        raise ValueError(f"id={record['id']}: expected exactly one nonempty string in responses")
    return record


def _unique_results(records):
    seen = set()
    for record in records:
        validate_result(record)
        # 讲解：同一个 ID 出现两次即报错，不取最后一次覆盖。
        if record["id"] in seen:
            raise ValueError(f"Duplicate checkpoint id: {record['id']}")
        seen.add(record["id"])
    return records


def _decode_jsonl(raw):
    """Return records, valid byte count, and a possible incomplete final tail."""
    records = []
    offset = 0
    lines = raw.splitlines(keepends=True)
    for number, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            # 讲解：容忍范围只限无法解析的最后一个未换行片段。
            if number == len(lines) and not line.endswith(b"\n"):
                return _unique_results(records), offset, line
            raise ValueError(f"Invalid JSONL record at line {number}") from exc
        validate_result(record)
        records.append(record)
        offset += len(line)
    return _unique_results(records), offset, b""


def read_results(path):
    """Read committed JSONL or legacy Parquet results without changing the file."""
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() == ".parquet":
        import pandas as pd

        return _unique_results(to_jsonable(pd.read_parquet(path).to_dict(orient="records")))
    if path.suffix.lower() != ".jsonl":
        raise ValueError("Results must use a .jsonl or .parquet extension")
    records, _, tail = _decode_jsonl(path.read_bytes())
    if tail:
        # 讲解：只读读取发出警告，原文件保持不变。
        warnings.warn(f"Ignoring an incomplete final JSONL record in {path}", RuntimeWarning)
    return records


```

**打开单写者 JSONL 并有条件修复尾部（原文件 488—534 行）**

以 a+b 打开结果并尝试非阻塞 flock 排他锁，另一写者存在时拒绝。先完整校验已有指纹和外部记录校验器（含恢复元数据及路由），通过后才允许修复末尾残片：以独占创建保存残片备份，fsync 后截到完整记录边界。如果最后是可解析记录但缺换行，则补换行，不把它丢弃。

```python
class JsonlCheckpoint:
    """Single-writer durable checkpoint; successful append is the commit point."""

    def __init__(self, path, dataset_sha256=None, records_validator=None):
        import fcntl

        self.path = Path(path).expanduser().resolve()
        self.dataset_sha256 = dataset_sha256
        if self.path.suffix.lower() != ".jsonl":
            raise ValueError("Use --output=/absolute/path/results.jsonl for incremental output")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a+b")
        try:
            try:
                # 讲解：文件级排他锁防止两个生成进程同时写同一路径。
                fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another writer is using {self.path}") from exc
            self.file.seek(0)
            raw = self.file.read()
            self.records, valid_bytes, tail = _decode_jsonl(raw)
            # Hash mismatch must not even repair/truncate the result file.
            # 讲解：指纹不匹配时连尾部修复也不做。
            if dataset_sha256 is not None:
                validate_dataset_sha256(self.records, dataset_sha256)
            # In collection mode, reject missing/corrupt routing artifacts
            # before repairing even an incomplete JSONL tail.
            # 讲解：收集模式的路由验证也发生在修改结果文件之前。
            if records_validator is not None:
                records_validator(self.records)
            if tail:
                # 讲解：只保存损坏的尾部字节到新 .bak 文件。
                backup = self.path.with_name(self.path.name + f".incomplete.{time.time_ns()}.bak")
                with backup.open("xb") as saved:
                    saved.write(tail)
                    saved.flush()
                    os.fsync(saved.fileno())
                # 讲解：截断到最后完整记录，不删除已经提交的合法记录。
                self.file.truncate(valid_bytes)
                self.file.flush()
                os.fsync(self.file.fileno())
                warnings.warn(f"Backed up incomplete final record to {backup} and repaired checkpoint")
            self.file.seek(0, os.SEEK_END)
            # 讲解：合法 JSON 末尾缺换行时仅补分隔换行。
            if self.records and raw[:valid_bytes] and not raw[:valid_bytes].endswith(b"\n"):
                self.file.write(b"\n")
                self.file.flush()
                os.fsync(self.file.fileno())
            self.ids = {record["id"] for record in self.records}
        except BaseException:
            self.file.close()
            raise

```

**单条结果 append、flush、fsync 后才算提交（原文件 535—557 行）**

每条写入前重新确认结果结构、数据指纹和 ID 唯一性。编码为一行 UTF-8 JSON，write/flush/fsync 成功后才更新内存记录和 ID 集；上下文退出关闭文件并释放锁。崩溃中的未完成尾行由下次打开时按上述规则恢复。

```python
    def append(self, record):
        record = validate_result(to_jsonable(record))
        if self.dataset_sha256 is not None:
            validate_dataset_sha256([record], self.dataset_sha256)
        # 讲解：不允许同一结果 ID 二次追加。
        if record["id"] in self.ids:
            raise ValueError(f"Refusing to append duplicate id={record['id']}")
        # 讲解：每个完成样本占一条 JSONL，中文保留。
        encoded = (_json(record) + "\n").encode("utf-8")
        self.file.write(encoded)
        self.file.flush()
        # 讲解：持久化成功是提交点；进度更新在调用方更晚发生。
        os.fsync(self.file.fileno())
        self.records.append(record)
        # 讲解：只有落盘成功才加入已完成集合。
        self.ids.add(record["id"])

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


```

**校验消息输入、计算行摘要并固定 thinking 参数（原文件 558—592 行）**

完整数据需要唯一 ID 和非空 chat 消息列表；input_digest 对包括 id 的整行规范 JSON 建摘要。采样参数归一化把旧 thinking 别名移除，统一保存为 chat_template_kwargs.enable_thinking；默认 false，类型和别名冲突都检查，避免不明确的模式进入恢复身份。

```python
def validate_dataset(rows, prompt_key="prompt"):
    by_id = {}
    for row in rows:
        sample_id = _sample_id(row.get("id"))
        if sample_id in by_id:
            raise ValueError(f"Duplicate dataset id={sample_id}; use one split or globally unique ids")
        messages = row.get(prompt_key)
        # 讲解：生成器要求已结构化的消息列表，不接收裸文本 prompt。
        if not isinstance(messages, list) or not messages or not all(
            isinstance(message, dict) and "role" in message and "content" in message for message in messages
        ):
            raise ValueError(f"id={sample_id}: {prompt_key} must contain a nonempty chat message list")
        by_id[sample_id] = row
    return by_id


def input_digest(row):
    # 讲解：行内容摘要用于恢复时发现题目或元数据变化。
    return hashlib.sha256(_json(row).encode("utf-8")).hexdigest()


def normalize_sampling_params(sampling_params):
    """Send and persist an explicit thinking mode, including for helper callers."""
    result = dict(sampling_params)
    template_kwargs = dict(result.get("chat_template_kwargs", {}))
    # 讲解：兼容别名后统一使用 enable_thinking 字段。
    alias = template_kwargs.pop("thinking", None)
    if alias is not None and not isinstance(alias, bool):
        raise ValueError("chat_template_kwargs.thinking must be a boolean")
    # 讲解：未指定模式也显式归一化为 false。
    template_kwargs.setdefault("enable_thinking", alias if alias is not None else False)
    if not isinstance(template_kwargs["enable_thinking"], bool):
        raise ValueError("chat_template_kwargs.enable_thinking must be a boolean")
    # 讲解：两个模式字段同时给且含义冲突时停止。
    if alias is not None and alias != template_kwargs["enable_thinking"]:
        raise ValueError("Conflicting thinking and enable_thinking values")
    result["chat_template_kwargs"] = template_kwargs
    return result


```

**严格比对恢复身份和采样条件（原文件 593—640 行）**

先检查完整数据指纹，再对每个样本核验 ID/index 对应和存在性。默认必须有明确布尔 thinking，并且与本次一致；有 _generation 时还比对行摘要、绝对模型路径和整个归一化采样字典。require_explicit_thinking=False 仅供历史离线审计的 Python 调用，CLI 不提供绕过；模型路径比较不证明权重内容未被改。

```python
def validate_resume(records, by_id, model_path, sampling_params, prompt_key="prompt", *, dataset_sha256,
                    require_explicit_thinking=True):
    """Require a known mode for generation; offline historical audits may opt out."""
    validate_dataset_sha256(records, dataset_sha256)
    if require_explicit_thinking:
        sampling_params = normalize_sampling_params(sampling_params)
    legacy = False
    for record in records:
        validate_result(record)
        sample_id = record["id"]
        extra_info = record.get("extra_info")
        # 讲解：已有 extra_info.index 时必须与结果 id 一致。
        if isinstance(extra_info, Mapping) and "index" in extra_info:
            if _sample_id(extra_info["index"]) != sample_id:
                raise ValueError(
                    f"id={sample_id}: checkpoint id differs from extra_info.index; "
                    "use a new output path and keep the old positional-ID results unchanged"
                )
        if sample_id not in by_id:
            raise ValueError(f"Checkpoint id={sample_id} does not exist in the current full dataset")
        metadata = record.get("_generation")
        saved_sampling = metadata.get("sampling") if isinstance(metadata, dict) else None
        saved_template = saved_sampling.get("chat_template_kwargs") if isinstance(saved_sampling, dict) else None
        # 讲解：当前 CLI 不接受缺少明确 thinking 模式的旧检查点。
        if require_explicit_thinking and (not isinstance(saved_template, dict)
                or not isinstance(saved_template.get("enable_thinking"), bool)):
            raise ValueError(
                f"id={sample_id}: checkpoint has no explicit thinking mode; "
                "use a new output path and keep the old results unchanged"
            )
        # 讲解：thinking 模式改变必须另建结果文件。
        if (require_explicit_thinking
                and saved_template["enable_thinking"] != sampling_params["chat_template_kwargs"]["enable_thinking"]):
            raise ValueError(
                f"id={sample_id}: thinking mode differs from the checkpoint; use a new output path"
            )
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise ValueError(f"id={sample_id}: invalid generation metadata")
            # 讲解：比较完整源行摘要，不能只靠相同题号。
            if metadata.get("input_sha256") != input_digest(by_id[sample_id]):
                raise ValueError(f"id={sample_id}: dataset content differs from the checkpoint")
            # 讲解：温度、top_p、max_tokens、seed 和模板 kwargs 都纳入一致性比较。
            if metadata.get("model_path") != str(model_path) or metadata.get("sampling") != sampling_params:
                raise ValueError(f"id={sample_id}: model path or sampling parameters differ from the checkpoint")
        else:
            legacy = True
            if prompt_key in record and _json(record[prompt_key]) != _json(by_id[sample_id][prompt_key]):
                raise ValueError(f"id={sample_id}: prompt differs from the checkpoint")
    # 讲解：legacy 分支用于特殊辅助调用；常规 CLI 之前已要求显式模式。
    if legacy:
        warnings.warn("Checkpoint dataset SHA256 matched, but generation metadata is absent; model identity unverified")


```

**先选择再排除完成项，并检查 HTTP 文本与 token usage（原文件 641—674 行）**

select_pending 将 selection 的完整数据行位置映射为行，再以稳定 id 排除完成项。response_text 限制一个 choice 且 message.content 为非空文本；_usage_tokens 在采集路由时要求 prompt/completion token 计数均为正整数，为期望路由形状提供基础。

```python
def select_pending(rows, selection, completed_ids):
    # 讲解：selection 的索引空间不因已完成项删除而改变。
    return [rows[position] for position in parse_selection(selection, len(rows))
            if rows[position]["id"] not in completed_ids]


def response_text(response):
    """Validate the single non-streaming choice without discarding raw data."""
    if not isinstance(response, dict):
        raise ValueError("The HTTP response must be a JSON object")
    choices = response.get("choices", [])
    # 讲解：服务不得返回多 choice；本链路一题一条答案。
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("Expected exactly one response choice")
    if not isinstance(choices[0], dict):
        raise ValueError("The response choice must be an object")
    message = choices[0].get("message", {})
    content = message.get("content") if isinstance(message, dict) else None
    # 讲解：只有 reasoning_content 而没有 content 不满足完成条件。
    if not isinstance(content, str) or not content.strip():
        raise ValueError("The server returned no nonempty answer text; sample was not checkpointed")
    return content


def _usage_tokens(response):
    usage = response.get("usage")
    if not isinstance(usage, dict):
        raise ValueError("Native routing requires prompt_tokens/completion_tokens in response usage")
    values = []
    for key in ("prompt_tokens", "completion_tokens"):
        value = usage.get(key)
        # 讲解：计数必须是正整数，不能是 bool 或零。
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"usage.{key} must be a positive integer")
        values.append(value)
    return tuple(values)


```

**解码 base64 NPY 路由并检查几何和专家 ID（原文件 675—714 行）**

取原生 choices[0].routed_experts，严格 base64 解码、禁止 pickle 加载 NPY、拒绝尾随数据，要求整数数组和 (P+G−1,layers,experts_per_token) 形状。专家编号在 [0,experts)；只对 learned layers 的每个 token top-k 检查重复，前 hash_layers 层不作这一去重约束。结构有效不等于运行时 token 对齐已获证明。

```python
def decode_routed_experts(response, *, layers=43, experts=256, experts_per_token=6, hash_layers=3):
    """Decode native HTTP base64 NPY routes as (P + G - 1, layers, top-k).

    Rows [0:P] are prefill; rows [P:P+G-1] are decode. The final output
    token has not been forwarded, so it has no routed-expert row.
    """
    import numpy as np

    response_text(response)
    prompt_tokens, completion_tokens = _usage_tokens(response)
    encoded = response["choices"][0].get("routed_experts")
    if not isinstance(encoded, str) or not encoded:
        raise ValueError(
            "Missing base64 choices[0].routed_experts; start a compatible vLLM HTTP server "
            "with --enable-return-routed-experts (the CLI flag alone on older releases is insufficient)"
        )
    try:
        payload = base64.b64decode(encoded, validate=True)
        stream = io.BytesIO(payload)
        # 讲解：allow_pickle=False 避免把对象反序列化当作数组数据。
        routes = np.load(stream, allow_pickle=False)
    except Exception as exc:
        raise ValueError("routed_experts is not a valid base64, non-pickled NPY array") from exc
    if not isinstance(routes, np.ndarray) or not np.issubdtype(routes.dtype, np.integer):
        raise ValueError("routed_experts must be an integer NPY array")
    if stream.tell() != len(payload):
        raise ValueError("Unexpected trailing data after routed_experts NPY array")
    # 讲解：prefill 是 P 行，decode 是 G−1 行；最终生成 token 尚未前向。
    expected = (prompt_tokens + completion_tokens - 1, layers, experts_per_token)
    if routes.shape != expected:
        raise ValueError(f"routed_experts shape {routes.shape} differs from expected {expected}")
    # 讲解：ID 必须指向原模型的有效专家编号。
    if routes.size == 0 or int(routes.min()) < 0 or int(routes.max()) >= experts:
        raise ValueError(f"routed_experts IDs must be in [0, {experts})")
    if not 0 <= hash_layers <= layers:
        raise ValueError("hash_layers must be in [0, layers]")
    if layers > hash_layers and experts_per_token > 1:
        # 讲解：hash 层与学习路由层分开处理，不对前三层施加同一去重规则。
        sorted_learned = np.sort(routes[:, hash_layers:, :], axis=-1)
        if bool(np.any(sorted_learned[..., 1:] == sorted_learned[..., :-1])):
            # 讲解：学习层 top-k 重复常指示捕获不完整，因此拒绝产物。
            raise ValueError("Learned-layer top-k contains repeated expert IDs; routing capture may be incomplete")
    return routes


```

**先持久化不可变路由产物再返回检查点引用（原文件 715—770 行）**

将 schema、id、完整数据指纹、prompt_start=0 和完整原始 HTTP 响应封装为 gzip JSON；mtime=0 令同内容压缩字节确定。以压缩字节摘要命名产物。先独占创建临时文件并 fsync，再通过不覆盖的硬链接发布目标并 fsync 目录；同名已存在时检查内容一致。返回绝对路径、摘要、形状和 usage，供 JSONL 引用。

```python
def _fsync_directory(path):
    """Persist a newly created directory entry on the Linux runtime."""
    if hasattr(os, "O_DIRECTORY"):
        descriptor = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def save_routed_artifact(directory, sample_id, dataset_sha256, response, *,
                         layers=43, experts=256, experts_per_token=6, hash_layers=3):
    """Commit an immutable response before committing its checkpoint reference."""
    # 讲解：先验证原生路由，再允许发布任何产物。
    routes = decode_routed_experts(
        response, layers=layers, experts=experts, experts_per_token=experts_per_token, hash_layers=hash_layers
    )
    prompt_tokens, completion_tokens = _usage_tokens(response)
    payload = {
        "schema": ARTIFACT_SCHEMA,
        "id": _sample_id(sample_id),
        "dataset_sha256": dataset_sha256,
        "routed_experts_prompt_start": 0,
        "response": response,
    }
    # 讲解：固定 gzip 时间戳，内容相同则压缩字节可重复。
    encoded = gzip.compress(_json(payload).encode("utf-8"), mtime=0)
    digest = hashlib.sha256(encoded).hexdigest()
    directory = Path(directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    # 讲解：文件名同时含稳定 ID 和字节摘要。
    destination = directory / f"id_{sample_id}_{digest}.json.gz"
    temporary = directory / f".id_{sample_id}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        with temporary.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            # Linking publishes a complete file and cannot overwrite an
            # existing artifact, even if another process picked this name.
            # 讲解：硬链接发布完整文件；不覆盖现有产物。
            os.link(temporary, destination)
        except FileExistsError:
            if destination.is_symlink() or destination.read_bytes() != encoded:
                raise ValueError(f"Existing artifact differs from its content-addressed name: {destination}")
        # 讲解：刷新目录条目，提升崩溃后可见性的持久性。
        _fsync_directory(directory)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "schema": ARTIFACT_SCHEMA,
        # 讲解：引用保存绝对路径，移动实验目录不会自动修复它。
        "path": str(destination),
        "sha256": digest,
        "shape": list(routes.shape),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "routed_experts_prompt_start": 0,
    }


```

**重新验证已提交路由引用的身份、字节和回答（原文件 771—811 行）**

要求引用 schema 正确、绝对路径指向非符号链接普通文件、字节摘要吻合；解压后比较 schema、完整路由起点、样本 id 和数据指纹，再重新解码校验 NPY，最后比较引用的 shape/usage 和结果答案。这样避免把别题、损坏文件或不同回答的路由混入统计；不对模型数值质量作结论。

```python
def validate_routed_artifact(record, *, layers=43, experts=256, experts_per_token=6, hash_layers=3):
    """Return routes only after verifying committed identity, bytes and shape."""
    validate_result(record)
    validate_dataset_sha256([record], record.get("dataset_sha256"))
    reference = record.get("routed_experts_artifact")
    if not isinstance(reference, dict) or reference.get("schema") != ARTIFACT_SCHEMA:
        raise ValueError(f"id={record['id']}: missing native routed-expert artifact; old text-log results cannot resume collection")
    filename = reference.get("path")
    # 讲解：绝对路径用于稳定定位；导入检查点保留这些引用。
    if not isinstance(filename, str) or not Path(filename).is_absolute():
        raise ValueError(f"id={record['id']}: routing artifact path must be absolute")
    path = Path(filename)
    # 讲解：不接受符号链接来替换不可变原始产物。
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"id={record['id']}: routing artifact is missing or is not a regular file: {path}")
    raw = path.read_bytes()
    digest = reference.get("sha256")
    # 讲解：SHA256 对比的是实际 gzip 文件字节。
    if not isinstance(digest, str) or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"id={record['id']}: routing artifact SHA256 mismatch")
    try:
        payload = json.loads(gzip.decompress(raw))
    except (OSError, EOFError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"id={record['id']}: invalid compressed routing response") from exc
    if not isinstance(payload, dict) or payload.get("schema") != ARTIFACT_SCHEMA:
        raise ValueError(f"id={record['id']}: unsupported routing artifact schema")
    if payload.get("routed_experts_prompt_start") != 0 or reference.get("routed_experts_prompt_start") != 0:
        raise ValueError(f"id={record['id']}: full routing requires routed_experts_prompt_start=0")
    # 讲解：产物内部身份必须与 JSONL 记录吻合。
    if _sample_id(payload.get("id")) != record["id"] or payload.get("dataset_sha256") != record.get("dataset_sha256"):
        raise ValueError(f"id={record['id']}: routing artifact sample/dataset identity mismatch")
    response = payload.get("response")
    routes = decode_routed_experts(
        response, layers=layers, experts=experts, experts_per_token=experts_per_token, hash_layers=hash_layers
    )
    prompt_tokens, completion_tokens = _usage_tokens(response)
    # 讲解：引用摘要信息与真实响应重新推得的值必须一致。
    if (reference.get("shape") != list(routes.shape)
            or reference.get("prompt_tokens") != prompt_tokens
            or reference.get("completion_tokens") != completion_tokens):
        raise ValueError(f"id={record['id']}: routing artifact shape/usage differs from checkpoint")
    # 讲解：路由响应的回答文本也必须等于已提交答案。
    if response_text(response) != record["responses"][0]:
        raise ValueError(f"id={record['id']}: routing artifact answer differs from checkpoint")
    return routes


```

**向原生 Chat Completions API 提交请求（原文件 812—828 行）**

复用调用方 aiohttp session，或临时创建不限制总时长的 session。POST 到 /v1/chat/completions，Authorization 从 VLLM_API_KEY 读取，否则使用固定默认 token；raise_for_status 使 HTTP 错误直接传播，响应 JSON 通过单回答检查后返回完整对象。没有在这一层自动重试。

```python
async def submit_request(server_address, *, session=None, **request):
    if session is None:
        import aiohttp

        # 讲解：total=None：单请求无总时限，生命周期仍受任务取消与服务退出影响。
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as owned_session:
            return await submit_request(server_address, session=owned_session, **request)
    async with session.post(
        # 讲解：使用 chat/completions，messages 来自数据集原结构。
        f"{server_address.rstrip('/')}/v1/chat/completions",
        # 讲解：这是客户端请求头；本地服务命令未额外设置 --api-key。
        headers={"Authorization": "Bearer " + os.environ.get("VLLM_API_KEY", "token-abc123")},
        json=request,
    ) as response:
        # 讲解：非成功状态不写成空答案，异常向上传递。
        response.raise_for_status()
        result = await response.json()
    response_text(result)
    return result


```

**建立有界异步请求窗口与共享连接池（原文件 829—866 行）**

检查地址、并发及路由目录后归一化采样。默认创建共享 aiohttp 连接池，连接上限等于请求并发；支持注入 request_fn 用于外部集成或测试。完成队列和 in_flight 集合约束同时存在的任务数，剩余行迭代器保留 selection 后的输入顺序。

```python
async def generate_samples(server_addresses, model_path, sampling_params, rows, checkpoint, prompt_key="prompt",
                           request_fn=None, *, dataset_sha256, served_model_name="pruning-model",
                           capture_routed_experts=False, routes_dir=None, layers=43, experts=256,
                           experts_per_token=6, hash_layers=3, request_concurrency=1):
    """Keep a bounded request window and durably commit each completed sample.

    Requests start in the supplied row order. A single writer commits their
    results in completion order, so a slow early sample cannot block refill.
    The default of one preserves the historical sequential behavior. A failed
    request stops refill; every owned task is cancelled and awaited on exit.
    """
    if not server_addresses:
        raise ValueError("No generation servers are available")
    # 讲解：并发必须是严格正整数；默认一条。
    if (isinstance(request_concurrency, bool) or not isinstance(request_concurrency, int)
            or request_concurrency < 1):
        raise ValueError("request_concurrency must be a positive integer")
    # 讲解：捕获路由必须有独立产物目录。
    if capture_routed_experts and routes_dir is None:
        raise ValueError("--routes-dir is required when collecting native routed experts")
    validate_dataset_sha256([], dataset_sha256)
    sampling_params = normalize_sampling_params(sampling_params)

    async with AsyncExitStack() as stack:
        if request_fn is None:
            import aiohttp

            session = await stack.enter_async_context(aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None),
                # 讲解：客户端连接窗口由 request_concurrency 控制。
                connector=aiohttp.TCPConnector(limit=request_concurrency),
            ))

            async def request_fn(address, **request):
                return await submit_request(address, session=session, **request)

        # 讲解：已完成但等待落盘的任务也算在窗口内。
        completed = asyncio.Queue(maxsize=request_concurrency)
        in_flight = set()
        remaining = iter(enumerate(rows))
        # 讲解：一旦某请求失败，后续 refill 会立即停止。
        request_failed = False

```

**构造单样本请求与按顺序补发（原文件 867—893 行）**

每个请求复制采样参数并加服务模型名、消息、n=1、stream=False；捕获时明确从 prompt 第 0 个 token 返回路由。按 index 轮询地址；任何 BaseException 都设置失败标记。refill_one 只发一个新任务，任务完成即进入完成队列，保证慢样本不阻挡其他完成项处理。

```python
        async def request_one(index, row):
            nonlocal request_failed
            request = dict(sampling_params)
            # 讲解：每题只请求一个非流式回答。
            request.update(model=served_model_name, messages=row[prompt_key], n=1, stream=False)
            if capture_routed_experts:
                # 讲解：完整 prompt 路由起点为零，不只收集 decode。
                request["routed_experts_prompt_start"] = 0
            try:
                # 讲解：Python 辅助 API 可轮询多个地址；CLI 实际仅传自有单服务。
                response = await request_fn(server_addresses[index % len(server_addresses)], **request)
                return row, response
            except BaseException:
                # A failed task may be queued behind earlier successes. Stop
                # submitting new work as soon as the request itself fails.
                # 讲解：请求一失败即关闭补发，即使异常还在完成队列中等待消费。
                request_failed = True
                raise

        def refill_one():
            if request_failed:
                return
            item = next(remaining, None)
            if item is None:
                return
            task = asyncio.create_task(request_one(*item))
            in_flight.add(task)
            # At most request_concurrency tasks exist, including completed
            # responses waiting for the single durable writer below.
            # 讲解：回调仅排队，持久化仍由下方单写者完成。
            task.add_done_callback(completed.put_nowait)

```

**按完成顺序持久化、推进进度并取消剩余任务（原文件 894—935 行）**

初始填满窗口，然后逐个取完成任务，复制原行并保存数据指纹、答案、来源标记、行摘要、模型路径和采样元数据。采集时先写不可变响应产物再追加 JSONL；两者持久化成功后才更新进度并补发。异常退出取消并 await 所有在途任务，已提交样本不回滚；未引用产物可能保留。

```python
        with tqdm(total=len(rows), desc="Generating", unit="sample", dynamic_ncols=True) as progress:
            try:
                for _ in range(min(request_concurrency, len(rows))):
                    refill_one()
                while in_flight:
                    task = await completed.get()
                    in_flight.remove(task)
                    # 讲解：task.result() 将请求异常传到单写者循环。
                    row, response = task.result()
                    progress.set_postfix(id=row["id"], in_flight=len(in_flight))
                    record = dict(row)
                    record["dataset_sha256"] = dataset_sha256
                    record["responses"] = [response_text(response)]
                    # 讲解：每条记录包含恢复所需的完整生成身份。
                    record["_generation"] = {
                        "upstream_commit": UPSTREAM_COMMIT,
                        "input_sha256": input_digest(row),
                        "model_path": str(model_path),
                        "sampling": sampling_params,
                        "backend": "vllm-http",
                        "served_model_name": served_model_name,
                        "capture_routed_experts": capture_routed_experts,
                    }
                    if capture_routed_experts:
                        record["_generation"]["routing"] = {
                            "layers": layers, "experts": experts,
                            "experts_per_token": experts_per_token, "hash_layers": hash_layers,
                        }
                        # 讲解：先写路由文件，再保存指向它的 JSONL 引用。
                        record["routed_experts_artifact"] = save_routed_artifact(
                            routes_dir, row["id"], dataset_sha256, response,
                            layers=layers, experts=experts, experts_per_token=experts_per_token,
                            hash_layers=hash_layers,
                        )
                    # 讲解：append 的 flush/fsync 成功才算该样本完成。
                    checkpoint.append(record)
                    # Advance/refill only after routing and JSONL are durable.
                    progress.update(1)
                    # 讲解：提交成功之后才补发下一个，窗口包含等待落盘任务。
                    refill_one()
            finally:
                for task in in_flight:
                    # 讲解：失败或取消时仅取消本函数拥有的在途任务。
                    task.cancel()
                if in_flight:
                    await asyncio.gather(*in_flight, return_exceptions=True)


```

**兼容旧 helper 名称、校验导入并选出待生成项（原文件 936—964 行）**

generate_sequential 保留为 generate_samples 别名，默认并发仍为一。prepare_checkpoint 对完整输入、selection、原输出和导入记录先做结构及身份校验，捕获模式加路由验证；相同 id 若答案或路由引用冲突则拒绝，否则把尚未存在的导入项追加到输出，再按 selection 排除已完成 ID。导入不限本次选择范围。

```python
# Preserve the historical helper imported by downstream scripts and tests.
# Its default remains one request; new callers should use generate_samples.
# 讲解：名称虽叫 sequential，传 request_concurrency>1 仍会采用并发实现。
generate_sequential = generate_samples


def prepare_checkpoint(rows, checkpoint, selection, resume_records, model_path, sampling_params, prompt_key="prompt",
                       *, dataset_sha256, records_validator=None):
    """Validate first, import prior results, then select pending original rows."""
    by_id = validate_dataset(rows, prompt_key)
    parse_selection(selection, len(rows))
    _unique_results(resume_records)
    # 讲解：原输出与导入检查点都必须满足本次条件。
    validate_resume(checkpoint.records, by_id, model_path, sampling_params, prompt_key, dataset_sha256=dataset_sha256)
    validate_resume(resume_records, by_id, model_path, sampling_params, prompt_key, dataset_sha256=dataset_sha256)
    if records_validator is not None:
        records_validator(checkpoint.records)
        records_validator(resume_records)
    existing = {record["id"]: record for record in checkpoint.records}
    for record in resume_records:
        # 讲解：同 ID 的两个不同答案不能默默覆盖。
        if record["id"] in existing and record["responses"] != existing[record["id"]]["responses"]:
            raise ValueError(f"Conflicting saved responses for id={record['id']}")
        if (records_validator is not None and record["id"] in existing
                and record.get("routed_experts_artifact") != existing[record["id"]].get("routed_experts_artifact")):
            raise ValueError(f"Conflicting saved routing artifacts for id={record['id']}")
    for record in resume_records:
        # 讲解：仅导入目标尚未拥有的 ID。
        if record["id"] not in checkpoint.ids:
            checkpoint.append(record)
    # 讲解：选中行的已完成判断在导入完成后进行。
    return select_pending(rows, selection, checkpoint.ids)


```

**加载所有输入、验证稳定字节并准备本次采样身份（原文件 965—987 行）**

输入路径绝对化后先计算完整文件指纹，载入所有 Parquet 并按传参顺序拼接，转换 JSON 值、赋 extra_info.index 为 id，再重算指纹发现加载期间文件变化。完整数据和 selection 通过后整理结果路径、显式 thinking、温度/top_p/max_tokens/seed 以及绝对模型路径。

```python
def run_generation(args):
    import pandas as pd

    files = [Path(path).expanduser().resolve() for path in args.dataset]
    # 讲解：计算指纹时尚未应用 selection。
    dataset_sha256 = dataset_fingerprint(files)
    frames = [pd.read_parquet(path) for path in files]
    # 讲解：多文件顺序拼接；所有 extra_info.index 必须全局唯一。
    rows = assign_sample_ids(to_jsonable(pd.concat(frames, ignore_index=True).to_dict(orient="records")))
    # 讲解：双重指纹避免加载过程中源文件被替换却继续生成。
    if dataset_fingerprint(files) != dataset_sha256:
        raise ValueError("Dataset files changed while being loaded; refusing to generate")
    selection = args.selection
    by_id = validate_dataset(rows, args.prompt_key)
    parse_selection(selection, len(rows))
    resume_path = args.resume_path
    output_path = Path(args.output).expanduser().resolve()
    sampling_params = normalize_sampling_params({
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        # 讲解：thinking 作为明确布尔采样身份存入每条记录。
        "chat_template_kwargs": {"enable_thinking": args.enable_thinking},
    })
    # 讲解：记录绝对模型路径，但不对权重本身计算摘要。
    model_path = str(Path(args.model).expanduser().resolve())

```

**在创建或修复输出前核对所有已有记录（原文件 988—1026 行）**

内部 validate_records 统一调用严格恢复检查；路由模式额外要求 HTTP backend、capture=true、服务名称、路由几何吻合，并逐条验证 gzip 引用。不同 resume_path 才读取导入；已有输出也是只读先校验。两边相同 id 若答案或路由引用不同则报错。只有这些检查完成才打印身份并进入可写检查点上下文。

```python
    def validate_records(records):
        validate_resume(
            records, by_id, model_path, sampling_params, args.prompt_key,
            dataset_sha256=dataset_sha256,
        )
        # 讲解：普通生成无需路由；捕获模式则所有旧记录都必须满足路由身份。
        if args.capture_routed_experts:
            routing = {
                "layers": args.layers, "experts": args.experts,
                "experts_per_token": args.experts_per_token, "hash_layers": args.hash_layers,
            }
            for record in records:
                metadata = record.get("_generation")
                if (not isinstance(metadata, dict)
                        or metadata.get("backend") != "vllm-http"
                        or metadata.get("capture_routed_experts") is not True
                        or metadata.get("served_model_name") != args.served_model_name
                        # 讲解：43/256/6/3 等几何变更也不能混在同一收集结果。
                        or metadata.get("routing") != routing):
                    raise ValueError(f"id={record['id']}: checkpoint lacks matching native routing metadata")
                validate_routed_artifact(
                    record, layers=args.layers, experts=args.experts,
                    experts_per_token=args.experts_per_token, hash_layers=args.hash_layers,
                )

    imported = []
    # 讲解：resume_path 与 output 相同无需再导入一遍。
    if resume_path and Path(resume_path).expanduser().resolve() != output_path:
        imported = read_results(resume_path)
    # Validate every identity and artifact before creating or repairing output.
    # 讲解：在创建输出、修复坏尾行之前先校验外部导入文件。
    validate_records(imported)
    existing = read_results(output_path) if output_path.exists() else []
    validate_records(existing)
    existing_by_id = {record["id"]: record for record in existing}
    for record in imported:
        previous = existing_by_id.get(record["id"])
        # 讲解：原输出与导入相互冲突时保持已有结果不变。
        if previous is not None and (previous["responses"] != record["responses"] or (
                args.capture_routed_experts
                and previous.get("routed_experts_artifact") != record.get("routed_experts_artifact"))):
            raise ValueError(f"Conflicting imported checkpoint for id={record['id']}")
    print(f"dataset_sha256={dataset_sha256}", flush=True)
    print(f"chat_template_kwargs={_json(sampling_params['chat_template_kwargs'])}", flush=True)
```

**打开检查点、打印覆盖状态并按需启动服务（原文件 1027—1055 行）**

带完整校验器打开 JsonlCheckpoint，导入合法结果后计算 pending。已选全部完成时立即返回，不启动 vLLM。只有存在待处理项才进入 generation_server，运行异步生成；上下文负责结果文件关闭和自有服务清理。最后的 complete 只表明本次 pending 请求提交结束，不等于答案全对或裁剪模型已验证质量。

```python
    with JsonlCheckpoint(
        # 讲解：重复传入 records_validator，使文件锁内的最终状态也经过核验。
        output_path, dataset_sha256=dataset_sha256, records_validator=validate_records
    ) as checkpoint:
        pending = prepare_checkpoint(
            rows, checkpoint, selection, imported, model_path,
            sampling_params, args.prompt_key, dataset_sha256=dataset_sha256,
            records_validator=validate_records,
        )
        selected = parse_selection(selection, len(rows))
        # 讲解：selected/already_done/pending 都针对当前 selection。
        print(f"dataset={len(rows)}, selected={len(selected)}, already_done={len(selected) - len(pending)}, pending={len(pending)}")
        # 讲解：没有待生成工作不会占用 NPU 启动服务。
        if not pending:
            print(f"Nothing to generate. Results: {output_path}", flush=True)
            return

        # No service is launched until dataset/checkpoint validation succeeds
        # and there is pending work.
        # 讲解：数据和恢复校验都成功后才启动服务进程组。
        with generation_server(args, model_path) as server_url:
            asyncio.run(generate_samples(
                [server_url], model_path, sampling_params, pending, checkpoint,
                args.prompt_key, dataset_sha256=dataset_sha256,
                served_model_name=args.served_model_name,
                capture_routed_experts=args.capture_routed_experts,
                routes_dir=args.routes_dir, layers=args.layers, experts=args.experts,
                experts_per_token=args.experts_per_token, hash_layers=args.hash_layers,
                request_concurrency=getattr(args, "request_concurrency", 1),
            ))
    # 讲解：完成标志是生成提交完成，评分另由 main_eval.py 执行。
    print(f"Generation complete. Results: {output_path}", flush=True)


```

**定位评分配置与公开全部生成参数默认值（原文件 1056—1106 行）**

resolve_config_dir 供 main_eval 使用，定位当前安装 verl 的 evaluation.yaml；生成本身不用 Hydra。argparse 支持重复 --dataset、并行/容量/服务日志、结果/选择/导入、路由与互斥 thinking 参数。默认请求并发一、thinking false、43 层/256 专家/每 token 6/前三 hash 层；这些几何仅用于路由校验，不会自动从任意模型推导。

```python
def resolve_config_dir():
    """Locate the installed verl evaluator config; generation does not use it."""
    spec = importlib.util.find_spec("verl")
    if spec is None or spec.origin is None:
        raise RuntimeError("Use a verl environment to run main_eval.py")
    # 讲解：评分配置跟随实际安装的 verl，而不是硬编码本地仓库路径。
    directory = Path(spec.origin).resolve().parent / "trainer" / "config"
    if not (directory / "evaluation.yaml").is_file():
        raise RuntimeError(f"Cannot find the installed verl evaluation config: {directory}")
    return str(directory)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    # 讲解：重复传 --dataset 会按顺序追加，而非覆盖。
    parser.add_argument("--dataset", action="append", required=True, help="Full input Parquet; repeat to concatenate")
    parser.add_argument("--model", required=True, help="Local model path recorded for resume validation")
    parser.add_argument("--served-model-name", default="pruning-model")
    parser.add_argument("--npu-count", type=int, default=16)
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--data-parallel-size", type=int, default=8)
    parser.add_argument("--pipeline-parallel-size", type=int, default=1)
    parser.add_argument("--server-port", type=int, default=8000)
    parser.add_argument("--server-log", help="vLLM log; default: timestamped file beside --output (explicit path appends)")
    parser.add_argument("--server-start-timeout", type=float, default=1800)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--max-num-batched-tokens", type=int, default=1024)
    parser.add_argument("--max-num-seqs", type=int, default=48)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    # 讲解：Python 入口默认 1；Shell 包装器的默认并发可能另设。
    parser.add_argument("--request-concurrency", type=int, default=1,
                        help="Maximum in-flight HTTP samples; >1 commits results in completion order")
    parser.add_argument("--output", required=True, help="Incrementally committed JSONL checkpoint")
    parser.add_argument("--selection", default="null", help="Python row-position list or slice; negative indices supported, null selects all")
    parser.add_argument("--resume-path", help="Import an existing checkpoint, including its absolute artifact references")
    parser.add_argument("--capture-routed-experts", action="store_true")
    parser.add_argument("--routes-dir", help="Immutable native HTTP response archive")
    # 讲解：两个 thinking 开关互斥；不能同时传。
    thinking = parser.add_mutually_exclusive_group()
    thinking.add_argument("--disable-thinking", dest="enable_thinking", action="store_false",
                          help="Explicitly disable thinking in each chat request (default)")
    thinking.add_argument("--enable-thinking", dest="enable_thinking", action="store_true",
                          help="Enable thinking; cannot resume results generated with thinking disabled")
    # 讲解：没有开关也明确为 non-thinking。
    parser.set_defaults(enable_thinking=False)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prompt-key", default="prompt")
    # 讲解：路由几何默认针对当前 DeepSeek-V4-Flash 工作流。
    parser.add_argument("--layers", type=int, default=43)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--experts-per-token", type=int, default=6)
    parser.add_argument("--hash-layers", type=int, default=3)
    return parser

```

**CLI 组合合法性检查与正式入口（原文件 1107—1125 行）**

解析参数后检查路由目录、请求并发、正路由维度、hash 层范围和基础采样取值，随后进入 run_generation。更细的设备、版本、端口检查在存在 pending 并准备启动服务时执行，因此数据全已完成时可以只做恢复验证而不启动服务。

```python

def cli():
    parser = build_parser()
    args = parser.parse_args()
    # 讲解：收集标志与产物目录必须成对给出。
    if args.capture_routed_experts and not args.routes_dir:
        parser.error("--routes-dir is required with --capture-routed-experts")
    if args.request_concurrency < 1:
        parser.error("--request-concurrency must be positive")
    # 讲解：每 token 专家数不可超过总专家数。
    if args.layers < 1 or args.experts < 1 or not 1 <= args.experts_per_token <= args.experts:
        parser.error("routing dimensions must be positive and experts-per-token <= experts")
    if not 0 <= args.hash_layers <= args.layers:
        parser.error("--hash-layers must be in [0, layers]")
    # 讲解：限制 max_tokens、temperature、top_p 的基本范围。
    if args.max_tokens < 1 or not 0 <= args.temperature or not 0 < args.top_p <= 1:
        parser.error("max-tokens must be positive, temperature nonnegative, and top-p in (0, 1]")
    # 讲解：所有 CLI 检查成功后开始数据/检查点处理。
    run_generation(args)


if __name__ == "__main__":
    cli()
```


## 3. main_eval.py

读取已完成的单回答结果并调用当前 verl 奖励函数评分，串行执行，脚本本身不初始化 Ray。输出逐题明细与汇总 JSON；分母始终是输入文件中实际可读取且合法的完成记录数，不把选择子集或中断文件冒充完整数据集成绩。

来源：[main_eval.py](main_eval.py)；388 行；SHA256 `ad187502d37be6d939f54d02bebf47775388282e0a13ebf63c37a6bde23dd6b1`。

### 1. 用法

正式命令需要安装好的 `verl`、`Hydra` 及该 verl 版本所用的奖励函数依赖；Parquet 结果还需要 `pandas` 和 Parquet 引擎。通过同目录 `main_generation_server.py` 复用结果读取和 JSON 转换，所以导入该 helper 还需要 `tqdm`。评分不启动 vLLM，不使用生成阶段的 NPU 拓扑参数；自定义奖励函数本身需要哪些运行环境，取决于具体实现。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
export RUN_DIR=/absolute/path/to/run  # 示例占位路径：换成本次实验目录

# 用法一：使用当前 verl 的 evaluation.yaml 默认评分器，评分所有合法完成记录
# 默认输出为 <输入路径>.eval.details.jsonl 和 <输入路径>.eval.summary.json
python3 util/main_eval.py data.path="$RUN_DIR/train_responses.jsonl"

# 用法二：指定输出，+ 表示给原 Hydra 配置添加字段；两输出和输入必须各不相同
python3 util/main_eval.py \
  data.path="$RUN_DIR/train_responses.jsonl" \
  +data.details_path="$RUN_DIR/train_eval.details.jsonl" \
  +data.summary_path="$RUN_DIR/train_eval.summary.json"

# 用法三：直接评分部分完成文件；只对文件中的完成记录计分，不能推断全量准确率
python3 util/main_eval.py \
  data.path="$RUN_DIR/partial_results.jsonl" \
  +data.summary_path="$RUN_DIR/partial_eval.summary.json"

# 用法四：读旧版生成器的 Parquet 结果，可沿用配置中的列名设置
# 无 id 的旧 Parquet 会仅为离线评分临时分配结果文件行位置 ID，并发出警告
python3 util/main_eval.py \
  data.path="$RUN_DIR/legacy_results.parquet" \
  data.response_key=responses data.data_source_key=data_source data.reward_model_key=reward_model

# 用法五：显式配置自定义奖励函数；旧版 evaluation.yaml 的顶层字段受到兼容
# score_fn 必须是该 Python 文件中真实存在的可调用对象；替换下面的示例路径/函数名
python3 util/main_eval.py \
  data.path="$RUN_DIR/train_responses.jsonl" \
  custom_reward_function.path=/absolute/path/to/custom_reward.py \
  custom_reward_function.name=score_fn
```

不要传 `data.selection`：评分入口明确拒绝在评分时再筛样本，应在生成时确定 selection，或传入另一个已经按合法流程生成的结果文件。每行要有唯一非负整数 `id`、单个非空字符串回答、字符串 `data_source` 和 `reward_model.ground_truth`。JSONL 最后一个无换行且无法解析的残片会警告后忽略，不会修复输入；中间坏行、重复 ID、空回答会失败。

评分器通过官方 `get_custom_reward_fn` 加载；没配置自定义路径时使用 `verl.utils.reward_score.default_compute_score`。同时给出 `reward.custom_reward_function` 与旧顶层 `custom_reward_function` 且两者已配置却不一致，会报冲突而不偷偷选一个。若调用方是 Python，可以注入同步或异步奖励函数；回传值必须是有限数值，或者包含有限数值 `score` 的字典，其他奖励明细保存在 `reward_result`。仅当原始函数签名支持 `extra_info` 或 `**kwargs` 时传这一字段。

汇总中的 `count` 是实际完成记录数，`score_mean` 是这些分值的均值；只有所有分值都是 0/1 时才填 `accuracy` 和 `correct`，否则二者为 null。`scope="completed_results_only"`，`full_dataset_size/full_dataset_coverage` 固定为 null；没有读取原 Parquet 核对覆盖率。所有记录都有一致合法 `dataset_sha256` 只意味着声明一致，不代表此脚本与源文件字节核验；完全不带指纹的历史结果允许评分但明确标记 `unverified`，混有缺失或不同指纹则失败。脚本也不打开路由产物核验，只统计引用数量。

明细先写临时文件、fsync、原子替换；随后汇总同样替换作为最终提交标记。两个文件都有同一个 `evaluation_id`，可发现两次替换之间崩溃造成的不匹配；这不是跨两个文件的原子事务。输入文件会保留。

### 2. 代码讲解

以下按源文件顺序覆盖全部 388 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**评分范围、来源和轻量导入（原文件 1—47 行）**

模块说明明确串行、不初始化 Ray、分母为完成结果数。这里先只导入标准库，真正执行入口才导入 verl/Hydra/pandas；然而后续导入共享生成 helper 时仍需其 tqdm 依赖。UPSTREAM 版本来自说明中的固定提交，不代替当前安装版本核验。

```python
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# 讲解：分母不使用原数据集假定大小。
# 讲解：只读容忍未完成末行，不修改结果输入。
"""Evaluate completed single-response JSONL/parquet records, without starting Ray.

Adapted from verl v0.10.0 commit 769b3e600203af5257caad7b7cdb4588b75e4e2e.
Run beside the native HTTP generation client in a verl scoring environment:

    python3 main_eval.py data.path=/output/results.jsonl

Optional Hydra additions: +data.details_path=... +data.summary_path=...
The denominator is the completed records in this file, never an assumed full
dataset. Shared read_results validates IDs and one nonempty response per row;
an incomplete JSONL tail is ignored with a warning, without changing the input.
Only standard-library modules are imported until execution, so helper tests do
not require verl, pandas, Hydra, Ray, or an accelerator runtime.
"""

# 讲解：推迟类型注解求值以降低模块导入耦合。
from __future__ import annotations

import asyncio
import hashlib
import importlib
import inspect
import json
import math
import os
# 讲解：用于同目录临时文件的原子替换。
import tempfile
import uuid
import warnings
from collections import defaultdict
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from types import SimpleNamespace


```

**导入共享结果 helper 并兼容奖励配置层级（原文件 48—79 行）**

支持包导入和直接脚本执行两种路径。_get 兼容 Mapping/OmegaConf 风格 get 与对象属性。reward_loader_config 把旧顶层 custom_reward_function 桥接到官方 loader 要求的 reward.custom_reward_function，保留 reward 其他设置；两边显式配置不一致就报错。返回轻量 SimpleNamespace，不修改 Hydra 原配置。

```python
def _helpers():
    # 讲解：作为包使用时走相对导入，直接运行时走同目录模块。
    if __package__:
        return importlib.import_module(".main_generation_server", package=__package__)
    return importlib.import_module("main_generation_server")


def _get(config, key, default=None):
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


def reward_loader_config(config):
    """Bridge the official evaluation YAML to the official reward loader.

At the pinned commit evaluation.yaml has legacy top-level
custom_reward_function, whereas get_custom_reward_fn reads
config.reward.custom_reward_function. Preserve the reward section and use the
legacy value when the nested custom path is not configured. Reject conflicting
configured values rather than silently picking a different scorer.
"""
    # 讲解：复制 reward 节点，避免原配置被静默写入。
    reward = dict(_get(config, "reward", {}) or {})
    nested = dict(reward.get("custom_reward_function") or {})
    legacy = dict(_get(config, "custom_reward_function", {}) or {})
    # 讲解：两个已配置自定义奖励不能互相覆盖。
    if nested.get("path") and legacy.get("path") and nested != legacy:
        raise ValueError("Conflicting reward.custom_reward_function and custom_reward_function")
    # 讲解：优先有效的嵌套路径，否则使用旧顶层配置。
    reward["custom_reward_function"] = nested if nested.get("path") else legacy or nested
    # The pinned loader accesses only .reward.get(...). No Hydra mutation is
    # necessary, and all reward_kwargs still reach the official loader.
    # 讲解：官方加载器得到与其读取接口相容的对象。
    return SimpleNamespace(reward=reward)


```

**通过官方加载器选择评分器并检查 extra_info 签名（原文件 80—130 行）**

有自定义评分器时确认可调用并记录路径、名字与 kwargs；未配置才选择官方 default_compute_score。加载失败不会吞掉或退回默认函数。_accepts_extra_info 特别解开官方 partial 包装，检查原始函数是否接受 extra_info 或 **kwargs，避免给旧的三位置参数函数强塞新关键字。

```python
def load_reward_function(config):
    from verl.trainer.ppo.reward import get_custom_reward_fn

    loader_config = reward_loader_config(config)
    # 讲解：让当前安装 verl 的官方函数负责实际加载。
    reward_fn = get_custom_reward_fn(loader_config)
    if reward_fn is not None:
        if not callable(reward_fn):
            raise TypeError("Configured custom reward is not callable")
        custom = loader_config.reward["custom_reward_function"]
        return reward_fn, {
            "kind": "custom",
            "path": custom.get("path"),
            "name": custom.get("name"),
            "reward_kwargs": dict(custom.get("reward_kwargs") or {}),
        }
    # 讲解：仅“未配置返回 None”才转默认评分器；自定义导入错误不容错替代。
    # The official loader explicitly returns None when no custom path is set.
    # Import/load failures from a configured custom function are not swallowed.
    from verl.utils.reward_score import default_compute_score

    return default_compute_score, {
        "kind": "default",
        "callable": "verl.utils.reward_score.default_compute_score",
    }


def _accepts_extra_info(reward_fn):
    # The pinned official loader wraps raw_fn using
    # partial(_call_with_kwargs[_async], raw_fn, reward_kwargs). Its wrapper
    # accepts arbitrary kwargs but the raw custom function might accept only
    # the original evaluator's three positional arguments.
    signature_target = reward_fn
    if (
        # 讲解：识别官方 wrapper 的 partial 形式以检查真实函数签名。
        isinstance(reward_fn, partial)
        and reward_fn.args
        and getattr(reward_fn.func, "__name__", "") in ("_call_with_kwargs", "_call_with_kwargs_async")
    ):
        signature_target = reward_fn.args[0]
    try:
        parameters = inspect.signature(signature_target).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        or (
            # 讲解：仅显式支持该参数或任意 kwargs 时才传 extra_info。
            parameter.name == "extra_info"
            and parameter.kind != inspect.Parameter.POSITIONAL_ONLY
        )
        for parameter in parameters
    )


```

**限制有限数值并给出准确率适用条件（原文件 131—166 行）**

奖励可直接为数值或带 score 的字典，缺失 score、非数字或 NaN/无穷都报错。统计使用 math.fsum 求均值，空结果 count=0 其余空；所有分值仅为 0/1 才把均值解释为 accuracy 并统计 correct。ID 范围把排序后的样本 ID 压缩成闭区间，不按行位置推断覆盖。

```python
def _numeric_score(result):
    # 讲解：字典奖励只取 score 参与汇总，完整返回值仍保留到明细。
    value = result.get("score") if isinstance(result, Mapping) else result
    if isinstance(result, Mapping) and "score" not in result:
        raise ValueError("A reward dictionary must contain a numeric 'score' field")
    if not isinstance(value, (int, float)):
        raise TypeError("Reward score must be numeric, got %r" % (value,))
    score = float(value)
    # 讲解：有限值约束防止 NaN/Inf 污染输出指标。
    if not math.isfinite(score):
        raise ValueError("Reward score must be finite")
    return score


def _statistics(scores):
    if not scores:
        return {"count": 0, "score_mean": None, "accuracy": None, "correct": None}
    mean = math.fsum(scores) / len(scores)
    # 讲解：非二元奖励均值不能直接称作准确率。
    binary = all(score in (0.0, 1.0) for score in scores)
    return {
        "count": len(scores),
        "score_mean": mean,
        # 讲解：只有二元奖励时 accuracy 才有数值。
        "accuracy": mean if binary else None,
        "correct": sum(score == 1.0 for score in scores) if binary else None,
    }


def _id_ranges(ids):
    """Represent validated sample IDs as sorted inclusive ranges."""
    ranges = []
    # 讲解：范围展示的是稳定结果 ID，可能不连续。
    for sample_id in sorted(ids):
        if ranges and sample_id == ranges[-1][1] + 1:
            ranges[-1][1] = sample_id
        else:
            ranges.append([sample_id, sample_id])
    return ranges


```

**先验证全部记录和数据集身份声明（原文件 167—219 行）**

评分前一次校验每行结构、唯一 ID、单非空回答、来源与 ground truth。declared_dataset_identity 不读源数据：全缺指纹的历史文件发警告并标记 unverified；部分有部分无、格式错或声明不同直接拒绝。所有声明合法一致仅标记 consistent_declared_sha256，而不是源文件已验证。

```python
def validate_records(records, response_key="responses", data_source_key="data_source", reward_model_key="reward_model"):
    """Validate all rows before invoking a potentially expensive/custom scorer."""
    seen = set()
    for position, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise TypeError("Result row %d is not an object" % position)
        sample_id = row.get("id")
        # 讲解：严格排除 bool、负数和重复 ID。
        if type(sample_id) is not int or sample_id < 0 or sample_id in seen:
            raise ValueError("Result row %d has an invalid or duplicate id: %r" % (position, sample_id))
        seen.add(sample_id)
        responses = row.get(response_key)
        # 讲解：一行只能对应一个已完成回答。
        if not isinstance(responses, (list, tuple)) or len(responses) != 1:
            raise ValueError("id=%d must contain exactly one response" % sample_id)
        if not isinstance(responses[0], str) or not responses[0].strip():
            raise ValueError("id=%d response must be a nonempty string" % sample_id)
        if not isinstance(row.get(data_source_key), str) or not row[data_source_key]:
            raise ValueError("id=%d has no string data source" % sample_id)
        # 讲解：评分必须有标准答案字段，不能把缺真值当错题打零。
        reward_data = row.get(reward_model_key)
        if not isinstance(reward_data, Mapping) or "ground_truth" not in reward_data:
            raise ValueError("id=%d has no reward ground_truth" % sample_id)


def declared_dataset_identity(records):
    """Check result declarations without claiming to have read source files.

Legacy files wholly without dataset_sha256 remain available for evaluation
only. A partially populated, malformed or conflicting declaration is an error.
"""
    if not records:
        return None, "no_completed_results"
    # 讲解：先确定所有行是否都携带数据指纹。
    has_hash = ["dataset_sha256" in row for row in records]
    if not any(has_hash):
        warnings.warn(
            "Legacy results have no dataset_sha256; dataset identity is unverified. "
            "Evaluation only: these results cannot be used for generation resume.",
            RuntimeWarning,
        )
        return None, "unverified"
    # 讲解：不允许新旧身份不明记录混在一个文件里。
    if not all(has_hash):
        raise ValueError("Results must either all contain dataset_sha256 or all omit it")
    hashes = set()
    for row in records:
        value = row["dataset_sha256"]
        if not isinstance(value, str) or len(value) != 64 or any(
            char not in "0123456789abcdef" for char in value
        ):
            raise ValueError("id=%d has an invalid dataset_sha256; expected 64 lowercase hex characters" % row["id"])
        hashes.add(value)
    if len(hashes) != 1:
        raise ValueError("Results contain conflicting dataset_sha256 declarations")
    # 讲解：这里只证明各行声明一致。
    return next(iter(hashes)), "consistent_declared_sha256"


```

**串行调用同步/异步评分器并保留逐题来源（原文件 220—263 行）**

将输入转为 JSON 值、验证完成后建立 evaluation_id，按输入顺序串行评分。只在函数支持时传 extra_info；await 可等待异步奖励。明细保留 ID、数据声明、回答、标准答案、数值分值、完整奖励结果，以及生成元数据和路由引用；它不在这里重新验证路由文件。

```python
async def evaluate_records_async(
    records,
    reward_fn,
    scorer=None,
    response_key="responses",
    data_source_key="data_source",
    reward_model_key="reward_model",
    to_jsonable=None,
):
    """Score rows serially and retain their existing stable IDs and order."""
    to_jsonable = to_jsonable or (lambda value: value)
    records = [to_jsonable(row) for row in records]
    # 讲解：先验证全文件，再调用可能昂贵或有自定义行为的评分器。
    validate_records(records, response_key, data_source_key, reward_model_key)
    dataset_sha256, dataset_identity_status = declared_dataset_identity(records)
    evaluation_id = str(uuid.uuid4())
    details = []
    by_source = defaultdict(list)
    extra_info_supported = _accepts_extra_info(reward_fn)
    for row in records:
        source = row[data_source_key]
        response = row[response_key][0]
        ground_truth = row[reward_model_key]["ground_truth"]
        kwargs = {"extra_info": row.get("extra_info")} if extra_info_supported else {}
        # 讲解：标准调用约定为 source、response、ground_truth。
        result = reward_fn(source, response, ground_truth, **kwargs)
        # 讲解：可兼容返回 awaitable 的自定义评分器。
        if inspect.isawaitable(result):
            result = await result
        result = to_jsonable(result)
        # 讲解：有限数值检查在每题评分后执行。
        score = _numeric_score(result)
        by_source[source].append(score)
        details.append(
            {
                "evaluation_id": evaluation_id,
                "id": row["id"],
                "dataset_sha256": row.get("dataset_sha256"),
                "data_source": source,
                "response": response,
                "ground_truth": ground_truth,
                "score": score,
                "reward_result": result,
                # 讲解：保留生成身份，便于事后定位条件。
                "_generation": row.get("_generation"),
                # 讲解：仅携带引用；此评分器不打开 gzip 产物核验。
                "routed_experts_artifact": row.get("routed_experts_artifact"),
            }
        )
    scores = [detail["score"] for detail in details]
```

**汇总完成结果指标、声明验证边界及同步适配（原文件 264—291 行）**

对规范化输入记录再做摘要，汇总只覆盖完成结果，完整数据规模和覆盖率空置；明确 source hash 未对源文件验证、路由未被评分器验证。按 data_source 统计，metrics 也仅为各来源均值。同步 evaluate_records 用 asyncio.run 包装；已处在事件循环内的调用方应直接 await evaluate_records_async。

```python
    # 讲解：摘要刻画本次实际评分记录内容，不等同原始 Parquet 文件摘要。
    record_bytes = json.dumps(records, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    summary = {
        "evaluation_id": evaluation_id,
        "status": "complete" if records else "no_completed_results",
        # 讲解：显式记录完成结果范围，防止误报全量成绩。
        "scope": "completed_results_only",
        "full_dataset_size": None,
        "full_dataset_coverage": None,
        "ids": _id_ranges(row["id"] for row in records),
        "dataset_sha256": dataset_sha256,
        "dataset_identity_status": dataset_identity_status,
        # 讲解：即使数据声明一致，也没有源文件字节比对。
        "dataset_sha256_verified_against_input_files": False,
        "routed_experts_references": sum(isinstance(row.get("routed_experts_artifact"), dict) for row in records),
        # 讲解：不把“有路由引用”误报为路由已验证。
        "routed_experts_verified_by_evaluator": False,
        "input_records_sha256": hashlib.sha256(record_bytes).hexdigest(),
        "scorer": scorer or {"kind": "injected"},
        "execution": "serial; no Ray initialized by this script",
        # 讲解：accuracy 的定义限定于二元奖励。
        "accuracy_definition": "Mean of binary reward scores over evaluated records; null for nonbinary scores",
        **_statistics(scores),
        "by_data_source": {source: _statistics(values) for source, values in sorted(by_source.items())},
        "metrics": {"test_score/" + source: _statistics(values)["score_mean"] for source, values in sorted(by_source.items())},
    }
    return details, summary


def evaluate_records(records, reward_fn, **kwargs):
    # 讲解：同步包装会新建事件循环，不适合嵌套在已运行 loop 中。
    return asyncio.run(evaluate_records_async(records, reward_fn, **kwargs))


```

**独立原子写明细与汇总，防止覆盖输入（原文件 292—320 行）**

每个输出在同目录写临时文件并 flush/fsync，再 os.replace 原子替换；finally 清理未发布临时文件。write_outputs 禁止两个输出同路径或与输入同路径，先明细后汇总。两文件各自原子、共同 evaluation_id 便于检测不一致，但不能称为两文件事务。

```python
def _atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        # 讲解：临时文件与目标同目录，便于原子替换。
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=str(path.parent), prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        # 讲解：发布单个完整输出文件。
        os.replace(str(temporary), str(path))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def write_outputs(details, summary, details_path, summary_path, input_path=None):
    details_path, summary_path = Path(details_path), Path(summary_path)
    paths = [details_path.resolve(), summary_path.resolve()]
    # 讲解：拒绝输出互相覆盖或覆盖评分输入。
    if paths[0] == paths[1] or (input_path is not None and Path(input_path).resolve() in paths):
        raise ValueError("Evaluation details, summary, and input must use distinct paths")
    detail_text = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in details)
    summary_text = json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    # The summary is the final commit marker. Both files carry evaluation_id so
    # a crash between replacements is detectable; this is not a two-file transaction.
    # 讲解：先提交明细；此后崩溃可能暂时仍有旧汇总。
    _atomic_write(details_path, detail_text)
    # 讲解：汇总是最后提交标记，应同时核对两者 evaluation_id。
    _atomic_write(summary_path, summary_text)


```

**只为旧 Parquet 离线评分补结果行位置 ID（原文件 321—346 行）**

JSONL 走共享 read_results，保留规范 ID 并仅容忍末尾残片。Parquet 转换后要求 id 全有或全无；全无时为评分兼容按当前结果文件行位置分配临时 ID 并警告，这不能证明原样本身份，也不能使其变成可恢复生成检查点。

```python
def read_evaluation_records(path, helpers=None):
    """Preserve canonical JSONL IDs, and accept original upstream parquet files.

The upstream generator did not add an id column. For that legacy format only,
synthetic IDs mean positions in this result file, not original dataset IDs.
Generation checkpoint import must remain stricter about identity.
"""
    helpers = helpers or _helpers()
    # 讲解：JSONL 保持规范 ID，绝不按行号重新编号。
    if Path(path).suffix.lower() != ".parquet":
        return helpers.read_results(path), "file"
    import pandas as pd

    records = helpers.to_jsonable(pd.read_parquet(path).to_dict(orient="records"))
    has_ids = ["id" in row for row in records]
    # 讲解：有些行有 id、有些没有会被视为混乱格式。
    if any(has_ids) and not all(has_ids):
        raise ValueError("Parquet rows must either all contain id or all omit it")
    # 讲解：只有全无 ID 的旧 Parquet 才启用兼容。
    if records and not any(has_ids):
        warnings.warn(
            "Legacy parquet has no id column; assigning result-row positions. "
            "These IDs do not establish original dataset identity.",
            RuntimeWarning,
        )
        # 讲解：这些 synthetic ID 是结果位置，不是 extra_info.index 的证明。
        return [dict(row, id=position) for position, row in enumerate(records)], "result_row_position"
    return records, "file"


```

**读配置、取本地输入、评分并写出结果（原文件 347—379 行）**

通过 verl copy_to_local 解析可能的远程输入路径，读取所有完成结果。显式拒绝 data.selection，避免在评分层变更样本范围。按可配置列名加载官方奖励、调用评估，默认输出为本地输入路径加 .eval.details.jsonl/.eval.summary.json；补充路径和 id_source 后写出并打印汇总。

```python
def run(config):
    from verl.utils.fs import copy_to_local

    helpers = _helpers()
    data = _get(config, "data")
    input_path = str(_get(data, "path"))
    if not input_path or input_path == "None":
        raise ValueError("data.path is required")
    # 讲解：任何非 None 的评分 selection 均拒绝；应在生成时选择。
    if _get(data, "selection") is not None:
        raise ValueError("Evaluation scores all completed records in data.path; select samples during generation")
    # 讲解：远程输入可以先复制到本地，再按本地文件读取。
    local_path = copy_to_local(input_path, use_shm=_get(data, "use_shm", False))
    records, id_source = read_evaluation_records(local_path, helpers)
    # JSONL uses the adapted canonical schema. Parquet retains the original
    # evaluator's configurable column names.
    response_key = _get(data, "response_key", "responses")
    # 讲解：由当前配置决定官方默认或自定义奖励函数。
    reward_fn, scorer = load_reward_function(config)
    details, summary = evaluate_records(
        records,
        reward_fn,
        scorer=scorer,
        response_key=response_key,
        data_source_key=_get(data, "data_source_key", "data_source"),
        reward_model_key=_get(data, "reward_model_key", "reward_model"),
        to_jsonable=helpers.to_jsonable,
    )
    # 讲解：未给 details_path 时采用确定的旁文件默认名称。
    details_path = _get(data, "details_path") or str(local_path) + ".eval.details.jsonl"
    summary_path = _get(data, "summary_path") or str(local_path) + ".eval.summary.json"
    summary.update({"input_path": input_path, "id_source": id_source, "details_path": str(Path(details_path).resolve()), "summary_path": str(Path(summary_path).resolve())})
    # 讲解：输出路径保护和原子写由 write_outputs 统一完成。
    write_outputs(details, summary, details_path, summary_path, input_path=local_path)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2))
    return summary


```

**绑定当前安装 verl 的 Hydra evaluation 配置（原文件 380—388 行）**

执行入口延迟导入 Hydra，使用共享 helper 定位当前安装 verl 的 trainer/config/evaluation.yaml，再将 run 装饰成配置入口。命令行使用 data.path=... 而不是生成器的 --dataset 风格。

```python
def main():
    import hydra

    # 讲解：配置来源跟随安装环境，不是读取 util 目录中的 YAML。
    configured_main = hydra.main(config_path=_helpers().resolve_config_dir(), config_name="evaluation", version_base=None)(run)
    return configured_main()


# 讲解：仅直接运行模块时启动 Hydra；导入辅助函数不会自动评分。
if __name__ == "__main__":
    main()
```


## 4. check_pruning_artifacts.py

只读检查三个边界：GSM8K 数据结构和离线 prompt 长度、选定生成结果的完成性/身份及可选路由产物、裁剪模型 manifest/配置/分片是否齐备。通过检查不代表模型推理数值正确、路由严格 token 对齐或答案准确。

来源：[check_pruning_artifacts.py](check_pruning_artifacts.py)；227 行；SHA256 `05588a92bfb10a3a4cca615356b60da611dbd57210e6893fc7164c8eb58f0473`。

### 1. 用法

各子命令按需导入依赖：`dataset` 要 `pandas`、Parquet 引擎和 `transformers`，通过源模型目录的 `AutoTokenizer` 做离线 `apply_chat_template`；`generation` 要 `pandas`、同目录生成 helper（因此需要 `tqdm`），加 `--require-routes` 时还要 `numpy`；`model` 本身只读 JSON 和检查文件，不加载权重张量。tokenizer 以 `trust_remote_code=True` 加载，需要当前模型的 tokenizer 环境。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
export RUN_DIR=/absolute/path/to/run                  # 示例占位路径
export SOURCE_MODEL=/absolute/path/to/source-model   # 示例占位路径
export OUTPUT_MODEL="$RUN_DIR/model-top16"
python3 util/check_pruning_artifacts.py --help        # 查看三个必选子命令

# 用法一：验证完整 train=7473、test=1319，以及离线提示长度不超过 512
python3 util/check_pruning_artifacts.py dataset \
  --data-dir "$RUN_DIR/data" --model "$SOURCE_MODEL" --max-prompt-tokens 512

# 用法二：核对完整 train 输入与选定前 128 行的完成记录
# results 可以含同一完整数据集的其他已完成题，会报告 completed_outside_selection
python3 util/check_pruning_artifacts.py generation \
  --dataset "$RUN_DIR/data/train.parquet" --results "$RUN_DIR/train_responses.jsonl" \
  --selection '0:128'

# 用法三：验证全部生成完成性，同时核验每个已提交记录引用的原生路由响应
# --require-routes 核验的是文件内所有完成记录，不仅当前 selection 的记录
python3 util/check_pruning_artifacts.py generation \
  --dataset "$RUN_DIR/data/train.parquet" --results "$RUN_DIR/train_responses.jsonl" \
  --selection 'null' --require-routes \
  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3

# 用法四：用负索引/稀疏位置只核对选中项是否齐全；结果 ID 仍须来自 extra_info.index
python3 util/check_pruning_artifacts.py generation \
  --dataset "$RUN_DIR/data/train.parquet" --results "$RUN_DIR/sparse.jsonl" \
  --selection '[1,3,7,-1]'

# 用法五：检查 Top16 裁剪模型的 manifest、每层专家数及索引分片存在性
python3 util/check_pruning_artifacts.py model --model "$OUTPUT_MODEL" --top-k 16

# 检查其他 TopK 时，--top-k 要与真实产物一致；允许范围为 [6,256]
python3 util/check_pruning_artifacts.py model --model "$RUN_DIR/model-top32" --top-k 32
```

`dataset` 的行数和模型结构检查都针对当前 GSM8K/43 层工作流，并非任意数据集/任意 MoE 的通用检查器。其 token 长度来自离线 HF tokenizer；没有显式传 `enable_thinking`，也不会对 live vLLM 的架构专用渲染路径作验证，所以不能把这里的 token 计数直接视作实际服务请求的完全同口径计数。

`generation` 先对完整单个 Parquet 取原字节 SHA256，分配 `extra_info.index` 为稳定 ID，再检查加载期间字节没变；selection 是完整数据的行位置。结果必须是 `.jsonl`，每个完成记录 ID 都属于完整数据且与其 `extra_info.index` 相同，所有选中 ID 都有完成结果。它核对数据指纹、基本结果结构和可选路由引用；不调用 `validate_resume`，因此不比较模型路径、温度、thinking 等全部恢复条件，也不做答案评分。只读读取可能忽略无法解析的最后未换行残片，仍只检查合法完成部分。

`model` 要求 `pruning_manifest.json.status="complete"`、配置 `num_experts_per_layer=[256,256,256]+[top_k]*40`、索引 weight_map 非空且每个索引分片是模型目录内存在的文件。它不打开 safetensors 核验张量值、形状、索引所有键和实际参数一致性，更不证明可加载推理或准确率。任一异常打印 `<子命令> check failed` 并返回 1，成功返回 0。

### 2. 代码讲解

以下按源文件顺序覆盖全部 227 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**只读校验定位与统一断言（原文件 1—19 行）**

模块说明把检查结果限定在数据/结果/模型产物读取，不启动推理或证明数值正确。require 将失败转为 ValueError，主入口统一捕获并转成非零退出码；目前只导入标准库。

```python
#!/usr/bin/env python3
# 讲解：文件读取校验与实际 NPU 推理验证是不同验收项。
"""Validate the data, generated JSONL, and model used by the pruning README.

These checks read artifacts only. They neither start model inference nor prove
the numerical correctness of a pruned checkpoint.
"""

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path


# 讲解：把失败条件与清晰错误消息绑定。
def require(condition, message):
    if not condition:
        # 讲解：后面 main 会报告这个异常并 exit 1。
        raise ValueError(message)


```

**检查 GSM8K 两个完整 split 和离线模板长度（原文件 20—69 行）**

延迟加载 pandas/AutoTokenizer，要求正 token 预算。固定 train 7473/test 1319 行，逐条确认 prompt 为非空消息列表且 role/content 是字符串；用 HF apply_chat_template(tokenize=True,add_generation_prompt=True) 计数并统计最大值。tokenizer 由本地模型目录加载且信任自定义代码；没有显式 thinking 模板参数，不能据此证明 live 服务同样渲染。

```python
def check_dataset(args):
    import pandas as pd
    from transformers import AutoTokenizer

    data_dir = Path(args.data_dir).expanduser().resolve()
    require(args.max_prompt_tokens > 0, "--max-prompt-tokens must be positive")
    # 讲解：使用本地模型 tokenizer；这会按 trust_remote_code 加载其自定义实现。
    tokenizer = AutoTokenizer.from_pretrained(
        str(Path(args.model).expanduser().resolve()), trust_remote_code=True
    )
    statistics = []
    # 讲解：固定 GSM8K 标准行数，部分数据集在这里不会通过。
    for split, expected in (("train", 7473), ("test", 1319)):
        dataset_path = data_dir / (split + ".parquet")
        frame = pd.read_parquet(dataset_path)
        require(
            len(frame) == expected,
            "%s: expected %d rows, found %d" % (dataset_path, expected, len(frame)),
        )
        require("prompt" in frame.columns, "%s: missing prompt column" % dataset_path)
        max_tokens = 0
        # 讲解：遍历每个 prompt，不只抽样验证。
        for position, value in enumerate(frame["prompt"]):
            messages = value.tolist() if hasattr(value, "tolist") else value
            require(
                isinstance(messages, list) and bool(messages),
                "%s row %d: prompt must be a nonempty message list" % (split, position),
            )
            require(
                all(
                    isinstance(message, Mapping)
                    and isinstance(message.get("role"), str)
                    and bool(message["role"])
                    and isinstance(message.get("content"), str)
                    for message in messages
                ),
                "%s row %d: each message needs string role and content" % (split, position),
            )
            # 讲解：离线 HF 模板渲染；与架构专用 vLLM 编码路径可能有差异。
            encoded = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True
            )
            token_count = len(encoded)
            max_tokens = max(max_tokens, token_count)
            require(
                # 讲解：任一题超过预算即失败，而不是截断输入。
                token_count <= args.max_prompt_tokens,
                "%s row %d: %d prompt tokens exceed budget %d"
                % (split, position, token_count, args.max_prompt_tokens),
            )
        statistics.append(
            # 讲解：输出每个 split 实际行数和最大离线 token 长度。
            {"split": split, "rows": len(frame), "max_prompt_tokens": max_tokens}
        )
    print(json.dumps({"dataset_checks": "passed", "splits": statistics}, ensure_ascii=False))

```

**读完整输入指纹、选中位置和结果稳定 ID（原文件 70—113 行）**

generation 延迟导入共享 helper，要求结果扩展名 jsonl；完整单文件指纹应等于 sha256sum。读取原数据并从 extra_info.index 赋 ID，加载后再次核对指纹。selection 的行位置映射成 selected_ids；结果读取检查重复和单回答结构，再核对指纹、全数据成员以及 id/index 对应。

```python

def check_generation(args):
    import pandas as pd
    from main_generation_server import (
        assign_sample_ids,
        dataset_fingerprint,
        parse_selection,
        read_results,
        to_jsonable,
        validate_dataset_sha256,
    )

    dataset_path = Path(args.dataset).expanduser().resolve()
    results_path = Path(args.results).expanduser().resolve()
    require(results_path.suffix.lower() == ".jsonl", "--results must be a .jsonl file")
    # 讲解：哈希针对完整原 Parquet；不能用裁出的 selection 文件替代。
    expected_sha256 = dataset_fingerprint([dataset_path])
    # 讲解：stable id 来自原始 extra_info.index，不按结果行顺序重新编号。
    rows = assign_sample_ids(to_jsonable(pd.read_parquet(dataset_path).to_dict(orient="records")))
    total_rows = len(rows)
    dataset_ids = {row["id"] for row in rows}
    require(
        dataset_fingerprint([dataset_path]) == expected_sha256,
        "Dataset bytes changed during validation; retry with a stable dataset file",
    )
    selection = args.selection
    if selection is None or selection.strip() in ("null", "None"):
        selection = None
    # 讲解：把选择的行位置映射成稳定 ID 后再谈完成性。
    selected_ids = [rows[position]["id"] for position in parse_selection(selection, len(rows))]
    records = read_results(results_path)
    # read_results also rejects duplicate/invalid IDs and anything other than
    # exactly one nonempty string response per completed record.
    # 讲解：结果每条数据声明均须等于当前完整输入字节摘要。
    validate_dataset_sha256(records, expected_sha256)
    result_ids = {record["id"] for record in records}
    # 讲解：结果允许在 selection 外，但不允许在完整数据集外。
    outside = sorted(result_ids - dataset_ids)
    require(not outside, "Result IDs outside the complete dataset: %s" % outside[:20])
    for record in records:
        extra_info = record.get("extra_info")
        require(isinstance(extra_info, Mapping) and "index" in extra_info,
                "id=%s: checkpoint has no extra_info.index; keep legacy results unchanged and use a new output path"
                % record["id"])
        sample_index = extra_info["index"]
        # 讲解：旧位置 ID 若与 extra_info.index 不一致会拒绝，不自动改写原文件。
        require(type(sample_index) is int and sample_index >= 0 and sample_index == record["id"],
                "id=%s: checkpoint id differs from extra_info.index; keep legacy positional-ID results unchanged"
                % record["id"])
    missing = [sample_id for sample_id in selected_ids if sample_id not in result_ids]
```

**检查选中 ID 覆盖并可选验证所有路由产物（原文件 114—146 行）**

所有 selection 对应 ID 必须已在结果中，不要求结果恰好等于 selection。require-routes 时遍历整个结果文件的每个完成记录进行 gzip 字节/身份/几何校验。输出区分所选完成数、全部完成数、选择外完成数和已核验路由数量，并声明这里不评分。

```python
    require(
        # 讲解：缺少任何选中样本都会失败，错误列出缺失 ID。
        not missing,
        "%d selected samples have no completed result; first IDs: %s"
        % (len(missing), missing[:20]),
    )
    selected_set = set(selected_ids)
    checked_routes = 0
    if getattr(args, "require_routes", False):
        from main_generation_server import validate_routed_artifact

        # 讲解：注意遍历的是全部 records，而非 selected_set。
        for record in records:
            validate_routed_artifact(record, layers=args.layers, experts=args.experts,
                                     experts_per_token=args.experts_per_token,
                                     hash_layers=args.hash_layers)
            checked_routes += 1
    print(
        json.dumps(
            {
                "generation_checks": "passed",
                "dataset_rows": total_rows,
                "selected_rows": len(selected_ids),
                # 讲解：selected_completed 只有全通过才等于 selected_rows。
                "selected_completed": len(selected_ids),
                "total_completed_records": len(records),
                # 讲解：同一完整数据集的 selection 外记录保留且单独计数。
                "completed_outside_selection": len(result_ids - selected_set),
                "dataset_sha256": expected_sha256,
                "validated_route_artifacts": checked_routes,
                # 讲解：通过表示完成性/身份/路由结构条件满足，不等于准确率达标。
                "scope": "generation completeness, dataset identity and optional native route artifacts; no accuracy scoring",
            },
            ensure_ascii=False,
        )
    )


```

**检查裁剪模型清单、层专家布局和分片存在性（原文件 147—191 行）**

read_json 要求对象结构。model 只允许 top-k 6..256，并固定前三层 256、后四十层 top-k；manifest 必须 complete。索引 weight_map 必须非空，所有 shard 名必须是非空字符串，解析后的分片路径要在模型根目录内部且为存在文件。只核验索引引用文件，不加载其内容。

```python
def read_json(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), "%s: expected a JSON object" % path)
    return value


def check_model(args):
    root = Path(args.model).expanduser().resolve()
    # 讲解：最小 TopK 为 6，与当前路由每 token 6 专家相容。
    require(6 <= args.top_k <= 256, "--top-k must be between 6 and 256")
    manifest = read_json(root / "pruning_manifest.json")
    config = read_json(root / "config.json")
    index = read_json(root / "model.safetensors.index.json")
    # 讲解：43 层中前三 hash 层保留全专家，后 40 层按 TopK。
    expected = [256] * 3 + [args.top_k] * 40
    require(manifest.get("status") == "complete", "Pruning manifest status is not complete")
    require(
        config.get("num_experts_per_layer") == expected,
        "config.num_experts_per_layer must equal 3 layers of 256 and 40 layers of %d"
        % args.top_k,
    )
    # 讲解：不允许没有任何权重映射的空索引蒙混通过。
    weight_map = index.get("weight_map")
    require(isinstance(weight_map, dict) and bool(weight_map), "Weight index has no nonempty weight_map")
    require(
        all(isinstance(value, str) and bool(value) for value in weight_map.values()),
        "weight_map entries must name shard files",
    )
    shard_names = sorted(set(weight_map.values()))
    for name in shard_names:
        shard = (root / name).resolve()
        # 讲解：绝对化后检查目录边界，避免索引引用模型目录之外。
        require(root in shard.parents, "Weight shard path is outside the model directory: %s" % name)
        # 讲解：存在性通过不代表 safetensors 结构和数值正确。
        require(shard.is_file(), "Missing weight shard: %s" % shard)
    print(
        json.dumps(
            {
                "model_structure_checks": "passed",
                "model": str(root),
                "top_k": args.top_k,
                "num_experts_per_layer": expected,
                "weight_shards": len(shard_names),
                # 讲解：输出明确限定为 manifest/config/shard presence。
                "scope": "manifest, configuration, and shard presence only",
            },
            ensure_ascii=False,
        )
    )


```

**三个必选子命令、参数默认值和退出状态（原文件 192—227 行）**

argparse 为 dataset/generation/model 分别绑定检查函数；generation 的几何默认 43/256/6/3、model 的默认 TopK16。主函数解析后运行 args.check，异常统一输出到 stderr 并返回 1；成功 0，直接执行时用 SystemExit 把返回值转换为进程退出状态。

```python
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # 讲解：必须选择一个子命令，不存在默认全检查。
    commands = parser.add_subparsers(dest="command", required=True)
    dataset = commands.add_parser("dataset", help="Check full train/test splits and actual prompt token lengths")
    dataset.add_argument("--data-dir", required=True)
    dataset.add_argument("--model", required=True, help="Local source-model/tokenizer directory")
    dataset.add_argument("--max-prompt-tokens", type=int, default=512)
    dataset.set_defaults(check=check_dataset)

    generation = commands.add_parser("generation", help="Check selected-ID completion and full-dataset SHA256")
    generation.add_argument("--dataset", required=True, help="Complete original Parquet, before selection")
    generation.add_argument("--results", required=True, help="Incremental .jsonl result file")
    # 讲解：selection 参数遵循共享 Python 行位置语义。
    generation.add_argument("--selection", default=None, help="Python row positions or slice; negative indices supported; null/default selects all")
    # 讲解：路由核验是显式选项，普通生成完成性检查不会自动打开产物。
    generation.add_argument("--require-routes", action="store_true", help="Validate every committed record's native HTTP route artifact")
    generation.add_argument("--layers", type=int, default=43)
    generation.add_argument("--experts", type=int, default=256)
    generation.add_argument("--experts-per-token", type=int, default=6)
    generation.add_argument("--hash-layers", type=int, default=3)
    generation.set_defaults(check=check_generation)

    model = commands.add_parser("model", help="Check the 43-layer pruned-model layout and indexed shard presence")
    model.add_argument("--model", required=True)
    # 讲解：模型检查默认 Top16；检查其他产物要同步调整。
    model.add_argument("--top-k", type=int, default=16)
    model.set_defaults(check=check_model)

    args = parser.parse_args()
    try:
        args.check(args)
    # 讲解：格式错误、缺文件、身份冲突等都变为清晰失败退出。
    except Exception as exc:
        print("%s check failed: %s" % (args.command, exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # 讲解：进程返回码可由 set -e 的阶段脚本用于中止后续步骤。
    raise SystemExit(main())
```


## 5. merge_topk_logs.py

把已提交的原生 HTTP 路由采集 JSONL 所引用的专家数组汇总为可追溯的频次文件。历史文件名中的 logs 不代表扫描 rank TXT：当前实现只处理被选中、已提交、验证通过的请求工件，每个样本 ID 只计一次。

来源：[merge_topk_logs.py](merge_topk_logs.py)；234 行；SHA256 `a5433607a5730a3353d43724a8ae0979cdcc0561ce526996fadad40552a9a07d`。

### 1. 用法

依赖 Python、NumPy、pandas 与 Parquet 引擎；从同目录导入 main_generation_server 中的 ID、恢复和路由校验函数。开始汇总前应让对应生成进程结束写入，完整原始 Parquet、JSONL 及其引用的路由工件都必须保留。`--results`、`--dataset`、`--output` 必填；输出目录必须不存在。默认几何为 43 层、256 专家、每 token 6 专家、前 3 层为 hash 层。

```bash
# 以下命令在 small_for_large 目录执行；把路径替换为本次真实运行目录。
RUN=/path/to/pruning-run
# 全量统计：null 表示完整 train.parquet 的所有行位置。
python3 util/merge_topk_logs.py \
  --results "$RUN/train_responses.jsonl" \
  --dataset "$RUN/data/train.parquet" \
  --output "$RUN/frequencies_full_new" \
  --selection null

# 只汇总第 0 至 127 行；末端 128 不包含在切片内。
# 每个被选行先映射成 extra_info.index，要求这些 ID 都已提交。
python3 util/merge_topk_logs.py \
  --results "$RUN/train_responses.jsonl" \
  --dataset "$RUN/data/train.parquet" \
  --output "$RUN/frequencies_first128_new" --selection '0:128' \
  --layers 43 --experts 256 --experts-per-token 6 --hash-layers 3

# 指定不连续行位置，允许 Python 负索引；这不是直接指定样本 ID。
python3 util/merge_topk_logs.py \
  --results "$RUN/train_responses.jsonl" \
  --dataset "$RUN/data/train.parquet" \
  --output "$RUN/frequencies_subset_new" --selection '[0, 7, -1]'
```

输出 `expert_frequencies.json` 和最后发布的 `frequency_manifest.json`。每层同时记录 prefill、decode、total、原始专家频次排序及 Top8/16/32 覆盖率；覆盖率分母是该层被观测的专家选择次数，不是样本数或准确率。单请求的路由形状严格为 `(P+G-1,L,K)`，prefill 计 P 行，decode 计 G−1 行，最后一个生成 token 没有后续 forward 对应的路由行。前 3 层仍统计，但后续裁剪会保留这些 hash 层的全部专家。

### 2. 代码讲解

以下按源文件顺序覆盖全部 234 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**模块契约、断言与原子 JSON 写入（原文件 1—42 行）**

声明频次和发布清单的 schema；SHA256 用于核对文件字节身份。JSON 先以独占创建方式写到 .tmp，flush/fsync 后替换目标，避免把写到一半的内容当作完成产物。

```python
#!/usr/bin/env python3
"""Count native vLLM routed-expert artifacts referenced by committed JSONL.

The historical filename is retained. No rank TXT logs, warmup directories or
unreferenced response files are read; each selected extra_info.index counts once.
"""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path


# 讲解：频次正文与发布清单使用不同 schema，后续重建脚本会同时验证。
FREQUENCY_SCHEMA = "native-routed-expert-frequencies-v1"
MANIFEST_SCHEMA = "native-routed-expert-frequency-manifest-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


# 讲解：分块计算文件摘要，避免一次把完整结果或数据文件读入内存。
def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    # 讲解：临时文件独占创建；残留同名 .tmp 会报错，不能静默覆盖。
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    # 讲解：同目录 replace 在最终路径上发布完整 JSON。
    temporary.replace(path)

```

**逐请求拆分 prefill 与 decode 专家观测（原文件 43—70 行）**

路由数组的每个元素都是一个逻辑专家 ID。先约束 token 数、维度、整型和范围，再分别对前 P 行及剩余 G−1 行做 bincount；每层的观测总数必须满足 token 行数乘每 token 专家数。

```python

def count_routes(routes, prompt_tokens, completion_tokens, layers, experts, experts_per_token):
    """Return prefill/decode counts for an array with exact P+G-1 row coverage."""
    import numpy as np

    # 讲解：bool 虽是 Python int 子类，也不允许充当 token 数。
    require(isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool)
            and prompt_tokens > 0, "prompt_tokens must be a positive integer")
    require(isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool)
            and completion_tokens > 0, "completion_tokens must be a positive integer")
    # 讲解：精确要求 P+G−1 行；不能靠补零或裁切修复不匹配。
    require(routes.shape == (prompt_tokens + completion_tokens - 1, layers, experts_per_token),
            "Routed-expert shape does not equal (P+G-1, layers, experts_per_token)")
    require(np.issubdtype(routes.dtype, np.integer), "Routed experts must have an integer dtype")
    require(routes.size > 0 and int(routes.min()) >= 0 and int(routes.max()) < experts,
            "Routed-expert ID is outside the configured logical expert range")
    # 讲解：每个 phase 对应一个 layers×experts 的 int64 计数矩阵。
    counts = {phase: np.zeros((layers, experts), dtype=np.int64)
              for phase in ("prefill", "decode", "total")}
    for layer in range(layers):
        # 讲解：把同层的 token×TopK 选择展平后，按原始专家 ID 统计。
        counts["prefill"][layer] = np.bincount(
            routes[:prompt_tokens, layer].reshape(-1).astype(np.int64), minlength=experts)
        # 讲解：切片从 P 开始，因此 decode 总行数是 G−1。
        counts["decode"][layer] = np.bincount(
            routes[prompt_tokens:, layer].reshape(-1).astype(np.int64), minlength=experts)
    counts["total"] = counts["prefill"] + counts["decode"]
    # 讲解：守恒检查可发现形状或统计口径不一致。
    require(bool((counts["prefill"].sum(axis=1) == prompt_tokens * experts_per_token).all()),
            "Prefill expert-observation conservation failed")
    require(bool((counts["decode"].sum(axis=1) == (completion_tokens - 1) * experts_per_token).all()),
            "Decode expert-observation conservation failed")
    return counts

```

**按已提交样本 ID 校验并汇总路由工件（原文件 71—109 行）**

拒绝重复 ID、混合模型路径和混合采样参数。validate_routed_artifact 对 JSONL 引用的路由工件做实际验证，再累加每请求观测；没有被 JSONL 引用的目录内容不会进入统计。

```python

def summarize_records(records, *, layers=43, experts=256, experts_per_token=6, hash_layers=3):
    """Count each sample once and reject absent/tampered response artifacts."""
    import numpy as np
    from main_generation_server import validate_routed_artifact

    require(layers > 0 and experts > 0 and 0 < experts_per_token <= experts,
            "Invalid layer/expert dimensions")
    require(0 <= hash_layers < layers, "hash_layers must be in 0..layers-1")
    require(bool(records), "No committed selected samples to summarize")
    # 讲解：seen 保证一个已提交 ID 只能贡献一次。
    seen = set()
    counts = {phase: np.zeros((layers, experts), dtype=np.int64)
              for phase in ("prefill", "decode", "total")}
    prompt_tokens = completion_tokens = 0
    sources = []
    model_path = sampling = None
    for record in records:
        sample_id = record["id"]
        require(sample_id not in seen, f"Duplicate committed sample ID: {sample_id}")
        seen.add(sample_id)
        # 讲解：要求原生采集时写入的模型与采样元信息。
        metadata = record.get("_generation")
        require(isinstance(metadata, dict) and isinstance(metadata.get("model_path"), str)
                and bool(metadata["model_path"]) and isinstance(metadata.get("sampling"), dict),
                f"id={sample_id}: native collection requires model/sampling metadata")
        if model_path is None:
            model_path, sampling = metadata["model_path"], metadata["sampling"]
        # 讲解：同一次频次汇总必须来自相同模型与相同 sampling。
        require(metadata["model_path"] == model_path and metadata["sampling"] == sampling,
                f"id={sample_id}: mixed model paths or sampling parameters")
        # 讲解：路由校验函数返回数组，而不只检查文件名是否存在。
        routes = validate_routed_artifact(record, layers=layers, experts=experts,
                                         experts_per_token=experts_per_token, hash_layers=hash_layers)
        artifact = record["routed_experts_artifact"]
        p, g = artifact["prompt_tokens"], artifact["completion_tokens"]
        # 讲解：计数按该请求自己的 P/G 拆分，再加入全局矩阵。
        counted = count_routes(routes, p, g, layers, experts, experts_per_token)
        for phase in counts:
            counts[phase] += counted[phase]
        prompt_tokens += p
        completion_tokens += g
        # 讲解：把每份源工件引用写入 provenance，供重建时回放核对。
        sources.append({"id": sample_id, **artifact})
    layer_records = {}
```

**生成每层频次、排名与覆盖率（原文件 110—136 行）**

排名按次数降序、原始专家 ID 升序稳定打破平局；保留频次向量的索引含义，不把数组轴改为排名轴。TopN 覆盖率是前 N 名专家的次数和除以全层专家观测数。

```python
    for layer in range(layers):
        total = counts["total"][layer]
        # 讲解：同频时优先小专家 ID；ranking 保存的是原始 ID。
        ranking = sorted(range(experts), key=lambda expert: (-int(total[expert]), expert))
        observations = int(total.sum())
        layer_records[str(layer)] = {
            "prefill": counts["prefill"][layer].tolist(),
            "decode": counts["decode"][layer].tolist(),
            "total": total.tolist(),
            "observed_distinct_experts": int((total > 0).sum()),
            "expert_observations": observations,
            # 讲解：hash_layer_unchanged 是裁剪策略标识，不是忽略这些层的统计。
            "hash_layer_unchanged": layer < hash_layers,
            "frequency_ranking_original_expert_ids": ranking,
            "coverage_by_top_n": {
                # 讲解：覆盖率衡量采样到的路由频次覆盖，不能当作能力或准确率。
                str(n): sum(int(total[expert]) for expert in ranking[:n]) / observations
                for n in (8, 16, 32) if n <= experts
            },
        }
    return {
        "model_path": model_path, "sampling": sampling,
        "sample_count": len(records), "selected_ids": [record["id"] for record in records],
        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
        "routed_prefill_rows": prompt_tokens,
        # 讲解：总 decode 路由行数等于生成 token 总数减样本数。
        "routed_decode_rows": completion_tokens - len(records),
        "layers": layer_records,
    }, sources


```

**读取完整数据、解析 selection 并固定输入快照（原文件 137—174 行）**

selection 先选择完整 Parquet 的 Python 行位置，再通过 extra_info.index 对应到提交 ID。检查结果内 ID、数据摘要与恢复契约；所有选中 ID 必须已有结果。汇总前后重新计算数据和结果摘要，若生成仍改写结果则不发布频次。

```python
def summarize_checkpoint(results, dataset, output, selection=None, *, layers=43, experts=256,
                         experts_per_token=6, hash_layers=3):
    import pandas as pd
    from main_generation_server import (
        assign_sample_ids, dataset_fingerprint, parse_selection, read_results,
        to_jsonable, validate_dataset_sha256, validate_resume,
    )

    results, dataset, output = [Path(path).expanduser().resolve() for path in (results, dataset, output)]
    # 讲解：只接受已提交 .jsonl；输出目录必须是本次新路径。
    require(results.suffix.lower() == ".jsonl", "--results must be a committed .jsonl checkpoint")
    require(not output.exists(), f"Output directory must not already exist: {output}")
    # 讲解：摘要针对完整原始数据文件，不能换成切片另存的新文件。
    dataset_sha256 = dataset_fingerprint([dataset])
    dataset_frame = pd.read_parquet(dataset)
    dataset_rows = len(dataset_frame)
    # 讲解：数据行被规范化并赋予 extra_info.index 对应的 ID。
    dataset_records = assign_sample_ids(to_jsonable(dataset_frame.to_dict(orient="records")))
    dataset_by_id = {row["id"]: row for row in dataset_records}
    results_sha256 = file_hash(results)
    records = read_results(results)
    validate_dataset_sha256(records, dataset_sha256)
    require(all(record["id"] in dataset_by_id for record in records),
            "Checkpoint contains sample IDs outside the complete dataset")
    if selection is None or (isinstance(selection, str) and selection.strip() in ("null", "None")):
        selection = None
    # 讲解：行位置和样本 ID 分开处理，负索引含义来自 parse_selection。
    selected = [dataset_records[position]["id"]
                for position in parse_selection(selection, dataset_rows)]
    require(bool(selected), "An empty selection cannot produce pruning frequencies")
    by_id = {record["id"]: record for record in records}
    missing = [sample_id for sample_id in selected if sample_id not in by_id]
    # 讲解：任一选中 ID 未提交，整个汇总失败，避免把缺样本当零次路由。
    require(not missing, f"Selected samples are not all committed; missing IDs: {missing[:20]}")
    summary, sources = summarize_records([by_id[sample_id] for sample_id in selected], layers=layers,
                                        experts=experts, experts_per_token=experts_per_token,
                                        hash_layers=hash_layers)
    # 讲解：兼容历史未显式写 thinking 的记录，但仍核对其余恢复身份。
    validate_resume(records, dataset_by_id, summary["model_path"], summary["sampling"],
                    dataset_sha256=dataset_sha256, require_explicit_thinking=False)
    require(dataset_fingerprint([dataset]) == dataset_sha256,
            "Dataset changed while summarizing; no frequencies published")
    # 讲解：结果文件写入中发生变化会失败，不把跨快照混合统计发布。
    require(file_hash(results) == results_sha256,
            "Checkpoint changed while summarizing; stop generation before summarizing")
```

**构建频次正文并最后发布追溯清单（原文件 175—207 行）**

正文记录完整来源路径、字节摘要、selection、几何与层统计；清单额外列出每个路由工件。先写频次，计算其摘要，最后写清单，因此重建脚本可将清单视为完成发布记录。

```python
    created = datetime.datetime.now(datetime.timezone.utc).isoformat()
    # 讲解：数组第二轴直接对应原始模型层 0..L−1。
    dimensions = {"num_hidden_layers": layers, "original_experts": experts,
                  "experts_per_token": experts_per_token, "num_hash_layers": hash_layers,
                  "moe_layer_ids": list(range(layers))}
    statistics = {
        "schema": FREQUENCY_SCHEMA, "status": "complete", "created_utc": created,
        "method": "vllm-native-http-routed-experts", "dataset_sha256": dataset_sha256,
        "dataset": str(dataset), "dataset_rows": dataset_rows,
        "results": str(results), "results_sha256": results_sha256,
        "selection": selection, **dimensions, **summary,
        # 讲解：明确 P 行 prefill、G−1 行 decode 的统计口径。
        "counting_policy": "Count each selected committed sample ID once, with P prefill rows and G-1 decode rows. The last generated token has no subsequent routed row.",
        "layer_mapping": "Array axis 1 maps to original model layer IDs 0..L-1; every declared DeepSeek-V4 layer must be an MoE layer.",
    }
    manifest = {
        "schema": MANIFEST_SCHEMA, "status": "complete", "created_utc": created,
        "method": statistics["method"], "dataset_sha256": dataset_sha256,
        "results": str(results), "results_sha256": results_sha256,
        "output": str(output), "selection": selection,
        "selected_ids": selected, "sample_count": len(selected), **dimensions,
        "prompt_tokens": summary["prompt_tokens"], "completion_tokens": summary["completion_tokens"],
        "routed_prefill_rows": summary["routed_prefill_rows"],
        "routed_decode_rows": summary["routed_decode_rows"],
        "sources": sources,
        # 讲解：这里只计 selected committed ID；warmup 或 rank TXT 不参与。
        "deduplication": "Dataset extra_info.index values must be unique. Selection uses Python row positions, then maps them to extra_info.index IDs; each selected committed ID is counted once. Unreferenced response files are ignored.",
        "warmup_policy": "Only request response artifacts referenced by committed JSONL contribute; engine startup, warmup and rank TXT files are not scanned.",
    }
    # 讲解：exist_ok=False 避免覆盖已有频次目录。
    output.mkdir(parents=True, exist_ok=False)
    frequencies_path = output / "expert_frequencies.json"
    write_json(frequencies_path, statistics)
    # 讲解：发布清单绑定最终频次 JSON 的真实字节摘要。
    manifest["frequencies"] = {"path": str(frequencies_path), "sha256": file_hash(frequencies_path)}
    write_json(output / "frequency_manifest.json", manifest)
    return manifest

```

**命令行入口与错误报告（原文件 208—234 行）**

CLI 默认几何对应当前 DeepSeek-V4-Flash 流程。常见输入和工件错误转为 exit 2；成功打印状态、输出目录、样本数以及频次和清单位置。

```python

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, help="Committed native-capture JSONL")
    parser.add_argument("--dataset", required=True, help="Complete original Parquet before selection")
    parser.add_argument("--output", required=True, help="New frequency directory; must not exist")
    # 讲解：selection 为行位置或切片，null/None 选择全部。
    parser.add_argument("--selection", default=None, help="Python row positions or slice; negative indices supported; null selects all")
    parser.add_argument("--layers", type=int, default=43)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--experts-per-token", type=int, default=6)
    parser.add_argument("--hash-layers", type=int, default=3)
    args = parser.parse_args()
    try:
        # 讲解：真正的数据读取、回放与发布都集中在 summarize_checkpoint。
        manifest = summarize_checkpoint(args.results, args.dataset, args.output, args.selection,
                                        layers=args.layers, experts=args.experts,
                                        experts_per_token=args.experts_per_token, hash_layers=args.hash_layers)
    except (ValueError, IndexError, OSError, KeyError) as error:
        # 讲解：失败时不打印 success；错误信息写到 argparse 的错误通道。
        parser.exit(2, f"Native routed-expert summary failed: {error}\n")
    # 讲解：成功摘要便于脚本或人工定位两个输出 JSON。
    print(json.dumps({"status": manifest["status"], "output": manifest["output"],
                      "sample_count": manifest["sample_count"],
                      "frequencies": manifest["frequencies"],
                      "manifest": str(Path(manifest["output"]) / "frequency_manifest.json")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
```


## 6. rebuild_model.py

从经校验的原生路由频次重建 DeepSeek-V4 safetensors 模型。前若干 hash 层完整保留；其余层按累计 total 频次取 TopK，并一致重排专家权重、gate.weight 与 gate.bias。MTP 参数和相关原始配置保持原样。

来源：[rebuild_model.py](rebuild_model.py)；416 行；SHA256 `9d41cedb4ce193e1287c66c673b8af938cc4bbd4137068f7c84887b0cff492da`。

### 1. 用法

依赖 PyTorch、safetensors、pandas、NumPy 和 Parquet 引擎，以及同目录的采集/汇总辅助函数。输入模型必须提供 config.json 和 model.safetensors.index.json；源专家 tensor 命名只接受 `layers.<layer>.ffn.experts.<id>.w1/w2/w3.weight` 这类显式格式。默认 `--top-k 16 --layers 43 --experts 256 --hash-layers 3`；TopK 至少为模型 num_experts_per_tok。`--workers 8` 是保留的兼容参数，当前写 shard 仍按循环串行执行。

```bash
# 独立逻辑自测：不读取大模型，不启动 NPU。
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 util/rebuild_model.py --self-test

# 从完整来源链仍可访问的频次文件重建 Top16，目标须为全新或空目录。
SOURCE_MODEL=/path/to/source-bf16-model
RUN=/path/to/pruning-run
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 util/rebuild_model.py \
  --model "$SOURCE_MODEL" \
  --frequencies "$RUN/frequencies_full_new/expert_frequencies.json" \
  --output "$RUN/model-top16-new" --top-k 16 --workers 8

# 保留每个 learned MoE 层 32 个专家，hash 层仍保留全部 256 个。
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 util/rebuild_model.py \
  --model "$SOURCE_MODEL" \
  --frequencies "$RUN/frequencies_full_new/expert_frequencies.json" \
  --output "$RUN/model-top32-new" --top-k 32 \
  --layers 43 --experts 256 --hash-layers 3

# 重建后独立核对结构；这不等价于已经完成 NPU 部署或准确率测试。
python3 util/check_pruning_artifacts.py model \
  --model "$RUN/model-top16-new" --top-k 16
```

频次文件不能单独搬走后脱离来源使用：同目录必须有 `frequency_manifest.json`，其记录的完整 Parquet、提交 JSONL 和引用路由工件仍须存在且摘要/内容一致。输出包括重写的 shards、config、索引、复制的非权重配套文件和 `pruning_manifest.json`。manifest 先为 building，写完全部 shard、索引、配置后才改为 complete；失败留下的非空目录不能直接续写，应保留排查并另选新目录。频次降序选中 TopK 后，按原始 ID 升序映射为新 ID 0..K−1；例如原始 ID `[2, 9, 13]` 对应新 `[0, 1, 2]`，gate 权重和 bias 取同样的行顺序。该路径面向普通解码；MTP 未校准、未裁剪，不能据此声称已支持 MTP speculative decoding。

### 2. 代码讲解

以下按源文件顺序覆盖全部 416 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**支持的权重键与通用读写函数（原文件 1—52 行）**

正则严格识别主模型专家的 w1/w2/w3 权重，并单独允许 MTP 专家权重原样通过。JSON 采用临时文件替换；摘要用于绑定频次、源配置和索引字节。

```python
#!/usr/bin/env python3
"""Rebuild a DeepSeek-V4 checkpoint from validated native routed-expert frequencies."""

import argparse
import collections
import datetime
import gc
import hashlib
import json
import re
import shutil
from pathlib import Path


# 讲解：只匹配完整受支持专家键，避免误裁其他张量。
EXPERT_RE = re.compile(
    r"(?P<prefix>.*layers\.(?P<layer>\d+)\.ffn\.experts\.)"
    r"(?P<expert>\d+)(?P<suffix>\.(?:w1|w2|w3)\.weight)\Z"
)
# 讲解：MTP 专家有独立识别规则，后续不重编号。
MTP_EXPERT_RE = re.compile(r"mtp\.\d+\.ffn\.experts\.\d+\.(?:w1|w2|w3)\.weight\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, data):
    path = Path(path)
    # 讲解：以独占模式写 .tmp，发布前目标 JSON 不暴露半截内容。
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=True)
        handle.write("\n")
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


```

**验证频次正文、清单与样本覆盖（原文件 53—91 行）**

要求原生频次 schema、complete 状态和最后发布的清单，核对清单绑定的路径/摘要、模型几何、样本 ID 的类型唯一性与数量。rank TXT 或手工拼装的不完整频次不符合输入契约。

```python
def load_frequencies(path, layers, experts, hash_layers, experts_per_token, model_path=None):
    """Validate the native summary and its final publication manifest."""
    path = Path(path).expanduser().resolve()
    require(path.is_file(), f"Missing native expert frequencies: {path}")
    original_hash = file_hash(path)
    data = read_json(path)
    # 讲解：仅接受 native-routed-expert-frequencies-v1，而非旧 rank TXT。
    require(data.get("schema") == "native-routed-expert-frequencies-v1",
            "Only native routed-expert frequency JSON is accepted; rank TXT logs are unsupported")
    require(data.get("status") == "complete", "Frequency summary is not complete")
    manifest_path = path.parent / "frequency_manifest.json"
    require(manifest_path.is_file(), "Missing final frequency_manifest.json publication record")
    original_manifest_hash = file_hash(manifest_path)
    manifest = read_json(manifest_path)
    require(manifest.get("schema") == "native-routed-expert-frequency-manifest-v1"
            and manifest.get("status") == "complete", "Invalid/incomplete frequency manifest")
    reference = manifest.get("frequencies", {})
    # 讲解：清单中记载的 SHA256 必须等于当前频次字节。
    require(reference.get("sha256") == original_hash, "Frequency JSON SHA256 differs from its manifest")
    require(Path(reference.get("path", "")).expanduser().resolve() == path,
            "Frequency manifest references a different frequency file")
    # 讲解：层数、原始专家数、hash 层数、TopK 路由宽度必须完全一致。
    for key, expected in (("num_hidden_layers", layers), ("original_experts", experts),
                          ("num_hash_layers", hash_layers), ("experts_per_token", experts_per_token),
                          ("moe_layer_ids", list(range(layers)))):
        require(data.get(key) == expected and manifest.get(key) == expected,
                f"Frequency dimensions do not match source model: {key}")
    # 讲解：selected_ids 要求非空、唯一、非负整数；bool 不能充当 ID。
    ids = data.get("selected_ids")
    require(isinstance(ids, list) and bool(ids)
            and all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in ids)
            and len(ids) == len(set(ids)), "Frequency selected IDs must be unique nonnegative integers")
    require(data.get("sample_count") == len(ids) and manifest.get("selected_ids") == ids
            and manifest.get("sample_count") == len(ids), "Frequency sample-ID coverage mismatch")
    dataset_sha = data.get("dataset_sha256")
    require(isinstance(dataset_sha, str) and len(dataset_sha) == 64
            and all(char in "0123456789abcdef" for char in dataset_sha), "Missing dataset SHA256")
    for key in ("dataset_sha256", "results", "results_sha256", "selection", "prompt_tokens",
                "completion_tokens", "routed_prefill_rows", "routed_decode_rows"):
        require(data.get(key) == manifest.get(key), f"Frequency/manifest provenance mismatch: {key}")
    # 讲解：每个被选样本必须在 sources 中准确出现一次。
    sources = manifest.get("sources")
    require(isinstance(sources, list) and [item.get("id") for item in sources] == ids,
            "Frequency manifest does not identify each selected response artifact once")
```

**回放原始采集来源，阻止频次孤立编辑（原文件 92—129 行）**

重新打开原始 Parquet 与提交 JSONL，按 selection 还原 ID 顺序，核对 JSONL 的恢复元数据和每条路由引用，再用 summarize_records 重算频次。正文必须与重新统计逐项一致，且来源模型路径等于本次被裁剪模型。

```python
    # Provenance must still refer to the exact immutable source bytes. A
    # standalone JSON edit cannot silently replace the collected responses.
    import pandas as pd
    from main_generation_server import (
        assign_sample_ids, dataset_fingerprint, parse_selection, read_results,
        to_jsonable, validate_dataset_sha256, validate_resume,
    )
    from merge_topk_logs import summarize_records
    dataset_path, results_path = Path(data.get("dataset", "")), Path(data.get("results", ""))
    # 讲解：频次目录本身不足以重建；原始数据和结果仍须可访问。
    require(dataset_path.is_file() and results_path.is_file(), "Frequency source dataset/checkpoint is missing")
    require(dataset_fingerprint([dataset_path]) == dataset_sha, "Frequency dataset SHA256 no longer matches")
    require(file_hash(results_path) == data.get("results_sha256"), "Frequency checkpoint SHA256 no longer matches")
    dataset_rows = assign_sample_ids(to_jsonable(pd.read_parquet(dataset_path).to_dict(orient="records")))
    dataset_by_id = {row["id"]: row for row in dataset_rows}
    # 讲解：从完整数据的行位置映射回 extra_info.index。
    expected_ids = [dataset_rows[position]["id"]
                    for position in parse_selection(data.get("selection"), len(dataset_rows))]
    require(ids == expected_ids,
            "Frequency selected IDs do not match dataset extra_info.index values in selection order")
    committed = read_results(results_path)
    validate_dataset_sha256(committed, dataset_sha)
    validate_resume(committed, dataset_by_id, data.get("model_path"), data.get("sampling"),
                    dataset_sha256=dataset_sha, require_explicit_thinking=False)
    by_id = {record["id"]: record for record in committed}
    for source in sources:
        require(source["id"] in by_id, "Frequency source sample is absent from the committed checkpoint")
        record = by_id[source["id"]]
        # 讲解：清单中的工件引用必须与 JSONL 中保存的引用完全相等。
        require({key: value for key, value in source.items() if key != "id"}
                == record.get("routed_experts_artifact"), "Frequency source differs from committed artifact reference")
    # 讲解：从路由数组重新统计，而非只相信 frequencies.json 内的数字。
    replayed, _ = summarize_records([by_id[sample_id] for sample_id in ids], layers=layers,
                                    experts=experts, experts_per_token=experts_per_token,
                                    hash_layers=hash_layers)
    for key in ("model_path", "sampling", "sample_count", "selected_ids", "prompt_tokens",
                "completion_tokens", "routed_prefill_rows", "routed_decode_rows", "layers"):
        require(data.get(key) == replayed[key], f"Frequency JSON differs from replayed response artifacts: {key}")
    # 讲解：校准模型路径与本次 source 模型路径不同则拒绝裁剪。
    if model_path is not None:
        require(isinstance(data.get("model_path"), str)
                and Path(data["model_path"]).expanduser().resolve() == Path(model_path).resolve(),
                "Frequency collection model path differs from the checkpoint being pruned")
```

**核对 token/专家守恒并再次固定来源快照（原文件 130—171 行）**

检查每层 prefill、decode、total 向量长度与非负整数计数，逐专家验证 total=prefill+decode，每层观测数匹配 P×K 和 (G−样本数)×K。末尾重新验证所有摘要，返回可写进裁剪 manifest 的来源摘要。

```python
    require(isinstance(data.get("sampling"), dict), "Missing frequency sampling metadata")
    p, g = data.get("prompt_tokens"), data.get("completion_tokens")
    require(isinstance(p, int) and not isinstance(p, bool) and p >= len(ids)
            and isinstance(g, int) and not isinstance(g, bool) and g >= len(ids),
            "Invalid aggregate prompt/completion token counts")
    # 讲解：最后生成 token 没有后续路由，因此汇总 decode 行数为 G−N。
    require(data.get("routed_prefill_rows") == p and data.get("routed_decode_rows") == g - len(ids),
            "Invalid aggregate P/G routed-row accounting")
    layer_records = data.get("layers")
    require(isinstance(layer_records, dict) and set(layer_records) == {str(layer) for layer in range(layers)},
            "Incomplete frequency layer coverage")
    for layer in range(layers):
        record = layer_records[str(layer)]
        for phase in ("prefill", "decode", "total"):
            values = record.get(phase)
            require(isinstance(values, list) and len(values) == experts
                    and all(isinstance(value, int) and not isinstance(value, bool) and value >= 0
                            for value in values), f"Layer {layer}: invalid {phase} counts")
        # 讲解：逐专家求和一致，防止阶段计数与 total 脱节。
        require(all(total == prefill + decode for total, prefill, decode in
                    zip(record["total"], record["prefill"], record["decode"])),
                f"Layer {layer}: total counts differ from prefill+decode")
        require(sum(record["prefill"]) == p * experts_per_token
                and sum(record["decode"]) == (g - len(ids)) * experts_per_token,
                f"Layer {layer}: token/expert-observation conservation failed")
        # 讲解：hash 层标识必须与层号和 hash_layers 一致。
        require(record.get("hash_layer_unchanged") == (layer < hash_layers),
                f"Layer {layer}: incorrect hash-layer policy")
    # 讲解：回放期间输入被改动会失败，不产生混合快照计划。
    require(file_hash(path) == original_hash, "Frequency JSON changed while being loaded")
    require(file_hash(manifest_path) == original_manifest_hash,
            "Frequency manifest changed while being loaded")
    require(dataset_fingerprint([dataset_path]) == dataset_sha,
            "Frequency dataset changed while replaying source artifacts")
    require(file_hash(results_path) == data.get("results_sha256"),
            "Frequency checkpoint changed while replaying source artifacts")
    return data, {"path": str(path), "sha256": original_hash,
                  "manifest_path": str(manifest_path), "manifest_sha256": original_manifest_hash,
                  "dataset_sha256": dataset_sha, "results": data["results"],
                  "results_sha256": data["results_sha256"], "selection": data["selection"],
                  "selected_ids": ids, "sample_count": len(ids),
                  "counting_policy": data.get("counting_policy"),
                  "prompt_tokens": p, "completion_tokens": g,
                  "routed_prefill_rows": p, "routed_decode_rows": g - len(ids)}


```

**确定 TopK 与校验原始专家/gate 完整性（原文件 172—213 行）**

选择规则先次数降序、ID 升序打平局；最终 retained IDs 升序，保证稳定重编号。计划阶段先确认每层 256×3 份专家权重齐全，并要求 learned 层有 gate.weight/bias，hash 层有 gate.weight 和 tid2eid。

```python
def choose_experts(counts, top_k):
    require(0 < top_k <= len(counts), "Invalid top-k")
    # 讲解：ranking 是频次名次，返回的 selected 则按原始专家 ID 升序。
    ranking = sorted(range(len(counts)), key=lambda expert: (-counts[expert], expert))
    return sorted(ranking[:top_k]), ranking


def make_plan(weight_map, selections, layers, experts, hash_layers):
    by_shard = collections.defaultdict(list)
    # 讲解：expected_experts 为每层所有专家的三份矩阵建立完整性集合。
    expected_experts = {
        layer: {(expert, f".w{projection}.weight")
                for expert in range(experts) for projection in (1, 2, 3)}
        for layer in range(layers)
    }
    prefixes = {}
    output_keys = set()
    gate_rows = {}
    for key in weight_map:
        match = EXPERT_RE.fullmatch(key)
        if match:
            layer, expert = int(match["layer"]), int(match["expert"])
            require(layer in expected_experts, f"Unexpected expert layer: {key}")
            pair = (expert, match["suffix"])
            require(pair in expected_experts[layer], f"Unexpected/duplicate expert: {key}")
            expected_experts[layer].remove(pair)
            prefix = match["prefix"]
            require(layer not in prefixes or prefixes[layer] == prefix,
                    f"Inconsistent expert prefix in layer {layer}")
            prefixes[layer] = prefix
        else:
            # 讲解：未知专家 tensor 格式会拒绝，MTP 允许原样保留。
            require(".ffn.experts." not in key or MTP_EXPERT_RE.fullmatch(key) is not None,
                    f"Unsupported expert tensor: {key}")
    for layer, missing in expected_experts.items():
        require(not missing, f"Layer {layer} is missing {len(missing)} expert tensors")
        gate_prefix = prefixes[layer].rsplit(".experts.", 1)[0] + ".gate."
        # 讲解：hash 层只处理其 weight；learned 层 weight 与 bias 同时取行。
        for suffix in (("weight",) if layer < hash_layers else ("weight", "bias")):
            gate_key = gate_prefix + suffix
            require(gate_key in weight_map, f"Missing gate tensor: {gate_key}")
            gate_rows[gate_key] = None if layer < hash_layers else selections[layer]
        if layer < hash_layers:
            # 讲解：hash 路由查表 tid2eid 必须存在，并保持原样。
            require(gate_prefix + "tid2eid" in weight_map,
                    f"Missing hash routing table: {gate_prefix}tid2eid")

```

**按 shard 组织重编号任务并复制配套资产（原文件 214—248 行）**

拒绝绝对 shard 路径和 .. 跳转。未选专家的权重直接从输出计划删除；保留专家映射到 selected 列表中的位置。其余张量原样复制。非权重资产递归复制，跳过缓存与待重写配置/索引。

```python
    for key, shard in weight_map.items():
        # 讲解：索引中的 shard 名必须限制在模型相对目录内。
        shard_path = Path(shard)
        require(not shard_path.is_absolute() and ".." not in shard_path.parts,
                f"Unsafe shard path: {shard}")
        match = EXPERT_RE.fullmatch(key)
        new_key = key
        if match:
            layer, expert = int(match["layer"]), int(match["expert"])
            selected = selections[layer]
            # 讲解：未被保留的专家不进入写出计划。
            if expert not in selected:
                continue
            # 讲解：新专家号是升序 retained-ID 列表中的下标。
            new_key = match["prefix"] + str(selected.index(expert)) + match["suffix"]
        require(new_key not in output_keys, f"Duplicate output tensor: {new_key}")
        output_keys.add(new_key)
        # 讲解：gate_rows 只为 gate 张量传递需要选取的行号。
        by_shard[shard].append((key, new_key, gate_rows.get(key)))
    removed = sum((experts - len(selections[layer])) * 3 for layer in range(layers))
    require(len(output_keys) == len(weight_map) - removed, "Incorrect output tensor count")
    return dict(by_shard), output_keys, set(gate_rows)


def copy_assets(source, output):
    # 讲解：权重文件不走资产复制，避免把未裁剪大文件带入输出。
    weight_suffixes = {".safetensors", ".bin", ".pt", ".pth", ".gguf", ".h5", ".msgpack"}
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if any(part in {".git", ".cache", "__pycache__"} for part in relative.parts):
            continue
        if not path.is_file() or path.suffix in weight_suffixes:
            continue
        if relative.as_posix() in {"config.json", "model.safetensors.index.json"}:
            continue
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)


```

**检查模型/目标，构建逐层保留方案（原文件 249—298 行）**

目标不得位于源目录内部，也不得是非空目录。核对配置与指定几何后加载频次；learned 层须至少观测到 TopK 个不同专家。hash 层记录 TopK 作为统计参考，但实际 retained IDs 是全部专家。

```python
def rebuild(args):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    source, frequencies, output = [Path(p).resolve() for p in (args.model, args.frequencies, args.output)]
    require(source.is_dir(), f"Missing model directory: {source}")
    require(frequencies.is_file(), f"Missing native frequency JSON: {frequencies}")
    # 讲解：阻止原地裁剪或把输出放进源模型内部。
    require(output != source and source not in output.parents,
            "Output directory must be outside the source checkpoint")
    # 讲解：允许新目录或空 staging，拒绝在已有产物上继续写。
    require(not output.exists() or (output.is_dir() and not any(output.iterdir())),
            f"Output must be a new or empty staging directory: {output}")
    config_path = source / "config.json"
    index_path = source / "model.safetensors.index.json"
    config, index = read_json(config_path), read_json(index_path)
    layers = config["num_hidden_layers"]
    experts = config["n_routed_experts"]
    hash_layers = config["num_hash_layers"]
    require(layers == args.layers, f"Expected {args.layers} layers, found {layers}")
    require(experts == args.experts, f"Expected {args.experts} experts, found {experts}")
    require(hash_layers == args.hash_layers,
            f"Expected {args.hash_layers} hash layers, found {hash_layers}")
    # 讲解：TopK 不能小于每 token 实际需要选的专家数。
    require(config["num_experts_per_tok"] <= args.top_k <= experts,
            "top-k must retain at least num_experts_per_tok experts")
    weight_map = index["weight_map"]
    frequency_data, frequency_source = load_frequencies(
        frequencies, layers, experts, hash_layers, config["num_experts_per_tok"], source)
    records = {}
    print(f"Selecting experts from {frequency_data['sample_count']} committed request artifacts", flush=True)
    for layer in range(layers):
        layer_frequency = frequency_data["layers"][str(layer)]
        counts = layer_frequency["total"]
        selected, ranking = choose_experts(counts, args.top_k)
        # 讲解：learned 层不能靠零频专家凑满 TopK。
        require(layer < hash_layers or sum(count > 0 for count in counts) >= args.top_k,
                f"Layer {layer} observed fewer than {args.top_k} distinct experts")
        records[layer] = {
            "counts_by_original_expert_id": counts,
            "prefill_counts_by_original_expert_id": layer_frequency["prefill"],
            "decode_counts_by_original_expert_id": layer_frequency["decode"],
            "expert_observations": sum(counts),
            "pooled_top_k_original_expert_ids": selected,
            "frequency_ranking_original_expert_ids": ranking,
            # 讲解：hash 层实际保留 range(experts)，不采用 pooled TopK。
            "retained_original_expert_ids": list(range(experts)) if layer < hash_layers else selected,
            "hash_layer_unchanged": layer < hash_layers,
        }
        print(f"Layer {layer:02d}: observations={sum(counts)}, top_k={selected}", flush=True)
    require(set(records) == set(range(layers)), "Incomplete layer frequency coverage")
    selections = {layer: records[layer]["retained_original_expert_ids"] for layer in range(layers)}
    # 讲解：全部验证通过才创建输出目录与写入构建 manifest。
    plan, expected_keys, gate_keys = make_plan(weight_map, selections, layers, experts, hash_layers)
    output.mkdir(parents=True, exist_ok=True)
```

**写 building 清单，逐 shard 重建 tensor（原文件 299—351 行）**

先记录完整来源和映射策略，随后逐 shard 在 CPU 读取保留 tensor。gate 行宽需等于原始专家数，weight 第二维需匹配 hidden_size；learned gate 按与专家一致的 retained-ID 行顺序 index_select。每写完一个 shard 更新 building 清单。

```python
    manifest = {
        # 讲解：building 只是构建开始，不代表可用检查点。
        "schema_version": 2, "status": "building", "created_utc": utc_now(),
        "source_model": str(source), "output_model": str(output),
        "source_config_sha256": file_hash(config_path),
        "source_index_sha256": file_hash(index_path),
        "calibration_method": "vllm-native-http-routed-experts",
        "frequency_source": frequency_source,
        "selection_rule": "Use total=prefill+decode logical expert counts from selected committed HTTP request artifacts; sort by decreasing count, then increasing expert ID; retain top-k; remap retained IDs in increasing original-ID order.",
        "padding_policy": "Require native response shape (P+G-1,L,K). No rank logs, warmup data or unreferenced response artifacts contribute. Expert ID zero remains a valid logical expert.",
        # 讲解：MTP 权重和相关配置保持原样，此模型声明面向普通解码。
        "mtp_policy": "All mtp.* tensors and original MTP config fields are preserved unchanged; MTP layers were not calibrated or pruned. This checkpoint is intended for ordinary decoding without MTP speculative decoding.",
        "top_k": args.top_k, "original_experts": experts,
        "num_hash_layers": hash_layers, "num_hidden_layers": layers,
        "layers": {str(layer): records[layer] for layer in range(layers)},
        "written_shards": [],
    }
    manifest_path = output / "pruning_manifest.json"
    write_json(manifest_path, manifest)
    output_map = {}
    total_size = 0
    for shard_number, (shard, entries) in enumerate(sorted(plan.items()), 1):
        destination = output / shard
        destination.parent.mkdir(parents=True, exist_ok=True)
        tensors = {}
        # 讲解：一次打开一个源 shard，设备固定 CPU。
        with safe_open(str(source / shard), framework="pt", device="cpu") as reader:
            shard_keys = set(reader.keys())
            for old_key, new_key, rows in entries:
                require(old_key in shard_keys, f"Indexed tensor missing from shard {shard}: {old_key}")
                # 讲解：gate.weight/bias 在真正读取前额外核对形状。
                if old_key in gate_keys:
                    shape = reader.get_slice(old_key).get_shape()
                    require(shape and shape[0] == experts,
                            f"Invalid original gate shape {shape}: {old_key}")
                    require(len(shape) == (2 if old_key.endswith(".weight") else 1),
                            f"Invalid gate tensor rank: {old_key} {shape}")
                    if old_key.endswith(".weight"):
                        require(shape[1] == config["hidden_size"],
                                f"Invalid gate hidden size: {old_key} {shape}")
                tensor = reader.get_tensor(old_key)
                if rows is not None:
                    # 讲解：同一 rows 同时作用于 gate weight 与 bias，和专家重编号一致。
                    tensor = tensor.index_select(0, torch.tensor(rows, dtype=torch.long)).contiguous()
                tensors[new_key] = tensor
                output_map[new_key] = shard
                total_size += tensor.numel() * tensor.element_size()
            shard_metadata = reader.metadata()
            # 讲解：沿用源 shard 的 safetensors metadata。
            save_file(tensors, str(destination), metadata=shard_metadata)
        tensor_count = len(tensors)
        del tensor
        tensors.clear()
        gc.collect()
        manifest["written_shards"].append({
            "file": shard, "tensors": tensor_count, "bytes": destination.stat().st_size,
        })
        # 讲解：逐 shard 更新进度，异常时留下可定位的构建记录。
        write_json(manifest_path, manifest)
        print(f"Wrote shard {shard_number}/{len(plan)}: {shard} ({tensor_count} tensors)", flush=True)
```

**发布最终配置、索引和 complete 清单（原文件 352—369 行）**

全部输出 tensor key 必须等于计划集合。配置同时写全局 TopK 和每层专家数，重新计算索引 total_size，最后才把 manifest 标记 complete。源码没有主动清理 inherited quantization_config，因此源权重和配置的 dtype/量化一致性仍需独立核对。

```python
    require(set(output_map) == expected_keys, "Written tensor keys differ from pruning plan")
    # 讲解：全局 routed expert 数反映 learned 层 TopK。
    config["n_routed_experts"] = args.top_k
    # 讲解：异构列表明确 hash 层 256 与 learned 层 TopK。
    config["num_experts_per_layer"] = [len(selections[layer]) for layer in range(layers)]
    copy_assets(source, output)
    write_json(output / "config.json", config)
    metadata = dict(index.get("metadata") or {})
    # 讲解：total_size 是实际输出 tensor 字节之和，不是文件体积之和。
    metadata["total_size"] = total_size
    write_json(output / "model.safetensors.index.json", {
        "metadata": metadata, "weight_map": dict(sorted(output_map.items())),
    })
    # 讲解：配置、索引和所有 shard 完成后才发布 complete。
    manifest.update(status="complete", completed_utc=utc_now(),
                    tensor_count=len(output_map), total_tensor_bytes=total_size,
                    num_experts_per_layer=config["num_experts_per_layer"])
    write_json(manifest_path, manifest)
    print(json.dumps({"status": "complete", "output": str(output),
                      "tensor_count": len(output_map), "total_tensor_bytes": total_size}, indent=2), flush=True)


```

**纯逻辑自测与命令行入口（原文件 370—416 行）**

自测构造小型 weight_map 验证同频排序、重编号、hash 保留、gate bias 行和 MTP 原样保留；不读取真实模型。CLI 默认 Top16，workers 只检查正整数，当前实现没有把它用作并行写 shard 数。

```python
def self_test():
    # 讲解：小列表验证频次降序和同频小 ID 优先。
    kept, ranking = choose_experts([4, 8, 8, 0, 7], 3)
    assert kept == [1, 2, 4] and ranking == [1, 2, 4, 0, 3]
    assert choose_experts([2, 2, 2, 2], 2)[0] == [0, 1]
    mapping = {}
    for layer in range(3):
        for expert in range(4):
            for projection in (1, 2, 3):
                mapping[f"model.layers.{layer}.ffn.experts.{expert}.w{projection}.weight"] = "a.safetensors"
        for suffix in (("weight",) if layer == 0 else ("weight", "bias")):
            mapping[f"model.layers.{layer}.ffn.gate.{suffix}"] = "a.safetensors"
    mapping["model.layers.0.ffn.gate.tid2eid"] = "a.safetensors"
    mapping["mtp.0.ffn.experts.0.w1.weight"] = "a.safetensors"
    selections = {0: [0, 1, 2, 3], 1: [1, 3], 2: [0, 2]}
    plan, keys, _ = make_plan(mapping, selections, 3, 4, 1)
    remaps = {old: (new, rows) for old, new, rows in plan["a.safetensors"]}
    assert len(keys) == len(mapping) - 12
    assert remaps["model.layers.1.ffn.experts.3.w2.weight"][0] == "model.layers.1.ffn.experts.1.w2.weight"
    assert remaps["model.layers.0.ffn.gate.weight"][1] is None
    # 讲解：确认 gate.bias 采用相同 retained 行列表。
    assert remaps["model.layers.1.ffn.gate.bias"][1] == [1, 3]
    assert remaps["mtp.0.ffn.experts.0.w1.weight"] == ("mtp.0.ffn.experts.0.w1.weight", None)
    print("Self-test passed: frequency tie order, expert remapping, unchanged hash layers, gate bias rows, and MTP preservation.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/share/DeepSeek-V4-Flash-Bf16")
    parser.add_argument("--frequencies", help="Native expert_frequencies.json with its frequency_manifest.json")
    parser.add_argument("--output")
    parser.add_argument("--top-k", type=int, default=16)
    # 讲解：兼容参数 workers 当前未驱动多进程执行。
    parser.add_argument("--workers", type=int, default=8, help="Compatibility option; native frequencies are already pooled")
    parser.add_argument("--layers", type=int, default=43)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--hash-layers", type=int, default=3)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        # 讲解：非自测路径必须显式提供 output 与 frequencies。
        require(args.output, "--output is required")
        require(args.frequencies, "--frequencies is required; rank TXT logs are unsupported")
        require(args.workers > 0, "workers must be positive")
        rebuild(args)


if __name__ == "__main__":
    main()
```


## 7. convert_model_deepseekV4_flash.py

读取 DeepSeek-V4 分片量化权重，反量化后写 BF16，或再量化为 INT8/MX 格式。当前代码包含不同格式的参数命名与实现限制，文档必须区分命令行接受的选项和已经具备完整调用条件的路径。

来源：[convert_model_deepseekV4_flash.py](convert_model_deepseekV4_flash.py)；474 行；SHA256 `a063eab936c59584ce3c196daa6dae899b054c0646e2ea72be8541e1acddc29e`。

### 1. 用法

依赖 PyTorch、safetensors、tqdm；模块顶层会导入同目录 mx_quantize，因此连 BF16/INT8 模式也需要可导入的 torchao 私有量化工具。输入应包含 config.json、model.safetensors.index.json、各 shard 和对应 `.scale`。默认 quant_type 是 w8a8-int；必须显式传 `--quant_type bfloat16` 才是 BF16 反量化。源与目标路径应分开，目标使用全新目录；本实现没有防原地覆盖检查，也没有完整失败回滚。

```bash
# 在 small_for_large 下执行；示例路径需替换为真实模型目录。
FP8_MODEL=/path/to/source-fp8-model
BF16_MODEL=/path/to/new-bf16-output
# BF16 反量化：会跳过源 .scale tensor，输出反量化权重和新索引。
python3 util/convert_model_deepseekV4_flash.py \
  --input_fp8_hf_path "$FP8_MODEL" \
  --output_hf_path "$BF16_MODEL" --quant_type bfloat16

# INT8 路径：先按输入 scale 反量化，再对选中的线性层逐行对称量化。
python3 util/convert_model_deepseekV4_flash.py \
  --input_fp8_hf_path "$FP8_MODEL" \
  --output_hf_path /path/to/new-w8a8-int-output --quant_type w8a8-int

# 查看命令行声明；这只列出选项，不执行转换。
python3 util/convert_model_deepseekV4_flash.py --help
# argparse 还接受 w8a8-mx、w4a8-mx、w4a4-mx，当前源码不应直接作为可跑通示例：
# worker 调用 quantize_mx 时漏传 axes；mx_quantize 的默认 axes=None 随即被迭代，
# 这些 MX 路径会触发 TypeError。应先审查/修复并验证实现再使用。
# --quant_param_path 当前只是接收和传递参数，正文没有读取它。
```

BF16 分支没有删除继承来的 `quantization_config`，也没有统一改写所有 dtype 元数据；完成后必须核对真实 tensor dtype、scale 是否残留及配置一致性，不能只因命令返回或目标目录出现就认定模型可部署。worker 遇到缺失 scale 只告警、仍保留原 tensor；父进程 join 后不检查子进程 exitcode，因此部分 worker 失败也可能继续写出不完整索引。当前固定最多每批 16 个进程同时读写，CPU 内存与共享存储压力取决于 shard 大小；不存在 workers CLI。脚本只复制 `.py/.json/.jinja` 配套文件，不覆盖所有可能的 tokenizer 资产格式。

### 2. 代码讲解

以下按源文件顺序覆盖全部 474 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**来源许可、依赖和位宽常量（原文件 1—38 行）**

保留上游来源和 Apache 许可。即使只做 BF16，顶层导入 mx_quantize 也会加载 torchao；ROOT_DIR 加入模块查找路径。

```python
# Adapted from
# https://gitee.com/ascend/ModelZoo-PyTorch/blob/master/MindIE/LLM/DeepSeek/DeepSeek-V2/NPU_inference/fp8_cast_bf16.py
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import multiprocessing
import os
import shutil
import sys
from argparse import ArgumentParser
from glob import glob

# 讲解：转换主体使用 CPU PyTorch 张量运算，不通过 vLLM 服务。
import torch
# 讲解：顶层依赖意味着 BF16 模式也要求 mx_quantize 及 torchao 可导入。
from mx_quantize import f32_to_f4_unpacked, pack_uint4, quantize_mx
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tqdm import tqdm

CUR_DIR = os.path.dirname(__file__)
# 讲解：按当前文件位置计算仓库相关路径，并追加到 sys.path。
ROOT_DIR = os.path.realpath(os.path.join(CUR_DIR, "../../../"))
sys.path.append(ROOT_DIR)

NUM_BITS_4 = 4
NUM_BITS_8 = 8


```

**按块展开 scale 并反量化二维权重（原文件 39—87 行）**

普通 FP8 以 128×128 block 的 scale 扩展两维；MX 路径按行内 block 扩展列。先转 FP32 计算，scale 扩展后裁去补齐部分，再乘权重，最后转换为全局默认 dtype。

```python
def weight_dequant(
    weight: torch.Tensor, scale: torch.Tensor, block_size: int = 128, is_mx: bool = False
) -> torch.Tensor:
    """
    Dequantizes the given weight tensor using the provided scale tensor, efficiently handling cases where
    `weight` is not a multiple of `block_size` by broadcasting `scale`.

    Args:
        weight (torch.Tensor): The quantized weight tensor of shape(M, N).
        scale (torch.Tensor): The scale tensor of shape (M // block_size, N // block_size).
        block_size (int, optional): The block size to use for dequantization. Defaults to 128.

    Returns:
        torch.Tensor: The dequantized weight tensor of the same shape as `weight`, converted to the default dtype.

    Raises:
        AssertionError: If `scale` dimensions do not align with `weight` shape after scaling.
    """

    # Get the original dimensions of weight
    # 讲解：该函数要求二维矩阵，M/N 取原始 tensor 的两个维度。
    M, N = weight.shape

    # Convert weight to float32 for calculations
    # 讲解：乘法在 FP32 进行，避免低精度先乘造成额外舍入。
    weight = weight.to(torch.float32)
    scale = scale.to(torch.float32)

    if is_mx:
        # 讲解：MX 按列维扩展；调用方传 block_size=32。
        scale_expanded = scale.repeat_interleave(block_size, dim=1)
    else:
        # Compute the effective block dimensions for scale
        scale_m, scale_n = scale.shape
        # 讲解：普通分块 scale 形状需对应 ceil(M/B)×ceil(N/B)。
        assert scale_m == (M + block_size - 1) // block_size, "Mismatch in scale rows and weight rows."
        assert scale_n == (N + block_size - 1) // block_size, "Mismatch in scale columns and weight columns."

        # Expand scale to match the weight tensor's shape
        scale_expanded = scale.repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)

    # Trim scale_expanded to match weight's shape if necessary
    # 讲解：矩阵边缘不必整除 block_size，展开后裁回原始形状。
    scale_expanded = scale_expanded[:M, :N]

    # Perform element-wise multiplication
    dequantized_weight = weight * scale_expanded

    # Convert the output to the default dtype
    # 讲解：main 将默认 dtype 设为 BF16，因此这里返回 BF16。
    dequantized_weight = dequantized_weight.to(torch.get_default_dtype())

    return dequantized_weight


```

**MXFP4 解包与逐行 INT 对称量化（原文件 88—119 行）**

FP4 解包使用显式 E2M1 查值表，当前函数按低 nibble、再高 nibble 顺序展开；不要直接等同于 mx_quantize.unpack_uint4 的高、低顺序。INT 量化逐行取 absmax，除以有符号 qmax，四舍五入并截断。零行没有额外 epsilon 处理。

```python
def unpack_mxfloat4_to_fp32(packed_tensor):
    e2m1_values = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=packed_tensor.device,
    )

    # 讲解：此函数的 nibble 展开顺序是低四位在先。
    low_4bits = packed_tensor & 0x0F
    high_4bits = (packed_tensor // 16) & 0x0F

    unpacked = torch.stack([low_4bits, high_4bits], dim=-1)

    fp32_tensor = e2m1_values[unpacked.long()]
    new_shape = list(packed_tensor.shape)
    new_shape[-1] = new_shape[-1] * 2

    return fp32_tensor.view(*new_shape)


def int_weight_quant(tensor: torch.Tensor, bits=8, weight_clip_factor=None):
    assert tensor.dim() == 2
    # 讲解：8-bit 时 qmax=127，对称范围使用 [−127,127]。
    qmax = 2 ** (bits - 1) - 1
    # 讲解：每行独立 scale，shape 为 [输出行数,1]。
    abs_max = torch.abs(tensor).max(dim=1, keepdim=True)[0]
    if weight_clip_factor is not None:
        abs_max = abs_max * weight_clip_factor
    # 讲解：全零行 scale 为0，当前实现没有单独处理。
    scale = abs_max / qmax
    assert scale.shape == (tensor.shape[0], 1)
    quantized = torch.round(tensor / scale)
    quantized = torch.clamp(quantized, -qmax, qmax)
    # 讲解：bias 固定返回 None，输出为 int8 权重和 FP32 scale。
    return quantized.to(torch.int8), scale.to(torch.float32), None


```

**生成量化忽略层和通用量化组（原文件 120—180 行）**

根据每层 attention 压缩率确定不量化的投影；head 和部分 MTP 层也在忽略列表。量化组声明 token 级动态激活量化、channel 级静态权重量化以及对称量化位数。

```python
def generate_ignore_item(num_layers, compress_ratios, is_mx=False):
    """
    Generate a list of layer names to be ignored during quantization.
    """
    ignore = []
    for i in range(0, num_layers):
        ratio = compress_ratios[i]
        # 讲解：非 MX 分支额外跳过 wq_a 与 wkv。
        if not is_mx:
            ignore.append(f"layers.{i}.attn.wq_a")
            ignore.append(f"layers.{i}.attn.wkv")
        ignore.append(f"layers.{i}.attn.wo_a")
        # 讲解：ratio=4 的 attention/indexer compressor 有额外忽略项。
        if ratio == 4:  # model have compress ratios [1, 4, 128]
            ignore.append(f"layers.{i}.attn.indexer.weights_proj")
            ignore.append(f"layers.{i}.attn.indexer.compressor.wgate")
            ignore.append(f"layers.{i}.attn.indexer.compressor.wkv")
            ignore.append(f"layers.{i}.attn.compressor.wgate")
            ignore.append(f"layers.{i}.attn.compressor.wkv")
        if ratio == 128:  # model have compress ratios [1, 4, 128]
            ignore.append(f"layers.{i}.attn.compressor.wgate")
            ignore.append(f"layers.{i}.attn.compressor.wkv")
    if not is_mx:
        ignore.append("mtp.0.attn.wq_a")
        ignore.append("mtp.0.attn.wkv")
    ignore.append("mtp.0.attn.wo_a")
    # 讲解：输出头保持忽略，不能把全模型都描述成同一种低位格式。
    ignore.append("mtp.0.head")
    ignore.append("head")
    return ignore


def generate_quant_group(a_num_bits=8, w_num_bits=8, qtype="float", activation_use_clip=False):
    quant_group = {
        "input_activations": {
            "actorder": None,
            "block_structure": None,
            # 讲解：输入激活 dynamic=True，量化发生在运行时。
            "dynamic": True,
            "group_size": None,
            "num_bits": a_num_bits,
            "observer": "memoryless",
            "observer_kwargs": {},
            "strategy": "token",
            "symmetric": True,
            "type": qtype,
        },
        "activation_use_clip": activation_use_clip,
        "output_activations": None,
        "weights": {
            "actorder": None,
            "block_structure": None,
            # 讲解：weights dynamic=False，转换脚本负责生成量化权重。
            "dynamic": False,
            "group_size": None,
            "num_bits": w_num_bits,
            "observer": "minmax",
            "observer_kwargs": {},
            "strategy": "channel",
            "symmetric": True,
            "type": qtype,
        },
    }
    return quant_group


```

**枚举各线性层目标位宽（原文件 181—216 行）**

为主模型逐层逐专家 w1/w2/w3、shared experts、attention 以及 MTP 生成目标层字典。W4 模式只让 routed MoE 使用 4 bit，共享专家、attention 和部分 MTP 仍按代码指定 8 bit。

```python
def generate_quant_layers(num_layers, num_experts, compress_ratios, is_w4=False, is_mx=False):
    quant_layers = {}
    # 讲解：moe_bit 由 is_w4 决定，其余类别默认8位。
    moe_bit = NUM_BITS_4 if is_w4 else NUM_BITS_8
    se_bit = NUM_BITS_8
    attn_bit = NUM_BITS_8
    mtp_bit = NUM_BITS_8
    mlp_linears = ["w1", "w2", "w3"]
    for i in range(num_layers):
        ratio = compress_ratios[i]
        # 讲解：每层按全局 num_experts 枚举 routed experts。
        for j in range(num_experts):
            for n in mlp_linears:
                quant_layers[f"layers.{i}.ffn.experts.{j}.{n}"] = moe_bit
        for n in mlp_linears:
            quant_layers[f"layers.{i}.ffn.shared_experts.{n}"] = se_bit
        # 讲解：MX 模式允许额外量化 attention wq_a/wkv。
        if is_mx:
            quant_layers[f"layers.{i}.attn.wq_a"] = attn_bit
            quant_layers[f"layers.{i}.attn.wkv"] = attn_bit
        quant_layers[f"layers.{i}.attn.wq_b"] = attn_bit
        quant_layers[f"layers.{i}.attn.wo_b"] = attn_bit
        if ratio == NUM_BITS_4:
            quant_layers[f"layers.{i}.attn.indexer.wq_b"] = attn_bit
    # 讲解：MTP 的 routed experts 也进入转换枚举，这与裁剪脚本保留MTP不同。
    for j in range(num_experts):
        for n in mlp_linears:
            quant_layers[f"mtp.0.ffn.experts.{j}.{n}"] = moe_bit
    for n in mlp_linears:
        quant_layers[f"mtp.0.ffn.shared_experts.{n}"] = mtp_bit
    if is_mx:
        quant_layers["mtp.0.attn.wq_a"] = mtp_bit
        quant_layers["mtp.0.attn.wkv"] = mtp_bit
    quant_layers["mtp.0.attn.wq_b"] = mtp_bit
    quant_layers["mtp.0.attn.wo_b"] = mtp_bit
    quant_layers["mtp.0.e_proj"] = mtp_bit
    quant_layers["mtp.0.h_proj"] = mtp_bit
    return quant_layers


```

**构造 compressed-tensors / MX 量化元数据（原文件 217—276 行）**

声明格式、忽略列表、cache scheme 和各目标 group。W4A4 将 UpGate 和 Down 分组，Down 仍使用 8-bit 激活；MX 配置增加 [1,32] 权重 block 大小。这里只生成元数据，不验证运行时内核是否支持。

```python
def generate_quant_config(cache_scheme, ignores, w4a8=False, w4a4=False, is_mx=False):
    """
    Generate a quantization configuration dictionary based on the specified parameters.
    """
    # 讲解：Linear 是基础组，MX 下还会按 MoEGMM 类别添加组。
    config_groups = {"group_0": {"targets": ["Linear"]}}
    if is_mx:
        if w4a4:
            config_groups.update({"group_1": {"targets": ["MoEGMMUpGate"]}})
            config_groups.update({"group_2": {"targets": ["MoEGMMDown"]}})
        else:
            config_groups.update({"group_1": {"targets": ["MoEGMM"]}})

    # 字典多行拆分，消除超长行
    quant_config = {
        "config_groups": config_groups,
        # 讲解：INT 与 MX 分别声明 int-quantized / float-quantized。
        "format": "float-quantized" if is_mx else "int-quantized",
        "global_compression_ratio": 1,
        "ignore": ignores,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }
    quant_config.update(cache_scheme)
    qtype = "float" if is_mx else "int"

    # 长函数调用拆分行，缩短单行长度
    base_quant_group = generate_quant_group(
        a_num_bits=NUM_BITS_8,
        w_num_bits=NUM_BITS_8,
        qtype=qtype,
    )
    quant_config["config_groups"]["group_0"].update(base_quant_group)

    if is_mx:
        # 讲解：W4A4 的 group_1 使用4位激活和4位权重。
        if w4a4:
            group1_cfg = generate_quant_group(
                a_num_bits=NUM_BITS_4,
                w_num_bits=NUM_BITS_4,
                qtype=qtype,
            )
            quant_config["config_groups"]["group_1"].update(group1_cfg)

            # 讲解：group_2 的激活仍是8位，不能笼统说所有激活都为4位。
            group2_cfg = generate_quant_group(
                a_num_bits=NUM_BITS_8,
                w_num_bits=NUM_BITS_4,
                qtype=qtype,
            )
            quant_config["config_groups"]["group_2"].update(group2_cfg)
        else:
            w_bits = NUM_BITS_4 if w4a8 else NUM_BITS_8
            group1_cfg = generate_quant_group(
                a_num_bits=NUM_BITS_8,
                w_num_bits=w_bits,
                qtype=qtype,
            )
            quant_config["config_groups"]["group_1"].update(group1_cfg)
        # 讲解：MX 权重块配置为每行32个元素共享scale。
        quant_config["weight_block_size"] = [1, 32]

    return quant_config


```

**复制有限配套资产、读取模型并解析目标模式（原文件 277—337 行）**

只复制 py/json/jinja。main 设置全局 BF16 默认 dtype，允许复用已有输出目录，读取模型索引、config 与 compress_ratios，再依据字符串前后缀决定是否量化、是否 MX、MoE 是否 4 bit。BF16 模式下 is_quant 为假。

```python
def copy_py_json(src, target):
    for root, _, files in os.walk(src):
        for file in files:
            # 讲解：tokenizer.model、txt 等其他扩展不会被此函数自动复制。
            if file.endswith((".py", ".json", ".jinja")):
                src_path = os.path.join(root, file)
                rel_dir = os.path.relpath(root, src)
                dst_dir = os.path.join(target, rel_dir)
                os.makedirs(dst_dir, exist_ok=True)
                dst_path = os.path.join(dst_dir, file)
                shutil.copy2(src_path, dst_path)


def main(fp8_path, output_path, quant_type, quant_param_path=None):
    """
    Converts FP8 weights to BF16 and saves the converted weights.

    This function reads FP8 weights from the specified directory, converts them to BF16,
    and saves the converted weights to another specified directory. It also updates the
    model index file to reflect the changes.

    Args:
    fp8_path (str): The path to the directory containing the FP8 weights and model index file.
    output_path (str): The path to the directory where the converted BF16/INT8/MXFP4/8 weights will be saved.
    quant_type (str): The type of quantization to apply. Supported values are "bfloat16",
    "w8a8-int",  "w8a8-mx", "w4a8-mx".
    clip (bool, optional): Whether to apply clipping during quantization. Defaults to False.
    quant_param_path (str, optional): The path to the directory containing quantization parameters.
    w4a8 (bool): Quantize the MoE to W4A8.

    Raises:
    KeyError: If a required scale_inv tensor is missing for a weight.

    Notes:
    - The function assumes that the FP8 weights are stored in safetensor files.
    - The function caches loaded safetensor files to optimize memory usage.
    - The function updates the model index file to remove references to scale_inv tensors.
    """
    # 讲解：后续 weight_dequant 的输出 dtype 由该全局设置决定。
    torch.set_default_dtype(torch.bfloat16)
    # 讲解：exist_ok=True 没有防覆盖保护，使用者应选择新目录。
    os.makedirs(output_path, exist_ok=True)
    assert quant_type in ["bfloat16", "w8a8-int", "w8a8-mx", "w4a8-mx", "w4a4-mx"], (
        f"Unsupported quant_type: {quant_type}"
    )
    model_index_file = os.path.join(fp8_path, "model.safetensors.index.json")
    config_file = os.path.join(fp8_path, "config.json")
    with open(model_index_file) as f:
        model_index = json.load(f)
    with open(config_file) as f:
        config = json.load(f)

    weight_map = model_index["weight_map"]
    num_layers = config["num_hidden_layers"]
    num_experts = config["n_routed_experts"]
    # 讲解：转换依赖 DeepSeek-V4 特有 compress_ratios 配置。
    compress_ratios = config["compress_ratios"]

    w4a4 = quant_type.startswith("w4a4")
    w4a8 = quant_type.startswith("w4a8")
    w8a8 = quant_type.startswith("w8a8")
    mx = quant_type.endswith("mx")
    # 讲解：bfloat16 不进入后续再量化和量化配置重建分支。
    is_quant = w8a8 or w4a8 or w4a4
    is_w4 = w4a8 or w4a4

```

**更新量化配置，定位跨 shard 的 scale（原文件 338—381 行）**

INT/W4 路径重建 quantization_config；w8a8-mx 依赖输入已有 quantization_config 并改成 mxfp8。BF16 不进入本分支，因此继承的 FP8 元数据不会自动移除。get_tensor 每次按索引打开目标 shard，不是实际常驻缓存。

```python
    if is_quant:
        cache_scheme = {
            "kv_cache_scheme": {"num_bits": NUM_BITS_8, "type": "float"} if mx else None,
            "li_cache_scheme": {
                "type": "float" if mx else "int",
                "num_bits": NUM_BITS_8,
            },
        }
        if mx and w8a8:
            # 讲解：该分支假定 quantization_config 与 weight_block_size 原本存在。
            config["quantization_config"]["quant_method"] = "mxfp8"
            config["quantization_config"].pop("weight_block_size")
            config["quantization_config"].update(cache_scheme)
        else:
            # 讲解：其他再量化模式丢掉原配置后生成新配置。
            if "quantization_config" in config:
                config.pop("quantization_config")
            quant_ignore_layers = generate_ignore_item(num_layers, compress_ratios, is_mx=mx)
            quantization_config = generate_quant_config(
                cache_scheme, quant_ignore_layers, w4a8=w4a8, w4a4=w4a4, is_mx=mx
            )
            config["quantization_config"] = quantization_config
    # 讲解：BF16 也生成 quant_layers 字典，但 worker 仅在 is_quant 时使用。
    quant_layers = generate_quant_layers(num_layers, num_experts, compress_ratios, is_w4=is_w4, is_mx=mx)

    # Helper function to get tensor from the correct file
    def get_tensor(tensor_name):
        """
        Retrieves a tensor from the cached safetensor files or loads it from disk if not cached.

        Args:
            tensor_name (str): The name of the tensor to retrieve.

        Returns:
            torch.Tensor: The retrieved tensor.

        Raises:
            KeyError: If the tensor does not exist in the safetensor file.
        """
        # 讲解：scale 可能和权重不在同一个 shard，必须按总索引定位。
        file_name = weight_map[tensor_name]
        file_path = os.path.join(fp8_path, file_name)
        with safe_open(file_path, framework="pt", device="cpu") as f:
            return f.get_tensor(tensor_name)

    # 讲解：只扫描输入根目录下的 .safetensors 文件。
    safetensor_files = list(glob(os.path.join(fp8_path, "*.safetensors")))
    safetensor_files.sort()

```

**每 shard 反量化与可选再量化 worker（原文件 382—431 行）**

源 .scale 不直接写出。所有单字节 tensor 进入反量化尝试，int8 输入按 packed MXFP4 解包；缺 scale 仅打印告警并保留原值。选定线性层再量化后添加 `_scale` 名称。当前 MX 调用漏传 axes，会在量化库迭代 None 时失败。

```python
    def worker(new_weight_map, safetensor_file):
        file_name = os.path.basename(safetensor_file)
        current_state_dict = load_file(safetensor_file, device="cpu")

        new_state_dict = {}
        for weight_name, weight in current_state_dict.items():
            # 讲解：跳过源 .scale，而非所有名称带 scale 的参数。
            if weight_name.endswith(".scale"):
                continue
            # 讲解：以 element_size==1 进入该路径，不只根据FP8 dtype判断。
            elif weight.element_size() == 1:
                # FP8 weight
                scale_inv_name = weight_name.replace(".weight", ".scale")
                try:
                    # Get scale_inv from the correct file
                    scale_inv = get_tensor(scale_inv_name)
                    # 讲解：int8 被解释为 packed MXFP4，而非通用 INT8 权重。
                    if weight.dtype == torch.int8:
                        weight = unpack_mxfloat4_to_fp32(weight.view(torch.uint8))
                        weight = weight_dequant(weight, scale_inv, block_size=32, is_mx=True)
                    else:
                        weight = weight_dequant(weight, scale_inv)
                # 讲解：异常只捕获 KeyError；缺 scale 不会强制父进程失败。
                except KeyError:
                    print(f"Warning: Missing scale_inv tensor for {weight_name}, skipping conversion")
                new_state_dict[weight_name] = weight
                new_weight_map[weight_name] = file_name
            else:
                new_state_dict[weight_name] = weight
                new_weight_map[weight_name] = file_name
            if is_quant:
                new_weight_name = weight_name.rsplit(".", 1)[0]
                if new_weight_name in list(quant_layers.keys()):
                    bit = quant_layers[new_weight_name]
                    # if bit == NUM_BITS_4 and re.search(r'w1|w3', weight_name):
                    #     prefix, id = weight_name.split(".")[:2]
                    if mx:
                        # 讲解：当前调用没有 axes，和 quantize_mx 默认 None 不兼容。
                        quant_weight, scale_inv = quantize_mx(weight, bit, real_quant=True)
                        if bit == NUM_BITS_4:
                            quant_weight = f32_to_f4_unpacked(quant_weight.float())
                            # 讲解：4位值需要两两打包到一个uint8。
                            quant_weight = pack_uint4(quant_weight)
                    else:
                        quant_weight, scale_inv, bias = int_weight_quant(weight, bits=bit)
                    # 讲解：新量化scale命名为 weight_name + '_scale'，与源 .scale 不同。
                    new_scale_name = f"{weight_name}_scale"

                    new_state_dict[weight_name] = quant_weight
                    new_state_dict[new_scale_name] = scale_inv

                    new_weight_map[weight_name] = file_name
                    new_weight_map[new_scale_name] = file_name

        # 讲解：每个worker写回一个同名shard到目标目录。
        new_safetensor_file = os.path.join(output_path, file_name)
        save_file(new_state_dict, new_safetensor_file, metadata={"format": "pt"})

```

**分批多进程、索引写出和 CLI（原文件 432—474 行）**

固定每批最多16个worker，使用 Manager 字典汇总 tensor→shard 映射。父进程只 join，没有检查 exitcode；随后复制资产并覆盖新索引和配置，因此必须独立确认全部worker与tensor完整。CLI 的 quant_param_path 在当前正文未被读取。

```python
    #######
    manager = multiprocessing.Manager()
    shared_dict = manager.dict()  # 所有worker共享的字典

    # 启动多个worker
    # 讲解：并行批大小固定16，没有命令行调节项。
    dist_num = 16
    length = len(safetensor_files)
    for idx in range(0, length, dist_num):
        workers = []
        for safetensor_file in tqdm(safetensor_files[idx : min(length, idx + dist_num)]):
            p = multiprocessing.Process(target=worker, args=(shared_dict, safetensor_file))
            p.start()
            workers.append(p)

        # 等待所有worker完成
        for p in workers:
            # 讲解：join 只等待结束，不能证明worker成功；代码未检查退出码。
            p.join()

    ########

    # 讲解：先复制原配套文件，再重写索引/config。
    copy_py_json(fp8_path, output_path)

    # Update model index
    new_model_index_file = os.path.join(output_path, "model.safetensors.index.json")
    new_config_file = os.path.join(output_path, "config.json")
    with open(new_model_index_file, "w") as f:
        # 讲解：索引metadata被写为空对象，未计算total_size。
        json.dump({"metadata": {}, "weight_map": dict(shared_dict)}, f, indent=2)

    with open(new_config_file, "w") as f:
        json.dump(config, f, indent=2)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--input_fp8_hf_path", type=str, required=True)
    parser.add_argument("--output_hf_path", type=str, required=True)
    parser.add_argument(
        # 讲解：CLI默认是w8a8-int；BF16必须显式指定。
        "--quant_type", type=str, default="w8a8-int", choices=["w8a8-int", "w8a8-mx", "bfloat16", "w4a8-mx", "w4a4-mx"]
    )
    # 讲解：quant_param_path当前是未使用的预留参数。
    parser.add_argument("--quant_param_path", type=str, default=None)
    args = parser.parse_args()

    main(args.input_fp8_hf_path, args.output_hf_path, args.quant_type, args.quant_param_path)
```


## 8. mx_quantize.py

提供 MXFP8/MXFP4 的张量量化、共享指数、分块重排和 4-bit 打包工具。文件没有命令行入口，主要由转换脚本或其他 Python 程序 import；不能以伪造 CLI 参数调用。

来源：[mx_quantize.py](mx_quantize.py)；415 行；SHA256 `74b5180acd9c8537670360e7c3aee689a8c6c8c5d9d14b4499e6f4b98ea790dc`。

### 1. 用法

依赖 PyTorch 与提供 `torchao.prototype.custom_fp_utils` 私有函数的兼容 torchao 版本。`quantize_mx` 的 quant_bit 只接受 8 或 4；调用时必须显式传 axes，例如 axes=[-1]，虽然签名默认 None，但函数随后会迭代 axes，默认值当前不可用。block_size 默认32，scale_bits 默认8，round 默认 nearest，shared_exp_round_method 默认 round2decimal，real_quant 默认 False。

```bash
# 在 small_for_large 目录执行，以 PYTHONPATH 暴露util库；不需要运行大模型。
PYTHONPATH=util python3 - <<'PY'
import torch
from mx_quantize import quantize_mx, pack_uint4, unpack_uint4

x = torch.tensor([[0.25, -1.0, 2.0, 3.5] * 8], dtype=torch.float32)
# 模拟MXFP8量化后反量化：返回浮点近似值与共享指数。
x_approx, exponent = quantize_mx(x, 8, axes=[-1], block_size=32)
print(x_approx.shape, exponent.shape)
# 模拟MXFP4：仍返回可参与浮点运算的近似值，不会自动打包为4-bit。
x4_approx, exponent4 = quantize_mx(x, 4, axes=[-1], block_size=32)
# 实际MXFP8存储：q是float8_e4m3fn，scale是加127偏置后的uint8指数。
q, scale_u8 = quantize_mx(x, 8, axes=[-1], block_size=32, real_quant=True)
print(q.dtype, scale_u8.dtype)

# uint4打包示例：输入每项已是0..15的码值，末维必须为偶数。
codes = torch.tensor([[1, 2, 3, 4]], dtype=torch.uint8)
packed = pack_uint4(codes)
restored = unpack_uint4(packed.contiguous())
assert torch.equal(codes, restored)
PY
```

`real_quant=True` 当前无论 quant_bit=4/8 都先返回 float8_e4m3fn tensor；4-bit 调用方还要通过 `f32_to_f4_unpacked` 和 `pack_uint4` 编码/打包，不能只看 quant_bit=4 就认为返回了物理4-bit存储。推荐的共享指数示例使用默认 fp32_scale=False；fp32_scale=True 是另一条按浮点scale处理路径，和 real_quant 返回的偏置指数语义不能混为一谈。pack/unpack 的 nibble 顺序是高四位在先；转换脚本自己的 unpack_mxfloat4_to_fp32 是低四位在先，这两种约定不能无核对地交叉使用。库内还有稀疏/NaN处理限制：稀疏COO提取values后未重组稀疏张量，NaN相等比较也不能作为完整特殊值验证。

### 2. 代码讲解

以下按源文件顺序覆盖全部 415 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**格式常量、uint4 打包与 FP4 编解码（原文件 1—70 行）**

torchao 私有函数负责 E2M1 编码转换；两个 uint4 码存入一个 uint8，高 nibble 在先。尺寸辅助函数只改变最后一维，pack 要求偶数长度，unpack 要求连续内存。

```python
from enum import IntEnum

import torch
# 讲解：私有torchao接口可能随版本变化，需使用兼容依赖。
from torchao.prototype.custom_fp_utils import (
    _f32_to_floatx_unpacked,
    _floatx_unpacked_to_f32,
)

FP32_EXPONENT_BIAS = 127
FP32_MIN_NORMAL = 2 ** (-FP32_EXPONENT_BIAS + 1)
EBITS_F4_E2M1, MBITS_F4_E2M1 = 2, 1


def down_size(size):
    # 讲解：两个4-bit值合一个字节，末维必须能被2整除。
    assert size[-1] % 2 == 0, f"{size} last dim not divisible by two"
    return (*size[:-1], size[-1] // 2)


def up_size(size):
    return (*size[:-1], size[-1] * 2)


def unpack_uint4(uint8_data) -> torch.Tensor:
    """Get the original weight from the normalized float weight format"""
    assert uint8_data.is_contiguous()

    shape = uint8_data.shape

    # since we are using uint8 we will decode 2 entries per byte
    # Shift elements down 4 and select out the bottom 4 bits
    #
    # Note: known slow with triton
    # * currently generates two kernels with a cat in between
    # * after https://github.com/pytorch/pytorch/pull/123278 lands I
    #   verified that we get a single triton kernel, but that is even slower
    #   than the two kernels before this PR
    # * TODO add a microbenchmark of just the cast and profile this
    # 讲解：解包先取高四位，再取低四位。
    first_elements = (uint8_data >> 4).to(torch.uint8)
    second_elements = (uint8_data & 0b1111).to(torch.uint8)
    unpacked = torch.stack([first_elements, second_elements], dim=-1).view(up_size(shape))

    return unpacked


def pack_uint4(uint8_data) -> torch.Tensor:
    # converting to uint8 for operations
    shape = uint8_data.shape
    assert shape[-1] % 2 == 0
    uint8_data = uint8_data.contiguous().view(-1)
    # 讲解：偶数位置放高nibble，奇数位置放低nibble。
    return (uint8_data[::2] << 4 | uint8_data[1::2]).view(down_size(shape))


def f32_to_f4_unpacked(x):
    """
    Input: torch.Tensor of dtype torch.float
    Output: torch.Tensor of dtype torch.uint8, with bits 0-3 empty and
      bits 4-7 in fp4_e2m1
    """
    # 讲解：这里委托torchao生成FP4码，不是按普通整数四舍五入。
    return _f32_to_floatx_unpacked(x, EBITS_F4_E2M1, MBITS_F4_E2M1)


def f4_unpacked_to_f32(x: torch.Tensor):
    """
    Input: torch.Tensor of dtype uint8, with bits 0-3 empty and bits 4-7
      containing an fp4_e2m1 encoding
    Output: torch.Tensor of dtype fp32 with the dequantized value
    """
    return _floatx_unpacked_to_f32(x, EBITS_F4_E2M1, MBITS_F4_E2M1)


```

**舍入模式与共享指数选择（原文件 71—139 行）**

共享指数可由指定轴上的最大绝对值决定，也可不共享。零值通过 FP32_MIN_NORMAL 避免 log2(0)；指数的 floor、round、round2decimal 是不同策略。round2decimal 函数实际按尾数阈值1.75决定指数增一，不是保留两位十进制小数。

```python
# Enum for rounding modes
class RoundingMode(IntEnum):
    nearest = 0
    floor = 1
    even = 2

    @staticmethod
    def string_enums():
        return [s.name for s in list(RoundingMode)]


# 讲解：名称round_to_decimal不代表小数位数，此函数返回二进制指数。
def round_to_decimal(x):
    abs_x = torch.abs(x)
    exponent = torch.floor(torch.log2(abs_x))
    mantissa = abs_x / (2**exponent)
    exponent = torch.where(mantissa > 1.75, exponent + 1, exponent)
    return exponent


def _shared_exponents(A, method="max", axes=None, ebits=0, shared_exp_round_method="floor"):
    """
    Get shared exponents for the passed matrix A.
    Args:
      A      {PyTorch tensor} -- Input tensor
      method {str}            -- Exponent selection method.
                                 "max" uses the max absolute value
                                 "none" uses an exponent for each value (i.e., no sharing)
      axes   {list(int)}      -- List of integers which specifies the axes across which
                                 shared exponents are calculated.
    Returns:
      shared_exp {PyTorch tensor} -- Tensor of shared exponents
    """

    if method == "max":
        if axes is None:
            shared_exp = torch.max(torch.abs(A))
        else:
            shared_exp = A
            # 讲解：跨多个axes逐次归约，同时保留维度便于广播。
            for axis in axes:
                shared_exp, _ = torch.max(torch.abs(shared_exp), dim=axis, keepdim=True)
    elif method == "none":
        shared_exp = torch.abs(A)
    else:
        raise Exception(f"Unrecognized shared exponent selection method {method}")

    # log2(shared_exp) and truncate to integer
    # 讲解：对全零组加最小正规数，避免取log2(0)。
    shared_exp = shared_exp + FP32_MIN_NORMAL * (shared_exp == 0).type(shared_exp.dtype)
    if shared_exp_round_method == "floor":
        shared_exp = torch.floor(torch.log2(shared_exp))
    elif shared_exp_round_method == "round":
        shared_exp = torch.log2(shared_exp).round()
    # 讲解：round2decimal调用本文件的1.75阈值策略。
    elif shared_exp_round_method == "round2decimal":
        shared_exp = round_to_decimal(shared_exp)
    else:
        raise Exception("Unrecognized round method!")

    # Restrict to [-emax, emax] range
    if ebits > 0:
        emax = 2 ** (ebits - 1) - 1
        # shared_exp = torch.clamp(shared_exp, -emax, emax)
        # Overflow to Inf
        # 讲解：超过可表达指数上界设NaN，低于下界夹到−emax。
        shared_exp[shared_exp > emax] = float("NaN")
        # Underflows are set to -127 which causes them to be
        # flushed to 0 later
        shared_exp[shared_exp < -emax] = -emax

    return shared_exp


```

**把选定轴拆成固定大小 block（原文件 140—198 行）**

规范化轴，插入一个块内维度，按 block_size 补零，再 reshape 为块数×块内长度。返回原始/补齐形状及变换后的轴，供量化后逆变换使用。

```python
def _reshape_to_blocks(A, axes, block_size):
    # 讲解：分块需要明确axes，不能省略。
    if axes is None:
        raise Exception("axes required in order to determine which dimension toapply block size to")
    if block_size == 0:
        raise Exception("block_size == 0 in _reshape_to_blocks")

    # Fix axes to be positive and sort them
    axes = [(x + len(A.shape) if x < 0 else x) for x in axes]
    assert all(x >= 0 for x in axes)
    axes = sorted(axes)

    # Add extra dimension for tiles
    for i in range(len(axes)):
        # 讲解：每插一个维度，后续轴索引随之右移。
        axes[i] += i  # Shift axes due to added dimensions
        A = torch.unsqueeze(A, dim=axes[i] + 1)

    # Pad to block_size
    orig_shape = A.size()
    pad = []
    for i in range(len(orig_shape)):
        pad += [0, 0]

    do_padding = False
    for axis in axes:
        pre_pad_size = orig_shape[axis]
        if isinstance(pre_pad_size, torch.Tensor):
            pre_pad_size = int(pre_pad_size.value)
        # Don't pad if the axis is short enough to fit inside one tile
        if pre_pad_size % block_size == 0:
            pad[2 * axis] = 0
        else:
            # 讲解：尾部不足一个block时补零到整块。
            pad[2 * axis] = block_size - pre_pad_size % block_size
            do_padding = True

    if do_padding:
        # 讲解：PyTorch pad 参数从末维开始，因此需要反转。
        pad = list(reversed(pad))
        A = torch.nn.functional.pad(A, pad, mode="constant")

    def _reshape(shape, reshape_block_size):
        for axis in axes:
            # Reshape to tiles if axis length > reshape_block_size
            if shape[axis] >= reshape_block_size:
                assert shape[axis] % reshape_block_size == 0
                shape[axis + 1] = reshape_block_size
                shape[axis] = shape[axis] // reshape_block_size
            # Otherwise preserve length and insert a 1 into the shape
            else:
                shape[axis + 1] = shape[axis]
                shape[axis] = 1
        return shape

    # Reshape to tiles
    padded_shape = A.size()
    # 讲解：把目标轴拆为块个数和块大小两个维度。
    reshape = _reshape(list(padded_shape), block_size)

    A = A.view(reshape)
    return A, axes, orig_shape, padded_shape


```

**撤销分块与安全缩放辅助函数（原文件 199—231 行）**

先恢复补齐前的多维结构，再切掉padding并去掉插入维度。左右移辅助函数用浮点乘除2的幂实现尾数缩放，并不是整数位运算；最小正规数由指数位数计算。

```python
def _undo_reshape_to_blocks(A, padded_shape, orig_shape, axes):
    # Undo tile reshaping
    A = A.view(padded_shape)
    # Undo padding
    # 讲解：只裁掉padding，不重排样本或权重元素。
    if not list(padded_shape) == list(orig_shape):
        slices = [slice(0, x) for x in orig_shape]
        A = A[slices]
    # 讲解：逆序squeeze，避免先移除前维导致后面轴偏移。
    for axis in reversed(axes):
        # Remove extra dimension
        A = torch.squeeze(A, dim=axis + 1)
    return A


# 讲解：缩放到便于尾数舍入的数值区间。
def _safe_lshift(x, bits, exp):
    if exp is None:
        return x * (2**bits)
    else:
        return x / (2**exp) * (2**bits)


def _safe_rshift(x, bits, exp):
    if exp is None:
        return x / (2**bits)
    else:
        return x / (2**bits) * (2**exp)


# 讲解：整数格式ebits=0时最小正规数返回0。
def _get_min_norm(ebits):
    """Valid for all float formats"""
    emin = 2 - (2 ** (ebits - 1))
    return 0 if ebits == 0 else 2**emin


```

**尾数舍入与可选夹紧（原文件 232—268 行）**

实现随机dither、向零方向floor绝对值、nearest和ties-to-even。floor分支对绝对值向下再恢复符号，因此对负数不是数学floor。clamp为真时按尾数字段范围夹紧。

```python
def _round_mantissa(A, bits, round, clamp=False):
    """
    Rounds mantissa to nearest bits depending on the rounding method 'round'
    Args:
      A     {PyTorch tensor} -- Input tensor
      round {str}            --  Rounding method
                                 "floor" rounds to the floor
                                 "nearest" rounds to ceil or floor, whichever is nearest
    Returns:
      A {PyTorch tensor} -- Tensor with mantissas rounded
    """

    # 讲解：dither使用随机张量，复现实验需由调用者管理随机种子。
    if round == "dither":
        rand_A = torch.rand_like(A, requires_grad=False)
        A = torch.sign(A) * torch.floor(torch.abs(A) + rand_A)
    # 讲解：负值也先取绝对值floor，因此该模式实际朝零舍入。
    elif round == "floor":
        A = torch.sign(A) * torch.floor(torch.abs(A))
    elif round == "nearest":
        A = torch.sign(A) * torch.floor(torch.abs(A) + 0.5)
    # 讲解：even对正负对称的半数平局采用偶数端。
    elif round == "even":
        absA = torch.abs(A)
        # find 0.5, 2.5, 4.5 ...
        maskA = ((absA - 0.5) % 2 == torch.zeros_like(A)).type(A.dtype)
        A = torch.sign(A) * (torch.floor(absA + 0.5) - maskA)
    else:
        raise Exception(f"Unrecognized round method {round}")

    # Clip values that cannot be expressed by the specified number of bits
    # 讲解：当前量化核心调用clamp=False，范围处理在后面按max_norm完成。
    if clamp:
        max_mantissa = 2 ** (bits - 1) - 1
        A = torch.clamp(A, -max_mantissa, max_mantissa)
    return A


# -------------------------------------------------------------------------
# Main funcs
# -------------------------------------------------------------------------
```

**逐元素低精度格式模拟核心（原文件 269—336 行）**

可选清零次正规值，计算各元素指数，将尾数放大、舍入再缩回，最后按格式范围截断或溢出为Inf。稀疏COO路径只取values，返回值未重建稀疏布局；特殊值代码中的等于NaN不能命中NaN。

```python
def _quantize_elemwise_core(
    A, bits, exp_bits, max_norm, round="nearest", saturate_normals=False, allow_denorm=True, custom_cuda=False
):
    """Core function used for element-wise quantization
    Arguments:
      A         {PyTorch tensor} -- A tensor to be quantized
      bits      {int}            -- Number of mantissa bits. Includes
                                    sign bit and implicit one for floats
      exp_bits  {int}            -- Number of exponent bits, 0 for ints
      max_norm  {float}          -- Largest representable normal number
      round     {str}            -- Rounding mode: (floor, nearest, even)
      saturate_normals {bool}    -- If True, normal numbers (i.e., not NaN/Inf)
                                    that exceed max norm are clamped.
                                    Must be True for correct MX conversion.
      allow_denorm     {bool}    -- If False, flush denorm numbers in the
                                    elem_format to zero.
    Returns:
      quantized tensor {PyTorch tensor} -- A tensor that has been quantized
    """
    A_is_sparse = A.is_sparse
    if A_is_sparse:
        # 讲解：只接受稀疏COO；但后面返回的是values张量而非重建稀疏tensor。
        if A.layout != torch.sparse_coo:
            raise NotImplementedError("Only COO layout sparse tensors are currently supported.")

        sparse_A = A.coalesce()
        A = sparse_A.values().clone()

    # Flush values < min_norm to zero if denorms are not allowed
    if not allow_denorm and exp_bits > 0:
        min_norm = _get_min_norm(exp_bits)
        out = (torch.abs(A) >= min_norm).type(A.dtype) * A
    else:
        out = A

    if exp_bits != 0:
        # 讲解：零值加1后取log2，避免产生负无穷指数。
        private_exp = torch.floor(torch.log2(torch.abs(A) + (A == 0).type(A.dtype)))

        # The minimum representable exponent for 8 exp bits is -126
        min_exp = -(2 ** (exp_bits - 1)) + 2
        private_exp = private_exp.clip(min=min_exp)
    else:
        private_exp = None

    # Scale up so appropriate number of bits are in the integer portion of the number
    # 讲解：把保留位移到整数部分，再执行尾数舍入。
    out = _safe_lshift(out, bits - 2, private_exp)

    out = _round_mantissa(out, bits, round, clamp=False)

    # Undo scaling
    out = _safe_rshift(out, bits - 2, private_exp)

    # Set values > max_norm to Inf if desired, else clamp them
    # 讲解：MX要求saturate_normals=True，有限溢出值夹到max_norm。
    if saturate_normals or exp_bits == 0:
        out = torch.clamp(out, min=-max_norm, max=max_norm)
    else:
        out = torch.where((torch.abs(out) > max_norm), torch.sign(out) * float("Inf"), out)

    # handle Inf/NaN
    out[A == float("Inf")] = float("Inf")
    out[A == -float("Inf")] = -float("Inf")
    # 讲解：NaN与自身不相等，此行不是完整NaN恢复逻辑。
    out[A == float("NaN")] = float("NaN")

    return out


# -------------------------------------------------------------------------
# Main funcs
# -------------------------------------------------------------------------
```

**quantize_mx 参数、格式与分块准备（原文件 337—371 行）**

8bit使用E4M3，4bit使用E2M1；mbits包含符号和隐含位的内部计数。调用方须传axes，负轴转正后再按block_size拆分。当前默认axes=None会在列表推导式失败。

```python
def quantize_mx(
    A,
    quant_bit,
    scale_bits=8,
    fp32_scale=False,
    shared_exp_method="max",
    # 讲解：签名虽然允许None，下面实际要求可迭代axes。
    axes=None,
    block_size=32,
    round="nearest",
    flush_fp32_subnorms=False,
    shared_exp_round_method="round2decimal",
    real_quant=False,
):
    """Function used for MX* quantization"""

    assert scale_bits > 0

    # Make sure axes is a list of non-negative numbers
    axes = [axes] if isinstance(axes, int) else axes
    # 讲解：调用时请显式传axes=[-1]等目标轴。
    axes = [x + A.ndim if x < 0 else x for x in axes]

    if quant_bit == 8:
        # 讲解：MXFP8元素最大正规值448。
        ebits, mbits, emax, max_norm = 4, 5, 8, 448.0  # e4m3
    elif quant_bit == 4:
        # 讲解：MXFP4 E2M1最大正规值6。
        ebits, mbits, emax, max_norm = 2, 3, 2, 6.0  # e2m1
    else:
        raise Exception("quant_bit must be 8 or 4")

    # Perform tiling to the hardware vector size
    if block_size > 0:
        # 讲解：分块后共享指数沿新增的块内轴归约。
        A, axes, orig_shape, padded_shape = _reshape_to_blocks(A, axes, block_size)

    ####################
    # Quantize
    ####################
```

**共享缩放、量化与实际/模拟输出（原文件 372—415 行）**

默认路径计算共享二进制指数并减去元素格式emax，限制scale指数范围，除去共享因子后做逐元素量化。real_quant返回存储tensor和偏置指数；模拟路径乘回共享因子并恢复原形状。fp32_scale分支使用浮点比例，是不同表示。

```python
    # 讲解：fp32_scale=True计算浮点scale；不能和偏置指数返回契约混读。
    if fp32_scale:
        for axis in axes:
            shared_exp, _ = torch.max(torch.abs(A), dim=axis, keepdim=True)
        scale = shared_exp / max_norm
        A = A / scale
    else:
        # 讲解：block_size>0时，新增的块内轴是原axes+1。
        shared_exp_axes = [x + 1 for x in axes] if block_size > 0 else axes

        # Get shared exponents
        shared_exp = _shared_exponents(
            A, method=shared_exp_method, axes=shared_exp_axes, ebits=0, shared_exp_round_method=shared_exp_round_method
        )

        # Flush subnormal FP32 inputs to zero
        if flush_fp32_subnorms:
            A = A * (shared_exp > -FP32_EXPONENT_BIAS).type(A.dtype)

        # Offset the max exponent by the largest representable exponent
        # in the element data format
        # 讲解：减去emax，使组内最大值能落入目标元素范围。
        shared_exp = shared_exp - emax

        scale_emax = 2 ** (scale_bits - 1) - 1
        shared_exp[shared_exp > scale_emax] = float("NaN")
        shared_exp[shared_exp < -scale_emax] = -scale_emax

        # 讲解：真正的量化输入是除掉共享2幂scale后的数值。
        A = A / (2**shared_exp)

    A = _quantize_elemwise_core(
        A, mbits, ebits, max_norm, round=round, allow_denorm=True, saturate_normals=True, custom_cuda=False
    )
    if real_quant:
        if block_size:
            A = _undo_reshape_to_blocks(A, padded_shape, orig_shape, axes)
        # 讲解：即使quant_bit=4也先转float8；调用方需另行FP4编码和打包。
        return A.to(torch.float8_e4m3fn), (shared_exp + 127).to(torch.uint8).squeeze(-1)
    if fp32_scale:
        A = A * scale
    else:
        # 讲解：默认模拟模式把scale乘回，返回近似重建的浮点权重。
        A = A * (2**shared_exp)

    # Undo tile reshaping
    if block_size:
        A = _undo_reshape_to_blocks(A, padded_shape, orig_shape, axes)

    return A, shared_exp
```


## 9. patch_vllm_ascend030.py

为固定审计版本的 vllm-ascend 0.30 DeepSeek-V4 实现安装异构专家数兼容补丁。模型目录只读，真正可能修改的是目标 Python 环境安装包中的 models/deepseek_v4/model.py；补丁不修改模型权重，也不负责路由采集。

来源：[patch_vllm_ascend030.py](patch_vllm_ascend030.py)；178 行；SHA256 `bae0be7f89851bfa3529ea427c704130f6216d7bac317dd825563eb1c30ac06f`。

### 1. 用法

依赖Python标准库，以及能定位 vllm_ascend 的目标环境；补丁文件位于 `small_for_large/patches/vllm_ascend030_heterogeneous_experts.patch`，必须保留。模型要求43层、3个hash层、每token选6专家、PP1、hash层256专家且其余40层TopN、TopN处于6..256，并且每层专家数可被实际EP整除，quantization_config为空。这里只检查配置，权重结构可另外调用check_pruning_artifacts。

```bash
MODEL=/path/to/pruned-model
# 只检查：在将来运行vLLM的同一环境内验证模型和待修改源码，不落盘。
python3 util/patch_vllm_ascend030.py \
  --model "$MODEL" --ep-size 16 --pipeline-parallel-size 1 --check

# 安装：会修改该环境内已安装的model.py，并先保存审计原版备份。
# 确认操作的环境就是本次目标运行时，再执行这一用法。
python3 util/patch_vllm_ascend030.py \
  --model "$MODEL" --ep-size 16 --pipeline-parallel-size 1

# 指定源码副本做离线检查；该路径主要用于CPU验证/指定目标文件。
python3 util/patch_vllm_ascend030.py \
  --model "$MODEL" --ep-size 16 \
  --source /path/to/audited/model.py --check

# 查看CLI定义，不安装补丁。
python3 util/patch_vllm_ascend030.py --help
```

仅接受源码SHA256等于脚本固定的原版或补丁版，其他修改过的版本会拒绝。`--check` 状态为 ready_to_patch 或 already_patched；正常安装状态为 patched，重复安装为already_patched。备份命名为 `model.py.before_pruning_<原版摘要前12位>.bak`；已有备份也必须校验为原版。脚本没有回滚CLI，内部reverse只是核对已打补丁源码可恢复到审计原文。补丁通过编译只证明CPU侧源码兼容检查通过，不代表NPU服务可启动、推理数值正确或任务准确率达标。

### 2. 代码讲解

以下按源文件顺序覆盖全部 178 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**固定源码摘要与补丁路径（原文件 1—33 行）**

用两份固定SHA256界定仅接受的安装状态；补丁路径相对当前脚本的上级small_for_large定位。统一require和digest用于后续拒绝未知源码或异常模型配置。

```python
#!/usr/bin/env python3
"""Install the pinned DeepSeek-V4 heterogeneous-expert compatibility patch.

This changes the container's model implementation, not checkpoint bytes or
routed-expert capture. It requires the exact audited vllm-ascend 0.30 source.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import tempfile
from pathlib import Path


# 讲解：只有这一份原版源码字节可被安装补丁。
ORIGINAL_SHA256 = "7fdfedc44a328fde9913b281cca36b13f70c6777b9762857ed5ff07626a842cd"
# 讲解：已经是此摘要时判为已安装，支持幂等调用。
PATCHED_SHA256 = "5de2a1aa8fbc66fb788b54f075457110c806e6eab1ee99fb0ed7997c3aa6a328"
# 讲解：不是联网获取补丁，而是读取同仓库patches目录中的固定文件。
PATCH_PATH = Path(__file__).resolve().parents[1] / "patches" / "vllm_ascend030_heterogeneous_experts.patch"
HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


```

**在内存精确应用 unified diff（原文件 34—73 行）**

解析hunk头与行数，严格匹配上下文后复制/删除/插入行。reverse会对调+/-并使用新文件坐标；不调用shell patch命令，也不做模糊匹配。

```python
def apply_diff(source, patch, *, reverse=False):
    """Apply this single-file unified diff using exact lines, without a shell."""
    # 讲解：保留换行符，以便最终摘要严格对应原始字节。
    original = source.decode("utf-8").splitlines(keepends=True)
    lines = patch.decode("utf-8").splitlines(keepends=True)
    result, cursor, index, hunks = [], 0, 0, 0
    while index < len(lines):
        match = HUNK.match(lines[index])
        if match is None:
            index += 1
            continue
        old_start, old_count, new_start, new_count = (
            int(value) if value is not None else 1 for value in match.groups()
        )
        # 讲解：正向使用旧文件坐标，反向使用新文件坐标。
        start = (new_start if reverse else old_start) - 1
        require(cursor <= start <= len(original), "Patch hunk position is invalid")
        result.extend(original[cursor:start])
        cursor, consumed, produced = start, 0, 0
        index += 1
        while index < len(lines) and lines[index][:1] in (" ", "+", "-"):
            operation, value = lines[index][0], lines[index][1:]
            # 讲解：reverse把增加与删除互换。
            if reverse:
                operation = {"+": "-", "-": "+", " ": " "}[operation]
            if operation in (" ", "-"):
                # 讲解：任一上下文行不一致即拒绝，避免误打其他版本源码。
                require(cursor < len(original) and original[cursor] == value,
                        "Patch context does not match the pinned source")
                cursor += 1
                consumed += 1
            if operation in (" ", "+"):
                result.append(value)
                produced += 1
            index += 1
        # 讲解：实际消耗/生成行数必须和hunk头一致。
        require(consumed == (new_count if reverse else old_count)
                and produced == (old_count if reverse else new_count),
                "Patch hunk line counts are invalid")
        hunks += 1
    require(hunks > 0, "Compatibility patch contains no hunks")
    result.extend(original[cursor:])
    return "".join(result).encode("utf-8")


```

**识别安装状态并验证异构专家模型配置（原文件 74—109 行）**

若是补丁版则逆向恢复出原版，再验摘要；未知状态立即拒绝。模型配置限定43/3/6几何、PP1、每层[256×3,TopN×40]且都可被EP整除，并要求已去量化配置。

```python
def original_source(source_path):
    """Return audited original bytes from either accepted installation state."""
    data = Path(source_path).read_bytes()
    actual = digest(data)
    if actual == ORIGINAL_SHA256:
        return data
    # 讲解：任何第三种源码摘要都视为未知修改，不尝试兼容。
    require(actual == PATCHED_SHA256,
            f"Unknown vllm-ascend model source SHA256: {actual}; refusing to modify it")
    # 讲解：内部逆补丁用于核验原文，不是用户回滚操作。
    original = apply_diff(data, PATCH_PATH.read_bytes(), reverse=True)
    require(digest(original) == ORIGINAL_SHA256, "Reverse patch SHA256 mismatch")
    return original


def validate_model(model, ep_size, pipeline_parallel_size=1):
    require(isinstance(ep_size, int) and not isinstance(ep_size, bool) and ep_size > 0,
            "--ep-size must be a positive integer")
    # 讲解：当前兼容路径只支持pipeline_parallel_size=1。
    require(pipeline_parallel_size == 1, "Pruned runtime requires PP1")
    root = Path(model).expanduser().resolve()
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    top_k = config.get("n_routed_experts")
    require(isinstance(top_k, int) and not isinstance(top_k, bool) and 6 <= top_k <= 256,
            "Model n_routed_experts must be an integer between 6 and 256")
    require(config.get("num_hidden_layers") == 43 and config.get("num_hash_layers") == 3
            and config.get("num_experts_per_tok") == 6,
            "Only the audited DeepSeek-V4 43-layer, 3-hash-layer, top-6 layout is supported")
    # 讲解：每层专家数列表必须精确符合hash256+learnedTopN。
    counts = config.get("num_experts_per_layer")
    require(isinstance(counts, list)
            and all(isinstance(n, int) and not isinstance(n, bool) for n in counts)
            and counts == [256] * 3 + [top_k] * 40,
            "Model must retain 256 experts in hash layers and TopN in learned layers")
    # 讲解：要求count % EP == 0，不能仅保证总NPU数看起来匹配。
    require(all(count % ep_size == 0 for count in counts),
            f"Every layer's expert count must divide evenly across EP={ep_size}")
    # 讲解：拒绝带有效quantization_config的模型配置。
    require(not config.get("quantization_config"), "This compatibility path requires dequantized weights")
    return {"model": str(root), "ep_size": ep_size, "num_experts_per_layer": counts}


```

**定位安装包、预演并保存审计备份（原文件 110—145 行）**

只查顶层包位置，不导入NPU相关model模块。安装前在内存重新应用补丁并compile验证。check或already_patched不写文件；真正安装用xb独占创建原版备份，已有备份必须摘要匹配。

```python
def discover_source():
    # Find only the top-level package: do not import its GPU-dependent model.
    # 讲解：find_spec只定位包，避免导入DeepSeek-V4设备模型。
    specification = importlib.util.find_spec("vllm_ascend")
    require(specification is not None and specification.submodule_search_locations,
            "Cannot locate the installed vllm_ascend package; run this inside the target container")
    locations = list(specification.submodule_search_locations)
    require(len(locations) == 1, "Ambiguous vllm_ascend package locations")
    return Path(locations[0]) / "models" / "deepseek_v4" / "model.py"


def install(source_path, *, check=False):
    source_path = Path(source_path).expanduser().resolve(strict=True)
    data = source_path.read_bytes()
    actual = digest(data)
    require(actual in (ORIGINAL_SHA256, PATCHED_SHA256),
            f"Unknown vllm-ascend model source SHA256: {actual}; refusing to modify it")
    original = original_source(source_path)
    patched = apply_diff(original, PATCH_PATH.read_bytes())
    require(digest(patched) == PATCHED_SHA256, "Forward patch SHA256 mismatch")
    # 讲解：compile验证Python语法，不执行模型代码。
    compile(patched, str(source_path), "exec")
    report = {"source": str(source_path), "source_sha256": actual,
              "patched_sha256": PATCHED_SHA256,
              "scope": "CPU source compatibility only; NPU serving and task accuracy require separate validation"}
    # 讲解：--check和已安装状态直接返回，无安装写入。
    if check or actual == PATCHED_SHA256:
        report["status"] = "already_patched" if actual == PATCHED_SHA256 else "ready_to_patch"
        return report
    # 讲解：备份名包含审计原版摘要前12位，便于识别来源。
    backup = source_path.with_name(source_path.name + ".before_pruning_" + ORIGINAL_SHA256[:12] + ".bak")
    try:
        with backup.open("xb") as handle:
            handle.write(original)
            handle.flush()
            os.fsync(handle.fileno())
        shutil.copystat(source_path, backup)
    except FileExistsError:
        # 讲解：已有备份不覆盖；必须仍然是固定审计原文。
        require(digest(backup.read_bytes()) == ORIGINAL_SHA256, "Existing backup is not the audited original")
    temporary = None
```

**原子替换源码、最终校验与 CLI（原文件 146—178 行）**

在同目录写临时文件，fsync并复制权限/时间属性；替换前再次检查源码没被并发修改，replace后验证补丁版摘要，最后输出模型和安装报告。CLI model与ep-size必填。

```python
    try:
        # 讲解：临时文件建在目标同目录，便于最终原子替换。
        with tempfile.NamedTemporaryFile(dir=source_path.parent, prefix=source_path.name + ".pruning_",
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(patched)
            handle.flush()
            os.fsync(handle.fileno())
        shutil.copystat(source_path, temporary)
        # 讲解：操作中若其他进程改了源文件，拒绝覆盖其更新。
        require(digest(source_path.read_bytes()) == actual, "Model source changed during patch installation")
        # 讲解：这里真正写入安装包model.py，不修改checkpoint字节。
        temporary.replace(source_path)
    finally:
        # 讲解：异常或正常退出后清理仍存在的临时文件。
        if temporary is not None and temporary.exists():
            temporary.unlink()
    require(digest(source_path.read_bytes()) == PATCHED_SHA256, "Installed model source SHA256 mismatch")
    report.update(status="patched", backup=str(backup), source_sha256=PATCHED_SHA256)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Pruned checkpoint directory; read only")
    parser.add_argument("--ep-size", required=True, type=int, help="Actual expert parallel group size")
    parser.add_argument("--pipeline-parallel-size", type=int, default=1)
    parser.add_argument("--source", help="Explicit model.py path, primarily for CPU testing")
    # 讲解：--check只验证，不保存备份也不替换源码。
    parser.add_argument("--check", action="store_true", help="Validate both inputs without modifying source")
    args = parser.parse_args()
    # 讲解：先验证模型几何，再定位/检查/安装运行时源码补丁。
    model = validate_model(args.model, args.ep_size, args.pipeline_parallel_size)
    report = install(args.source or discover_source(), check=args.check)
    print(json.dumps({**report, **model}, ensure_ascii=False))


if __name__ == "__main__":
    main()
```


## 10. upstream_v0.10.0/gsm8k.py

GSM8K 预处理的上游参考版本。

来源：[upstream_v0.10.0/gsm8k.py](upstream_v0.10.0/gsm8k.py)；105 行；SHA256 `b67a4b58eb97a1a8c5f4157072296798668af13d2db0958b921cfff1f4938975`。

### 1. 用法

这是历史参考副本；需要 datasets、Parquet 写入依赖和可导入的 verl。参数与当前同名入口相似，但历史身份约定不同。本版只在 extra_info.index 保存 split 内编号，没有顶层 id。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
# 查看本副本实际支持的参数；不会下载数据。
python3 "util/upstream_v0.10.0/gsm8k.py" --help

# 以下为历史复现示例：传入可由 datasets.load_dataset 加载的原始 GSM8K 路径。
# 输出目录使用独立位置；不是一个已经存在的 train.parquet 文件。
mkdir -p "$RUN_DIR/history-gsm8k"
python3 "util/upstream_v0.10.0/gsm8k.py" \
  --local_dataset_path "$GSM8K_DATASET_PATH" \
  --local_save_dir "$RUN_DIR/history-gsm8k"

# 省略 local_dataset_path 时会加载 openai/gsm8k 的 main 配置，可能联网。
# hdfs_dir 还可把本地输出目录复制至 HDFS；local_dir 是已弃用但优先的别名。
```

保存操作会覆盖目标同名 Parquet；代码未展开 Python 字符串中的 ~，示例应使用已经展开的绝对路径。

### 2. 代码讲解

以下按源文件顺序覆盖全部 105 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**许可证、导入与数据集职责（原文件 1—26 行）**

保留 Apache 许可证；argparse 管理命令行，datasets 负责加载和映射，verl 的 HDFS 工具只在用户提供 HDFS 目标时使用。

```python
# 讲解：保留 Apache 许可证；argparse 管理命令行，datasets 负责加载和映射，verl 的 HDFS 工具只在用户提供 HDFS 目标时使用。
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Preprocess the GSM8k dataset to parquet format
"""

import argparse
import os
import re

import datasets

from verl.utils.hdfs_io import copy, makedirs


```

**从标准答案提取数值（原文件 27—34 行）**

正则寻找 #### 后的带符号数字，断言必须匹配，然后删除千位逗号；这是生成监督答案，不是对模型输出打分。

```python
# 讲解：正则寻找 #### 后的带符号数字，断言必须匹配，然后删除千位逗号；这是生成监督答案，不是对模型输出打分。
def extract_solution(solution_str):
    solution = re.search("#### (\\-?[0-9\\.\\,]+)", solution_str)
    assert solution is not None
    final_solution = solution.group(0)
    final_solution = final_solution.split("#### ")[1].replace(",", "")
    return final_solution


```

**解析路径并加载 train/test（原文件 35—58 行）**

local_dataset_path 给出时作为 datasets.load_dataset 的数据源，否则使用 openai/gsm8k；两条路径都选择 main 配置，并要求 train/test 两个 split。

```python
# 讲解：local_dataset_path 给出时作为 datasets.load_dataset 的数据源，否则使用 openai/gsm8k；两条路径都选择 main 配置，并要求 train/test 两个 split。
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default=None, help="The save directory for the preprocessed dataset.")
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument("--local_dataset_path", default=None, help="The local path to the raw dataset, if it exists.")
    parser.add_argument(
        "--local_save_dir", default="~/data/gsm8k", help="The save directory for the preprocessed dataset."
    )

    args = parser.parse_args()
    local_dataset_path = args.local_dataset_path

    data_source = "openai/gsm8k"

    if local_dataset_path is not None:
        dataset = datasets.load_dataset(local_dataset_path, "main")
    else:
        dataset = datasets.load_dataset(data_source, "main")

    train_dataset = dataset["train"]
    test_dataset = dataset["test"]

    instruction_following = 'Let\'s think step by step and output the final answer after "####".'

```

**映射消息、答案与身份元数据（原文件 59—90 行）**

闭包捕获 split，with_indices 提供原始 split 内行号；取出 question/answer 并保存原文，把 user 消息、math 能力和规则答案组成新记录。此版本没有顶层 id，编号保存在 extra_info.index。字面提示词要求 step by step，并在 #### 后输出答案；这不等于配置服务端 thinking 开关。

```python
    # 讲解：闭包捕获 split，with_indices 提供原始 split 内行号；取出 question/answer 并保存原文，把 user 消息、math 能力和规则答案组成新记录。此版本没有顶层 id，编号保存在 extra_info.index。字面提示词要求 step by step，并在 #### 后输出答案；这不等于配置服务端 thinking 开关。
    # add a row to each data item that represents a unique id
    def make_map_fn(split):
        def process_fn(example, idx):
            question_raw = example.pop("question")

            question = question_raw + " " + instruction_following

            answer_raw = example.pop("answer")
            solution = extract_solution(answer_raw)
            data = {
                "data_source": data_source,
                "prompt": [
                    {
                        "role": "user",
                        "content": question,
                    }
                ],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": solution},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": answer_raw,
                    "question": question_raw,
                },
            }
            return data

        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn("train"), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True)
```

**保存 Parquet 与可选 HDFS 复制（原文件 91—105 行）**

分别映射 train/test，local_dir 非空时覆盖 local_save_dir 的选择并打印弃用提示；写出 train.parquet/test.parquet，配置 hdfs_dir 才执行远端复制。

```python
# 讲解：分别映射 train/test，local_dir 非空时覆盖 local_save_dir 的选择并打印弃用提示；写出 train.parquet/test.parquet，配置 hdfs_dir 才执行远端复制。

    hdfs_dir = args.hdfs_dir
    local_save_dir = args.local_dir
    if local_save_dir is not None:
        print("Warning: Argument 'local_dir' is deprecated. Please use 'local_save_dir' instead.")
    else:
        local_save_dir = args.local_save_dir

    train_dataset.to_parquet(os.path.join(local_save_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(local_save_dir, "test.parquet"))

    if hdfs_dir is not None:
        makedirs(hdfs_dir)

        copy(src=local_save_dir, dst=hdfs_dir)
```


## 11. .backups/gsm8k_incremental_20261224T015506Z_1798077306232718490/gsm8k.py

加入增量机制前保存的数据预处理历史备份，不参与当前阶段脚本调用。

来源：[.backups/gsm8k_incremental_20261224T015506Z_1798077306232718490/gsm8k.py](.backups/gsm8k_incremental_20261224T015506Z_1798077306232718490/gsm8k.py)；105 行；SHA256 `b67a4b58eb97a1a8c5f4157072296798668af13d2db0958b921cfff1f4938975`。

### 1. 用法

这是历史参考副本；需要 datasets、Parquet 写入依赖和可导入的 verl。参数与当前同名入口相似，但历史身份约定不同。本版只在 extra_info.index 保存 split 内编号，没有顶层 id。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
# 查看本副本实际支持的参数；不会下载数据。
python3 "util/.backups/gsm8k_incremental_20261224T015506Z_1798077306232718490/gsm8k.py" --help

# 以下为历史复现示例：传入可由 datasets.load_dataset 加载的原始 GSM8K 路径。
# 输出目录使用独立位置；不是一个已经存在的 train.parquet 文件。
mkdir -p "$RUN_DIR/history-gsm8k"
python3 "util/.backups/gsm8k_incremental_20261224T015506Z_1798077306232718490/gsm8k.py" \
  --local_dataset_path "$GSM8K_DATASET_PATH" \
  --local_save_dir "$RUN_DIR/history-gsm8k"

# 省略 local_dataset_path 时会加载 openai/gsm8k 的 main 配置，可能联网。
# hdfs_dir 还可把本地输出目录复制至 HDFS；local_dir 是已弃用但优先的别名。
```

保存操作会覆盖目标同名 Parquet；代码未展开 Python 字符串中的 ~，示例应使用已经展开的绝对路径。

### 2. 代码讲解

以下按源文件顺序覆盖全部 105 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**许可证、导入与数据集职责（原文件 1—26 行）**

保留 Apache 许可证；argparse 管理命令行，datasets 负责加载和映射，verl 的 HDFS 工具只在用户提供 HDFS 目标时使用。

```python
# 讲解：保留 Apache 许可证；argparse 管理命令行，datasets 负责加载和映射，verl 的 HDFS 工具只在用户提供 HDFS 目标时使用。
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Preprocess the GSM8k dataset to parquet format
"""

import argparse
import os
import re

import datasets

from verl.utils.hdfs_io import copy, makedirs


```

**从标准答案提取数值（原文件 27—34 行）**

正则寻找 #### 后的带符号数字，断言必须匹配，然后删除千位逗号；这是生成监督答案，不是对模型输出打分。

```python
# 讲解：正则寻找 #### 后的带符号数字，断言必须匹配，然后删除千位逗号；这是生成监督答案，不是对模型输出打分。
def extract_solution(solution_str):
    solution = re.search("#### (\\-?[0-9\\.\\,]+)", solution_str)
    assert solution is not None
    final_solution = solution.group(0)
    final_solution = final_solution.split("#### ")[1].replace(",", "")
    return final_solution


```

**解析路径并加载 train/test（原文件 35—58 行）**

local_dataset_path 给出时作为 datasets.load_dataset 的数据源，否则使用 openai/gsm8k；两条路径都选择 main 配置，并要求 train/test 两个 split。

```python
# 讲解：local_dataset_path 给出时作为 datasets.load_dataset 的数据源，否则使用 openai/gsm8k；两条路径都选择 main 配置，并要求 train/test 两个 split。
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default=None, help="The save directory for the preprocessed dataset.")
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument("--local_dataset_path", default=None, help="The local path to the raw dataset, if it exists.")
    parser.add_argument(
        "--local_save_dir", default="~/data/gsm8k", help="The save directory for the preprocessed dataset."
    )

    args = parser.parse_args()
    local_dataset_path = args.local_dataset_path

    data_source = "openai/gsm8k"

    if local_dataset_path is not None:
        dataset = datasets.load_dataset(local_dataset_path, "main")
    else:
        dataset = datasets.load_dataset(data_source, "main")

    train_dataset = dataset["train"]
    test_dataset = dataset["test"]

    instruction_following = 'Let\'s think step by step and output the final answer after "####".'

```

**映射消息、答案与身份元数据（原文件 59—90 行）**

闭包捕获 split，with_indices 提供原始 split 内行号；取出 question/answer 并保存原文，把 user 消息、math 能力和规则答案组成新记录。此版本没有顶层 id，编号保存在 extra_info.index。字面提示词要求 step by step，并在 #### 后输出答案；这不等于配置服务端 thinking 开关。

```python
    # 讲解：闭包捕获 split，with_indices 提供原始 split 内行号；取出 question/answer 并保存原文，把 user 消息、math 能力和规则答案组成新记录。此版本没有顶层 id，编号保存在 extra_info.index。字面提示词要求 step by step，并在 #### 后输出答案；这不等于配置服务端 thinking 开关。
    # add a row to each data item that represents a unique id
    def make_map_fn(split):
        def process_fn(example, idx):
            question_raw = example.pop("question")

            question = question_raw + " " + instruction_following

            answer_raw = example.pop("answer")
            solution = extract_solution(answer_raw)
            data = {
                "data_source": data_source,
                "prompt": [
                    {
                        "role": "user",
                        "content": question,
                    }
                ],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": solution},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": answer_raw,
                    "question": question_raw,
                },
            }
            return data

        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn("train"), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True)
```

**保存 Parquet 与可选 HDFS 复制（原文件 91—105 行）**

分别映射 train/test，local_dir 非空时覆盖 local_save_dir 的选择并打印弃用提示；写出 train.parquet/test.parquet，配置 hdfs_dir 才执行远端复制。

```python
# 讲解：分别映射 train/test，local_dir 非空时覆盖 local_save_dir 的选择并打印弃用提示；写出 train.parquet/test.parquet，配置 hdfs_dir 才执行远端复制。

    hdfs_dir = args.hdfs_dir
    local_save_dir = args.local_dir
    if local_save_dir is not None:
        print("Warning: Argument 'local_dir' is deprecated. Please use 'local_save_dir' instead.")
    else:
        local_save_dir = args.local_save_dir

    train_dataset.to_parquet(os.path.join(local_save_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(local_save_dir, "test.parquet"))

    if hdfs_dir is not None:
        makedirs(hdfs_dir)

        copy(src=local_save_dir, dst=hdfs_dir)
```


## 12. .backups/index_dataset_sha_20261224T025034Z_1798080634947333650/gsm8k.py

早期增量流程使用的数据预处理备份，具有顶层 id。

来源：[.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/gsm8k.py](.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/gsm8k.py)；109 行；SHA256 `d2d015daf4974674049fccc8afd78d4a5961b571d04f273ba0c31114a60bfc06`。

### 1. 用法

这是历史参考副本；需要 datasets、Parquet 写入依赖和可导入的 verl。参数与当前同名入口相似，但历史身份约定不同。本版给每个 split 增加顶层 id，train/test 的编号各自从零开始，不能直接拼接后当作全局唯一 ID。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
# 查看本副本实际支持的参数；不会下载数据。
python3 "util/.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/gsm8k.py" --help

# 以下为历史复现示例：传入可由 datasets.load_dataset 加载的原始 GSM8K 路径。
# 输出目录使用独立位置；不是一个已经存在的 train.parquet 文件。
mkdir -p "$RUN_DIR/history-gsm8k"
python3 "util/.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/gsm8k.py" \
  --local_dataset_path "$GSM8K_DATASET_PATH" \
  --local_save_dir "$RUN_DIR/history-gsm8k"

# 省略 local_dataset_path 时会加载 openai/gsm8k 的 main 配置，可能联网。
# hdfs_dir 还可把本地输出目录复制至 HDFS；local_dir 是已弃用但优先的别名。
```

保存操作会覆盖目标同名 Parquet；代码未展开 Python 字符串中的 ~，示例应使用已经展开的绝对路径。

### 2. 代码讲解

以下按源文件顺序覆盖全部 109 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**许可证、导入与数据集职责（原文件 1—29 行）**

保留 Apache 许可证；argparse 管理命令行，datasets 负责加载和映射，verl 的 HDFS 工具只在用户提供 HDFS 目标时使用。

```python
# 讲解：保留 Apache 许可证；argparse 管理命令行，datasets 负责加载和映射，verl 的 HDFS 工具只在用户提供 HDFS 目标时使用。
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Preprocess the GSM8k dataset to parquet format

Based on verl v0.10.0, commit 769b3e600203af5257caad7b7cdb4588b75e4e2e.
Each split has stable top-level integer ids 0..N-1 before any selection.
"""

import argparse
import os
import re

import datasets

from verl.utils.hdfs_io import copy, makedirs


```

**从标准答案提取数值（原文件 30—37 行）**

正则寻找 #### 后的带符号数字，断言必须匹配，然后删除千位逗号；这是生成监督答案，不是对模型输出打分。

```python
# 讲解：正则寻找 #### 后的带符号数字，断言必须匹配，然后删除千位逗号；这是生成监督答案，不是对模型输出打分。
def extract_solution(solution_str):
    solution = re.search("#### (\\-?[0-9\\.\\,]+)", solution_str)
    assert solution is not None
    final_solution = solution.group(0)
    final_solution = final_solution.split("#### ")[1].replace(",", "")
    return final_solution


```

**解析路径并加载 train/test（原文件 38—61 行）**

local_dataset_path 给出时作为 datasets.load_dataset 的数据源，否则使用 openai/gsm8k；两条路径都选择 main 配置，并要求 train/test 两个 split。

```python
# 讲解：local_dataset_path 给出时作为 datasets.load_dataset 的数据源，否则使用 openai/gsm8k；两条路径都选择 main 配置，并要求 train/test 两个 split。
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default=None, help="The save directory for the preprocessed dataset.")
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument("--local_dataset_path", default=None, help="The local path to the raw dataset, if it exists.")
    parser.add_argument(
        "--local_save_dir", default="~/data/gsm8k", help="The save directory for the preprocessed dataset."
    )

    args = parser.parse_args()
    local_dataset_path = args.local_dataset_path

    data_source = "openai/gsm8k"

    if local_dataset_path is not None:
        dataset = datasets.load_dataset(local_dataset_path, "main")
    else:
        dataset = datasets.load_dataset(data_source, "main")

    train_dataset = dataset["train"]
    test_dataset = dataset["test"]

    instruction_following = 'Let\'s think step by step and output the final answer after "####".'

```

**映射消息、答案与身份元数据（原文件 62—94 行）**

闭包捕获 split，with_indices 提供原始 split 内行号；取出 question/answer 并保存原文，把 user 消息、math 能力和规则答案组成新记录。此历史版本另外保存顶层 id=idx。字面提示词要求 step by step，并在 #### 后输出答案；这不等于配置服务端 thinking 开关。

```python
    # 讲解：闭包捕获 split，with_indices 提供原始 split 内行号；取出 question/answer 并保存原文，把 user 消息、math 能力和规则答案组成新记录。此历史版本另外保存顶层 id=idx。字面提示词要求 step by step，并在 #### 后输出答案；这不等于配置服务端 thinking 开关。
    # add a row to each data item that represents a unique id
    def make_map_fn(split):
        def process_fn(example, idx):
            question_raw = example.pop("question")

            question = question_raw + " " + instruction_following

            answer_raw = example.pop("answer")
            solution = extract_solution(answer_raw)
            data = {
                "id": idx,
                "data_source": data_source,
                "prompt": [
                    {
                        "role": "user",
                        "content": question,
                    }
                ],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": solution},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": answer_raw,
                    "question": question_raw,
                },
            }
            return data

        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn("train"), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True)
```

**保存 Parquet 与可选 HDFS 复制（原文件 95—109 行）**

分别映射 train/test，local_dir 非空时覆盖 local_save_dir 的选择并打印弃用提示；写出 train.parquet/test.parquet，配置 hdfs_dir 才执行远端复制。

```python
# 讲解：分别映射 train/test，local_dir 非空时覆盖 local_save_dir 的选择并打印弃用提示；写出 train.parquet/test.parquet，配置 hdfs_dir 才执行远端复制。

    hdfs_dir = args.hdfs_dir
    local_save_dir = args.local_dir
    if local_save_dir is not None:
        print("Warning: Argument 'local_dir' is deprecated. Please use 'local_save_dir' instead.")
    else:
        local_save_dir = args.local_save_dir

    train_dataset.to_parquet(os.path.join(local_save_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(local_save_dir, "test.parquet"))

    if hdfs_dir is not None:
        makedirs(hdfs_dir)

        copy(src=local_save_dir, dst=hdfs_dir)
```


## 13. upstream_v0.10.0/main_generation_server.py

上游 v0.10.0 批量生成参考文件：Ray 启动 rollout 副本，全部请求结束后一次写出 Parquet；没有当前 JSONL 逐样本恢复与原生路由提交机制。

来源：[upstream_v0.10.0/main_generation_server.py](upstream_v0.10.0/main_generation_server.py)；193 行；SHA256 `8c4cfe2462207e860f5fd7822ca613c0c49ba5add42732baaf2752948f2ae6bb`。

### 1. 用法

依赖匹配的 verl、Ray、Hydra、OmegaConf、pandas、aiohttp 和 OpenAI 类型定义。此文件相对 config 路径在当前参考目录中缺失，直接调用不能假定可用。复现时显式给出安装版配置路径，并先查看展开配置。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
# 仅用于匹配的历史 verl 环境；此目录本身没有 config 子目录。
VERL_CONFIG_DIR="$(python3 -c 'import pathlib, verl; print(pathlib.Path(verl.__file__).resolve().parent / "trainer" / "config")')"
# 只检查历史入口配置，不启动模型；其依赖仍需可导入。
python3 util/upstream_v0.10.0/main_generation_server.py --config-path "$VERL_CONFIG_DIR" --cfg job

# 历史生成模板：需匹配历史 rollout 配置和已分配的设备。
# 输出是 Parquet，所有请求结束前不会提交逐条结果。
python3 util/upstream_v0.10.0/main_generation_server.py --config-path "$VERL_CONFIG_DIR" \
  data.train_files="$DATA_DIR/train.parquet" \
  +data.output_path="$RUN_DIR/history-responses.parquet" \
  actor_rollout_ref.model.path="$SOURCE_MODEL" \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.temperature=1.0

# 多候选生成需 n>1 且 temperature 不为0；没有 --selection/--resume-path 选项。
```

副本数只除以 TP；它不具备后续备份中 TP×DP×PP 的分配校验。不要把它当作当前 02 阶段的替代入口。

### 2. 代码讲解

以下按源文件顺序覆盖全部 193 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**依赖与进程环境（原文件 1—37 行）**

许可证后导入异步 HTTP、Ray 与配置库；设置 NCCL_DEBUG 和 TOKENIZERS_PARALLELISM，主入口随后把相应环境传给 Ray worker。

```python
# 讲解：许可证后导入异步 HTTP、Ray 与配置库；设置 NCCL_DEBUG 和 TOKENIZERS_PARALLELISM，主入口随后把相应环境传给 Ray worker。
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Generate responses given a dataset of prompts
"""

import os

import aiohttp
import hydra
import numpy as np
import ray

os.environ["NCCL_DEBUG"] = "WARN"
os.environ["TOKENIZERS_PARALLELISM"] = "true"
# os.environ['TORCH_COMPILE_DISABLE'] = '1'

import asyncio
from pprint import pprint

import pandas as pd
from omegaconf import OmegaConf
from openai.types.chat import ChatCompletion

from verl.utils.hdfs_io import makedirs
from verl.workers.rollout.replica import get_rollout_replica_class
```

**启动 rollout 副本（原文件 38—65 行）**

设备总数除以 tensor_model_parallel_size 得到副本数；逐个创建 rollout server，再并发等待 init_standalone，返回 actor 句柄和地址以维持服务存活。

```python
# 讲解：设备总数除以 tensor_model_parallel_size 得到副本数；逐个创建 rollout server，再并发等待 init_standalone，返回 actor 句柄和地址以维持服务存活。


async def start_server(config):
    tp_size = config.actor_rollout_ref.rollout.tensor_model_parallel_size
    num_replicas = (config.trainer.n_gpus_per_node * config.trainer.nnodes) // tp_size
    rollout_config = config.actor_rollout_ref.rollout
    model_config = config.actor_rollout_ref.model
    # create standalone rollout server
    rollout_server_class = get_rollout_replica_class(config.actor_rollout_ref.rollout.name)
    rollout_servers = [
        rollout_server_class(
            replica_rank=replica_rank,
            config=rollout_config,
            model_config=model_config,
            gpus_per_node=config.trainer.n_gpus_per_node,
        )
        for replica_rank in range(num_replicas)
    ]
    await asyncio.gather(*[server.init_standalone() for server in rollout_servers])

    server_handles = [server._server_handle for server in rollout_servers]
    server_addresses = [server._server_address for server in rollout_servers]
    assert len(server_handles) == num_replicas
    assert len(server_addresses) == num_replicas

    return server_handles, server_addresses


```

**提交单次聊天请求（原文件 66—82 行）**

建立无总时限的 aiohttp 会话，向 /v1/chat/completions 发送 messages 和采样参数，把返回字典转换为 ChatCompletion；finally 关闭会话。此参考实现没有显式 raise_for_status。

```python
# 讲解：建立无总时限的 aiohttp 会话，向 /v1/chat/completions 发送 messages 和采样参数，把返回字典转换为 ChatCompletion；finally 关闭会话。此参考实现没有显式 raise_for_status。
async def submit_request(server_address, **chat_complete_request):
    try:
        extra_headers = chat_complete_request.pop("extra_headers", {})
        timeout = aiohttp.ClientTimeout(total=None)
        session = aiohttp.ClientSession(timeout=timeout)
        async with session.post(
            url=f"http://{server_address}/v1/chat/completions",
            headers={"Authorization": "Bearer token-abc123", **extra_headers},
            json=chat_complete_request,
        ) as resp:
            data = await resp.json()
            return ChatCompletion(**data)
    finally:
        await session.close()


async def generate_per_replica(server_address, model_path: str, n_samples: int, sampling_params: dict, chat_lst: list):
```

**每副本构造多候选任务（原文件 83—105 行）**

为每条消息复制 n_samples 个请求，一次 asyncio.gather 等待所有结果；没有 Semaphore 并发上限、逐条持久化或恢复校验。

```python
    # 讲解：为每条消息复制 n_samples 个请求，一次 asyncio.gather 等待所有结果；没有 Semaphore 并发上限、逐条持久化或恢复校验。
    # here we should sample n_samples for each chat_lst.
    # we use aiohttp to avoid hang in AsyncOpenAI when the number of requests is large.

    # client = AsyncOpenAI(
    #     api_key="123-abc",
    #     base_url=f"http://{server_address}/v1",
    # )

    chat_complete_request = [
        {
            "model": model_path,
            "messages": messages,
            **sampling_params,
        }
        for messages in chat_lst
        for _ in range(n_samples)
    ]

    tasks = [submit_request(server_address, **req) for req in chat_complete_request]
    results = await asyncio.gather(*tasks)
    return results


```

**拆分消息并分发给副本（原文件 106—121 行）**

numpy.array_split 把聊天数组分成与副本数相等的子数组，各副本异步生成，返回嵌套的候选结果。

```python
# 讲解：numpy.array_split 把聊天数组分成与副本数相等的子数组，各副本异步生成，返回嵌套的候选结果。
async def generate(
    server_addresses: list, model_path: str, n_samples: int, sampling_params: dict, chat_numpy: np.ndarray
):
    num_replicas = len(server_addresses)
    chat_sub_array = np.array_split(chat_numpy, num_replicas)
    chat_sub_array = [chat.tolist() for chat in chat_sub_array]
    assert len(server_addresses) == len(chat_sub_array)
    results = await asyncio.gather(
        *[
            generate_per_replica(server_addresses[i], model_path, n_samples, sampling_params, chat_sub_array[i])
            for i in range(num_replicas)
        ]
    )
    return results


```

**读取 Hydra 配置与采样约束（原文件 122—143 行）**

初始化 Ray，展开并打印配置；n_samples 来自 rollout.n，temperature=0 时强制 n=1，否则也要求 n>=1。请求传 temperature/top_p/max_tokens。

```python
# 讲解：初始化 Ray，展开并打印配置；n_samples 来自 rollout.n，temperature=0 时强制 n=1，否则也要求 n>=1。请求传 temperature/top_p/max_tokens。
@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    ray.init(runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN", "VLLM_USE_V1": "1"}})

    pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
    OmegaConf.resolve(config)

    n_samples = config.actor_rollout_ref.rollout.n

    if config.actor_rollout_ref.rollout.temperature == 0.0:
        assert n_samples == 1, "When temperature=0, n_samples must be 1."
    assert n_samples >= 1, "n_samples should always >= 1"

    sampling_params = {
        "temperature": config.actor_rollout_ref.rollout.temperature,
        "top_p": config.actor_rollout_ref.rollout.top_p,
        # "top_k": config.actor_rollout_ref.rollout.top_k,
        "max_tokens": config.actor_rollout_ref.rollout.response_length,
    }

    from omegaconf import ListConfig

```

**读取多个输入 Parquet（原文件 144—161 行）**

train_files 支持单个路径和 ListConfig；逐个读取后重排行索引，提取消息列为 numpy 数组。这里没有稳定顶层 id 校验或完整数据集摘要。

```python
    # 讲解：train_files 支持单个路径和 ListConfig；逐个读取后重排行索引，提取消息列为 numpy 数组。这里没有稳定顶层 id 校验或完整数据集摘要。
    train_files = config.data.train_files
    if not isinstance(train_files, list | ListConfig):
        train_files = [train_files]

    # read dataset. Note that the dataset should directly contain chat template format (e.g., a list of dictionary)

    datasets = []
    for train_file in train_files:
        dataset = pd.read_parquet(train_file)
        datasets.append(dataset)

    # concat dataset
    dataset = pd.concat(datasets, axis=0, ignore_index=True)
    chat_lst = dataset[config.data.prompt_key].tolist()
    chat_lst = [chat.tolist() for chat in chat_lst]
    chat_numpy = np.array(chat_lst)

    # start native server
```

**生成、重塑并保存完整结果（原文件 162—193 行）**

先启动服务，再运行批量生成；展开结果、抽取第一个 choice 的 content，重塑为样本数×候选数并断言形状，然后把 responses 列写入新 Parquet。程序到文件尾才执行 main。

```python
    # 讲解：先启动服务，再运行批量生成；展开结果、抽取第一个 choice 的 content，重塑为样本数×候选数并断言形状，然后把 responses 列写入新 Parquet。程序到文件尾才执行 main。
    server_handles, server_addresses = asyncio.run(start_server(config))

    # run generate
    gen_results = asyncio.run(
        generate(server_addresses, config.actor_rollout_ref.model.path, n_samples, sampling_params, chat_numpy)
    )

    # reshape results into a numpy array
    import itertools

    results = list(itertools.chain.from_iterable(gen_results))

    # extract content from results
    results = np.array([result.choices[0].message.content for result in results])
    results = np.reshape(results, (-1, n_samples))

    assert results.shape == (len(chat_lst), n_samples)

    results = results.tolist()

    # add to the data frame
    dataset["responses"] = results

    # write to a new parquet
    output_dir = os.path.dirname(config.data.output_path)
    makedirs(output_dir, exist_ok=True)
    print(f"Saving results to {config.data.output_path}")
    dataset.to_parquet(config.data.output_path)


if __name__ == "__main__":
    main()
```


## 14. upstream_v0.10.0/main_eval.py

上游 v0.10.0 离线评估参考文件，只读 Parquet，并使用 Ray 并行计算每条记录的候选平均分。

来源：[upstream_v0.10.0/main_eval.py](upstream_v0.10.0/main_eval.py)；80 行；SHA256 `f437f3e57e6d801ef832989ddb20218e283b82b0c7e76042373c84fd1c7c490d`。

### 1. 用法

需要匹配的 verl reward API 与 evaluation.yaml，以及 pandas、numpy、Ray、Hydra。该文件的相对 config 目录同样未随参考文件放置，复现需要显式指定配置路径。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
# 仅用于匹配的历史 verl 环境；此目录本身没有 config 子目录。
VERL_CONFIG_DIR="$(python3 -c 'import pathlib, verl; print(pathlib.Path(verl.__file__).resolve().parent / "trainer" / "config")')"
# 查看历史评估配置，不启动 Ray。
python3 util/upstream_v0.10.0/main_eval.py --config-path "$VERL_CONFIG_DIR" --cfg job

# 历史评估只接受 Parquet；responses 可以是多个候选。
python3 util/upstream_v0.10.0/main_eval.py --config-path "$VERL_CONFIG_DIR" \
  data.path="$RUN_DIR/history-responses.parquet"

# 列名可通过 data.response_key、data.data_source_key、data.reward_model_key 配置。
# 不支持当前 JSONL 详情/摘要写出参数；最后只打印各数据源平均值。
```

每条记录先对自己的候选求均值，再在同一 data_source 内对记录求均值；不能直接称为单候选 accuracy，也不能据文件记录数推断全数据集完成。历史 reward loader 返回值必须与该版本匹配。

### 2. 代码讲解

以下按源文件顺序覆盖全部 80 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**依赖、许可证和输入格式（原文件 1—32 行）**

模块导入时就依赖 Ray、pandas、numpy、Hydra 和 verl；文档字符串声明输入是含候选及答案的 Parquet。

```python
# 讲解：模块导入时就依赖 Ray、pandas、numpy、Hydra 和 verl；文档字符串声明输入是含候选及答案的 Parquet。
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Offline evaluate the performance of a generated file using reward model and ground truth verifier.
The input is a parquet file that contains N generated sequences and (optional) the ground truth.

"""

from collections import defaultdict

import hydra
import numpy as np
import pandas as pd
import ray
from omegaconf import OmegaConf
from tqdm import tqdm

from verl.trainer.ppo.reward import get_custom_reward_fn
from verl.utils.fs import copy_to_local


```

**Ray 远程打分函数（原文件 33—40 行）**

每个远程任务调用官方 get_custom_reward_fn，从 reward_model 取得 ground_truth，对 response_lst 所有候选打分，返回 data_source 与候选平均值。

```python
# 讲解：每个远程任务调用官方 get_custom_reward_fn，从 reward_model 取得 ground_truth，对 response_lst 所有候选打分，返回 data_source 与候选平均值。
@ray.remote
def process_item(config, data_source, response_lst, reward_data):
    reward_fn = get_custom_reward_fn(config)
    ground_truth = reward_data["ground_truth"]
    score_lst = [reward_fn(data_source, r, ground_truth) for r in response_lst]
    return data_source, np.mean(score_lst)


```

**加载数据并初始化 Ray（原文件 41—55 行）**

Hydra 使用 evaluation 配置；copy_to_local 可使用共享内存，按配置列名取出响应、数据源、答案。总任务数为输入文件行数。

```python
# 讲解：Hydra 使用 evaluation 配置；copy_to_local 可使用共享内存，按配置列名取出响应、数据源、答案。总任务数为输入文件行数。
@hydra.main(config_path="config", config_name="evaluation", version_base=None)
def main(config):
    local_path = copy_to_local(config.data.path, use_shm=config.data.get("use_shm", False))
    dataset = pd.read_parquet(local_path)
    responses = dataset[config.data.response_key]
    data_sources = dataset[config.data.data_source_key]
    reward_model_data = dataset[config.data.reward_model_key]

    total = len(dataset)

    # Initialize Ray
    if not ray.is_initialized():
        ray.init(**OmegaConf.to_container(config.ray_kwargs.get("ray_init", {})))

    # evaluate test_score based on data source
```

**提交任务并收集完成结果（原文件 56—70 行）**

为每条记录建立 process_item.remote；ray.wait 按完成顺序取回结果并更新进度条，把记录平均分按数据源分组。

```python
    # 讲解：为每条记录建立 process_item.remote；ray.wait 按完成顺序取回结果并更新进度条，把记录平均分按数据源分组。
    data_source_reward = defaultdict(list)
    # Create remote tasks
    remote_tasks = [
        process_item.remote(config, data_sources[i], responses[i], reward_model_data[i]) for i in range(total)
    ]

    # Process results as they come in
    with tqdm(total=total) as pbar:
        while len(remote_tasks) > 0:
            # Use ray.wait to get completed tasks
            done_ids, remote_tasks = ray.wait(remote_tasks)
            for result_id in done_ids:
                data_source, score = ray.get(result_id)
                data_source_reward[data_source].append(score)
                pbar.update(1)
```

**汇总与程序入口（原文件 71—80 行）**

每个数据源的记录平均分再做 numpy.mean，打印 test_score/<source>；没有逐题输出、有限数检查或原子提交摘要。

```python
# 讲解：每个数据源的记录平均分再做 numpy.mean，打印 test_score/<source>；没有逐题输出、有限数检查或原子提交摘要。

    metric_dict = {}
    for data_source, rewards in data_source_reward.items():
        metric_dict[f"test_score/{data_source}"] = np.mean(rewards)

    print(metric_dict)


if __name__ == "__main__":
    main()
```


## 15. .backups/index_dataset_sha_20261224T025034Z_1798080634947333650/main_generation_server.py

早期顺序增量生成备份：输入要求顶层 id，使用历史 verl/Ray rollout，按样本提交 JSONL，并归档 TOPK 文本日志。此版本早于当前原生 HTTP routed_experts 流程。

来源：[.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/main_generation_server.py](.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/main_generation_server.py)；468 行；SHA256 `c6a9af8e6c826bf5ad86144fa763019607312c177b6c01c932c7321ea5b0c8f1`。

### 1. 用法

普通帮助函数只依赖标准库，实际生成需要匹配的 verl v0.10.0 环境及 Hydra、pandas、Ray、aiohttp。CLI 使用 Hydra 配置键，不能把当前 argparse 的 --dataset、--model 等参数传进本文件。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
# 下列仅在匹配的历史 verl 环境使用；当前阶段请使用 util 顶层入口。
# 展示配置，不启动模型。
python3 "util/.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/main_generation_server.py" --cfg job

# 历史单样本串行生成；输入必须包含唯一非负整数顶层 id。
python3 "util/.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/main_generation_server.py" \
  data.train_files="$DATA_DIR/history-with-id.parquet" \
  +data.output_path="$RUN_DIR/history-generation.jsonl" \
  +data.selection="0:10" \
  actor_rollout_ref.model.path="$SOURCE_MODEL" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.data_parallel_size=8 \
  actor_rollout_ref.rollout.pipeline_model_parallel_size=1 \
  trainer.n_gpus_per_node=16 trainer.nnodes=1

# 重复相同配置/输出即可跳过已有 id；可从其他文件导入完成结果。
# 在上例相同命令后添加以下 Hydra 键：
# +data.resume_path=/absolute/path/old-results.jsonl
# +data.selection="[1,3,8]" 仍指完整数据集的位置，而不是剩余记录的位置。
```

本版 provenance 比较每行输入摘要、模型路径与采样参数，没有当前版的完整数据集文件摘要和原生路由产物检查；旧结果缺 provenance 时仅警告，身份保障较弱。TOPK_SAVE_PATH 仅在设置时把旧 txt 和 warmup txt 改名移入邻接归档目录，执行会移动文件。它不支持当前 thinking 参数，也不记录当前思考模式元数据。

### 2. 代码讲解

以下按源文件顺序覆盖全部 468 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**版本、标准库依赖与 JSON 规范（原文件 1—60 行）**

标注来源 commit；to_jsonable 把 numpy/pandas 容器转为原生 JSON 值，不认识的对象拒绝转换。_json 排序键并禁 NaN，_sample_id 拒绝布尔、负数与非整数。

```python
# 讲解：标注来源 commit；to_jsonable 把 numpy/pandas 容器转为原生 JSON 值，不认识的对象拒绝转换。_json 排序键并禁 NaN，_sample_id 拒绝布尔、负数与非整数。
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Sequential, resumable generation derived from verl v0.10.0.

Upstream commit: 769b3e600203af5257caad7b7cdb4588b75e4e2e.
The checkpoint is an append-only JSONL file. Each row retains the input id,
prompt, reward metadata, and exactly one response. No model dependencies are
imported until the CLI is invoked, so checkpoint tests need only Python.
"""

import ast
import asyncio
import hashlib
import importlib.util
import json
import os
import time
import warnings
from collections.abc import Mapping
from pathlib import Path

UPSTREAM_COMMIT = "769b3e600203af5257caad7b7cdb4588b75e4e2e"


def to_jsonable(value):
    """Convert parquet/numpy containers without silently stringifying objects."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return to_jsonable(value.tolist())
    if hasattr(value, "item"):
        return to_jsonable(value.item())
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def _json(value):
    return json.dumps(to_jsonable(value), ensure_ascii=False, allow_nan=False, sort_keys=True)


def _sample_id(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Sample id must be a nonnegative integer, got {value!r}")
    return value


```

**按完整数据集位置解释 selection（原文件 61—99 行）**

支持 Python 切片、单个索引、索引列表与负索引；先解析完整数据集的位置，重复位置或越界索引报错。

```python
# 讲解：支持 Python 切片、单个索引、索引列表与负索引；先解析完整数据集的位置，重复位置或越界索引报错。
def parse_selection(value, total):
    """Python positional indexing, applied BEFORE removing completed ids.

    Examples: None, ':', '2:10:2', '::-1', '[1,3,4,5,8]', or [1, 3].
    Negative indices and slice bounds follow Python. Repeated positions fail.
    """
    if value is None:
        return list(range(total))
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("[") and text.endswith("]") and ":" in text:
            text = text[1:-1]
        if ":" in text:
            parts = text.split(":")
            if len(parts) not in (2, 3):
                raise ValueError("selection slice must be start:stop[:step]")
            bounds = [None if not part.strip() else int(part.strip()) for part in parts]
            return list(range(total))[slice(*bounds)]
        try:
            value = ast.literal_eval(text)
        except (SyntaxError, ValueError) as exc:
            raise ValueError("selection must be a Python slice or an integer index list") from exc
    if isinstance(value, int) and not isinstance(value, bool):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise ValueError("selection must be a slice string or an integer index list")
    positions = []
    for index in value:
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError(f"Invalid selection index: {index!r}")
        position = index + total if index < 0 else index
        if not 0 <= position < total:
            raise IndexError(f"selection index {index} outside dataset of {total} rows")
        positions.append(position)
    if len(set(positions)) != len(positions):
        raise ValueError("selection contains duplicate positions")
    return positions


```

**校验结果及读取 JSONL/Parquet（原文件 100—157 行）**

每行必须有 id 且 responses 只有一个非空字符串；重复 id 报错。只容忍最后一行无换行且解析失败的尾片段，文件中部损坏不能恢复；Parquet 延迟导入 pandas。

```python
# 讲解：每行必须有 id 且 responses 只有一个非空字符串；重复 id 报错。只容忍最后一行无换行且解析失败的尾片段，文件中部损坏不能恢复；Parquet 延迟导入 pandas。
def validate_result(record):
    if not isinstance(record, dict) or "id" not in record:
        raise ValueError("Every checkpoint record must contain an integer id")
    _sample_id(record["id"])
    responses = record.get("responses")
    if (
        not isinstance(responses, list)
        or len(responses) != 1
        or not isinstance(responses[0], str)
        or not responses[0].strip()
    ):
        raise ValueError(f"id={record['id']}: expected exactly one nonempty string in responses")
    return record


def _unique_results(records):
    seen = set()
    for record in records:
        validate_result(record)
        if record["id"] in seen:
            raise ValueError(f"Duplicate checkpoint id: {record['id']}")
        seen.add(record["id"])
    return records


def _decode_jsonl(raw):
    """Return records, valid byte count, and a possible incomplete final tail."""
    records = []
    offset = 0
    lines = raw.splitlines(keepends=True)
    for number, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if number == len(lines) and not line.endswith(b"\n"):
                return _unique_results(records), offset, line
            raise ValueError(f"Invalid JSONL record at line {number}") from exc
        validate_result(record)
        records.append(record)
        offset += len(line)
    return _unique_results(records), offset, b""


def read_results(path):
    """Read committed JSONL or legacy Parquet results without changing the file."""
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() == ".parquet":
        import pandas as pd

        return _unique_results(to_jsonable(pd.read_parquet(path).to_dict(orient="records")))
    if path.suffix.lower() != ".jsonl":
        raise ValueError("Results must use a .jsonl or .parquet extension")
    records, _, tail = _decode_jsonl(path.read_bytes())
    if tail:
        warnings.warn(f"Ignoring an incomplete final JSONL record in {path}", RuntimeWarning)
    return records


```

**锁定检查点并备份未完成尾行（原文件 158—198 行）**

a+b 打开 JSONL，fcntl 非阻塞排他锁保证单写者；将未完成尾部独立备份并 fsync，再截断到有效字节；为最后完整但无换行的记录补换行。

```python
# 讲解：a+b 打开 JSONL，fcntl 非阻塞排他锁保证单写者；将未完成尾部独立备份并 fsync，再截断到有效字节；为最后完整但无换行的记录补换行。
class JsonlCheckpoint:
    """Single-writer durable checkpoint; successful append is the commit point."""

    def __init__(self, path):
        import fcntl

        self.path = Path(path).expanduser().resolve()
        if self.path.suffix.lower() != ".jsonl":
            raise ValueError("Use +data.output_path=/absolute/path/results.jsonl for incremental output")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a+b")
        try:
            try:
                fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another writer is using {self.path}") from exc
            self.file.seek(0)
            raw = self.file.read()
            self.records, valid_bytes, tail = _decode_jsonl(raw)
            if tail:
                backup = self.path.with_name(self.path.name + f".incomplete.{time.time_ns()}.bak")
                with backup.open("xb") as saved:
                    saved.write(tail)
                    saved.flush()
                    os.fsync(saved.fileno())
                self.file.truncate(valid_bytes)
                self.file.flush()
                os.fsync(self.file.fileno())
                warnings.warn(f"Backed up incomplete final record to {backup} and repaired checkpoint")
            self.file.seek(0, os.SEEK_END)
            if self.records and raw[:valid_bytes] and not raw[:valid_bytes].endswith(b"\n"):
                self.file.write(b"\n")
                self.file.flush()
                os.fsync(self.file.fileno())
            self.ids = {record["id"] for record in self.records}
        except BaseException:
            self.file.close()
            raise

    def append(self, record):
        record = validate_result(to_jsonable(record))
```

**逐条提交和上下文资源释放（原文件 199—217 行）**

append 先验证并拒绝重复 id，再写 UTF-8 JSONL、flush/fsync；只有持久化成功后才更新内存记录和 id 集合。close 和上下文退出释放文件锁。

```python
        # 讲解：append 先验证并拒绝重复 id，再写 UTF-8 JSONL、flush/fsync；只有持久化成功后才更新内存记录和 id 集合。close 和上下文退出释放文件锁。
        if record["id"] in self.ids:
            raise ValueError(f"Refusing to append duplicate id={record['id']}")
        encoded = (_json(record) + "\n").encode("utf-8")
        self.file.write(encoded)
        self.file.flush()
        os.fsync(self.file.fileno())
        self.records.append(record)
        self.ids.add(record["id"])

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


```

**校验顶层身份与恢复来源（原文件 218—259 行）**

validate_dataset 要求唯一顶层 id 与非空聊天消息，input_digest 使用整行内容摘要；恢复逐条验证输入、模型路径、采样参数，legacy 仅检查可用 prompt 并发出警告。

```python
# 讲解：validate_dataset 要求唯一顶层 id 与非空聊天消息，input_digest 使用整行内容摘要；恢复逐条验证输入、模型路径、采样参数，legacy 仅检查可用 prompt 并发出警告。
def validate_dataset(rows, prompt_key="prompt"):
    by_id = {}
    for row in rows:
        sample_id = _sample_id(row.get("id"))
        if sample_id in by_id:
            raise ValueError(f"Duplicate dataset id={sample_id}; use one split or globally unique ids")
        messages = row.get(prompt_key)
        if not isinstance(messages, list) or not messages or not all(
            isinstance(message, dict) and "role" in message and "content" in message for message in messages
        ):
            raise ValueError(f"id={sample_id}: {prompt_key} must contain a nonempty chat message list")
        by_id[sample_id] = row
    return by_id


def input_digest(row):
    return hashlib.sha256(_json(row).encode("utf-8")).hexdigest()


def validate_resume(records, by_id, model_path, sampling_params, prompt_key="prompt"):
    legacy = False
    for record in records:
        validate_result(record)
        sample_id = record["id"]
        if sample_id not in by_id:
            raise ValueError(f"Checkpoint id={sample_id} does not exist in the current full dataset")
        metadata = record.get("_generation")
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise ValueError(f"id={sample_id}: invalid generation metadata")
            if metadata.get("input_sha256") != input_digest(by_id[sample_id]):
                raise ValueError(f"id={sample_id}: dataset content differs from the checkpoint")
            if metadata.get("model_path") != str(model_path) or metadata.get("sampling") != sampling_params:
                raise ValueError(f"id={sample_id}: model path or sampling parameters differ from the checkpoint")
        else:
            legacy = True
            if prompt_key in record and _json(record[prompt_key]) != _json(by_id[sample_id][prompt_key]):
                raise ValueError(f"id={sample_id}: prompt differs from the checkpoint")
    if legacy:
        warnings.warn("Legacy checkpoint lacks provenance: ids and available prompts checked; model identity unverified")


```

**筛选剩余样本并归档路由文本（原文件 260—296 行）**

选出原始行位置后去除已完成 id；archive_topk_files 仅处理 TOPK_SAVE_PATH 下普通 txt，拒绝软链、保留旧文件并创建不重名归档目录。

```python
# 讲解：选出原始行位置后去除已完成 id；archive_topk_files 仅处理 TOPK_SAVE_PATH 下普通 txt，拒绝软链、保留旧文件并创建不重名归档目录。
def select_pending(rows, selection, completed_ids):
    return [rows[index] for index in parse_selection(selection, len(rows)) if rows[index]["id"] not in completed_ids]


def archive_topk_files(phase):
    """Keep preexisting captures and startup/warmup observations separate.

    Like the earlier v0.10.0 patch, this moves completed .txt files between
    requests. The routing hook must reopen its output path for each write.
    Existing files are never overwritten, including on a resumed invocation.
    """
    value = os.environ.get("TOPK_SAVE_PATH")
    if not value:
        return None
    if phase not in ("previous_capture", "warmup"):
        raise ValueError("Unknown TOPK archive phase")
    capture = Path(value).expanduser().resolve()
    capture.mkdir(parents=True, exist_ok=True)
    files = sorted(capture.glob("*.txt"))
    if not files:
        return None
    if any(path.is_symlink() or not path.is_file() for path in files):
        raise ValueError(f"Expected regular TOPK .txt files in {capture}")
    archive = capture.parent / f"{capture.name}_{phase}"
    while True:
        try:
            archive.mkdir(exist_ok=False)
            break
        except FileExistsError:
            archive = capture.parent / f"{capture.name}_{phase}_{time.time_ns()}"
    for path in files:
        path.rename(archive / path.name)
    print(f"TOPK {phase}: preserved {len(files)} files in {archive}", flush=True)
    return archive


async def start_server(config):
```

**按 TP×DP×PP 启动历史 rollout（原文件 297—327 行）**

总设备数必须为 world_size 的正整数倍；创建并初始化 replica，返回句柄与地址。分配校验较上游参考增加 DP、PP。

```python
    # 讲解：总设备数必须为 world_size 的正整数倍；创建并初始化 replica，返回句柄与地址。分配校验较上游参考增加 DP、PP。
    # This allocation contract includes DP and PP, unlike the upstream entry.
    from verl.workers.rollout.replica import get_rollout_replica_class

    rollout_config = config.actor_rollout_ref.rollout
    world_size = (
        rollout_config.tensor_model_parallel_size
        * rollout_config.data_parallel_size
        * rollout_config.pipeline_model_parallel_size
    )
    total_devices = config.trainer.n_gpus_per_node * config.trainer.nnodes
    if world_size <= 0 or total_devices <= 0 or total_devices % world_size:
        raise ValueError("total_devices must be a positive multiple of TP * DP * PP")
    num_replicas = total_devices // world_size
    rollout_server_class = get_rollout_replica_class(rollout_config.name)
    servers = [
        rollout_server_class(
            replica_rank=rank,
            config=rollout_config,
            model_config=config.actor_rollout_ref.model,
            gpus_per_node=config.trainer.n_gpus_per_node,
        )
        for rank in range(num_replicas)
    ]
    await asyncio.gather(*(server.init_standalone() for server in servers))
    return [server._server_handle for server in servers], [server._server_address for server in servers]


async def submit_request(server_address, **request):
    import aiohttp

    timeout = aiohttp.ClientTimeout(total=None)
```

**提交聊天 HTTP 请求（原文件 328—349 行）**

无总时限会话发送到聊天接口，raise_for_status 捕获 HTTP 错误；严格要求单个 choice 与非空文本，否则不写检查点。

```python
    # 讲解：无总时限会话发送到聊天接口，raise_for_status 捕获 HTTP 错误；严格要求单个 choice 与非空文本，否则不写检查点。
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(
            f"http://{server_address}/v1/chat/completions",
            headers={"Authorization": "Bearer token-abc123"},
            json=request,
        ) as response:
            response.raise_for_status()
            result = await response.json()
    choices = result.get("choices", [])
    if len(choices) != 1:
        raise ValueError(f"Expected exactly one response choice; got {len(choices)}")
    content = choices[0].get("message", {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("The server returned no nonempty text response; sample was not checkpointed")
    return content


async def generate_sequential(server_addresses, model_path, sampling_params, rows, checkpoint, prompt_key="prompt",
                              request_fn=None):
    """One in-flight sample. Persist each success BEFORE submitting the next."""
    if not server_addresses:
        raise ValueError("No generation servers are available")
```

**串行生成与 provenance 提交（原文件 350—366 行）**

同一时刻只发一个请求；轮转服务器地址，强制 n=1、stream=False；响应成功后复制输入行，加 responses 和生成来源，再提交 JSONL，之后才发下一条。

```python
    # 讲解：同一时刻只发一个请求；轮转服务器地址，强制 n=1、stream=False；响应成功后复制输入行，加 responses 和生成来源，再提交 JSONL，之后才发下一条。
    request_fn = submit_request if request_fn is None else request_fn
    for index, row in enumerate(rows):
        request = dict(sampling_params)
        request.update(model=str(model_path), messages=row[prompt_key], n=1, stream=False)
        response = await request_fn(server_addresses[index % len(server_addresses)], **request)
        record = dict(row)
        record["responses"] = [response]
        record["_generation"] = {
            "upstream_commit": UPSTREAM_COMMIT,
            "input_sha256": input_digest(row),
            "model_path": str(model_path),
            "sampling": sampling_params,
        }
        checkpoint.append(record)
        print(f"saved id={row['id']} ({index + 1}/{len(rows)} pending samples)", flush=True)


```

**恢复冲突验证与结果导入（原文件 367—383 行）**

在追加任何导入记录前验证全部已有记录、导入记录和冲突；同 id 不同 responses 拒绝导入，之后按完整数据集选择剩余行。

```python
# 讲解：在追加任何导入记录前验证全部已有记录、导入记录和冲突；同 id 不同 responses 拒绝导入，之后按完整数据集选择剩余行。
def prepare_checkpoint(rows, checkpoint, selection, resume_records, model_path, sampling_params, prompt_key="prompt"):
    """Validate first, import prior results, then select pending original rows."""
    by_id = validate_dataset(rows, prompt_key)
    parse_selection(selection, len(rows))
    _unique_results(resume_records)
    validate_resume(checkpoint.records, by_id, model_path, sampling_params, prompt_key)
    validate_resume(resume_records, by_id, model_path, sampling_params, prompt_key)
    existing = {record["id"]: record for record in checkpoint.records}
    for record in resume_records:
        if record["id"] in existing and record["responses"] != existing[record["id"]]["responses"]:
            raise ValueError(f"Conflicting saved responses for id={record['id']}")
    for record in resume_records:
        if record["id"] not in checkpoint.ids:
            checkpoint.append(record)
    return select_pending(rows, selection, checkpoint.ids)


```

**加载输入与启动前判定（原文件 384—417 行）**

读取并拼接 Parquet，统一容器，解析 selection/resume_path；创建检查点并导入，全部完成时直接返回，避免创建 Ray 或挪动 TOPK 文件。

```python
# 讲解：读取并拼接 Parquet，统一容器，解析 selection/resume_path；创建检查点并导入，全部完成时直接返回，避免创建 Ray 或挪动 TOPK 文件。
def run_generation(config):
    import pandas as pd
    from omegaconf import ListConfig

    files = config.data.train_files
    if not isinstance(files, (list, tuple, ListConfig)):
        files = [files]
    frames = [pd.read_parquet(path) for path in files]
    rows = to_jsonable(pd.concat(frames, ignore_index=True).to_dict(orient="records"))
    selection = config.data.get("selection", None)
    if isinstance(selection, ListConfig):
        selection = list(selection)
    resume_path = config.data.get("resume_path", None)
    output_path = Path(config.data.output_path).expanduser().resolve()
    sampling_params = {
        "temperature": config.actor_rollout_ref.rollout.temperature,
        "top_p": config.actor_rollout_ref.rollout.top_p,
        "max_tokens": config.actor_rollout_ref.rollout.response_length,
    }
    imported = []
    if resume_path and Path(resume_path).expanduser().resolve() != output_path:
        imported = read_results(resume_path)
    with JsonlCheckpoint(output_path) as checkpoint:
        pending = prepare_checkpoint(
            rows, checkpoint, selection, imported, config.actor_rollout_ref.model.path,
            sampling_params, config.data.prompt_key,
        )
        selected = parse_selection(selection, len(rows))
        print(f"dataset={len(rows)}, selected={len(selected)}, already_done={len(selected) - len(pending)}, pending={len(pending)}")
        if not pending:
            print(f"Nothing to generate. Results: {output_path}", flush=True)
            return

        import ray
```

**归档 warmup、生成与 Ray 清理（原文件 418—440 行）**

有待处理样本才先归档 previous_capture，再初始化 Ray；服务启动后归档 warmup，串行生成；finally shutdown 回收本次 Ray 会话。

```python
# 讲解：有待处理样本才先归档 previous_capture，再初始化 Ray；服务启动后归档 warmup，串行生成；finally shutdown 回收本次 Ray 会话。

        # Preserve earlier calibration logs before any new server warmup.
        archive_topk_files("previous_capture")
        env_vars = {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN", "VLLM_USE_V1": "1"}
        ray.init(runtime_env={"env_vars": env_vars})

        async def generate_remaining():
            handles, addresses = await start_server(config)
            archive_topk_files("warmup")
            await generate_sequential(
                addresses, config.actor_rollout_ref.model.path, sampling_params, pending,
                checkpoint, config.data.prompt_key,
            )
            # Keep actor handles alive until every request has completed.
            return handles

        try:
            asyncio.run(generate_remaining())
        finally:
            ray.shutdown()
    print(f"Generation complete. Results: {output_path}", flush=True)


```

**查找历史安装配置与 CLI（原文件 441—468 行）**

从可导入的 verl 包查 trainer/config 并验证 ppo_trainer.yaml；Hydra 入口强制 rollout.n=1，解析配置，再调用 run_generation。

```python
# 讲解：从可导入的 verl 包查 trainer/config 并验证 ppo_trainer.yaml；Hydra 入口强制 rollout.n=1，解析配置，再调用 run_generation。
def resolve_config_dir():
    spec = importlib.util.find_spec("verl")
    if spec is None or spec.origin is None:
        raise RuntimeError("Install/use the matching verl v0.10.0 environment to run this entry")
    config_dir = Path(spec.origin).resolve().parent / "trainer" / "config"
    if not (config_dir / "ppo_trainer.yaml").is_file():
        raise RuntimeError(f"Cannot find the installed verl trainer config: {config_dir}")
    return str(config_dir)


def cli():
    import hydra
    from omegaconf import OmegaConf

    @hydra.main(config_path=resolve_config_dir(), config_name="ppo_trainer", version_base=None)
    def main(config):
        # Override even if the caller supplies rollout.n > 1.
        if config.actor_rollout_ref.rollout.n != 1:
            print("Forcing actor_rollout_ref.rollout.n=1 (one response per sample)", flush=True)
        config.actor_rollout_ref.rollout.n = 1
        OmegaConf.resolve(config)
        run_generation(config)

    main()


if __name__ == "__main__":
    cli()
```


## 16. .backups/index_dataset_sha_20261224T025034Z_1798080634947333650/main_eval.py

早期增量离线评估备份：串行打分 JSONL/旧 Parquet，依赖同目录历史生成器的读取与配置定位函数，不启动 Ray。

来源：[.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/main_eval.py](.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/main_eval.py)；338 行；SHA256 `e92a8d98574c70abd20efa97f23d859ef0f63e733cace94de09a596ebe11c03d`。

### 1. 用法

实际 CLI 需要匹配的 verl reward API、Hydra；JSONL 帮助函数可标准库导入，Parquet 才需要 pandas。下列用法限历史复现。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
# 本版配置从可导入的 verl/trainer/config 自动定位。
python3 "util/.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/main_eval.py" --cfg job

# 对文件中所有已完成单响应记录打分，写独立详情与摘要。
python3 "util/.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/main_eval.py" \
  data.path="$RUN_DIR/history-generation.jsonl" \
  +data.details_path="$RUN_DIR/history-eval.details.jsonl" \
  +data.summary_path="$RUN_DIR/history-eval.summary.json"

# 同样可读旧 Parquet；缺少 id 时只为评估生成结果行号，会发警告。
# 不能据这种合成行号证明原数据集身份；data.selection 非空会被拒绝。
```

默认输出为输入本地路径后追加 .eval.details.jsonl 和 .eval.summary.json。分母仅是文件中已完成记录；只有所有分数为0/1时 accuracy/correct 才有值。summary 最后替换，但两份文件不是跨文件事务，应核对 evaluation_id。

### 2. 代码讲解

以下按源文件顺序覆盖全部 338 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**职责、依赖与同目录助手（原文件 1—59 行）**

文档明确 completed_results_only；模块只导入标准库，_helpers 按包或直接脚本模式导入同目录生成器；_get 兼容配置映射和属性。

```python
# 讲解：文档明确 completed_results_only；模块只导入标准库，_helpers 按包或直接脚本模式导入同目录生成器；_get 兼容配置映射和属性。
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Evaluate completed single-response JSONL/parquet records, without starting Ray.

Adapted from verl v0.10.0 commit 769b3e600203af5257caad7b7cdb4588b75e4e2e.
Run beside the adapted main_generation_server.py in a verl environment:

    python3 main_eval.py data.path=/output/results.jsonl

Optional Hydra additions: +data.details_path=... +data.summary_path=...
The denominator is the completed records in this file, never an assumed full
dataset. Shared read_results validates IDs and one nonempty response per row;
an incomplete JSONL tail is ignored with a warning, without changing the input.
Only standard-library modules are imported until execution, so helper tests do
not require verl, pandas, Hydra, Ray, or an accelerator runtime.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import inspect
import json
import math
import os
import tempfile
import uuid
import warnings
from collections import defaultdict
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from types import SimpleNamespace


def _helpers():
    if __package__:
        return importlib.import_module(".main_generation_server", package=__package__)
    return importlib.import_module("main_generation_server")


def _get(config, key, default=None):
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


```

**桥接 reward 配置并加载打分器（原文件 60—104 行）**

兼容顶层 custom_reward_function 与 reward.custom_reward_function，配置冲突报错；官方 loader 返回 None 才使用默认 scorer，加载异常直接传播。

```python
# 讲解：兼容顶层 custom_reward_function 与 reward.custom_reward_function，配置冲突报错；官方 loader 返回 None 才使用默认 scorer，加载异常直接传播。
def reward_loader_config(config):
    """Bridge the official evaluation YAML to the official reward loader.

At the pinned commit evaluation.yaml has legacy top-level
custom_reward_function, whereas get_custom_reward_fn reads
config.reward.custom_reward_function. Preserve the reward section and use the
legacy value when the nested custom path is not configured. Reject conflicting
configured values rather than silently picking a different scorer.
"""
    reward = dict(_get(config, "reward", {}) or {})
    nested = dict(reward.get("custom_reward_function") or {})
    legacy = dict(_get(config, "custom_reward_function", {}) or {})
    if nested.get("path") and legacy.get("path") and nested != legacy:
        raise ValueError("Conflicting reward.custom_reward_function and custom_reward_function")
    reward["custom_reward_function"] = nested if nested.get("path") else legacy or nested
    # The pinned loader accesses only .reward.get(...). No Hydra mutation is
    # necessary, and all reward_kwargs still reach the official loader.
    return SimpleNamespace(reward=reward)


def load_reward_function(config):
    from verl.trainer.ppo.reward import get_custom_reward_fn

    loader_config = reward_loader_config(config)
    reward_fn = get_custom_reward_fn(loader_config)
    if reward_fn is not None:
        if not callable(reward_fn):
            raise TypeError("Configured custom reward is not callable")
        custom = loader_config.reward["custom_reward_function"]
        return reward_fn, {
            "kind": "custom",
            "path": custom.get("path"),
            "name": custom.get("name"),
            "reward_kwargs": dict(custom.get("reward_kwargs") or {}),
        }
    # The official loader explicitly returns None when no custom path is set.
    # Import/load failures from a configured custom function are not swallowed.
    from verl.utils.reward_score import default_compute_score

    return default_compute_score, {
        "kind": "default",
        "callable": "verl.utils.reward_score.default_compute_score",
    }


```

**检查 scorer 签名与有限数分数（原文件 105—142 行）**

解析官方 partial 包装中的原始函数，只有接受 extra_info 才传入；奖励可以是数字或含 score 的映射，必须为有限数。

```python
# 讲解：解析官方 partial 包装中的原始函数，只有接受 extra_info 才传入；奖励可以是数字或含 score 的映射，必须为有限数。
def _accepts_extra_info(reward_fn):
    # The pinned official loader wraps raw_fn using
    # partial(_call_with_kwargs[_async], raw_fn, reward_kwargs). Its wrapper
    # accepts arbitrary kwargs but the raw custom function might accept only
    # the original evaluator's three positional arguments.
    signature_target = reward_fn
    if (
        isinstance(reward_fn, partial)
        and reward_fn.args
        and getattr(reward_fn.func, "__name__", "") in ("_call_with_kwargs", "_call_with_kwargs_async")
    ):
        signature_target = reward_fn.args[0]
    try:
        parameters = inspect.signature(signature_target).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        or (
            parameter.name == "extra_info"
            and parameter.kind != inspect.Parameter.POSITIONAL_ONLY
        )
        for parameter in parameters
    )


def _numeric_score(result):
    value = result.get("score") if isinstance(result, Mapping) else result
    if isinstance(result, Mapping) and "score" not in result:
        raise ValueError("A reward dictionary must contain a numeric 'score' field")
    if not isinstance(value, (int, float)):
        raise TypeError("Reward score must be numeric, got %r" % (value,))
    score = float(value)
    if not math.isfinite(score):
        raise ValueError("Reward score must be finite")
    return score


```

**统计与逐行结构验证（原文件 143—179 行）**

空文件返回 count=0 且 accuracy=None；非二值分数仅报告均值。先检查每行唯一非负 id、单个非空响应、数据源与 ground_truth，再调用 scorer。

```python
# 讲解：空文件返回 count=0 且 accuracy=None；非二值分数仅报告均值。先检查每行唯一非负 id、单个非空响应、数据源与 ground_truth，再调用 scorer。
def _statistics(scores):
    if not scores:
        return {"count": 0, "score_mean": None, "accuracy": None, "correct": None}
    mean = math.fsum(scores) / len(scores)
    binary = all(score in (0.0, 1.0) for score in scores)
    return {
        "count": len(scores),
        "score_mean": mean,
        "accuracy": mean if binary else None,
        "correct": sum(score == 1.0 for score in scores) if binary else None,
    }


def validate_records(records, response_key="responses", data_source_key="data_source", reward_model_key="reward_model"):
    """Validate all rows before invoking a potentially expensive/custom scorer."""
    seen = set()
    for position, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise TypeError("Result row %d is not an object" % position)
        sample_id = row.get("id")
        if type(sample_id) is not int or sample_id < 0 or sample_id in seen:
            raise ValueError("Result row %d has an invalid or duplicate id: %r" % (position, sample_id))
        seen.add(sample_id)
        responses = row.get(response_key)
        if not isinstance(responses, (list, tuple)) or len(responses) != 1:
            raise ValueError("id=%d must contain exactly one response" % sample_id)
        if not isinstance(responses[0], str) or not responses[0].strip():
            raise ValueError("id=%d response must be a nonempty string" % sample_id)
        if not isinstance(row.get(data_source_key), str) or not row[data_source_key]:
            raise ValueError("id=%d has no string data source" % sample_id)
        reward_data = row.get(reward_model_key)
        if not isinstance(reward_data, Mapping) or "ground_truth" not in reward_data:
            raise ValueError("id=%d has no reward ground_truth" % sample_id)


async def evaluate_records_async(
    records,
```

**串行异步评分与明细摘要（原文件 180—237 行）**

保持记录顺序和 id，每行调用同步或 await 异步奖励；生成 evaluation_id、输入记录摘要、按来源统计和总统计，不宣称全数据集覆盖。

```python
    # 讲解：保持记录顺序和 id，每行调用同步或 await 异步奖励；生成 evaluation_id、输入记录摘要、按来源统计和总统计，不宣称全数据集覆盖。
    reward_fn,
    scorer=None,
    response_key="responses",
    data_source_key="data_source",
    reward_model_key="reward_model",
    to_jsonable=None,
):
    """Score rows serially and retain their existing stable IDs and order."""
    to_jsonable = to_jsonable or (lambda value: value)
    records = [to_jsonable(row) for row in records]
    validate_records(records, response_key, data_source_key, reward_model_key)
    evaluation_id = str(uuid.uuid4())
    details = []
    by_source = defaultdict(list)
    extra_info_supported = _accepts_extra_info(reward_fn)
    for row in records:
        source = row[data_source_key]
        response = row[response_key][0]
        ground_truth = row[reward_model_key]["ground_truth"]
        kwargs = {"extra_info": row.get("extra_info")} if extra_info_supported else {}
        result = reward_fn(source, response, ground_truth, **kwargs)
        if inspect.isawaitable(result):
            result = await result
        result = to_jsonable(result)
        score = _numeric_score(result)
        by_source[source].append(score)
        details.append(
            {
                "evaluation_id": evaluation_id,
                "id": row["id"],
                "data_source": source,
                "response": response,
                "ground_truth": ground_truth,
                "score": score,
                "reward_result": result,
                "_generation": row.get("_generation"),
            }
        )
    scores = [detail["score"] for detail in details]
    record_bytes = json.dumps(records, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    summary = {
        "evaluation_id": evaluation_id,
        "status": "complete" if records else "no_completed_results",
        "scope": "completed_results_only",
        "full_dataset_size": None,
        "full_dataset_coverage": None,
        "ids": [row["id"] for row in records],
        "input_records_sha256": hashlib.sha256(record_bytes).hexdigest(),
        "scorer": scorer or {"kind": "injected"},
        "execution": "serial; no Ray initialized by this script",
        "accuracy_definition": "Mean of binary reward scores over evaluated records; null for nonbinary scores",
        **_statistics(scores),
        "by_data_source": {source: _statistics(values) for source, values in sorted(by_source.items())},
        "metrics": {"test_score/" + source: _statistics(values)["score_mean"] for source, values in sorted(by_source.items())},
    }
    return details, summary


```

**同步包装与原子文本输出（原文件 238—257 行）**

evaluate_records 用 asyncio.run 包装；临时文件 flush/fsync 后 os.replace，异常时清理临时文件。

```python
# 讲解：evaluate_records 用 asyncio.run 包装；临时文件 flush/fsync 后 os.replace，异常时清理临时文件。
def evaluate_records(records, reward_fn, **kwargs):
    return asyncio.run(evaluate_records_async(records, reward_fn, **kwargs))


def _atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=str(path.parent), prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


```

**输出路径保护与旧格式身份（原文件 258—296 行）**

禁止详情、摘要、输入路径重合；先写详情再写摘要，两者共享 evaluation_id。无 id 的旧 Parquet 只能补结果文件内位置，不能用于严格恢复身份。

```python
# 讲解：禁止详情、摘要、输入路径重合；先写详情再写摘要，两者共享 evaluation_id。无 id 的旧 Parquet 只能补结果文件内位置，不能用于严格恢复身份。
def write_outputs(details, summary, details_path, summary_path, input_path=None):
    details_path, summary_path = Path(details_path), Path(summary_path)
    paths = [details_path.resolve(), summary_path.resolve()]
    if paths[0] == paths[1] or (input_path is not None and Path(input_path).resolve() in paths):
        raise ValueError("Evaluation details, summary, and input must use distinct paths")
    detail_text = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in details)
    summary_text = json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    # The summary is the final commit marker. Both files carry evaluation_id so
    # a crash between replacements is detectable; this is not a two-file transaction.
    _atomic_write(details_path, detail_text)
    _atomic_write(summary_path, summary_text)


def read_evaluation_records(path, helpers=None):
    """Preserve canonical JSONL IDs, and accept original upstream parquet files.

The upstream generator did not add an id column. For that legacy format only,
synthetic IDs mean positions in this result file, not original dataset IDs.
Generation checkpoint import must remain stricter about identity.
"""
    helpers = helpers or _helpers()
    if Path(path).suffix.lower() != ".parquet":
        return helpers.read_results(path), "file"
    import pandas as pd

    records = helpers.to_jsonable(pd.read_parquet(path).to_dict(orient="records"))
    has_ids = ["id" in row for row in records]
    if any(has_ids) and not all(has_ids):
        raise ValueError("Parquet rows must either all contain id or all omit it")
    if records and not any(has_ids):
        warnings.warn(
            "Legacy parquet has no id column; assigning result-row positions. "
            "These IDs do not establish original dataset identity.",
            RuntimeWarning,
        )
        return [dict(row, id=position) for position, row in enumerate(records)], "result_row_position"
    return records, "file"


```

**CLI 数据读取、配置列名与写出（原文件 297—329 行）**

拒绝评估阶段 selection，copy_to_local 后统一读取、加载 scorer、打分；采用配置详情摘要路径或默认后缀，写出并打印 JSON。

```python
# 讲解：拒绝评估阶段 selection，copy_to_local 后统一读取、加载 scorer、打分；采用配置详情摘要路径或默认后缀，写出并打印 JSON。
def run(config):
    from verl.utils.fs import copy_to_local

    helpers = _helpers()
    data = _get(config, "data")
    input_path = str(_get(data, "path"))
    if not input_path or input_path == "None":
        raise ValueError("data.path is required")
    if _get(data, "selection") is not None:
        raise ValueError("Evaluation scores all completed records in data.path; select samples during generation")
    local_path = copy_to_local(input_path, use_shm=_get(data, "use_shm", False))
    records, id_source = read_evaluation_records(local_path, helpers)
    # JSONL uses the adapted canonical schema. Parquet retains the original
    # evaluator's configurable column names.
    response_key = _get(data, "response_key", "responses")
    reward_fn, scorer = load_reward_function(config)
    details, summary = evaluate_records(
        records,
        reward_fn,
        scorer=scorer,
        response_key=response_key,
        data_source_key=_get(data, "data_source_key", "data_source"),
        reward_model_key=_get(data, "reward_model_key", "reward_model"),
        to_jsonable=helpers.to_jsonable,
    )
    details_path = _get(data, "details_path") or str(local_path) + ".eval.details.jsonl"
    summary_path = _get(data, "summary_path") or str(local_path) + ".eval.summary.json"
    summary.update({"input_path": input_path, "id_source": id_source, "details_path": str(Path(details_path).resolve()), "summary_path": str(Path(summary_path).resolve())})
    write_outputs(details, summary, details_path, summary_path, input_path=local_path)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2))
    return summary


```

**Hydra 主入口（原文件 330—338 行）**

evaluation 配置目录来自同目录历史生成器的 resolve_config_dir，最终调用 run。

```python
# 讲解：evaluation 配置目录来自同目录历史生成器的 resolve_config_dir，最终调用 run。
def main():
    import hydra

    configured_main = hydra.main(config_path=_helpers().resolve_config_dir(), config_name="evaluation", version_base=None)(run)
    return configured_main()


if __name__ == "__main__":
    main()
```


## 17. .backups/index_dataset_sha_20261224T025034Z_1798080634947333650/test_incremental_generation.py

历史顺序生成器及检查点机制的标准库单元测试。

来源：[.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/test_incremental_generation.py](.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/test_incremental_generation.py)；637 行；SHA256 `7979187453a975e17e35649dd23948ab387c31fe3575476a698319e79b12fd09`。

### 1. 用法

这些测试面向同目录历史备份。直接执行无需启动模型、Ray worker 或 NPU；生成器中的 fcntl 文件锁测试在 Linux 可完整运行，缺少 fcntl 的系统跳过相关测试。结果仅证明被测试的 Python 路径，不代表当前生成器、训练、推理或裁剪数值正确性。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
# 在历史目录运行本文件所有测试；-v 展示每个测试名称。
cd "util/.backups/index_dataset_sha_20261224T025034Z_1798080634947333650"
python3 -m unittest -v test_incremental_generation

# 只运行一个测试组，便于理解特定边界。
python3 -m unittest -v test_incremental_generation.SelectionTests

# 也可直接执行此测试文件；所有写入由 TemporaryDirectory 隔离。
python3 test_incremental_generation.py -v
```

### 2. 代码讲解

以下按源文件顺序覆盖全部 637 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**测试依赖与同目录被测模块（原文件 1—34 行）**

测试只使用标准库、临时文件和 mock；加载的是同目录历史模块，不会证明当前顶层入口通过测试或 NPU 推理可用。

```python
# 讲解：测试只使用标准库、临时文件和 mock；加载的是同目录历史模块，不会证明当前顶层入口通过测试或 NPU 推理可用。
"""Stdlib-only generation/checkpoint tests; never launch a model or Ray worker.

Run on Linux with Python 3.9+: python3 -m unittest -v test_incremental_generation
"""

import asyncio
import copy
import importlib.util
import json
import os
import runpy
import sys
import tempfile
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("incremental_generation_under_test", HERE / "main_generation_server.py")
generation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(generation)
MODEL = "/models/example"
SAMPLING = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 32}
try:
    import fcntl  # noqa: F401
except ImportError:
    HAVE_FCNTL = False
else:
    HAVE_FCNTL = True


```

**测试数据助手：dataset（原文件 35—47 行）**

构造可控数量和非连续 id 的输入，消息、答案与 extra_info 保留在每条记录；为身份测试提供独立于行位置的样本 id。

```python
# 讲解：构造可控数量和非连续 id 的输入，消息、答案与 extra_info 保留在每条记录；为身份测试提供独立于行位置的样本 id。
def dataset(count=10, ids=None):
    return [
        {
            "id": sample_id,
            "prompt": [{"role": "user", "content": "question {}".format(sample_id)}],
            "data_source": "openai/gsm8k",
            "reward_model": {"style": "rule", "ground_truth": str(sample_id)},
            "extra_info": {"index": position, "split": "test"},
        }
        for position, sample_id in enumerate(range(count) if ids is None else ids)
    ]


```

**测试数据助手：result（原文件 48—60 行）**

复制输入记录并添加单个响应；可选择加入符合历史模块约定的 provenance，测试有无元数据的恢复路径。

```python
# 讲解：复制输入记录并添加单个响应；可选择加入符合历史模块约定的 provenance，测试有无元数据的恢复路径。
def result(row, response="answer", provenance=True):
    record = copy.deepcopy(row)
    record["responses"] = [response]
    if provenance:
        record["_generation"] = {
            "upstream_commit": generation.UPSTREAM_COMMIT,
            "input_sha256": generation.input_digest(row),
            "model_path": MODEL,
            "sampling": copy.deepcopy(SAMPLING),
        }
    return record


```

**测试数据助手：jsonl（原文件 61—64 行）**

把测试记录编码为 UTF-8 JSONL 字节串，每条记录带换行，供完整与残缺尾部测试构造输入。

```python
# 讲解：把测试记录编码为 UTF-8 JSONL 字节串，每条记录带换行，供完整与残缺尾部测试构造输入。
def jsonl(records):
    return b"".join((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8") for record in records)


```

**AttrDict 测试组（原文件 65—68 行）**

与同目录历史生成器共用读取函数，确认不完整尾行只读忽略、中部损坏报错，输入文件不被修改。

```python
# 讲解：与同目录历史生成器共用读取函数，确认不完整尾行只读忽略、中部损坏报错，输入文件不被修改。
class AttrDict(dict):
    __getattr__ = dict.__getitem__


```

**测试数据助手：configuration（原文件 69—81 行）**

使用 SimpleNamespace 和字典属性包装构造最小配置，注入 output/selection/resume 与采样参数，避免依赖真实 Hydra。

```python
# 讲解：使用 SimpleNamespace 和字典属性包装构造最小配置，注入 output/selection/resume 与采样参数，避免依赖真实 Hydra。
def configuration(output_path, selection=None, resume_path=None):
    return types.SimpleNamespace(
        data=AttrDict(
            train_files="input.parquet", prompt_key="prompt", output_path=str(output_path),
            selection=selection, resume_path=None if resume_path is None else str(resume_path),
        ),
        actor_rollout_ref=types.SimpleNamespace(
            model=types.SimpleNamespace(path=MODEL),
            rollout=types.SimpleNamespace(temperature=0.0, top_p=1.0, response_length=32, n=8),
        ),
    )


```

**FakeFrame 测试组（原文件 82—91 行）**

与同目录历史生成器共用读取函数，确认不完整尾行只读忽略、中部损坏报错，输入文件不被修改。

```python
# 讲解：与同目录历史生成器共用读取函数，确认不完整尾行只读忽略、中部损坏报错，输入文件不被修改。
class FakeFrame:
    def __init__(self, rows):
        self.rows = copy.deepcopy(rows)

    def to_dict(self, orient):
        if orient != "records":
            raise AssertionError("Unexpected DataFrame conversion")
        return copy.deepcopy(self.rows)


```

**测试数据助手：runtime_modules（原文件 92—114 行）**

构造假 pandas、OmegaConf 和 Ray 模块；记录读文件、拼接、init/shutdown 调用，测试不会加载模型。

```python
# 讲解：构造假 pandas、OmegaConf 和 Ray 模块；记录读文件、拼接、init/shutdown 调用，测试不会加载模型。
def runtime_modules(rows, parquet_results=None):
    pandas = types.ModuleType("pandas")

    def read_parquet(path):
        if parquet_results is not None and str(path).endswith("resume.parquet"):
            return FakeFrame(parquet_results)
        return FakeFrame(rows)

    def concat(frames, ignore_index):
        if ignore_index is not True:
            raise AssertionError("Dataset positions must use a fresh concatenated index")
        return FakeFrame([row for frame in frames for row in frame.rows])

    pandas.read_parquet = mock.Mock(side_effect=read_parquet)
    pandas.concat = mock.Mock(side_effect=concat)
    omegaconf = types.ModuleType("omegaconf")
    omegaconf.ListConfig = type("ListConfig", (list,), {})
    ray = types.ModuleType("ray")
    ray.init = mock.Mock()
    ray.shutdown = mock.Mock()
    return {"pandas": pandas, "omegaconf": omegaconf, "ray": ray}


```

**SelectionTests 测试组（原文件 115—154 行）**

用样本 id 与行位置不同的构造，验证切片、负索引、索引列表、先 selection 后去已完成 id 的语义，并检查坏类型、重复或越界输入会失败。

```python
# 讲解：用样本 id 与行位置不同的构造，验证切片、负索引、索引列表、先 selection 后去已完成 id 的语义，并检查坏类型、重复或越界输入会失败。
class SelectionTests(unittest.TestCase):
    # 讲解：测试断言目标：test_slice_and_index_list_follow_original_python_positions；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_slice_and_index_list_follow_original_python_positions(self):
        cases = [
            (None, list(range(10))), (":", list(range(10))), ("2:9:2", [2, 4, 6, 8]),
            ("[1:8:3]", [1, 4, 7]), ("::-1", list(reversed(range(10)))),
            ("-4:-1", [6, 7, 8]), ("20:30", []), ("[]", []),
            ("[8, 1, -1]", [8, 1, 9]), ((3, 0), [3, 0]), (-1, [9]),
        ]
        for selection, expected in cases:
            with self.subTest(selection=selection):
                self.assertEqual(generation.parse_selection(selection, 10), expected)
        rows = dataset(ids=[90, 30, 70, 10])
        self.assertEqual([row["id"] for row in generation.select_pending(rows, [2, 0, -1], {90})], [70, 10])

    # 讲解：测试断言目标：test_mandatory_select_before_completed_filter_example；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_mandatory_select_before_completed_filter_example(self):
        pending = generation.select_pending(dataset(), [1, 3, 4, 5, 8], {4, 7})
        self.assertEqual([row["id"] for row in pending], [1, 3, 5, 8])

    # 讲解：测试断言目标：test_invalid_and_repeated_positions_fail；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_invalid_and_repeated_positions_fail(self):
        for selection in ([0, 0], [0, -10], [True], [1.0], True, "abc", "1:2:3:4", "::0"):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                generation.parse_selection(selection, 10)
        for selection in ([10], [-11]):
            with self.subTest(selection=selection), self.assertRaises(IndexError):
                generation.parse_selection(selection, 10)

    # 讲解：测试断言目标：test_dataset_requires_unique_integer_ids_and_chat_prompts；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_dataset_requires_unique_integer_ids_and_chat_prompts(self):
        invalid_rows = [
            [{"id": True, "prompt": [{"role": "user", "content": "q"}]}],
            [{"id": -1, "prompt": [{"role": "user", "content": "q"}]}],
            [{"id": "0", "prompt": [{"role": "user", "content": "q"}]}],
            dataset(ids=[0, 0]), [{"id": 0, "prompt": []}],
            [{"id": 0, "prompt": "question"}], [{"id": 0, "prompt": [{"content": "q"}]}],
        ]
        for rows in invalid_rows:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                generation.validate_dataset(rows)


@unittest.skipUnless(HAVE_FCNTL, "Durable checkpoint implementation targets Linux fcntl")
```

**CheckpointTests 测试组（原文件 155—224 行）**

全部文件位于 TemporaryDirectory；覆盖排他锁、逐条提交、尾行备份截断、只读解析、损坏中间行与重复 id 拒绝、导入冲突和逐样本提交时序。

```python
# 讲解：全部文件位于 TemporaryDirectory；覆盖排他锁、逐条提交、尾行备份截断、只读解析、损坏中间行与重复 id 拒绝、导入冲突和逐样本提交时序。
class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "results.jsonl"
        self.rows = dataset()

    # 讲解：测试断言目标：test_append_is_readable_and_rejects_duplicate_id；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_append_is_readable_and_rejects_duplicate_id(self):
        with generation.JsonlCheckpoint(self.path) as checkpoint:
            checkpoint.append(result(self.rows[3]))
            self.assertEqual(generation.read_results(self.path), [result(self.rows[3])])
            before = self.path.read_bytes()
            with self.assertRaises(ValueError):
                checkpoint.append(result(self.rows[3], "different"))
            self.assertEqual(self.path.read_bytes(), before)
        self.assertTrue(self.path.read_bytes().endswith(b"\n"))

    # 讲解：测试断言目标：test_second_writer_is_rejected；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_second_writer_is_rejected(self):
        with generation.JsonlCheckpoint(self.path):
            with self.assertRaises(RuntimeError):
                generation.JsonlCheckpoint(self.path)

    # 讲解：测试断言目标：test_incomplete_final_record_is_backed_up_then_repaired；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_incomplete_final_record_is_backed_up_then_repaired(self):
        committed = result(self.rows[4])
        tail = b'{"id": 7, "responses": ["incomplete'
        self.path.write_bytes(jsonl([committed]) + tail)
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always")
            with generation.JsonlCheckpoint(self.path) as checkpoint:
                self.assertEqual(checkpoint.ids, {4})
                checkpoint.append(result(self.rows[7]))
        backups = list(self.path.parent.glob("results.jsonl.incomplete.*.bak"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), tail)
        self.assertTrue(any("repaired" in str(item.message) for item in observed))
        self.assertEqual([row["id"] for row in generation.read_results(self.path)], [4, 7])

    # 讲解：测试断言目标：test_read_results_ignores_incomplete_tail_without_mutation；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_read_results_ignores_incomplete_tail_without_mutation(self):
        raw = jsonl([result(self.rows[1])]) + b'{"id":2'
        self.path.write_bytes(raw)
        with self.assertWarns(RuntimeWarning):
            self.assertEqual([row["id"] for row in generation.read_results(self.path)], [1])
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    # 讲解：测试断言目标：test_valid_final_record_without_newline_survives_append；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_valid_final_record_without_newline_survives_append(self):
        self.path.write_bytes(jsonl([result(self.rows[1])]).rstrip(b"\n"))
        self.assertEqual([row["id"] for row in generation.read_results(self.path)], [1])
        with generation.JsonlCheckpoint(self.path) as checkpoint:
            checkpoint.append(result(self.rows[2]))
        self.assertEqual([row["id"] for row in generation.read_results(self.path)], [1, 2])
        self.assertEqual(len(self.path.read_bytes().splitlines()), 2)
        self.assertFalse(list(self.path.parent.glob("*.bak")))

    # 讲解：测试断言目标：test_complete_corrupt_duplicate_or_invalid_records_are_never_repaired；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_complete_corrupt_duplicate_or_invalid_records_are_never_repaired(self):
        valid = jsonl([result(self.rows[0])])
        cases = [
            valid + b"bad json\n", b"bad json\n" + valid,
            valid + valid, b'{"id":1,"responses":[]}\n',
            b'{"id":1,"responses":["a","b"]}',
            b'{"id":true,"responses":["a"]}',
            b'{"id":1,"responses":[" "]}',
        ]
        for raw in cases:
            with self.subTest(raw=raw):
                self.path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    generation.read_results(self.path)
                with self.assertRaises(ValueError):
                    generation.JsonlCheckpoint(self.path)
```

**CheckpointTests 测试组（续）（原文件 225—294 行）**

全部文件位于 TemporaryDirectory；覆盖排他锁、逐条提交、尾行备份截断、只读解析、损坏中间行与重复 id 拒绝、导入冲突和逐样本提交时序。

```python
                self.assertEqual(self.path.read_bytes(), raw)
                self.assertFalse(list(self.path.parent.glob("*.bak")))

    # 讲解：测试断言目标：test_incremental_output_requires_jsonl；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_incremental_output_requires_jsonl(self):
        with self.assertRaises(ValueError):
            generation.JsonlCheckpoint(self.path.with_suffix(".parquet"))
        with self.assertRaises(ValueError):
            generation.read_results(self.path.with_suffix(".json"))

    # 讲解：测试断言目标：test_import_preserves_full_ids_and_selects_original_positions；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_import_preserves_full_ids_and_selects_original_positions(self):
        imported = [result(self.rows[4]), result(self.rows[7])]
        with generation.JsonlCheckpoint(self.path) as checkpoint:
            pending = generation.prepare_checkpoint(
                self.rows, checkpoint, [1, 3, 4, 5, 8], imported, MODEL, SAMPLING,
            )
            self.assertEqual([row["id"] for row in pending], [1, 3, 5, 8])
            self.assertEqual(checkpoint.ids, {4, 7})
        self.assertEqual([row["id"] for row in generation.read_results(self.path)], [4, 7])

    # 讲解：测试断言目标：test_resume_conflicts_fail_before_any_import；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_resume_conflicts_fail_before_any_import(self):
        changed_dataset = result(self.rows[2])
        changed_dataset["_generation"]["input_sha256"] = "wrong"
        changed_model = result(self.rows[2])
        changed_model["_generation"]["model_path"] = "/other/model"
        changed_sampling = result(self.rows[2])
        changed_sampling["_generation"]["sampling"]["temperature"] = 1.0
        changed_prompt = result(self.rows[2], provenance=False)
        changed_prompt["prompt"][0]["content"] = "different question"
        malformed_metadata = result(self.rows[2])
        malformed_metadata["_generation"] = "invalid"
        cases = [changed_dataset, changed_model, changed_sampling, changed_prompt, malformed_metadata,
                 result(dataset(ids=[100])[0]), result(self.rows[0], "conflicting response")]
        for invalid in cases:
            with self.subTest(invalid=invalid):
                self.path.write_bytes(jsonl([result(self.rows[0])]))
                before = self.path.read_bytes()
                with generation.JsonlCheckpoint(self.path) as checkpoint:
                    with self.assertRaises(ValueError):
                        generation.prepare_checkpoint(
                            self.rows, checkpoint, None, [result(self.rows[1]), invalid], MODEL, SAMPLING,
                        )
                    self.assertEqual(checkpoint.ids, {0})
                self.assertEqual(self.path.read_bytes(), before)

    # 讲解：测试断言目标：test_existing_checkpoint_provenance_is_validated；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_existing_checkpoint_provenance_is_validated(self):
        self.path.write_bytes(jsonl([result(self.rows[0])]))
        changed_rows = copy.deepcopy(self.rows)
        changed_rows[0]["reward_model"]["ground_truth"] = "changed"
        with generation.JsonlCheckpoint(self.path) as checkpoint:
            with self.assertRaises(ValueError):
                generation.prepare_checkpoint(changed_rows, checkpoint, [], [], MODEL, SAMPLING)

    # 讲解：测试断言目标：test_sequential_requests_force_one_and_commit_before_next_request；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_sequential_requests_force_one_and_commit_before_next_request(self):
        events = []
        active = 0
        max_active = 0
        real_fsync = os.fsync
        supplied = dict(SAMPLING, n=9)
        original = copy.deepcopy(self.rows[:3])

        def fsync(fd):
            real_fsync(fd)
            # Reading a second handle here proves the buffered record was flushed.
            ids = [record["id"] for record in generation.read_results(self.path)]
            events.append(("fsync", ids))

        async def request(address, **kwargs):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
```

**CheckpointTests 测试组（续）（原文件 295—325 行）**

全部文件位于 TemporaryDirectory；覆盖排他锁、逐条提交、尾行备份截断、只读解析、损坏中间行与重复 id 拒绝、导入冲突和逐样本提交时序。

```python
            self.assertEqual(kwargs["n"], 1)
            self.assertFalse(kwargs["stream"])
            self.assertEqual(kwargs["model"], MODEL)
            sample_id = int(kwargs["messages"][0]["content"].split()[-1])
            events.append(("request", sample_id, address))
            await asyncio.sleep(0)
            active -= 1
            return "response {}".format(sample_id)

        with generation.JsonlCheckpoint(self.path) as checkpoint:
            with mock.patch.object(generation.os, "fsync", side_effect=fsync):
                asyncio.run(generation.generate_sequential(
                    ["server-a", "server-b"], MODEL, supplied, self.rows[:3], checkpoint, request_fn=request,
                ))
        self.assertEqual(max_active, 1)
        self.assertEqual(events, [
            ("request", 0, "server-a"), ("fsync", [0]),
            ("request", 1, "server-b"), ("fsync", [0, 1]),
            ("request", 2, "server-a"), ("fsync", [0, 1, 2]),
        ])
        records = generation.read_results(self.path)
        for row, saved in zip(original, records):
            self.assertEqual(saved["responses"], ["response {}".format(row["id"])])
            self.assertEqual(saved["_generation"]["input_sha256"], generation.input_digest(row))
            for key in row:
                self.assertEqual(saved[key], row[key])
        self.assertEqual(self.rows[:3], original)
        self.assertEqual(supplied["n"], 9)


@unittest.skipUnless(HAVE_FCNTL, "Durable checkpoint implementation targets Linux fcntl")
```

**RunnerTests 测试组（原文件 326—395 行）**

用假 pandas、OmegaConf、Ray 和异步请求替换重依赖；检验空选择不启动服务，失败保留已提交记录，重启只处理剩余样本，历史 txt 与 warmup 分开归档。

```python
# 讲解：用假 pandas、OmegaConf、Ray 和异步请求替换重依赖；检验空选择不启动服务，失败保留已提交记录，重启只处理剩余样本，历史 txt 与 warmup 分开归档。
class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "results.jsonl"
        self.rows = dataset()
        # Keep every filesystem mutation inside the test's temporary directory,
        # even when the invoking shell has an active capture path configured.
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("TOPK_SAVE_PATH", None)

    # 讲解：测试断言目标：test_empty_or_all_completed_selection_never_initializes_ray_or_server；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_empty_or_all_completed_selection_never_initializes_ray_or_server(self):
        for selection, completed in (([], []), ([4, 7], [4, 7])):
            with self.subTest(selection=selection):
                self.path.write_bytes(jsonl([result(self.rows[index]) for index in completed]))
                modules = runtime_modules(self.rows)
                modules["ray"].init.side_effect = AssertionError("Ray must not initialize")
                with mock.patch.dict(sys.modules, modules), mock.patch.object(
                    generation, "start_server", new=mock.AsyncMock(side_effect=AssertionError("No server needed"))
                ) as start:
                    generation.run_generation(configuration(self.path, selection))
                modules["ray"].init.assert_not_called()
                modules["ray"].shutdown.assert_not_called()
                start.assert_not_called()

    # 讲解：测试断言目标：test_failure_keeps_prior_records_and_restart_requests_only_remaining_ids；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_failure_keeps_prior_records_and_restart_requests_only_remaining_ids(self):
        modules = runtime_modules(self.rows)
        first_calls = []
        second_calls = []

        async def first_request(address, **kwargs):
            sample_id = int(kwargs["messages"][0]["content"].split()[-1])
            first_calls.append(sample_id)
            if sample_id == 0:
                raise RuntimeError("injected network failure")
            return "answer {}".format(sample_id)

        async def second_request(address, **kwargs):
            sample_id = int(kwargs["messages"][0]["content"].split()[-1])
            second_calls.append(sample_id)
            return "answer {}".format(sample_id)

        config = configuration(self.path, [2, 0, 1])
        with mock.patch.dict(sys.modules, modules), mock.patch.object(
            generation, "start_server", new=mock.AsyncMock(return_value=([object()], ["server"]))
        ) as start:
            with mock.patch.object(generation, "submit_request", side_effect=first_request):
                with self.assertRaisesRegex(RuntimeError, "injected network failure"):
                    generation.run_generation(config)
            self.assertEqual([row["id"] for row in generation.read_results(self.path)], [2])
            with mock.patch.object(generation, "submit_request", side_effect=second_request):
                generation.run_generation(config)
        self.assertEqual(first_calls, [2, 0])
        self.assertEqual(second_calls, [0, 1])
        self.assertEqual([row["id"] for row in generation.read_results(self.path)], [2, 0, 1])
        self.assertEqual(start.await_count, 2)
        self.assertEqual(modules["ray"].init.call_count, 2)
        self.assertEqual(modules["ray"].shutdown.call_count, 2)

    # 讲解：测试断言目标：test_jsonl_resume_imported_without_requesting_completed_ids；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_jsonl_resume_imported_without_requesting_completed_ids(self):
        resume_path = self.path.with_name("resume.jsonl")
        resume_path.write_bytes(jsonl([result(self.rows[4]), result(self.rows[7])]))
        modules = runtime_modules(self.rows)
        calls = []

        async def request(address, **kwargs):
            calls.append(int(kwargs["messages"][0]["content"].split()[-1]))
            return "answer"
```

**RunnerTests 测试组（续）（原文件 396—465 行）**

用假 pandas、OmegaConf、Ray 和异步请求替换重依赖；检验空选择不启动服务，失败保留已提交记录，重启只处理剩余样本，历史 txt 与 warmup 分开归档。

```python

        with mock.patch.dict(sys.modules, modules), mock.patch.object(
            generation, "start_server", new=mock.AsyncMock(return_value=([], ["server"]))
        ), mock.patch.object(generation, "submit_request", side_effect=request):
            generation.run_generation(configuration(self.path, [1, 3, 4, 5, 8], resume_path))
        self.assertEqual(calls, [1, 3, 5, 8])
        self.assertEqual([row["id"] for row in generation.read_results(self.path)], [4, 7, 1, 3, 5, 8])
        self.assertEqual([row["id"] for row in generation.read_results(resume_path)], [4, 7])

    # 讲解：测试断言目标：test_legacy_parquet_import_warns_and_skips_server_when_selection_done；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_legacy_parquet_import_warns_and_skips_server_when_selection_done(self):
        legacy = [result(self.rows[4], provenance=False), result(self.rows[7], provenance=False)]
        modules = runtime_modules(self.rows, parquet_results=legacy)
        resume_path = self.path.with_name("resume.parquet")
        with mock.patch.dict(sys.modules, modules), mock.patch.object(
            generation, "start_server", new=mock.AsyncMock()
        ) as start, self.assertWarnsRegex(UserWarning, "Legacy checkpoint lacks provenance"):
            generation.run_generation(configuration(self.path, [7, 4], resume_path))
        self.assertEqual(generation.read_results(self.path), legacy)
        modules["ray"].init.assert_not_called()
        start.assert_not_called()

    # 讲解：测试断言目标：test_duplicate_legacy_parquet_results_are_rejected；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_duplicate_legacy_parquet_results_are_rejected(self):
        duplicate = [result(self.rows[4], provenance=False)] * 2
        modules = runtime_modules(self.rows, parquet_results=duplicate)
        with mock.patch.dict(sys.modules, modules), self.assertRaisesRegex(ValueError, "Duplicate"):
            generation.read_results(self.path.with_name("resume.parquet"))

    # 讲解：测试断言目标：test_resume_archives_history_before_startup_and_warmup_before_requests；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_resume_archives_history_before_startup_and_warmup_before_requests(self):
        capture = self.path.parent / "capture"
        capture.mkdir()
        routing_log = capture / "layer_3_0.txt"
        routing_log.write_text("historical", encoding="utf-8")
        (capture / "metadata.json").write_text("keep metadata", encoding="utf-8")
        # Existing archive names must survive both runs without replacement.
        for phase in ("previous_capture", "warmup"):
            reserved = self.path.parent / ("capture_" + phase)
            reserved.mkdir()
            (reserved / "reserved.txt").write_text("reserved", encoding="utf-8")
        modules = runtime_modules(self.rows)
        events = []
        server_starts = []

        def init(**kwargs):
            self.assertFalse(list(capture.glob("*.txt")))
            self.assertNotIn("TOPK_SAVE_PATH", kwargs["runtime_env"]["env_vars"])
            events.append("ray.init")

        async def start(config):
            self.assertEqual(events[-1], "ray.init")
            self.assertFalse(list(capture.glob("*.txt")))
            server_starts.append(len(server_starts) + 1)
            events.append("start_server")
            routing_log.write_text("warmup-{}".format(server_starts[-1]), encoding="utf-8")
            return [object()], ["server"]

        async def request(address, **kwargs):
            self.assertEqual(events[-1], "start_server")
            self.assertFalse(list(capture.glob("*.txt")), "Warmup must be moved before the first dataset request")
            sample_id = int(kwargs["messages"][0]["content"].split()[-1])
            events.append("request-{}".format(sample_id))
            routing_log.write_text("dataset-{}".format(sample_id), encoding="utf-8")
            return "answer {}".format(sample_id)

        modules["ray"].init.side_effect = init
        with mock.patch.dict(os.environ, {"TOPK_SAVE_PATH": str(capture)}), mock.patch.dict(
            sys.modules, modules
        ), mock.patch.object(generation, "start_server", side_effect=start), mock.patch.object(
            generation, "submit_request", side_effect=request
        ):
            generation.run_generation(configuration(self.path, [3]))
```

**RunnerTests 测试组（续）（原文件 466—495 行）**

用假 pandas、OmegaConf、Ray 和异步请求替换重依赖；检验空选择不启动服务，失败保留已提交记录，重启只处理剩余样本，历史 txt 与 warmup 分开归档。

```python
            generation.run_generation(configuration(self.path, [3, 5]))
        self.assertEqual(events, ["ray.init", "start_server", "request-3", "ray.init", "start_server", "request-5"])
        self.assertEqual([row["id"] for row in generation.read_results(self.path)], [3, 5])
        history = list(self.path.parent.glob("capture_previous_capture*"))
        warmup = list(self.path.parent.glob("capture_warmup*"))
        self.assertEqual(len(history), 3)
        self.assertEqual(len(warmup), 3)
        history_text = sorted(path.read_text(encoding="utf-8") for archive in history for path in archive.glob("*.txt"))
        warmup_text = sorted(path.read_text(encoding="utf-8") for archive in warmup for path in archive.glob("*.txt"))
        self.assertEqual(history_text, ["dataset-3", "historical", "reserved"])
        self.assertEqual(warmup_text, ["reserved", "warmup-1", "warmup-2"])
        self.assertEqual(routing_log.read_text(encoding="utf-8"), "dataset-5")
        self.assertEqual((capture / "metadata.json").read_text(encoding="utf-8"), "keep metadata")
        self.assertEqual(modules["ray"].shutdown.call_count, 2)

    # 讲解：测试断言目标：test_empty_or_done_selection_does_not_move_existing_capture；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_empty_or_done_selection_does_not_move_existing_capture(self):
        capture = self.path.parent / "capture"
        capture.mkdir()
        log = capture / "layer_3_0.txt"
        log.write_text("historical", encoding="utf-8")
        modules = runtime_modules(self.rows)
        self.path.write_bytes(jsonl([result(self.rows[4])]))
        with mock.patch.dict(os.environ, {"TOPK_SAVE_PATH": str(capture)}), mock.patch.dict(sys.modules, modules):
            generation.run_generation(configuration(self.path, []))
            generation.run_generation(configuration(self.path, [4]))
        self.assertEqual(log.read_text(encoding="utf-8"), "historical")
        self.assertFalse(list(self.path.parent.glob("capture_*")))
        modules["ray"].init.assert_not_called()


```

**CliAndPreprocessingTests 测试组（原文件 496—565 行）**

用假 rollout 验证 TP×DP×PP 副本分配；假 Hydra 验证强制 n=1；runpy 执行同目录预处理并用假 datasets 验证每个 split 独立编号和元数据保留。

```python
# 讲解：用假 rollout 验证 TP×DP×PP 副本分配；假 Hydra 验证强制 n=1；runpy 执行同目录预处理并用假 datasets 验证每个 split 独立编号和元数据保留。
class CliAndPreprocessingTests(unittest.TestCase):
    # 讲解：测试断言目标：test_server_replica_allocation_counts_tp_dp_and_pp；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_server_replica_allocation_counts_tp_dp_and_pp(self):
        replicas = []

        class Replica:
            def __init__(self, **kwargs):
                self.arguments = kwargs
                self.initialized = False
                self._server_handle = object()
                self._server_address = "server-{}".format(kwargs["replica_rank"])
                replicas.append(self)

            async def init_standalone(self):
                await asyncio.sleep(0)
                self.initialized = True

        replica_module = types.ModuleType("verl.workers.rollout.replica")
        replica_module.get_rollout_replica_class = mock.Mock(return_value=Replica)
        config = configuration("results.jsonl")
        rollout = config.actor_rollout_ref.rollout
        rollout.name = "vllm"
        for tp, dp, pp, nodes, expected in ((2, 8, 1, 1, 1), (2, 4, 2, 2, 2)):
            with self.subTest(tp=tp, dp=dp, pp=pp, nodes=nodes):
                replicas[:] = []
                rollout.tensor_model_parallel_size = tp
                rollout.data_parallel_size = dp
                rollout.pipeline_model_parallel_size = pp
                config.trainer = types.SimpleNamespace(n_gpus_per_node=16, nnodes=nodes)
                with mock.patch.dict(sys.modules, {"verl.workers.rollout.replica": replica_module}):
                    handles, addresses = asyncio.run(generation.start_server(config))
                self.assertEqual(len(replicas), expected)
                self.assertTrue(all(replica.initialized for replica in replicas))
                self.assertEqual([replica.arguments["replica_rank"] for replica in replicas], list(range(expected)))
                self.assertEqual(addresses, ["server-{}".format(index) for index in range(expected)])
                self.assertEqual(handles, [replica._server_handle for replica in replicas])
                for replica in replicas:
                    self.assertIs(replica.arguments["config"], rollout)
                    self.assertIs(replica.arguments["model_config"], config.actor_rollout_ref.model)
                    self.assertEqual(replica.arguments["gpus_per_node"], 16)

    # 讲解：测试断言目标：test_invalid_device_allocation_fails_before_creating_replicas；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_invalid_device_allocation_fails_before_creating_replicas(self):
        replica_module = types.ModuleType("verl.workers.rollout.replica")
        replica_module.get_rollout_replica_class = mock.Mock()
        for tp, dp, pp, devices, nodes in ((0, 1, 1, 16, 1), (2, 2, 2, 0, 1), (2, 4, 2, 8, 1)):
            with self.subTest(tp=tp, dp=dp, pp=pp, devices=devices, nodes=nodes):
                config = configuration("results.jsonl")
                rollout = config.actor_rollout_ref.rollout
                rollout.name = "vllm"
                rollout.tensor_model_parallel_size = tp
                rollout.data_parallel_size = dp
                rollout.pipeline_model_parallel_size = pp
                config.trainer = types.SimpleNamespace(n_gpus_per_node=devices, nnodes=nodes)
                with mock.patch.dict(sys.modules, {"verl.workers.rollout.replica": replica_module}):
                    with self.assertRaises(ValueError):
                        asyncio.run(generation.start_server(config))
        replica_module.get_rollout_replica_class.assert_not_called()

    # 讲解：测试断言目标：test_cli_forces_configured_rollout_n_to_one；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_cli_forces_configured_rollout_n_to_one(self):
        config = configuration("results.jsonl")
        hydra = types.ModuleType("hydra")

        def main(**kwargs):
            self.assertEqual(kwargs["config_name"], "ppo_trainer")
            return lambda fn: lambda: fn(config)

        hydra.main = main
        omegaconf = types.ModuleType("omegaconf")
        omegaconf.OmegaConf = types.SimpleNamespace(resolve=mock.Mock())
        with mock.patch.dict(sys.modules, {"hydra": hydra, "omegaconf": omegaconf}), mock.patch.object(
            generation, "resolve_config_dir", return_value="/config"
```

**CliAndPreprocessingTests 测试组（续）（原文件 566—635 行）**

用假 rollout 验证 TP×DP×PP 副本分配；假 Hydra 验证强制 n=1；runpy 执行同目录预处理并用假 datasets 验证每个 split 独立编号和元数据保留。

```python
        ), mock.patch.object(generation, "run_generation") as run:
            generation.cli()
        self.assertEqual(config.actor_rollout_ref.rollout.n, 1)
        omegaconf.OmegaConf.resolve.assert_called_once_with(config)
        run.assert_called_once_with(config)

    # 讲解：测试断言目标：test_actual_gsm8k_preprocessor_numbers_each_split_and_retains_metadata；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_actual_gsm8k_preprocessor_numbers_each_split_and_retains_metadata(self):
        raw = {
            "train": [
                {"question": "Train question zero", "answer": "reasoning #### 1,234"},
                {"question": "Train question one", "answer": "reasoning #### -2"},
                {"question": "Train question two", "answer": "reasoning #### 3.5"},
            ],
            "test": [
                {"question": "Test question zero", "answer": "reasoning #### 42"},
                {"question": "Test question one", "answer": "reasoning #### 7"},
            ],
        }
        original = copy.deepcopy(raw)
        saved = {}
        mapping_calls = []

        class FakeDataset:
            def __init__(self, rows, split):
                self.rows, self.split = rows, split

            def map(self, function, with_indices):
                mapping_calls.append((self.split, with_indices))
                if not with_indices:
                    raise AssertionError("Stable IDs require original split indices")
                return FakeDataset([function(copy.deepcopy(row), index) for index, row in enumerate(self.rows)], self.split)

            def to_parquet(self, path):
                saved[Path(path).name] = copy.deepcopy(self.rows)

        datasets = types.ModuleType("datasets")
        datasets.load_dataset = mock.Mock(return_value={
            split: FakeDataset(rows, split) for split, rows in raw.items()
        })
        verl = types.ModuleType("verl")
        verl.__path__ = []
        utils = types.ModuleType("verl.utils")
        utils.__path__ = []
        hdfs = types.ModuleType("verl.utils.hdfs_io")
        hdfs.copy, hdfs.makedirs = mock.Mock(), mock.Mock()
        modules = {"datasets": datasets, "verl": verl, "verl.utils": utils, "verl.utils.hdfs_io": hdfs}
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, modules), mock.patch.object(
            sys, "argv", ["gsm8k.py", "--local_save_dir", directory]
        ):
            runpy.run_path(str(HERE / "gsm8k.py"), run_name="__main__")
        datasets.load_dataset.assert_called_once_with("openai/gsm8k", "main")
        self.assertEqual(mapping_calls, [("train", True), ("test", True)])
        self.assertEqual([row["id"] for row in saved["train.parquet"]], [0, 1, 2])
        self.assertEqual([row["id"] for row in saved["test.parquet"]], [0, 1])
        for split in ("train", "test"):
            for index, row in enumerate(saved[split + ".parquet"]):
                self.assertIs(type(row["id"]), int)
                self.assertEqual(row["extra_info"]["index"], index)
                self.assertEqual(row["extra_info"]["split"], split)
                self.assertEqual(row["extra_info"]["question"], raw[split][index]["question"])
                self.assertEqual(row["extra_info"]["answer"], raw[split][index]["answer"])
                self.assertEqual(row["data_source"], "openai/gsm8k")
                self.assertTrue(row["prompt"][0]["content"].startswith(raw[split][index]["question"]))
                self.assertIn('final answer after "####"', row["prompt"][0]["content"])
        self.assertEqual([row["reward_model"]["ground_truth"] for row in saved["train.parquet"]], ["1234", "-2", "3.5"])
        self.assertEqual(raw, original)
        hdfs.copy.assert_not_called()
        hdfs.makedirs.assert_not_called()


```

**unittest 直接入口（原文件 636—637 行）**

直接执行时调用 unittest.main，支持 -v、类名和方法名选择。

```python
# 讲解：直接执行时调用 unittest.main，支持 -v、类名和方法名选择。
if __name__ == "__main__":
    unittest.main()
```


## 18. .backups/index_dataset_sha_20261224T025034Z_1798080634947333650/test_incremental_eval.py

历史离线评分器及共享结果读取器的标准库单元测试。

来源：[.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/test_incremental_eval.py](.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/test_incremental_eval.py)；253 行；SHA256 `b87198db5ed69bb221cbb6919ac9e48b293c02538696193e646a01887f46dd34`。

### 1. 用法

这些测试面向同目录历史备份。直接执行无需启动模型、Ray worker 或 NPU；生成器中的 fcntl 文件锁测试在 Linux 可完整运行，缺少 fcntl 的系统跳过相关测试。结果仅证明被测试的 Python 路径，不代表当前生成器、训练、推理或裁剪数值正确性。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
# 在历史目录运行本文件所有测试；-v 展示每个测试名称。
cd "util/.backups/index_dataset_sha_20261224T025034Z_1798080634947333650"
python3 -m unittest -v test_incremental_eval

# 只运行一个测试组，便于理解特定边界。
python3 -m unittest -v test_incremental_eval.EvaluationTests

# 也可直接执行此测试文件；所有写入由 TemporaryDirectory 隔离。
python3 test_incremental_eval.py -v
```

### 2. 代码讲解

以下按源文件顺序覆盖全部 253 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**测试依赖与同目录被测模块（原文件 1—17 行）**

测试只使用标准库、临时文件和 mock；加载的是同目录历史模块，不会证明当前顶层入口通过测试或 NPU 推理可用。

```python
# 讲解：测试只使用标准库、临时文件和 mock；加载的是同目录历史模块，不会证明当前顶层入口通过测试或 NPU 推理可用。
"""Stdlib-only correctness tests; never invoke a model, Ray, or NPU runtime."""

import asyncio
import copy
import json
import sys
import tempfile
import types
import unittest
import warnings
from functools import partial
from pathlib import Path
from unittest import mock

import main_eval


```

**测试数据助手：record（原文件 18—29 行）**

建立单响应、规则答案、身份及来源齐全的最小记录；供评分、输出和读取器测试复用。

```python
# 讲解：建立单响应、规则答案、身份及来源齐全的最小记录；供评分、输出和读取器测试复用。
def record(sample_id, response="answer", ground_truth="42", source="openai/gsm8k"):
    return {
        "id": sample_id,
        "prompt": [{"role": "user", "content": "question"}],
        "responses": [response],
        "data_source": source,
        "reward_model": {"ground_truth": ground_truth},
        "extra_info": {"index": sample_id},
        "_generation": {"input_sha256": "abc", "model_path": "/model", "sampling": {"n": 1}},
    }


```

**EvaluationTests 测试组（原文件 30—99 行）**

覆盖非连续 id、分母、重复记录、空响应、自定义 scorer 签名、异步和非二值奖励，以及原子输出路径与旧 Parquet 身份规则。

```python
# 讲解：覆盖非连续 id、分母、重复记录、空响应、自定义 scorer 签名、异步和非二值奖励，以及原子输出路径与旧 Parquet 身份规则。
class EvaluationTests(unittest.TestCase):
    # 讲解：测试断言目标：test_helpers_supports_direct_script_and_package_module；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_helpers_supports_direct_script_and_package_module(self):
        sentinel = object()
        with mock.patch.object(main_eval, "__package__", ""), mock.patch.object(main_eval.importlib, "import_module", return_value=sentinel) as importer:
            self.assertIs(main_eval._helpers(), sentinel)
            importer.assert_called_once_with("main_generation_server")
        with mock.patch.object(main_eval, "__package__", "verl.trainer"), mock.patch.object(main_eval.importlib, "import_module", return_value=sentinel) as importer:
            self.assertIs(main_eval._helpers(), sentinel)
            importer.assert_called_once_with(".main_generation_server", package="verl.trainer")

    # 讲解：测试断言目标：test_sparse_ids_order_and_completed_denominator；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_sparse_ids_order_and_completed_denominator(self):
        rows = [record(9, "yes"), record(2, "no")]
        original = copy.deepcopy(rows)
        calls = []

        def reward(source, response, truth, extra_info=None):
            calls.append((source, response, truth, extra_info))
            return float(response == "yes")

        details, summary = main_eval.evaluate_records(rows, reward)
        self.assertEqual([row["id"] for row in details], [9, 2])
        self.assertEqual(summary["ids"], [9, 2])
        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["accuracy"], 0.5)
        self.assertEqual(summary["correct"], 1)
        self.assertEqual(summary["scope"], "completed_results_only")
        self.assertIsNone(summary["full_dataset_size"])
        self.assertIsNone(summary["full_dataset_coverage"])
        self.assertEqual(calls[0][3], {"index": 9})
        self.assertEqual(rows, original)

    # 讲解：测试断言目标：test_async_reward_runs_in_input_order_without_overlap；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_async_reward_runs_in_input_order_without_overlap(self):
        events = []

        async def reward(source, response, truth):
            events.append("start:" + response)
            await asyncio.sleep(0)
            events.append("end:" + response)
            return 1

        main_eval.evaluate_records([record(8, "a"), record(3, "b")], reward)
        self.assertEqual(events, ["start:a", "end:a", "start:b", "end:b"])

    # 讲解：测试断言目标：test_official_custom_partial_does_not_forward_unaccepted_extra_info；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_official_custom_partial_does_not_forward_unaccepted_extra_info(self):
        def _call_with_kwargs(raw_fn, extra_kwargs, *args, **kwargs):
            return raw_fn(*args, **{**kwargs, **extra_kwargs})

        calls = []

        def original_three_argument_scorer(source, response, truth):
            calls.append((source, response, truth))
            return 1

        wrapped = partial(_call_with_kwargs, original_three_argument_scorer, {})
        _, summary = main_eval.evaluate_records([record(2)], wrapped)
        self.assertEqual(summary["accuracy"], 1.0)
        self.assertEqual(len(calls), 1)

        def scorer_with_extra_info(source, response, truth, extra_info=None):
            return int(extra_info["index"] == 6)

        _, summary = main_eval.evaluate_records([record(6)], partial(_call_with_kwargs, scorer_with_extra_info, {}))
        self.assertEqual(summary["accuracy"], 1.0)

    # 讲解：测试断言目标：test_official_async_partial_accepts_three_argument_custom_scorer；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_official_async_partial_accepts_three_argument_custom_scorer(self):
        async def _call_with_kwargs_async(raw_fn, extra_kwargs, *args, **kwargs):
            return await raw_fn(*args, **{**kwargs, **extra_kwargs})

        async def scorer(source, response, truth):
            await asyncio.sleep(0)
```

**EvaluationTests 测试组（续）（原文件 100—169 行）**

覆盖非连续 id、分母、重复记录、空响应、自定义 scorer 签名、异步和非二值奖励，以及原子输出路径与旧 Parquet 身份规则。

```python
            return 1

        _, summary = main_eval.evaluate_records([record(3)], partial(_call_with_kwargs_async, scorer, {}))
        self.assertEqual(summary["accuracy"], 1.0)

    # 讲解：测试断言目标：test_dictionary_nonbinary_reward_is_not_called_accuracy；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_dictionary_nonbinary_reward_is_not_called_accuracy(self):
        details, summary = main_eval.evaluate_records([record(7)], lambda *args: {"score": 0.25, "format": 1})
        self.assertEqual(details[0]["reward_result"], {"score": 0.25, "format": 1})
        self.assertEqual(summary["score_mean"], 0.25)
        self.assertIsNone(summary["accuracy"])
        self.assertIsNone(summary["correct"])

    # 讲解：测试断言目标：test_per_source_metrics；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_per_source_metrics(self):
        rows = [record(1, "yes", source="a"), record(4, "no", source="b"), record(8, "no", source="a")]
        _, summary = main_eval.evaluate_records(rows, lambda source, response, truth: response == "yes")
        self.assertEqual(summary["metrics"], {"test_score/a": 0.5, "test_score/b": 0.0})
        self.assertEqual(summary["by_data_source"]["a"]["count"], 2)

    # 讲解：测试断言目标：test_invalid_records_fail_before_reward_is_called；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_invalid_records_fail_before_reward_is_called(self):
        cases = [
            [record(True)],
            [record(-1)],
            [record(0), record(0)],
            [{**record(0), "responses": ["a", "b"]}],
            [{**record(0), "responses": [""]}],
            [{**record(0), "reward_model": {}}],
        ]
        for rows in cases:
            with self.subTest(rows=rows):
                reward = mock.Mock(return_value=1)
                with self.assertRaises((ValueError, TypeError)):
                    main_eval.evaluate_records(rows, reward)
                reward.assert_not_called()

    # 讲解：测试断言目标：test_bad_score_and_custom_exception_are_not_suppressed；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_bad_score_and_custom_exception_are_not_suppressed(self):
        for bad in [float("nan"), float("inf"), "1", {}, {"score": None}]:
            with self.subTest(bad=bad):
                with self.assertRaises((ValueError, TypeError)):
                    main_eval.evaluate_records([record(1)], lambda *args: bad)
        reward = mock.Mock(side_effect=TypeError("custom scorer bug"))
        with self.assertRaisesRegex(TypeError, "custom scorer bug"):
            main_eval.evaluate_records([record(1)], reward)
        self.assertEqual(reward.call_count, 1)

    # 讲解：测试断言目标：test_empty_results_have_no_accuracy；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_empty_results_have_no_accuracy(self):
        details, summary = main_eval.evaluate_records([], mock.Mock())
        self.assertEqual(details, [])
        self.assertEqual(summary["count"], 0)
        self.assertEqual(summary["status"], "no_completed_results")
        self.assertIsNone(summary["accuracy"])

    # 讲解：测试断言目标：test_reward_config_bridge_preserves_kwargs_and_rejects_conflict；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_reward_config_bridge_preserves_kwargs_and_rejects_conflict(self):
        custom = {"path": "/reward.py", "name": "compute_score", "reward_kwargs": {"strict": True}}
        bridged = main_eval.reward_loader_config({"custom_reward_function": custom, "reward": {"other": 3}})
        self.assertEqual(bridged.reward["custom_reward_function"], custom)
        self.assertEqual(bridged.reward["other"], 3)
        with self.assertRaises(ValueError):
            main_eval.reward_loader_config({"custom_reward_function": custom, "reward": {"custom_reward_function": {"path": "/different.py"}}})

    # 讲解：测试断言目标：test_legacy_parquet_ids_are_explicit_result_positions；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_legacy_parquet_ids_are_explicit_result_positions(self):
        rows = [record(8), record(9)]
        for row in rows:
            del row["id"]
        frame = mock.Mock()
        frame.to_dict.return_value = rows
        pandas = types.ModuleType("pandas")
        pandas.read_parquet = mock.Mock(return_value=frame)
        helpers = types.SimpleNamespace(to_jsonable=lambda value: value)
        with mock.patch.dict(sys.modules, {"pandas": pandas}), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
```

**EvaluationTests 测试组（续）（原文件 170—232 行）**

覆盖非连续 id、分母、重复记录、空响应、自定义 scorer 签名、异步和非二值奖励，以及原子输出路径与旧 Parquet 身份规则。

```python
            loaded, id_source = main_eval.read_evaluation_records("legacy.parquet", helpers)
        self.assertEqual([row["id"] for row in loaded], [0, 1])
        self.assertEqual(id_source, "result_row_position")
        self.assertTrue(caught)
        self.assertNotIn("id", rows[0])

    # 讲解：测试断言目标：test_parquet_existing_ids_are_preserved_and_partial_ids_rejected；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_parquet_existing_ids_are_preserved_and_partial_ids_rejected(self):
        frame = mock.Mock()
        frame.to_dict.return_value = [record(21), record(9)]
        pandas = types.ModuleType("pandas")
        pandas.read_parquet = mock.Mock(return_value=frame)
        helpers = types.SimpleNamespace(to_jsonable=lambda value: value)
        with mock.patch.dict(sys.modules, {"pandas": pandas}):
            loaded, id_source = main_eval.read_evaluation_records("results.parquet", helpers)
            self.assertEqual([row["id"] for row in loaded], [21, 9])
            self.assertEqual(id_source, "file")
            del frame.to_dict.return_value[1]["id"]
            with self.assertRaises(ValueError):
                main_eval.read_evaluation_records("results.parquet", helpers)

    # 讲解：测试断言目标：test_official_loader_none_uses_default_but_loader_error_is_not_swallowed；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_official_loader_none_uses_default_but_loader_error_is_not_swallowed(self):
        reward_module = types.ModuleType("verl.trainer.ppo.reward")
        score_module = types.ModuleType("verl.utils.reward_score")
        reward_module.get_custom_reward_fn = mock.Mock(return_value=None)
        score_module.default_compute_score = mock.Mock(return_value=1)
        with mock.patch.dict(sys.modules, {"verl.trainer.ppo.reward": reward_module, "verl.utils.reward_score": score_module}):
            scorer, metadata = main_eval.load_reward_function({})
            self.assertIs(scorer, score_module.default_compute_score)
            self.assertEqual(metadata["kind"], "default")
            reward_module.get_custom_reward_fn.side_effect = ImportError("custom dependency missing")
            with self.assertRaisesRegex(ImportError, "custom dependency missing"):
                main_eval.load_reward_function({"custom_reward_function": {"path": "/custom.py"}})

    # 讲解：测试断言目标：test_atomic_outputs_keep_ids_and_never_overwrite_input；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_atomic_outputs_keep_ids_and_never_overwrite_input(self):
        details, summary = main_eval.evaluate_records([record(31)], lambda *args: 1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path, details_path, summary_path = root / "input.jsonl", root / "details.jsonl", root / "summary.json"
            input_path.write_text("original", encoding="utf-8")
            main_eval.write_outputs(details, summary, details_path, summary_path, input_path)
            self.assertEqual(json.loads(details_path.read_text(encoding="utf-8"))["id"], 31)
            self.assertEqual(json.loads(summary_path.read_text(encoding="utf-8"))["evaluation_id"], details[0]["evaluation_id"])
            self.assertEqual(list(root.glob("*.tmp")), [])
            with self.assertRaises(ValueError):
                main_eval.write_outputs(details, summary, input_path, summary_path, input_path)
            self.assertEqual(input_path.read_text(encoding="utf-8"), "original")

    # 讲解：测试断言目标：test_run_delegates_reading_and_writes_completed_snapshot_without_ray；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_run_delegates_reading_and_writes_completed_snapshot_without_ray(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            path.write_text("input placeholder", encoding="utf-8")
            helpers = types.SimpleNamespace(read_results=mock.Mock(return_value=[record(44)]), to_jsonable=lambda x: x)
            fs_module = types.ModuleType("verl.utils.fs")
            fs_module.copy_to_local = mock.Mock(return_value=str(path))
            with mock.patch.dict(sys.modules, {"verl.utils.fs": fs_module}), mock.patch.object(main_eval, "_helpers", return_value=helpers), mock.patch.object(main_eval, "load_reward_function", return_value=(lambda *args: 1, {"kind": "mock"})), mock.patch("builtins.print"):
                summary = main_eval.run({"data": {"path": str(path)}})
            self.assertEqual(summary["ids"], [44])
            self.assertEqual(summary["scope"], "completed_results_only")
            helpers.read_results.assert_called_once_with(str(path))
            self.assertTrue(Path(str(path) + ".eval.details.jsonl").exists())
            self.assertTrue(Path(str(path) + ".eval.summary.json").exists())


```

**SharedReaderIntegrationTests 测试组（原文件 233—251 行）**

与同目录历史生成器共用读取函数，确认不完整尾行只读忽略、中部损坏报错，输入文件不被修改。

```python
# 讲解：与同目录历史生成器共用读取函数，确认不完整尾行只读忽略、中部损坏报错，输入文件不被修改。
class SharedReaderIntegrationTests(unittest.TestCase):
    # 讲解：测试断言目标：test_jsonl_incomplete_tail_is_ignored_readonly_and_middle_corruption_fails；下方构造输入并核对预期行为，mock 替代外部依赖。
    def test_jsonl_incomplete_tail_is_ignored_readonly_and_middle_corruption_fails(self):
        from main_generation_server import read_results

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            original = (json.dumps(record(8)) + "\n" + '{"id":').encode("utf-8")
            path.write_bytes(original)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                rows = read_results(path)
            self.assertEqual([row["id"] for row in rows], [8])
            self.assertTrue(caught)
            self.assertEqual(path.read_bytes(), original)
            path.write_text(json.dumps(record(8)) + "\n{bad}\n" + json.dumps(record(9)) + "\n", encoding="utf-8")
            with self.assertRaises((ValueError, json.JSONDecodeError)):
                read_results(path)


```

**unittest 直接入口（原文件 252—253 行）**

直接执行时调用 unittest.main，支持 -v、类名和方法名选择。

```python
# 讲解：直接执行时调用 unittest.main，支持 -v、类名和方法名选择。
if __name__ == "__main__":
    unittest.main()
```


## 19. .backups/index_dataset_sha_20261224T025034Z_1798080634947333650/upstream_v0.10.0/gsm8k.py

历史备份目录中另存的上游基线；GSM8K 预处理的上游参考版本。

来源：[.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/upstream_v0.10.0/gsm8k.py](.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/upstream_v0.10.0/gsm8k.py)；105 行；SHA256 `b67a4b58eb97a1a8c5f4157072296798668af13d2db0958b921cfff1f4938975`。

### 1. 用法

这是历史参考副本；需要 datasets、Parquet 写入依赖和可导入的 verl。参数与当前同名入口相似，但历史身份约定不同。本版只在 extra_info.index 保存 split 内编号，没有顶层 id。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
# 查看本副本实际支持的参数；不会下载数据。
python3 "util/.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/upstream_v0.10.0/gsm8k.py" --help

# 以下为历史复现示例：传入可由 datasets.load_dataset 加载的原始 GSM8K 路径。
# 输出目录使用独立位置；不是一个已经存在的 train.parquet 文件。
mkdir -p "$RUN_DIR/history-gsm8k"
python3 "util/.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/upstream_v0.10.0/gsm8k.py" \
  --local_dataset_path "$GSM8K_DATASET_PATH" \
  --local_save_dir "$RUN_DIR/history-gsm8k"

# 省略 local_dataset_path 时会加载 openai/gsm8k 的 main 配置，可能联网。
# hdfs_dir 还可把本地输出目录复制至 HDFS；local_dir 是已弃用但优先的别名。
```

保存操作会覆盖目标同名 Parquet；代码未展开 Python 字符串中的 ~，示例应使用已经展开的绝对路径。

该文件与 util/upstream_v0.10.0/gsm8k.py 在本次快照中逐字节相同；仍单独列章以对应实际路径。

### 2. 代码讲解

以下按源文件顺序覆盖全部 105 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**许可证、导入与数据集职责（原文件 1—26 行）**

保留 Apache 许可证；argparse 管理命令行，datasets 负责加载和映射，verl 的 HDFS 工具只在用户提供 HDFS 目标时使用。

```python
# 讲解：保留 Apache 许可证；argparse 管理命令行，datasets 负责加载和映射，verl 的 HDFS 工具只在用户提供 HDFS 目标时使用。
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Preprocess the GSM8k dataset to parquet format
"""

import argparse
import os
import re

import datasets

from verl.utils.hdfs_io import copy, makedirs


```

**从标准答案提取数值（原文件 27—34 行）**

正则寻找 #### 后的带符号数字，断言必须匹配，然后删除千位逗号；这是生成监督答案，不是对模型输出打分。

```python
# 讲解：正则寻找 #### 后的带符号数字，断言必须匹配，然后删除千位逗号；这是生成监督答案，不是对模型输出打分。
def extract_solution(solution_str):
    solution = re.search("#### (\\-?[0-9\\.\\,]+)", solution_str)
    assert solution is not None
    final_solution = solution.group(0)
    final_solution = final_solution.split("#### ")[1].replace(",", "")
    return final_solution


```

**解析路径并加载 train/test（原文件 35—58 行）**

local_dataset_path 给出时作为 datasets.load_dataset 的数据源，否则使用 openai/gsm8k；两条路径都选择 main 配置，并要求 train/test 两个 split。

```python
# 讲解：local_dataset_path 给出时作为 datasets.load_dataset 的数据源，否则使用 openai/gsm8k；两条路径都选择 main 配置，并要求 train/test 两个 split。
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default=None, help="The save directory for the preprocessed dataset.")
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument("--local_dataset_path", default=None, help="The local path to the raw dataset, if it exists.")
    parser.add_argument(
        "--local_save_dir", default="~/data/gsm8k", help="The save directory for the preprocessed dataset."
    )

    args = parser.parse_args()
    local_dataset_path = args.local_dataset_path

    data_source = "openai/gsm8k"

    if local_dataset_path is not None:
        dataset = datasets.load_dataset(local_dataset_path, "main")
    else:
        dataset = datasets.load_dataset(data_source, "main")

    train_dataset = dataset["train"]
    test_dataset = dataset["test"]

    instruction_following = 'Let\'s think step by step and output the final answer after "####".'

```

**映射消息、答案与身份元数据（原文件 59—90 行）**

闭包捕获 split，with_indices 提供原始 split 内行号；取出 question/answer 并保存原文，把 user 消息、math 能力和规则答案组成新记录。此版本没有顶层 id，编号保存在 extra_info.index。字面提示词要求 step by step，并在 #### 后输出答案；这不等于配置服务端 thinking 开关。

```python
    # 讲解：闭包捕获 split，with_indices 提供原始 split 内行号；取出 question/answer 并保存原文，把 user 消息、math 能力和规则答案组成新记录。此版本没有顶层 id，编号保存在 extra_info.index。字面提示词要求 step by step，并在 #### 后输出答案；这不等于配置服务端 thinking 开关。
    # add a row to each data item that represents a unique id
    def make_map_fn(split):
        def process_fn(example, idx):
            question_raw = example.pop("question")

            question = question_raw + " " + instruction_following

            answer_raw = example.pop("answer")
            solution = extract_solution(answer_raw)
            data = {
                "data_source": data_source,
                "prompt": [
                    {
                        "role": "user",
                        "content": question,
                    }
                ],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": solution},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": answer_raw,
                    "question": question_raw,
                },
            }
            return data

        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn("train"), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True)
```

**保存 Parquet 与可选 HDFS 复制（原文件 91—105 行）**

分别映射 train/test，local_dir 非空时覆盖 local_save_dir 的选择并打印弃用提示；写出 train.parquet/test.parquet，配置 hdfs_dir 才执行远端复制。

```python
# 讲解：分别映射 train/test，local_dir 非空时覆盖 local_save_dir 的选择并打印弃用提示；写出 train.parquet/test.parquet，配置 hdfs_dir 才执行远端复制。

    hdfs_dir = args.hdfs_dir
    local_save_dir = args.local_dir
    if local_save_dir is not None:
        print("Warning: Argument 'local_dir' is deprecated. Please use 'local_save_dir' instead.")
    else:
        local_save_dir = args.local_save_dir

    train_dataset.to_parquet(os.path.join(local_save_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(local_save_dir, "test.parquet"))

    if hdfs_dir is not None:
        makedirs(hdfs_dir)

        copy(src=local_save_dir, dst=hdfs_dir)
```


## 20. .backups/index_dataset_sha_20261224T025034Z_1798080634947333650/upstream_v0.10.0/main_generation_server.py

历史备份目录中另存的上游基线；上游 v0.10.0 批量生成参考文件：Ray 启动 rollout 副本，全部请求结束后一次写出 Parquet；没有当前 JSONL 逐样本恢复与原生路由提交机制。

来源：[.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/upstream_v0.10.0/main_generation_server.py](.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/upstream_v0.10.0/main_generation_server.py)；193 行；SHA256 `8c4cfe2462207e860f5fd7822ca613c0c49ba5add42732baaf2752948f2ae6bb`。

### 1. 用法

依赖匹配的 verl、Ray、Hydra、OmegaConf、pandas、aiohttp 和 OpenAI 类型定义。此文件相对 config 路径在当前参考目录中缺失，直接调用不能假定可用。复现时显式给出安装版配置路径，并先查看展开配置。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
# 仅用于匹配的历史 verl 环境；此目录本身没有 config 子目录。
VERL_CONFIG_DIR="$(python3 -c 'import pathlib, verl; print(pathlib.Path(verl.__file__).resolve().parent / "trainer" / "config")')"
# 只检查历史入口配置，不启动模型；其依赖仍需可导入。
python3 util/.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/upstream_v0.10.0/main_generation_server.py --config-path "$VERL_CONFIG_DIR" --cfg job

# 历史生成模板：需匹配历史 rollout 配置和已分配的设备。
# 输出是 Parquet，所有请求结束前不会提交逐条结果。
python3 util/.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/upstream_v0.10.0/main_generation_server.py --config-path "$VERL_CONFIG_DIR" \
  data.train_files="$DATA_DIR/train.parquet" \
  +data.output_path="$RUN_DIR/history-responses.parquet" \
  actor_rollout_ref.model.path="$SOURCE_MODEL" \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.temperature=1.0

# 多候选生成需 n>1 且 temperature 不为0；没有 --selection/--resume-path 选项。
```

副本数只除以 TP；它不具备后续备份中 TP×DP×PP 的分配校验。不要把它当作当前 02 阶段的替代入口。

该文件与 util/upstream_v0.10.0/main_generation_server.py 在本次快照中逐字节相同；仍单独列章以对应实际路径。

### 2. 代码讲解

以下按源文件顺序覆盖全部 193 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**依赖与进程环境（原文件 1—37 行）**

许可证后导入异步 HTTP、Ray 与配置库；设置 NCCL_DEBUG 和 TOKENIZERS_PARALLELISM，主入口随后把相应环境传给 Ray worker。

```python
# 讲解：许可证后导入异步 HTTP、Ray 与配置库；设置 NCCL_DEBUG 和 TOKENIZERS_PARALLELISM，主入口随后把相应环境传给 Ray worker。
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Generate responses given a dataset of prompts
"""

import os

import aiohttp
import hydra
import numpy as np
import ray

os.environ["NCCL_DEBUG"] = "WARN"
os.environ["TOKENIZERS_PARALLELISM"] = "true"
# os.environ['TORCH_COMPILE_DISABLE'] = '1'

import asyncio
from pprint import pprint

import pandas as pd
from omegaconf import OmegaConf
from openai.types.chat import ChatCompletion

from verl.utils.hdfs_io import makedirs
from verl.workers.rollout.replica import get_rollout_replica_class
```

**启动 rollout 副本（原文件 38—65 行）**

设备总数除以 tensor_model_parallel_size 得到副本数；逐个创建 rollout server，再并发等待 init_standalone，返回 actor 句柄和地址以维持服务存活。

```python
# 讲解：设备总数除以 tensor_model_parallel_size 得到副本数；逐个创建 rollout server，再并发等待 init_standalone，返回 actor 句柄和地址以维持服务存活。


async def start_server(config):
    tp_size = config.actor_rollout_ref.rollout.tensor_model_parallel_size
    num_replicas = (config.trainer.n_gpus_per_node * config.trainer.nnodes) // tp_size
    rollout_config = config.actor_rollout_ref.rollout
    model_config = config.actor_rollout_ref.model
    # create standalone rollout server
    rollout_server_class = get_rollout_replica_class(config.actor_rollout_ref.rollout.name)
    rollout_servers = [
        rollout_server_class(
            replica_rank=replica_rank,
            config=rollout_config,
            model_config=model_config,
            gpus_per_node=config.trainer.n_gpus_per_node,
        )
        for replica_rank in range(num_replicas)
    ]
    await asyncio.gather(*[server.init_standalone() for server in rollout_servers])

    server_handles = [server._server_handle for server in rollout_servers]
    server_addresses = [server._server_address for server in rollout_servers]
    assert len(server_handles) == num_replicas
    assert len(server_addresses) == num_replicas

    return server_handles, server_addresses


```

**提交单次聊天请求（原文件 66—82 行）**

建立无总时限的 aiohttp 会话，向 /v1/chat/completions 发送 messages 和采样参数，把返回字典转换为 ChatCompletion；finally 关闭会话。此参考实现没有显式 raise_for_status。

```python
# 讲解：建立无总时限的 aiohttp 会话，向 /v1/chat/completions 发送 messages 和采样参数，把返回字典转换为 ChatCompletion；finally 关闭会话。此参考实现没有显式 raise_for_status。
async def submit_request(server_address, **chat_complete_request):
    try:
        extra_headers = chat_complete_request.pop("extra_headers", {})
        timeout = aiohttp.ClientTimeout(total=None)
        session = aiohttp.ClientSession(timeout=timeout)
        async with session.post(
            url=f"http://{server_address}/v1/chat/completions",
            headers={"Authorization": "Bearer token-abc123", **extra_headers},
            json=chat_complete_request,
        ) as resp:
            data = await resp.json()
            return ChatCompletion(**data)
    finally:
        await session.close()


async def generate_per_replica(server_address, model_path: str, n_samples: int, sampling_params: dict, chat_lst: list):
```

**每副本构造多候选任务（原文件 83—105 行）**

为每条消息复制 n_samples 个请求，一次 asyncio.gather 等待所有结果；没有 Semaphore 并发上限、逐条持久化或恢复校验。

```python
    # 讲解：为每条消息复制 n_samples 个请求，一次 asyncio.gather 等待所有结果；没有 Semaphore 并发上限、逐条持久化或恢复校验。
    # here we should sample n_samples for each chat_lst.
    # we use aiohttp to avoid hang in AsyncOpenAI when the number of requests is large.

    # client = AsyncOpenAI(
    #     api_key="123-abc",
    #     base_url=f"http://{server_address}/v1",
    # )

    chat_complete_request = [
        {
            "model": model_path,
            "messages": messages,
            **sampling_params,
        }
        for messages in chat_lst
        for _ in range(n_samples)
    ]

    tasks = [submit_request(server_address, **req) for req in chat_complete_request]
    results = await asyncio.gather(*tasks)
    return results


```

**拆分消息并分发给副本（原文件 106—121 行）**

numpy.array_split 把聊天数组分成与副本数相等的子数组，各副本异步生成，返回嵌套的候选结果。

```python
# 讲解：numpy.array_split 把聊天数组分成与副本数相等的子数组，各副本异步生成，返回嵌套的候选结果。
async def generate(
    server_addresses: list, model_path: str, n_samples: int, sampling_params: dict, chat_numpy: np.ndarray
):
    num_replicas = len(server_addresses)
    chat_sub_array = np.array_split(chat_numpy, num_replicas)
    chat_sub_array = [chat.tolist() for chat in chat_sub_array]
    assert len(server_addresses) == len(chat_sub_array)
    results = await asyncio.gather(
        *[
            generate_per_replica(server_addresses[i], model_path, n_samples, sampling_params, chat_sub_array[i])
            for i in range(num_replicas)
        ]
    )
    return results


```

**读取 Hydra 配置与采样约束（原文件 122—143 行）**

初始化 Ray，展开并打印配置；n_samples 来自 rollout.n，temperature=0 时强制 n=1，否则也要求 n>=1。请求传 temperature/top_p/max_tokens。

```python
# 讲解：初始化 Ray，展开并打印配置；n_samples 来自 rollout.n，temperature=0 时强制 n=1，否则也要求 n>=1。请求传 temperature/top_p/max_tokens。
@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    ray.init(runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN", "VLLM_USE_V1": "1"}})

    pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
    OmegaConf.resolve(config)

    n_samples = config.actor_rollout_ref.rollout.n

    if config.actor_rollout_ref.rollout.temperature == 0.0:
        assert n_samples == 1, "When temperature=0, n_samples must be 1."
    assert n_samples >= 1, "n_samples should always >= 1"

    sampling_params = {
        "temperature": config.actor_rollout_ref.rollout.temperature,
        "top_p": config.actor_rollout_ref.rollout.top_p,
        # "top_k": config.actor_rollout_ref.rollout.top_k,
        "max_tokens": config.actor_rollout_ref.rollout.response_length,
    }

    from omegaconf import ListConfig

```

**读取多个输入 Parquet（原文件 144—161 行）**

train_files 支持单个路径和 ListConfig；逐个读取后重排行索引，提取消息列为 numpy 数组。这里没有稳定顶层 id 校验或完整数据集摘要。

```python
    # 讲解：train_files 支持单个路径和 ListConfig；逐个读取后重排行索引，提取消息列为 numpy 数组。这里没有稳定顶层 id 校验或完整数据集摘要。
    train_files = config.data.train_files
    if not isinstance(train_files, list | ListConfig):
        train_files = [train_files]

    # read dataset. Note that the dataset should directly contain chat template format (e.g., a list of dictionary)

    datasets = []
    for train_file in train_files:
        dataset = pd.read_parquet(train_file)
        datasets.append(dataset)

    # concat dataset
    dataset = pd.concat(datasets, axis=0, ignore_index=True)
    chat_lst = dataset[config.data.prompt_key].tolist()
    chat_lst = [chat.tolist() for chat in chat_lst]
    chat_numpy = np.array(chat_lst)

    # start native server
```

**生成、重塑并保存完整结果（原文件 162—193 行）**

先启动服务，再运行批量生成；展开结果、抽取第一个 choice 的 content，重塑为样本数×候选数并断言形状，然后把 responses 列写入新 Parquet。程序到文件尾才执行 main。

```python
    # 讲解：先启动服务，再运行批量生成；展开结果、抽取第一个 choice 的 content，重塑为样本数×候选数并断言形状，然后把 responses 列写入新 Parquet。程序到文件尾才执行 main。
    server_handles, server_addresses = asyncio.run(start_server(config))

    # run generate
    gen_results = asyncio.run(
        generate(server_addresses, config.actor_rollout_ref.model.path, n_samples, sampling_params, chat_numpy)
    )

    # reshape results into a numpy array
    import itertools

    results = list(itertools.chain.from_iterable(gen_results))

    # extract content from results
    results = np.array([result.choices[0].message.content for result in results])
    results = np.reshape(results, (-1, n_samples))

    assert results.shape == (len(chat_lst), n_samples)

    results = results.tolist()

    # add to the data frame
    dataset["responses"] = results

    # write to a new parquet
    output_dir = os.path.dirname(config.data.output_path)
    makedirs(output_dir, exist_ok=True)
    print(f"Saving results to {config.data.output_path}")
    dataset.to_parquet(config.data.output_path)


if __name__ == "__main__":
    main()
```


## 21. .backups/index_dataset_sha_20261224T025034Z_1798080634947333650/upstream_v0.10.0/main_eval.py

历史备份目录中另存的上游基线；上游 v0.10.0 离线评估参考文件，只读 Parquet，并使用 Ray 并行计算每条记录的候选平均分。

来源：[.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/upstream_v0.10.0/main_eval.py](.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/upstream_v0.10.0/main_eval.py)；80 行；SHA256 `f437f3e57e6d801ef832989ddb20218e283b82b0c7e76042373c84fd1c7c490d`。

### 1. 用法

需要匹配的 verl reward API 与 evaluation.yaml，以及 pandas、numpy、Ray、Hydra。该文件的相对 config 目录同样未随参考文件放置，复现需要显式指定配置路径。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
# 仅用于匹配的历史 verl 环境；此目录本身没有 config 子目录。
VERL_CONFIG_DIR="$(python3 -c 'import pathlib, verl; print(pathlib.Path(verl.__file__).resolve().parent / "trainer" / "config")')"
# 查看历史评估配置，不启动 Ray。
python3 util/.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/upstream_v0.10.0/main_eval.py --config-path "$VERL_CONFIG_DIR" --cfg job

# 历史评估只接受 Parquet；responses 可以是多个候选。
python3 util/.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/upstream_v0.10.0/main_eval.py --config-path "$VERL_CONFIG_DIR" \
  data.path="$RUN_DIR/history-responses.parquet"

# 列名可通过 data.response_key、data.data_source_key、data.reward_model_key 配置。
# 不支持当前 JSONL 详情/摘要写出参数；最后只打印各数据源平均值。
```

每条记录先对自己的候选求均值，再在同一 data_source 内对记录求均值；不能直接称为单候选 accuracy，也不能据文件记录数推断全数据集完成。历史 reward loader 返回值必须与该版本匹配。

该文件与 util/upstream_v0.10.0/main_eval.py 在本次快照中逐字节相同；仍单独列章以对应实际路径。

### 2. 代码讲解

以下按源文件顺序覆盖全部 80 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**依赖、许可证和输入格式（原文件 1—32 行）**

模块导入时就依赖 Ray、pandas、numpy、Hydra 和 verl；文档字符串声明输入是含候选及答案的 Parquet。

```python
# 讲解：模块导入时就依赖 Ray、pandas、numpy、Hydra 和 verl；文档字符串声明输入是含候选及答案的 Parquet。
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Offline evaluate the performance of a generated file using reward model and ground truth verifier.
The input is a parquet file that contains N generated sequences and (optional) the ground truth.

"""

from collections import defaultdict

import hydra
import numpy as np
import pandas as pd
import ray
from omegaconf import OmegaConf
from tqdm import tqdm

from verl.trainer.ppo.reward import get_custom_reward_fn
from verl.utils.fs import copy_to_local


```

**Ray 远程打分函数（原文件 33—40 行）**

每个远程任务调用官方 get_custom_reward_fn，从 reward_model 取得 ground_truth，对 response_lst 所有候选打分，返回 data_source 与候选平均值。

```python
# 讲解：每个远程任务调用官方 get_custom_reward_fn，从 reward_model 取得 ground_truth，对 response_lst 所有候选打分，返回 data_source 与候选平均值。
@ray.remote
def process_item(config, data_source, response_lst, reward_data):
    reward_fn = get_custom_reward_fn(config)
    ground_truth = reward_data["ground_truth"]
    score_lst = [reward_fn(data_source, r, ground_truth) for r in response_lst]
    return data_source, np.mean(score_lst)


```

**加载数据并初始化 Ray（原文件 41—55 行）**

Hydra 使用 evaluation 配置；copy_to_local 可使用共享内存，按配置列名取出响应、数据源、答案。总任务数为输入文件行数。

```python
# 讲解：Hydra 使用 evaluation 配置；copy_to_local 可使用共享内存，按配置列名取出响应、数据源、答案。总任务数为输入文件行数。
@hydra.main(config_path="config", config_name="evaluation", version_base=None)
def main(config):
    local_path = copy_to_local(config.data.path, use_shm=config.data.get("use_shm", False))
    dataset = pd.read_parquet(local_path)
    responses = dataset[config.data.response_key]
    data_sources = dataset[config.data.data_source_key]
    reward_model_data = dataset[config.data.reward_model_key]

    total = len(dataset)

    # Initialize Ray
    if not ray.is_initialized():
        ray.init(**OmegaConf.to_container(config.ray_kwargs.get("ray_init", {})))

    # evaluate test_score based on data source
```

**提交任务并收集完成结果（原文件 56—70 行）**

为每条记录建立 process_item.remote；ray.wait 按完成顺序取回结果并更新进度条，把记录平均分按数据源分组。

```python
    # 讲解：为每条记录建立 process_item.remote；ray.wait 按完成顺序取回结果并更新进度条，把记录平均分按数据源分组。
    data_source_reward = defaultdict(list)
    # Create remote tasks
    remote_tasks = [
        process_item.remote(config, data_sources[i], responses[i], reward_model_data[i]) for i in range(total)
    ]

    # Process results as they come in
    with tqdm(total=total) as pbar:
        while len(remote_tasks) > 0:
            # Use ray.wait to get completed tasks
            done_ids, remote_tasks = ray.wait(remote_tasks)
            for result_id in done_ids:
                data_source, score = ray.get(result_id)
                data_source_reward[data_source].append(score)
                pbar.update(1)
```

**汇总与程序入口（原文件 71—80 行）**

每个数据源的记录平均分再做 numpy.mean，打印 test_score/<source>；没有逐题输出、有限数检查或原子提交摘要。

```python
# 讲解：每个数据源的记录平均分再做 numpy.mean，打印 test_score/<source>；没有逐题输出、有限数检查或原子提交摘要。

    metric_dict = {}
    for data_source, rewards in data_source_reward.items():
        metric_dict[f"test_score/{data_source}"] = np.mean(rewards)

    print(metric_dict)


if __name__ == "__main__":
    main()
```


## 22. .backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/gsm8k_v0.10.0.patch

历史变更补丁文件。它是源码差异，不是可直接用 Python 执行的模块；不参与当前 01—04 脚本调用。

来源：[.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/gsm8k_v0.10.0.patch](.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/gsm8k_v0.10.0.patch)；21 行；SHA256 `d8a03ef2a3a0be5f582fadddbfae56b5394903d46ae98f81ee89950017b61f73`。

### 1. 用法

仅用于在隔离的历史 checkout 中审阅或复现对应更改。综合补丁 incremental_generation_v0.10.0.patch 已包含另外三个目标文件的更改，不能与三个单文件补丁叠加重复应用。这里展示只读检查用法，不对共享安装版源码执行补丁。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
PATCH_FILE="$PWD/util/.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/gsm8k_v0.10.0.patch"

# 在匹配的历史 verl Git 根目录检查补丁内容和适用性。
# HISTORY_VERL_ROOT 由你指定为已准备好的隔离 checkout。
git -C "$HISTORY_VERL_ROOT" rev-parse HEAD
git -C "$HISTORY_VERL_ROOT" apply --stat "$PATCH_FILE"
git -C "$HISTORY_VERL_ROOT" apply --check "$PATCH_FILE"

# --check 不修改文件；上下文不匹配或已应用时通常会报错。
# 核对的历史来源 commit 为 769b3e600203af5257caad7b7cdb4588b75e4e2e。
```

以下分块保留整个差异文本，块间讲解不属于 patch。实际审阅或应用时始终使用原 .patch 文件。

### 2. 代码讲解

以下按源文件顺序覆盖全部 21 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**examples/data_preprocess/gsm8k.py 差异（原文件 1—21 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。新增来源说明和每 split 的顶层 id=idx；prompt、标准答案和 extra_info 仍按原始映射生成。

```diff
diff --git a/examples/data_preprocess/gsm8k.py b/examples/data_preprocess/gsm8k.py
--- a/examples/data_preprocess/gsm8k.py
+++ b/examples/data_preprocess/gsm8k.py
@@ -13,6 +13,9 @@
 # limitations under the License.
 """
 Preprocess the GSM8k dataset to parquet format
+
+Based on verl v0.10.0, commit 769b3e600203af5257caad7b7cdb4588b75e4e2e.
+Each split has stable top-level integer ids 0..N-1 before any selection.
 """
 
 import argparse
@@ -66,6 +69,7 @@
             answer_raw = example.pop("answer")
             solution = extract_solution(answer_raw)
             data = {
+                "id": idx,
                 "data_source": data_source,
                 "prompt": [
                     {
```


## 23. .backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/main_generation_server_v0.10.0.patch

历史变更补丁文件。它是源码差异，不是可直接用 Python 执行的模块；不参与当前 01—04 脚本调用。

来源：[.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/main_generation_server_v0.10.0.patch](.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/main_generation_server_v0.10.0.patch)；621 行；SHA256 `03ce333b33d2ca2d45c24184b9e5a3e6bc19437ff3ee478c910e8ee2f763b80f`。

### 1. 用法

仅用于在隔离的历史 checkout 中审阅或复现对应更改。综合补丁 incremental_generation_v0.10.0.patch 已包含另外三个目标文件的更改，不能与三个单文件补丁叠加重复应用。这里展示只读检查用法，不对共享安装版源码执行补丁。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
PATCH_FILE="$PWD/util/.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/main_generation_server_v0.10.0.patch"

# 在匹配的历史 verl Git 根目录检查补丁内容和适用性。
# HISTORY_VERL_ROOT 由你指定为已准备好的隔离 checkout。
git -C "$HISTORY_VERL_ROOT" rev-parse HEAD
git -C "$HISTORY_VERL_ROOT" apply --stat "$PATCH_FILE"
git -C "$HISTORY_VERL_ROOT" apply --check "$PATCH_FILE"

# --check 不修改文件；上下文不匹配或已应用时通常会报错。
# 核对的历史来源 commit 为 769b3e600203af5257caad7b7cdb4588b75e4e2e。
```

以下分块保留整个差异文本，块间讲解不属于 patch。实际审阅或应用时始终使用原 .patch 文件。

### 2. 代码讲解

以下按源文件顺序覆盖全部 621 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**verl/trainer/main_generation_server.py 差异（原文件 1—90 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把上游整批并发 Parquet 生成替换为单请求顺序生成、带锁 JSONL 提交、selection/resume 校验、旧 TOPK/warmup 归档和正确的 TP×DP×PP 分配；完整目标代码在前述同目录历史生成器章。

```diff
diff --git a/verl/trainer/main_generation_server.py b/verl/trainer/main_generation_server.py
--- a/verl/trainer/main_generation_server.py
+++ b/verl/trainer/main_generation_server.py
@@ -11,183 +11,458 @@
 # WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 # See the License for the specific language governing permissions and
 # limitations under the License.
+"""Sequential, resumable generation derived from verl v0.10.0.
+
+Upstream commit: 769b3e600203af5257caad7b7cdb4588b75e4e2e.
+The checkpoint is an append-only JSONL file. Each row retains the input id,
+prompt, reward metadata, and exactly one response. No model dependencies are
+imported until the CLI is invoked, so checkpoint tests need only Python.
 """
-Generate responses given a dataset of prompts
-"""
-
+
+import ast
+import asyncio
+import hashlib
+import importlib.util
+import json
 import os
-
-import aiohttp
-import hydra
-import numpy as np
-import ray
-
-os.environ["NCCL_DEBUG"] = "WARN"
-os.environ["TOKENIZERS_PARALLELISM"] = "true"
-# os.environ['TORCH_COMPILE_DISABLE'] = '1'
-
-import asyncio
-from pprint import pprint
-
-import pandas as pd
-from omegaconf import OmegaConf
-from openai.types.chat import ChatCompletion
-
-from verl.utils.hdfs_io import makedirs
-from verl.workers.rollout.replica import get_rollout_replica_class
+import time
+import warnings
+from collections.abc import Mapping
+from pathlib import Path
+
+UPSTREAM_COMMIT = "769b3e600203af5257caad7b7cdb4588b75e4e2e"
+
+
+def to_jsonable(value):
+    """Convert parquet/numpy containers without silently stringifying objects."""
+    if value is None or isinstance(value, (str, bool, int, float)):
+        return value
+    if isinstance(value, Mapping):
+        return {str(key): to_jsonable(item) for key, item in value.items()}
+    if isinstance(value, (list, tuple)):
+        return [to_jsonable(item) for item in value]
+    if hasattr(value, "tolist"):
+        return to_jsonable(value.tolist())
+    if hasattr(value, "item"):
+        return to_jsonable(value.item())
+    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")
+
+
+def _json(value):
+    return json.dumps(to_jsonable(value), ensure_ascii=False, allow_nan=False, sort_keys=True)
+
+
+def _sample_id(value):
+    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
+        raise ValueError(f"Sample id must be a nonnegative integer, got {value!r}")
+    return value
+
+
+def parse_selection(value, total):
+    """Python positional indexing, applied BEFORE removing completed ids.
+
+    Examples: None, ':', '2:10:2', '::-1', '[1,3,4,5,8]', or [1, 3].
+    Negative indices and slice bounds follow Python. Repeated positions fail.
+    """
+    if value is None:
+        return list(range(total))
+    if isinstance(value, str):
+        text = value.strip()
+        if text.startswith("[") and text.endswith("]") and ":" in text:
+            text = text[1:-1]
+        if ":" in text:
+            parts = text.split(":")
```

**verl/trainer/main_generation_server.py 差异（续）（原文件 91—180 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把上游整批并发 Parquet 生成替换为单请求顺序生成、带锁 JSONL 提交、selection/resume 校验、旧 TOPK/warmup 归档和正确的 TP×DP×PP 分配；完整目标代码在前述同目录历史生成器章。

```diff
+            if len(parts) not in (2, 3):
+                raise ValueError("selection slice must be start:stop[:step]")
+            bounds = [None if not part.strip() else int(part.strip()) for part in parts]
+            return list(range(total))[slice(*bounds)]
+        try:
+            value = ast.literal_eval(text)
+        except (SyntaxError, ValueError) as exc:
+            raise ValueError("selection must be a Python slice or an integer index list") from exc
+    if isinstance(value, int) and not isinstance(value, bool):
+        value = [value]
+    if not isinstance(value, (list, tuple)):
+        raise ValueError("selection must be a slice string or an integer index list")
+    positions = []
+    for index in value:
+        if isinstance(index, bool) or not isinstance(index, int):
+            raise ValueError(f"Invalid selection index: {index!r}")
+        position = index + total if index < 0 else index
+        if not 0 <= position < total:
+            raise IndexError(f"selection index {index} outside dataset of {total} rows")
+        positions.append(position)
+    if len(set(positions)) != len(positions):
+        raise ValueError("selection contains duplicate positions")
+    return positions
+
+
+def validate_result(record):
+    if not isinstance(record, dict) or "id" not in record:
+        raise ValueError("Every checkpoint record must contain an integer id")
+    _sample_id(record["id"])
+    responses = record.get("responses")
+    if (
+        not isinstance(responses, list)
+        or len(responses) != 1
+        or not isinstance(responses[0], str)
+        or not responses[0].strip()
+    ):
+        raise ValueError(f"id={record['id']}: expected exactly one nonempty string in responses")
+    return record
+
+
+def _unique_results(records):
+    seen = set()
+    for record in records:
+        validate_result(record)
+        if record["id"] in seen:
+            raise ValueError(f"Duplicate checkpoint id: {record['id']}")
+        seen.add(record["id"])
+    return records
+
+
+def _decode_jsonl(raw):
+    """Return records, valid byte count, and a possible incomplete final tail."""
+    records = []
+    offset = 0
+    lines = raw.splitlines(keepends=True)
+    for number, line in enumerate(lines, 1):
+        try:
+            record = json.loads(line)
+        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
+            if number == len(lines) and not line.endswith(b"\n"):
+                return _unique_results(records), offset, line
+            raise ValueError(f"Invalid JSONL record at line {number}") from exc
+        validate_result(record)
+        records.append(record)
+        offset += len(line)
+    return _unique_results(records), offset, b""
+
+
+def read_results(path):
+    """Read committed JSONL or legacy Parquet results without changing the file."""
+    path = Path(path).expanduser().resolve()
+    if path.suffix.lower() == ".parquet":
+        import pandas as pd
+
+        return _unique_results(to_jsonable(pd.read_parquet(path).to_dict(orient="records")))
+    if path.suffix.lower() != ".jsonl":
+        raise ValueError("Results must use a .jsonl or .parquet extension")
+    records, _, tail = _decode_jsonl(path.read_bytes())
+    if tail:
+        warnings.warn(f"Ignoring an incomplete final JSONL record in {path}", RuntimeWarning)
+    return records
+
+
+class JsonlCheckpoint:
+    """Single-writer durable checkpoint; successful append is the commit point."""
+
+    def __init__(self, path):
+        import fcntl
+
+        self.path = Path(path).expanduser().resolve()
```

**verl/trainer/main_generation_server.py 差异（续）（原文件 181—270 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把上游整批并发 Parquet 生成替换为单请求顺序生成、带锁 JSONL 提交、selection/resume 校验、旧 TOPK/warmup 归档和正确的 TP×DP×PP 分配；完整目标代码在前述同目录历史生成器章。

```diff
+        if self.path.suffix.lower() != ".jsonl":
+            raise ValueError("Use +data.output_path=/absolute/path/results.jsonl for incremental output")
+        self.path.parent.mkdir(parents=True, exist_ok=True)
+        self.file = self.path.open("a+b")
+        try:
+            try:
+                fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
+            except BlockingIOError as exc:
+                raise RuntimeError(f"Another writer is using {self.path}") from exc
+            self.file.seek(0)
+            raw = self.file.read()
+            self.records, valid_bytes, tail = _decode_jsonl(raw)
+            if tail:
+                backup = self.path.with_name(self.path.name + f".incomplete.{time.time_ns()}.bak")
+                with backup.open("xb") as saved:
+                    saved.write(tail)
+                    saved.flush()
+                    os.fsync(saved.fileno())
+                self.file.truncate(valid_bytes)
+                self.file.flush()
+                os.fsync(self.file.fileno())
+                warnings.warn(f"Backed up incomplete final record to {backup} and repaired checkpoint")
+            self.file.seek(0, os.SEEK_END)
+            if self.records and raw[:valid_bytes] and not raw[:valid_bytes].endswith(b"\n"):
+                self.file.write(b"\n")
+                self.file.flush()
+                os.fsync(self.file.fileno())
+            self.ids = {record["id"] for record in self.records}
+        except BaseException:
+            self.file.close()
+            raise
+
+    def append(self, record):
+        record = validate_result(to_jsonable(record))
+        if record["id"] in self.ids:
+            raise ValueError(f"Refusing to append duplicate id={record['id']}")
+        encoded = (_json(record) + "\n").encode("utf-8")
+        self.file.write(encoded)
+        self.file.flush()
+        os.fsync(self.file.fileno())
+        self.records.append(record)
+        self.ids.add(record["id"])
+
+    def close(self):
+        self.file.close()
+
+    def __enter__(self):
+        return self
+
+    def __exit__(self, *_):
+        self.close()
+
+
+def validate_dataset(rows, prompt_key="prompt"):
+    by_id = {}
+    for row in rows:
+        sample_id = _sample_id(row.get("id"))
+        if sample_id in by_id:
+            raise ValueError(f"Duplicate dataset id={sample_id}; use one split or globally unique ids")
+        messages = row.get(prompt_key)
+        if not isinstance(messages, list) or not messages or not all(
+            isinstance(message, dict) and "role" in message and "content" in message for message in messages
+        ):
+            raise ValueError(f"id={sample_id}: {prompt_key} must contain a nonempty chat message list")
+        by_id[sample_id] = row
+    return by_id
+
+
+def input_digest(row):
+    return hashlib.sha256(_json(row).encode("utf-8")).hexdigest()
+
+
+def validate_resume(records, by_id, model_path, sampling_params, prompt_key="prompt"):
+    legacy = False
+    for record in records:
+        validate_result(record)
+        sample_id = record["id"]
+        if sample_id not in by_id:
+            raise ValueError(f"Checkpoint id={sample_id} does not exist in the current full dataset")
+        metadata = record.get("_generation")
+        if metadata is not None:
+            if not isinstance(metadata, dict):
+                raise ValueError(f"id={sample_id}: invalid generation metadata")
+            if metadata.get("input_sha256") != input_digest(by_id[sample_id]):
+                raise ValueError(f"id={sample_id}: dataset content differs from the checkpoint")
+            if metadata.get("model_path") != str(model_path) or metadata.get("sampling") != sampling_params:
+                raise ValueError(f"id={sample_id}: model path or sampling parameters differ from the checkpoint")
+        else:
+            legacy = True
+            if prompt_key in record and _json(record[prompt_key]) != _json(by_id[sample_id][prompt_key]):
```

**verl/trainer/main_generation_server.py 差异（续）（原文件 271—360 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把上游整批并发 Parquet 生成替换为单请求顺序生成、带锁 JSONL 提交、selection/resume 校验、旧 TOPK/warmup 归档和正确的 TP×DP×PP 分配；完整目标代码在前述同目录历史生成器章。

```diff
+                raise ValueError(f"id={sample_id}: prompt differs from the checkpoint")
+    if legacy:
+        warnings.warn("Legacy checkpoint lacks provenance: ids and available prompts checked; model identity unverified")
+
+
+def select_pending(rows, selection, completed_ids):
+    return [rows[index] for index in parse_selection(selection, len(rows)) if rows[index]["id"] not in completed_ids]
+
+
+def archive_topk_files(phase):
+    """Keep preexisting captures and startup/warmup observations separate.
+
+    Like the earlier v0.10.0 patch, this moves completed .txt files between
+    requests. The routing hook must reopen its output path for each write.
+    Existing files are never overwritten, including on a resumed invocation.
+    """
+    value = os.environ.get("TOPK_SAVE_PATH")
+    if not value:
+        return None
+    if phase not in ("previous_capture", "warmup"):
+        raise ValueError("Unknown TOPK archive phase")
+    capture = Path(value).expanduser().resolve()
+    capture.mkdir(parents=True, exist_ok=True)
+    files = sorted(capture.glob("*.txt"))
+    if not files:
+        return None
+    if any(path.is_symlink() or not path.is_file() for path in files):
+        raise ValueError(f"Expected regular TOPK .txt files in {capture}")
+    archive = capture.parent / f"{capture.name}_{phase}"
+    while True:
+        try:
+            archive.mkdir(exist_ok=False)
+            break
+        except FileExistsError:
+            archive = capture.parent / f"{capture.name}_{phase}_{time.time_ns()}"
+    for path in files:
+        path.rename(archive / path.name)
+    print(f"TOPK {phase}: preserved {len(files)} files in {archive}", flush=True)
+    return archive
 
 
 async def start_server(config):
-    tp_size = config.actor_rollout_ref.rollout.tensor_model_parallel_size
-    num_replicas = (config.trainer.n_gpus_per_node * config.trainer.nnodes) // tp_size
+    # This allocation contract includes DP and PP, unlike the upstream entry.
+    from verl.workers.rollout.replica import get_rollout_replica_class
+
     rollout_config = config.actor_rollout_ref.rollout
-    model_config = config.actor_rollout_ref.model
-    # create standalone rollout server
-    rollout_server_class = get_rollout_replica_class(config.actor_rollout_ref.rollout.name)
-    rollout_servers = [
+    world_size = (
+        rollout_config.tensor_model_parallel_size
+        * rollout_config.data_parallel_size
+        * rollout_config.pipeline_model_parallel_size
+    )
+    total_devices = config.trainer.n_gpus_per_node * config.trainer.nnodes
+    if world_size <= 0 or total_devices <= 0 or total_devices % world_size:
+        raise ValueError("total_devices must be a positive multiple of TP * DP * PP")
+    num_replicas = total_devices // world_size
+    rollout_server_class = get_rollout_replica_class(rollout_config.name)
+    servers = [
         rollout_server_class(
-            replica_rank=replica_rank,
+            replica_rank=rank,
             config=rollout_config,
-            model_config=model_config,
+            model_config=config.actor_rollout_ref.model,
             gpus_per_node=config.trainer.n_gpus_per_node,
         )
-        for replica_rank in range(num_replicas)
+        for rank in range(num_replicas)
     ]
-    await asyncio.gather(*[server.init_standalone() for server in rollout_servers])
-
-    server_handles = [server._server_handle for server in rollout_servers]
-    server_addresses = [server._server_address for server in rollout_servers]
-    assert len(server_handles) == num_replicas
-    assert len(server_addresses) == num_replicas
-
-    return server_handles, server_addresses
-
-
-async def submit_request(server_address, **chat_complete_request):
-    try:
-        extra_headers = chat_complete_request.pop("extra_headers", {})
-        timeout = aiohttp.ClientTimeout(total=None)
-        session = aiohttp.ClientSession(timeout=timeout)
+    await asyncio.gather(*(server.init_standalone() for server in servers))
```

**verl/trainer/main_generation_server.py 差异（续）（原文件 361—450 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把上游整批并发 Parquet 生成替换为单请求顺序生成、带锁 JSONL 提交、selection/resume 校验、旧 TOPK/warmup 归档和正确的 TP×DP×PP 分配；完整目标代码在前述同目录历史生成器章。

```diff
+    return [server._server_handle for server in servers], [server._server_address for server in servers]
+
+
+async def submit_request(server_address, **request):
+    import aiohttp
+
+    timeout = aiohttp.ClientTimeout(total=None)
+    async with aiohttp.ClientSession(timeout=timeout) as session:
         async with session.post(
-            url=f"http://{server_address}/v1/chat/completions",
-            headers={"Authorization": "Bearer token-abc123", **extra_headers},
-            json=chat_complete_request,
-        ) as resp:
-            data = await resp.json()
-            return ChatCompletion(**data)
-    finally:
-        await session.close()
-
-
-async def generate_per_replica(server_address, model_path: str, n_samples: int, sampling_params: dict, chat_lst: list):
-    # here we should sample n_samples for each chat_lst.
-    # we use aiohttp to avoid hang in AsyncOpenAI when the number of requests is large.
-
-    # client = AsyncOpenAI(
-    #     api_key="123-abc",
-    #     base_url=f"http://{server_address}/v1",
-    # )
-
-    chat_complete_request = [
-        {
-            "model": model_path,
-            "messages": messages,
-            **sampling_params,
+            f"http://{server_address}/v1/chat/completions",
+            headers={"Authorization": "Bearer token-abc123"},
+            json=request,
+        ) as response:
+            response.raise_for_status()
+            result = await response.json()
+    choices = result.get("choices", [])
+    if len(choices) != 1:
+        raise ValueError(f"Expected exactly one response choice; got {len(choices)}")
+    content = choices[0].get("message", {}).get("content")
+    if not isinstance(content, str) or not content.strip():
+        raise ValueError("The server returned no nonempty text response; sample was not checkpointed")
+    return content
+
+
+async def generate_sequential(server_addresses, model_path, sampling_params, rows, checkpoint, prompt_key="prompt",
+                              request_fn=None):
+    """One in-flight sample. Persist each success BEFORE submitting the next."""
+    if not server_addresses:
+        raise ValueError("No generation servers are available")
+    request_fn = submit_request if request_fn is None else request_fn
+    for index, row in enumerate(rows):
+        request = dict(sampling_params)
+        request.update(model=str(model_path), messages=row[prompt_key], n=1, stream=False)
+        response = await request_fn(server_addresses[index % len(server_addresses)], **request)
+        record = dict(row)
+        record["responses"] = [response]
+        record["_generation"] = {
+            "upstream_commit": UPSTREAM_COMMIT,
+            "input_sha256": input_digest(row),
+            "model_path": str(model_path),
+            "sampling": sampling_params,
         }
-        for messages in chat_lst
-        for _ in range(n_samples)
-    ]
-
-    tasks = [submit_request(server_address, **req) for req in chat_complete_request]
-    results = await asyncio.gather(*tasks)
-    return results
-
-
-async def generate(
-    server_addresses: list, model_path: str, n_samples: int, sampling_params: dict, chat_numpy: np.ndarray
-):
-    num_replicas = len(server_addresses)
-    chat_sub_array = np.array_split(chat_numpy, num_replicas)
-    chat_sub_array = [chat.tolist() for chat in chat_sub_array]
-    assert len(server_addresses) == len(chat_sub_array)
-    results = await asyncio.gather(
-        *[
-            generate_per_replica(server_addresses[i], model_path, n_samples, sampling_params, chat_sub_array[i])
-            for i in range(num_replicas)
-        ]
-    )
-    return results
-
```

**verl/trainer/main_generation_server.py 差异（续）（原文件 451—540 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把上游整批并发 Parquet 生成替换为单请求顺序生成、带锁 JSONL 提交、selection/resume 校验、旧 TOPK/warmup 归档和正确的 TP×DP×PP 分配；完整目标代码在前述同目录历史生成器章。

```diff
-
-@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
-def main(config):
-    ray.init(runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN", "VLLM_USE_V1": "1"}})
-
-    pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
-    OmegaConf.resolve(config)
-
-    n_samples = config.actor_rollout_ref.rollout.n
-
-    if config.actor_rollout_ref.rollout.temperature == 0.0:
-        assert n_samples == 1, "When temperature=0, n_samples must be 1."
-    assert n_samples >= 1, "n_samples should always >= 1"
-
+        checkpoint.append(record)
+        print(f"saved id={row['id']} ({index + 1}/{len(rows)} pending samples)", flush=True)
+
+
+def prepare_checkpoint(rows, checkpoint, selection, resume_records, model_path, sampling_params, prompt_key="prompt"):
+    """Validate first, import prior results, then select pending original rows."""
+    by_id = validate_dataset(rows, prompt_key)
+    parse_selection(selection, len(rows))
+    _unique_results(resume_records)
+    validate_resume(checkpoint.records, by_id, model_path, sampling_params, prompt_key)
+    validate_resume(resume_records, by_id, model_path, sampling_params, prompt_key)
+    existing = {record["id"]: record for record in checkpoint.records}
+    for record in resume_records:
+        if record["id"] in existing and record["responses"] != existing[record["id"]]["responses"]:
+            raise ValueError(f"Conflicting saved responses for id={record['id']}")
+    for record in resume_records:
+        if record["id"] not in checkpoint.ids:
+            checkpoint.append(record)
+    return select_pending(rows, selection, checkpoint.ids)
+
+
+def run_generation(config):
+    import pandas as pd
+    from omegaconf import ListConfig
+
+    files = config.data.train_files
+    if not isinstance(files, (list, tuple, ListConfig)):
+        files = [files]
+    frames = [pd.read_parquet(path) for path in files]
+    rows = to_jsonable(pd.concat(frames, ignore_index=True).to_dict(orient="records"))
+    selection = config.data.get("selection", None)
+    if isinstance(selection, ListConfig):
+        selection = list(selection)
+    resume_path = config.data.get("resume_path", None)
+    output_path = Path(config.data.output_path).expanduser().resolve()
     sampling_params = {
         "temperature": config.actor_rollout_ref.rollout.temperature,
         "top_p": config.actor_rollout_ref.rollout.top_p,
-        # "top_k": config.actor_rollout_ref.rollout.top_k,
         "max_tokens": config.actor_rollout_ref.rollout.response_length,
     }
-
-    from omegaconf import ListConfig
-
-    train_files = config.data.train_files
-    if not isinstance(train_files, list | ListConfig):
-        train_files = [train_files]
-
-    # read dataset. Note that the dataset should directly contain chat template format (e.g., a list of dictionary)
-
-    datasets = []
-    for train_file in train_files:
-        dataset = pd.read_parquet(train_file)
-        datasets.append(dataset)
-
-    # concat dataset
-    dataset = pd.concat(datasets, axis=0, ignore_index=True)
-    chat_lst = dataset[config.data.prompt_key].tolist()
-    chat_lst = [chat.tolist() for chat in chat_lst]
-    chat_numpy = np.array(chat_lst)
-
-    # start native server
-    server_handles, server_addresses = asyncio.run(start_server(config))
-
-    # run generate
-    gen_results = asyncio.run(
-        generate(server_addresses, config.actor_rollout_ref.model.path, n_samples, sampling_params, chat_numpy)
-    )
-
-    # reshape results into a numpy array
-    import itertools
-
-    results = list(itertools.chain.from_iterable(gen_results))
-
-    # extract content from results
-    results = np.array([result.choices[0].message.content for result in results])
```

**verl/trainer/main_generation_server.py 差异（续）（原文件 541—621 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把上游整批并发 Parquet 生成替换为单请求顺序生成、带锁 JSONL 提交、selection/resume 校验、旧 TOPK/warmup 归档和正确的 TP×DP×PP 分配；完整目标代码在前述同目录历史生成器章。

```diff
-    results = np.reshape(results, (-1, n_samples))
-
-    assert results.shape == (len(chat_lst), n_samples)
-
-    results = results.tolist()
-
-    # add to the data frame
-    dataset["responses"] = results
-
-    # write to a new parquet
-    output_dir = os.path.dirname(config.data.output_path)
-    makedirs(output_dir, exist_ok=True)
-    print(f"Saving results to {config.data.output_path}")
-    dataset.to_parquet(config.data.output_path)
+    imported = []
+    if resume_path and Path(resume_path).expanduser().resolve() != output_path:
+        imported = read_results(resume_path)
+    with JsonlCheckpoint(output_path) as checkpoint:
+        pending = prepare_checkpoint(
+            rows, checkpoint, selection, imported, config.actor_rollout_ref.model.path,
+            sampling_params, config.data.prompt_key,
+        )
+        selected = parse_selection(selection, len(rows))
+        print(f"dataset={len(rows)}, selected={len(selected)}, already_done={len(selected) - len(pending)}, pending={len(pending)}")
+        if not pending:
+            print(f"Nothing to generate. Results: {output_path}", flush=True)
+            return
+
+        import ray
+
+        # Preserve earlier calibration logs before any new server warmup.
+        archive_topk_files("previous_capture")
+        env_vars = {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN", "VLLM_USE_V1": "1"}
+        ray.init(runtime_env={"env_vars": env_vars})
+
+        async def generate_remaining():
+            handles, addresses = await start_server(config)
+            archive_topk_files("warmup")
+            await generate_sequential(
+                addresses, config.actor_rollout_ref.model.path, sampling_params, pending,
+                checkpoint, config.data.prompt_key,
+            )
+            # Keep actor handles alive until every request has completed.
+            return handles
+
+        try:
+            asyncio.run(generate_remaining())
+        finally:
+            ray.shutdown()
+    print(f"Generation complete. Results: {output_path}", flush=True)
+
+
+def resolve_config_dir():
+    spec = importlib.util.find_spec("verl")
+    if spec is None or spec.origin is None:
+        raise RuntimeError("Install/use the matching verl v0.10.0 environment to run this entry")
+    config_dir = Path(spec.origin).resolve().parent / "trainer" / "config"
+    if not (config_dir / "ppo_trainer.yaml").is_file():
+        raise RuntimeError(f"Cannot find the installed verl trainer config: {config_dir}")
+    return str(config_dir)
+
+
+def cli():
+    import hydra
+    from omegaconf import OmegaConf
+
+    @hydra.main(config_path=resolve_config_dir(), config_name="ppo_trainer", version_base=None)
+    def main(config):
+        # Override even if the caller supplies rollout.n > 1.
+        if config.actor_rollout_ref.rollout.n != 1:
+            print("Forcing actor_rollout_ref.rollout.n=1 (one response per sample)", flush=True)
+        config.actor_rollout_ref.rollout.n = 1
+        OmegaConf.resolve(config)
+        run_generation(config)
+
+    main()
 
 
 if __name__ == "__main__":
-    main()
+    cli()
```


## 24. .backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/main_eval_v0.10.0.patch

历史变更补丁文件。它是源码差异，不是可直接用 Python 执行的模块；不参与当前 01—04 脚本调用。

来源：[.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/main_eval_v0.10.0.patch](.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/main_eval_v0.10.0.patch)；392 行；SHA256 `c12d65418b355f18e8019e5e19fbd6ca1571f11d55bb3964b6c73e6910ac4044`。

### 1. 用法

仅用于在隔离的历史 checkout 中审阅或复现对应更改。综合补丁 incremental_generation_v0.10.0.patch 已包含另外三个目标文件的更改，不能与三个单文件补丁叠加重复应用。这里展示只读检查用法，不对共享安装版源码执行补丁。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
PATCH_FILE="$PWD/util/.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/main_eval_v0.10.0.patch"

# 在匹配的历史 verl Git 根目录检查补丁内容和适用性。
# HISTORY_VERL_ROOT 由你指定为已准备好的隔离 checkout。
git -C "$HISTORY_VERL_ROOT" rev-parse HEAD
git -C "$HISTORY_VERL_ROOT" apply --stat "$PATCH_FILE"
git -C "$HISTORY_VERL_ROOT" apply --check "$PATCH_FILE"

# --check 不修改文件；上下文不匹配或已应用时通常会报错。
# 核对的历史来源 commit 为 769b3e600203af5257caad7b7cdb4588b75e4e2e。
```

以下分块保留整个差异文本，块间讲解不属于 patch。实际审阅或应用时始终使用原 .patch 文件。

### 2. 代码讲解

以下按源文件顺序覆盖全部 392 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**verl/trainer/main_eval.py 差异（原文件 1—90 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把 Ray 平均候选评估替换为单响应已完成记录的串行评分，增加结构与有限分数检查、reward 配置兼容、摘要/详情和原子写出；完整目标代码在历史 main_eval.py 章。

```diff
diff --git a/verl/trainer/main_eval.py b/verl/trainer/main_eval.py
--- a/verl/trainer/main_eval.py
+++ b/verl/trainer/main_eval.py
@@ -11,69 +11,327 @@
 # WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 # See the License for the specific language governing permissions and
 # limitations under the License.
+"""Evaluate completed single-response JSONL/parquet records, without starting Ray.
+
+Adapted from verl v0.10.0 commit 769b3e600203af5257caad7b7cdb4588b75e4e2e.
+Run beside the adapted main_generation_server.py in a verl environment:
+
+    python3 main_eval.py data.path=/output/results.jsonl
+
+Optional Hydra additions: +data.details_path=... +data.summary_path=...
+The denominator is the completed records in this file, never an assumed full
+dataset. Shared read_results validates IDs and one nonempty response per row;
+an incomplete JSONL tail is ignored with a warning, without changing the input.
+Only standard-library modules are imported until execution, so helper tests do
+not require verl, pandas, Hydra, Ray, or an accelerator runtime.
 """
-Offline evaluate the performance of a generated file using reward model and ground truth verifier.
-The input is a parquet file that contains N generated sequences and (optional) the ground truth.
-
+
+from __future__ import annotations
+
+import asyncio
+import hashlib
+import importlib
+import inspect
+import json
+import math
+import os
+import tempfile
+import uuid
+import warnings
+from collections import defaultdict
+from collections.abc import Mapping
+from functools import partial
+from pathlib import Path
+from types import SimpleNamespace
+
+
+def _helpers():
+    if __package__:
+        return importlib.import_module(".main_generation_server", package=__package__)
+    return importlib.import_module("main_generation_server")
+
+
+def _get(config, key, default=None):
+    if hasattr(config, "get"):
+        return config.get(key, default)
+    return getattr(config, key, default)
+
+
+def reward_loader_config(config):
+    """Bridge the official evaluation YAML to the official reward loader.
+
+At the pinned commit evaluation.yaml has legacy top-level
+custom_reward_function, whereas get_custom_reward_fn reads
+config.reward.custom_reward_function. Preserve the reward section and use the
+legacy value when the nested custom path is not configured. Reject conflicting
+configured values rather than silently picking a different scorer.
 """
-
-from collections import defaultdict
-
-import hydra
-import numpy as np
-import pandas as pd
-import ray
-from omegaconf import OmegaConf
-from tqdm import tqdm
-
-from verl.trainer.ppo.reward import get_custom_reward_fn
-from verl.utils.fs import copy_to_local
-
-
-@ray.remote
-def process_item(config, data_source, response_lst, reward_data):
-    reward_fn = get_custom_reward_fn(config)
-    ground_truth = reward_data["ground_truth"]
-    score_lst = [reward_fn(data_source, r, ground_truth) for r in response_lst]
-    return data_source, np.mean(score_lst)
-
-
-@hydra.main(config_path="config", config_name="evaluation", version_base=None)
-def main(config):
-    local_path = copy_to_local(config.data.path, use_shm=config.data.get("use_shm", False))
```

**verl/trainer/main_eval.py 差异（续）（原文件 91—180 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把 Ray 平均候选评估替换为单响应已完成记录的串行评分，增加结构与有限分数检查、reward 配置兼容、摘要/详情和原子写出；完整目标代码在历史 main_eval.py 章。

```diff
-    dataset = pd.read_parquet(local_path)
-    responses = dataset[config.data.response_key]
-    data_sources = dataset[config.data.data_source_key]
-    reward_model_data = dataset[config.data.reward_model_key]
-
-    total = len(dataset)
-
-    # Initialize Ray
-    if not ray.is_initialized():
-        ray.init(**OmegaConf.to_container(config.ray_kwargs.get("ray_init", {})))
-
-    # evaluate test_score based on data source
-    data_source_reward = defaultdict(list)
-    # Create remote tasks
-    remote_tasks = [
-        process_item.remote(config, data_sources[i], responses[i], reward_model_data[i]) for i in range(total)
-    ]
-
-    # Process results as they come in
-    with tqdm(total=total) as pbar:
-        while len(remote_tasks) > 0:
-            # Use ray.wait to get completed tasks
-            done_ids, remote_tasks = ray.wait(remote_tasks)
-            for result_id in done_ids:
-                data_source, score = ray.get(result_id)
-                data_source_reward[data_source].append(score)
-                pbar.update(1)
-
-    metric_dict = {}
-    for data_source, rewards in data_source_reward.items():
-        metric_dict[f"test_score/{data_source}"] = np.mean(rewards)
-
-    print(metric_dict)
+    reward = dict(_get(config, "reward", {}) or {})
+    nested = dict(reward.get("custom_reward_function") or {})
+    legacy = dict(_get(config, "custom_reward_function", {}) or {})
+    if nested.get("path") and legacy.get("path") and nested != legacy:
+        raise ValueError("Conflicting reward.custom_reward_function and custom_reward_function")
+    reward["custom_reward_function"] = nested if nested.get("path") else legacy or nested
+    # The pinned loader accesses only .reward.get(...). No Hydra mutation is
+    # necessary, and all reward_kwargs still reach the official loader.
+    return SimpleNamespace(reward=reward)
+
+
+def load_reward_function(config):
+    from verl.trainer.ppo.reward import get_custom_reward_fn
+
+    loader_config = reward_loader_config(config)
+    reward_fn = get_custom_reward_fn(loader_config)
+    if reward_fn is not None:
+        if not callable(reward_fn):
+            raise TypeError("Configured custom reward is not callable")
+        custom = loader_config.reward["custom_reward_function"]
+        return reward_fn, {
+            "kind": "custom",
+            "path": custom.get("path"),
+            "name": custom.get("name"),
+            "reward_kwargs": dict(custom.get("reward_kwargs") or {}),
+        }
+    # The official loader explicitly returns None when no custom path is set.
+    # Import/load failures from a configured custom function are not swallowed.
+    from verl.utils.reward_score import default_compute_score
+
+    return default_compute_score, {
+        "kind": "default",
+        "callable": "verl.utils.reward_score.default_compute_score",
+    }
+
+
+def _accepts_extra_info(reward_fn):
+    # The pinned official loader wraps raw_fn using
+    # partial(_call_with_kwargs[_async], raw_fn, reward_kwargs). Its wrapper
+    # accepts arbitrary kwargs but the raw custom function might accept only
+    # the original evaluator's three positional arguments.
+    signature_target = reward_fn
+    if (
+        isinstance(reward_fn, partial)
+        and reward_fn.args
+        and getattr(reward_fn.func, "__name__", "") in ("_call_with_kwargs", "_call_with_kwargs_async")
+    ):
+        signature_target = reward_fn.args[0]
+    try:
+        parameters = inspect.signature(signature_target).parameters.values()
+    except (TypeError, ValueError):
+        return False
+    return any(
+        parameter.kind == inspect.Parameter.VAR_KEYWORD
+        or (
+            parameter.name == "extra_info"
+            and parameter.kind != inspect.Parameter.POSITIONAL_ONLY
```

**verl/trainer/main_eval.py 差异（续）（原文件 181—270 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把 Ray 平均候选评估替换为单响应已完成记录的串行评分，增加结构与有限分数检查、reward 配置兼容、摘要/详情和原子写出；完整目标代码在历史 main_eval.py 章。

```diff
+        )
+        for parameter in parameters
+    )
+
+
+def _numeric_score(result):
+    value = result.get("score") if isinstance(result, Mapping) else result
+    if isinstance(result, Mapping) and "score" not in result:
+        raise ValueError("A reward dictionary must contain a numeric 'score' field")
+    if not isinstance(value, (int, float)):
+        raise TypeError("Reward score must be numeric, got %r" % (value,))
+    score = float(value)
+    if not math.isfinite(score):
+        raise ValueError("Reward score must be finite")
+    return score
+
+
+def _statistics(scores):
+    if not scores:
+        return {"count": 0, "score_mean": None, "accuracy": None, "correct": None}
+    mean = math.fsum(scores) / len(scores)
+    binary = all(score in (0.0, 1.0) for score in scores)
+    return {
+        "count": len(scores),
+        "score_mean": mean,
+        "accuracy": mean if binary else None,
+        "correct": sum(score == 1.0 for score in scores) if binary else None,
+    }
+
+
+def validate_records(records, response_key="responses", data_source_key="data_source", reward_model_key="reward_model"):
+    """Validate all rows before invoking a potentially expensive/custom scorer."""
+    seen = set()
+    for position, row in enumerate(records):
+        if not isinstance(row, Mapping):
+            raise TypeError("Result row %d is not an object" % position)
+        sample_id = row.get("id")
+        if type(sample_id) is not int or sample_id < 0 or sample_id in seen:
+            raise ValueError("Result row %d has an invalid or duplicate id: %r" % (position, sample_id))
+        seen.add(sample_id)
+        responses = row.get(response_key)
+        if not isinstance(responses, (list, tuple)) or len(responses) != 1:
+            raise ValueError("id=%d must contain exactly one response" % sample_id)
+        if not isinstance(responses[0], str) or not responses[0].strip():
+            raise ValueError("id=%d response must be a nonempty string" % sample_id)
+        if not isinstance(row.get(data_source_key), str) or not row[data_source_key]:
+            raise ValueError("id=%d has no string data source" % sample_id)
+        reward_data = row.get(reward_model_key)
+        if not isinstance(reward_data, Mapping) or "ground_truth" not in reward_data:
+            raise ValueError("id=%d has no reward ground_truth" % sample_id)
+
+
+async def evaluate_records_async(
+    records,
+    reward_fn,
+    scorer=None,
+    response_key="responses",
+    data_source_key="data_source",
+    reward_model_key="reward_model",
+    to_jsonable=None,
+):
+    """Score rows serially and retain their existing stable IDs and order."""
+    to_jsonable = to_jsonable or (lambda value: value)
+    records = [to_jsonable(row) for row in records]
+    validate_records(records, response_key, data_source_key, reward_model_key)
+    evaluation_id = str(uuid.uuid4())
+    details = []
+    by_source = defaultdict(list)
+    extra_info_supported = _accepts_extra_info(reward_fn)
+    for row in records:
+        source = row[data_source_key]
+        response = row[response_key][0]
+        ground_truth = row[reward_model_key]["ground_truth"]
+        kwargs = {"extra_info": row.get("extra_info")} if extra_info_supported else {}
+        result = reward_fn(source, response, ground_truth, **kwargs)
+        if inspect.isawaitable(result):
+            result = await result
+        result = to_jsonable(result)
+        score = _numeric_score(result)
+        by_source[source].append(score)
+        details.append(
+            {
+                "evaluation_id": evaluation_id,
+                "id": row["id"],
+                "data_source": source,
+                "response": response,
+                "ground_truth": ground_truth,
+                "score": score,
+                "reward_result": result,
+                "_generation": row.get("_generation"),
```

**verl/trainer/main_eval.py 差异（续）（原文件 271—360 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把 Ray 平均候选评估替换为单响应已完成记录的串行评分，增加结构与有限分数检查、reward 配置兼容、摘要/详情和原子写出；完整目标代码在历史 main_eval.py 章。

```diff
+            }
+        )
+    scores = [detail["score"] for detail in details]
+    record_bytes = json.dumps(records, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
+    summary = {
+        "evaluation_id": evaluation_id,
+        "status": "complete" if records else "no_completed_results",
+        "scope": "completed_results_only",
+        "full_dataset_size": None,
+        "full_dataset_coverage": None,
+        "ids": [row["id"] for row in records],
+        "input_records_sha256": hashlib.sha256(record_bytes).hexdigest(),
+        "scorer": scorer or {"kind": "injected"},
+        "execution": "serial; no Ray initialized by this script",
+        "accuracy_definition": "Mean of binary reward scores over evaluated records; null for nonbinary scores",
+        **_statistics(scores),
+        "by_data_source": {source: _statistics(values) for source, values in sorted(by_source.items())},
+        "metrics": {"test_score/" + source: _statistics(values)["score_mean"] for source, values in sorted(by_source.items())},
+    }
+    return details, summary
+
+
+def evaluate_records(records, reward_fn, **kwargs):
+    return asyncio.run(evaluate_records_async(records, reward_fn, **kwargs))
+
+
+def _atomic_write(path, text):
+    path = Path(path)
+    path.parent.mkdir(parents=True, exist_ok=True)
+    temporary = None
+    try:
+        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=str(path.parent), prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
+            temporary = Path(handle.name)
+            handle.write(text)
+            handle.flush()
+            os.fsync(handle.fileno())
+        os.replace(str(temporary), str(path))
+    finally:
+        if temporary is not None and temporary.exists():
+            temporary.unlink()
+
+
+def write_outputs(details, summary, details_path, summary_path, input_path=None):
+    details_path, summary_path = Path(details_path), Path(summary_path)
+    paths = [details_path.resolve(), summary_path.resolve()]
+    if paths[0] == paths[1] or (input_path is not None and Path(input_path).resolve() in paths):
+        raise ValueError("Evaluation details, summary, and input must use distinct paths")
+    detail_text = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in details)
+    summary_text = json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
+    # The summary is the final commit marker. Both files carry evaluation_id so
+    # a crash between replacements is detectable; this is not a two-file transaction.
+    _atomic_write(details_path, detail_text)
+    _atomic_write(summary_path, summary_text)
+
+
+def read_evaluation_records(path, helpers=None):
+    """Preserve canonical JSONL IDs, and accept original upstream parquet files.
+
+The upstream generator did not add an id column. For that legacy format only,
+synthetic IDs mean positions in this result file, not original dataset IDs.
+Generation checkpoint import must remain stricter about identity.
+"""
+    helpers = helpers or _helpers()
+    if Path(path).suffix.lower() != ".parquet":
+        return helpers.read_results(path), "file"
+    import pandas as pd
+
+    records = helpers.to_jsonable(pd.read_parquet(path).to_dict(orient="records"))
+    has_ids = ["id" in row for row in records]
+    if any(has_ids) and not all(has_ids):
+        raise ValueError("Parquet rows must either all contain id or all omit it")
+    if records and not any(has_ids):
+        warnings.warn(
+            "Legacy parquet has no id column; assigning result-row positions. "
+            "These IDs do not establish original dataset identity.",
+            RuntimeWarning,
+        )
+        return [dict(row, id=position) for position, row in enumerate(records)], "result_row_position"
+    return records, "file"
+
+
+def run(config):
+    from verl.utils.fs import copy_to_local
+
+    helpers = _helpers()
+    data = _get(config, "data")
+    input_path = str(_get(data, "path"))
+    if not input_path or input_path == "None":
+        raise ValueError("data.path is required")
+    if _get(data, "selection") is not None:
```

**verl/trainer/main_eval.py 差异（续）（原文件 361—392 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把 Ray 平均候选评估替换为单响应已完成记录的串行评分，增加结构与有限分数检查、reward 配置兼容、摘要/详情和原子写出；完整目标代码在历史 main_eval.py 章。

```diff
+        raise ValueError("Evaluation scores all completed records in data.path; select samples during generation")
+    local_path = copy_to_local(input_path, use_shm=_get(data, "use_shm", False))
+    records, id_source = read_evaluation_records(local_path, helpers)
+    # JSONL uses the adapted canonical schema. Parquet retains the original
+    # evaluator's configurable column names.
+    response_key = _get(data, "response_key", "responses")
+    reward_fn, scorer = load_reward_function(config)
+    details, summary = evaluate_records(
+        records,
+        reward_fn,
+        scorer=scorer,
+        response_key=response_key,
+        data_source_key=_get(data, "data_source_key", "data_source"),
+        reward_model_key=_get(data, "reward_model_key", "reward_model"),
+        to_jsonable=helpers.to_jsonable,
+    )
+    details_path = _get(data, "details_path") or str(local_path) + ".eval.details.jsonl"
+    summary_path = _get(data, "summary_path") or str(local_path) + ".eval.summary.json"
+    summary.update({"input_path": input_path, "id_source": id_source, "details_path": str(Path(details_path).resolve()), "summary_path": str(Path(summary_path).resolve())})
+    write_outputs(details, summary, details_path, summary_path, input_path=local_path)
+    print(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2))
+    return summary
+
+
+def main():
+    import hydra
+
+    configured_main = hydra.main(config_path=_helpers().resolve_config_dir(), config_name="evaluation", version_base=None)(run)
+    return configured_main()
 
 
 if __name__ == "__main__":
```


## 25. .backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/incremental_generation_v0.10.0.patch

历史变更补丁文件。它是源码差异，不是可直接用 Python 执行的模块；不参与当前 01—04 脚本调用。

来源：[.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/incremental_generation_v0.10.0.patch](.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/incremental_generation_v0.10.0.patch)；1034 行；SHA256 `0ebee68c57b5abda2a4fa2c7cecf170b7c469e5baded3c25849feaec598e33cd`。

### 1. 用法

仅用于在隔离的历史 checkout 中审阅或复现对应更改。综合补丁 incremental_generation_v0.10.0.patch 已包含另外三个目标文件的更改，不能与三个单文件补丁叠加重复应用。这里展示只读检查用法，不对共享安装版源码执行补丁。

```bash
cd /mnt/share/m00955517/workspaces/dsv4f_sfb/project/verl-ascend-recipe/small_for_large
PATCH_FILE="$PWD/util/.backups/index_dataset_sha_20261224T025034Z_1798080634947333650/patches/incremental_generation_v0.10.0.patch"

# 在匹配的历史 verl Git 根目录检查补丁内容和适用性。
# HISTORY_VERL_ROOT 由你指定为已准备好的隔离 checkout。
git -C "$HISTORY_VERL_ROOT" rev-parse HEAD
git -C "$HISTORY_VERL_ROOT" apply --stat "$PATCH_FILE"
git -C "$HISTORY_VERL_ROOT" apply --check "$PATCH_FILE"

# --check 不修改文件；上下文不匹配或已应用时通常会报错。
# 核对的历史来源 commit 为 769b3e600203af5257caad7b7cdb4588b75e4e2e。
```

以下分块保留整个差异文本，块间讲解不属于 patch。实际审阅或应用时始终使用原 .patch 文件。

### 2. 代码讲解

以下按源文件顺序覆盖全部 1034 行；`# 讲解：` 是本文补充注释，其余代码保留本次快照原文。跨块的缩进、括号或函数需要结合相邻代码块阅读；使用时调用原文件。

**examples/data_preprocess/gsm8k.py 差异（原文件 1—21 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。新增来源说明和每 split 的顶层 id=idx；prompt、标准答案和 extra_info 仍按原始映射生成。

```diff
diff --git a/examples/data_preprocess/gsm8k.py b/examples/data_preprocess/gsm8k.py
--- a/examples/data_preprocess/gsm8k.py
+++ b/examples/data_preprocess/gsm8k.py
@@ -13,6 +13,9 @@
 # limitations under the License.
 """
 Preprocess the GSM8k dataset to parquet format
+
+Based on verl v0.10.0, commit 769b3e600203af5257caad7b7cdb4588b75e4e2e.
+Each split has stable top-level integer ids 0..N-1 before any selection.
 """
 
 import argparse
@@ -66,6 +69,7 @@
             answer_raw = example.pop("answer")
             solution = extract_solution(answer_raw)
             data = {
+                "id": idx,
                 "data_source": data_source,
                 "prompt": [
                     {
```

**verl/trainer/main_generation_server.py 差异（原文件 22—111 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把上游整批并发 Parquet 生成替换为单请求顺序生成、带锁 JSONL 提交、selection/resume 校验、旧 TOPK/warmup 归档和正确的 TP×DP×PP 分配；完整目标代码在前述同目录历史生成器章。

```diff
diff --git a/verl/trainer/main_generation_server.py b/verl/trainer/main_generation_server.py
--- a/verl/trainer/main_generation_server.py
+++ b/verl/trainer/main_generation_server.py
@@ -11,183 +11,458 @@
 # WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 # See the License for the specific language governing permissions and
 # limitations under the License.
+"""Sequential, resumable generation derived from verl v0.10.0.
+
+Upstream commit: 769b3e600203af5257caad7b7cdb4588b75e4e2e.
+The checkpoint is an append-only JSONL file. Each row retains the input id,
+prompt, reward metadata, and exactly one response. No model dependencies are
+imported until the CLI is invoked, so checkpoint tests need only Python.
 """
-Generate responses given a dataset of prompts
-"""
-
+
+import ast
+import asyncio
+import hashlib
+import importlib.util
+import json
 import os
-
-import aiohttp
-import hydra
-import numpy as np
-import ray
-
-os.environ["NCCL_DEBUG"] = "WARN"
-os.environ["TOKENIZERS_PARALLELISM"] = "true"
-# os.environ['TORCH_COMPILE_DISABLE'] = '1'
-
-import asyncio
-from pprint import pprint
-
-import pandas as pd
-from omegaconf import OmegaConf
-from openai.types.chat import ChatCompletion
-
-from verl.utils.hdfs_io import makedirs
-from verl.workers.rollout.replica import get_rollout_replica_class
+import time
+import warnings
+from collections.abc import Mapping
+from pathlib import Path
+
+UPSTREAM_COMMIT = "769b3e600203af5257caad7b7cdb4588b75e4e2e"
+
+
+def to_jsonable(value):
+    """Convert parquet/numpy containers without silently stringifying objects."""
+    if value is None or isinstance(value, (str, bool, int, float)):
+        return value
+    if isinstance(value, Mapping):
+        return {str(key): to_jsonable(item) for key, item in value.items()}
+    if isinstance(value, (list, tuple)):
+        return [to_jsonable(item) for item in value]
+    if hasattr(value, "tolist"):
+        return to_jsonable(value.tolist())
+    if hasattr(value, "item"):
+        return to_jsonable(value.item())
+    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")
+
+
+def _json(value):
+    return json.dumps(to_jsonable(value), ensure_ascii=False, allow_nan=False, sort_keys=True)
+
+
+def _sample_id(value):
+    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
+        raise ValueError(f"Sample id must be a nonnegative integer, got {value!r}")
+    return value
+
+
+def parse_selection(value, total):
+    """Python positional indexing, applied BEFORE removing completed ids.
+
+    Examples: None, ':', '2:10:2', '::-1', '[1,3,4,5,8]', or [1, 3].
+    Negative indices and slice bounds follow Python. Repeated positions fail.
+    """
+    if value is None:
+        return list(range(total))
+    if isinstance(value, str):
+        text = value.strip()
+        if text.startswith("[") and text.endswith("]") and ":" in text:
+            text = text[1:-1]
+        if ":" in text:
+            parts = text.split(":")
```

**verl/trainer/main_generation_server.py 差异（续）（原文件 112—201 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把上游整批并发 Parquet 生成替换为单请求顺序生成、带锁 JSONL 提交、selection/resume 校验、旧 TOPK/warmup 归档和正确的 TP×DP×PP 分配；完整目标代码在前述同目录历史生成器章。

```diff
+            if len(parts) not in (2, 3):
+                raise ValueError("selection slice must be start:stop[:step]")
+            bounds = [None if not part.strip() else int(part.strip()) for part in parts]
+            return list(range(total))[slice(*bounds)]
+        try:
+            value = ast.literal_eval(text)
+        except (SyntaxError, ValueError) as exc:
+            raise ValueError("selection must be a Python slice or an integer index list") from exc
+    if isinstance(value, int) and not isinstance(value, bool):
+        value = [value]
+    if not isinstance(value, (list, tuple)):
+        raise ValueError("selection must be a slice string or an integer index list")
+    positions = []
+    for index in value:
+        if isinstance(index, bool) or not isinstance(index, int):
+            raise ValueError(f"Invalid selection index: {index!r}")
+        position = index + total if index < 0 else index
+        if not 0 <= position < total:
+            raise IndexError(f"selection index {index} outside dataset of {total} rows")
+        positions.append(position)
+    if len(set(positions)) != len(positions):
+        raise ValueError("selection contains duplicate positions")
+    return positions
+
+
+def validate_result(record):
+    if not isinstance(record, dict) or "id" not in record:
+        raise ValueError("Every checkpoint record must contain an integer id")
+    _sample_id(record["id"])
+    responses = record.get("responses")
+    if (
+        not isinstance(responses, list)
+        or len(responses) != 1
+        or not isinstance(responses[0], str)
+        or not responses[0].strip()
+    ):
+        raise ValueError(f"id={record['id']}: expected exactly one nonempty string in responses")
+    return record
+
+
+def _unique_results(records):
+    seen = set()
+    for record in records:
+        validate_result(record)
+        if record["id"] in seen:
+            raise ValueError(f"Duplicate checkpoint id: {record['id']}")
+        seen.add(record["id"])
+    return records
+
+
+def _decode_jsonl(raw):
+    """Return records, valid byte count, and a possible incomplete final tail."""
+    records = []
+    offset = 0
+    lines = raw.splitlines(keepends=True)
+    for number, line in enumerate(lines, 1):
+        try:
+            record = json.loads(line)
+        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
+            if number == len(lines) and not line.endswith(b"\n"):
+                return _unique_results(records), offset, line
+            raise ValueError(f"Invalid JSONL record at line {number}") from exc
+        validate_result(record)
+        records.append(record)
+        offset += len(line)
+    return _unique_results(records), offset, b""
+
+
+def read_results(path):
+    """Read committed JSONL or legacy Parquet results without changing the file."""
+    path = Path(path).expanduser().resolve()
+    if path.suffix.lower() == ".parquet":
+        import pandas as pd
+
+        return _unique_results(to_jsonable(pd.read_parquet(path).to_dict(orient="records")))
+    if path.suffix.lower() != ".jsonl":
+        raise ValueError("Results must use a .jsonl or .parquet extension")
+    records, _, tail = _decode_jsonl(path.read_bytes())
+    if tail:
+        warnings.warn(f"Ignoring an incomplete final JSONL record in {path}", RuntimeWarning)
+    return records
+
+
+class JsonlCheckpoint:
+    """Single-writer durable checkpoint; successful append is the commit point."""
+
+    def __init__(self, path):
+        import fcntl
+
+        self.path = Path(path).expanduser().resolve()
```

**verl/trainer/main_generation_server.py 差异（续）（原文件 202—291 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把上游整批并发 Parquet 生成替换为单请求顺序生成、带锁 JSONL 提交、selection/resume 校验、旧 TOPK/warmup 归档和正确的 TP×DP×PP 分配；完整目标代码在前述同目录历史生成器章。

```diff
+        if self.path.suffix.lower() != ".jsonl":
+            raise ValueError("Use +data.output_path=/absolute/path/results.jsonl for incremental output")
+        self.path.parent.mkdir(parents=True, exist_ok=True)
+        self.file = self.path.open("a+b")
+        try:
+            try:
+                fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
+            except BlockingIOError as exc:
+                raise RuntimeError(f"Another writer is using {self.path}") from exc
+            self.file.seek(0)
+            raw = self.file.read()
+            self.records, valid_bytes, tail = _decode_jsonl(raw)
+            if tail:
+                backup = self.path.with_name(self.path.name + f".incomplete.{time.time_ns()}.bak")
+                with backup.open("xb") as saved:
+                    saved.write(tail)
+                    saved.flush()
+                    os.fsync(saved.fileno())
+                self.file.truncate(valid_bytes)
+                self.file.flush()
+                os.fsync(self.file.fileno())
+                warnings.warn(f"Backed up incomplete final record to {backup} and repaired checkpoint")
+            self.file.seek(0, os.SEEK_END)
+            if self.records and raw[:valid_bytes] and not raw[:valid_bytes].endswith(b"\n"):
+                self.file.write(b"\n")
+                self.file.flush()
+                os.fsync(self.file.fileno())
+            self.ids = {record["id"] for record in self.records}
+        except BaseException:
+            self.file.close()
+            raise
+
+    def append(self, record):
+        record = validate_result(to_jsonable(record))
+        if record["id"] in self.ids:
+            raise ValueError(f"Refusing to append duplicate id={record['id']}")
+        encoded = (_json(record) + "\n").encode("utf-8")
+        self.file.write(encoded)
+        self.file.flush()
+        os.fsync(self.file.fileno())
+        self.records.append(record)
+        self.ids.add(record["id"])
+
+    def close(self):
+        self.file.close()
+
+    def __enter__(self):
+        return self
+
+    def __exit__(self, *_):
+        self.close()
+
+
+def validate_dataset(rows, prompt_key="prompt"):
+    by_id = {}
+    for row in rows:
+        sample_id = _sample_id(row.get("id"))
+        if sample_id in by_id:
+            raise ValueError(f"Duplicate dataset id={sample_id}; use one split or globally unique ids")
+        messages = row.get(prompt_key)
+        if not isinstance(messages, list) or not messages or not all(
+            isinstance(message, dict) and "role" in message and "content" in message for message in messages
+        ):
+            raise ValueError(f"id={sample_id}: {prompt_key} must contain a nonempty chat message list")
+        by_id[sample_id] = row
+    return by_id
+
+
+def input_digest(row):
+    return hashlib.sha256(_json(row).encode("utf-8")).hexdigest()
+
+
+def validate_resume(records, by_id, model_path, sampling_params, prompt_key="prompt"):
+    legacy = False
+    for record in records:
+        validate_result(record)
+        sample_id = record["id"]
+        if sample_id not in by_id:
+            raise ValueError(f"Checkpoint id={sample_id} does not exist in the current full dataset")
+        metadata = record.get("_generation")
+        if metadata is not None:
+            if not isinstance(metadata, dict):
+                raise ValueError(f"id={sample_id}: invalid generation metadata")
+            if metadata.get("input_sha256") != input_digest(by_id[sample_id]):
+                raise ValueError(f"id={sample_id}: dataset content differs from the checkpoint")
+            if metadata.get("model_path") != str(model_path) or metadata.get("sampling") != sampling_params:
+                raise ValueError(f"id={sample_id}: model path or sampling parameters differ from the checkpoint")
+        else:
+            legacy = True
+            if prompt_key in record and _json(record[prompt_key]) != _json(by_id[sample_id][prompt_key]):
```

**verl/trainer/main_generation_server.py 差异（续）（原文件 292—381 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把上游整批并发 Parquet 生成替换为单请求顺序生成、带锁 JSONL 提交、selection/resume 校验、旧 TOPK/warmup 归档和正确的 TP×DP×PP 分配；完整目标代码在前述同目录历史生成器章。

```diff
+                raise ValueError(f"id={sample_id}: prompt differs from the checkpoint")
+    if legacy:
+        warnings.warn("Legacy checkpoint lacks provenance: ids and available prompts checked; model identity unverified")
+
+
+def select_pending(rows, selection, completed_ids):
+    return [rows[index] for index in parse_selection(selection, len(rows)) if rows[index]["id"] not in completed_ids]
+
+
+def archive_topk_files(phase):
+    """Keep preexisting captures and startup/warmup observations separate.
+
+    Like the earlier v0.10.0 patch, this moves completed .txt files between
+    requests. The routing hook must reopen its output path for each write.
+    Existing files are never overwritten, including on a resumed invocation.
+    """
+    value = os.environ.get("TOPK_SAVE_PATH")
+    if not value:
+        return None
+    if phase not in ("previous_capture", "warmup"):
+        raise ValueError("Unknown TOPK archive phase")
+    capture = Path(value).expanduser().resolve()
+    capture.mkdir(parents=True, exist_ok=True)
+    files = sorted(capture.glob("*.txt"))
+    if not files:
+        return None
+    if any(path.is_symlink() or not path.is_file() for path in files):
+        raise ValueError(f"Expected regular TOPK .txt files in {capture}")
+    archive = capture.parent / f"{capture.name}_{phase}"
+    while True:
+        try:
+            archive.mkdir(exist_ok=False)
+            break
+        except FileExistsError:
+            archive = capture.parent / f"{capture.name}_{phase}_{time.time_ns()}"
+    for path in files:
+        path.rename(archive / path.name)
+    print(f"TOPK {phase}: preserved {len(files)} files in {archive}", flush=True)
+    return archive
 
 
 async def start_server(config):
-    tp_size = config.actor_rollout_ref.rollout.tensor_model_parallel_size
-    num_replicas = (config.trainer.n_gpus_per_node * config.trainer.nnodes) // tp_size
+    # This allocation contract includes DP and PP, unlike the upstream entry.
+    from verl.workers.rollout.replica import get_rollout_replica_class
+
     rollout_config = config.actor_rollout_ref.rollout
-    model_config = config.actor_rollout_ref.model
-    # create standalone rollout server
-    rollout_server_class = get_rollout_replica_class(config.actor_rollout_ref.rollout.name)
-    rollout_servers = [
+    world_size = (
+        rollout_config.tensor_model_parallel_size
+        * rollout_config.data_parallel_size
+        * rollout_config.pipeline_model_parallel_size
+    )
+    total_devices = config.trainer.n_gpus_per_node * config.trainer.nnodes
+    if world_size <= 0 or total_devices <= 0 or total_devices % world_size:
+        raise ValueError("total_devices must be a positive multiple of TP * DP * PP")
+    num_replicas = total_devices // world_size
+    rollout_server_class = get_rollout_replica_class(rollout_config.name)
+    servers = [
         rollout_server_class(
-            replica_rank=replica_rank,
+            replica_rank=rank,
             config=rollout_config,
-            model_config=model_config,
+            model_config=config.actor_rollout_ref.model,
             gpus_per_node=config.trainer.n_gpus_per_node,
         )
-        for replica_rank in range(num_replicas)
+        for rank in range(num_replicas)
     ]
-    await asyncio.gather(*[server.init_standalone() for server in rollout_servers])
-
-    server_handles = [server._server_handle for server in rollout_servers]
-    server_addresses = [server._server_address for server in rollout_servers]
-    assert len(server_handles) == num_replicas
-    assert len(server_addresses) == num_replicas
-
-    return server_handles, server_addresses
-
-
-async def submit_request(server_address, **chat_complete_request):
-    try:
-        extra_headers = chat_complete_request.pop("extra_headers", {})
-        timeout = aiohttp.ClientTimeout(total=None)
-        session = aiohttp.ClientSession(timeout=timeout)
+    await asyncio.gather(*(server.init_standalone() for server in servers))
```

**verl/trainer/main_generation_server.py 差异（续）（原文件 382—471 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把上游整批并发 Parquet 生成替换为单请求顺序生成、带锁 JSONL 提交、selection/resume 校验、旧 TOPK/warmup 归档和正确的 TP×DP×PP 分配；完整目标代码在前述同目录历史生成器章。

```diff
+    return [server._server_handle for server in servers], [server._server_address for server in servers]
+
+
+async def submit_request(server_address, **request):
+    import aiohttp
+
+    timeout = aiohttp.ClientTimeout(total=None)
+    async with aiohttp.ClientSession(timeout=timeout) as session:
         async with session.post(
-            url=f"http://{server_address}/v1/chat/completions",
-            headers={"Authorization": "Bearer token-abc123", **extra_headers},
-            json=chat_complete_request,
-        ) as resp:
-            data = await resp.json()
-            return ChatCompletion(**data)
-    finally:
-        await session.close()
-
-
-async def generate_per_replica(server_address, model_path: str, n_samples: int, sampling_params: dict, chat_lst: list):
-    # here we should sample n_samples for each chat_lst.
-    # we use aiohttp to avoid hang in AsyncOpenAI when the number of requests is large.
-
-    # client = AsyncOpenAI(
-    #     api_key="123-abc",
-    #     base_url=f"http://{server_address}/v1",
-    # )
-
-    chat_complete_request = [
-        {
-            "model": model_path,
-            "messages": messages,
-            **sampling_params,
+            f"http://{server_address}/v1/chat/completions",
+            headers={"Authorization": "Bearer token-abc123"},
+            json=request,
+        ) as response:
+            response.raise_for_status()
+            result = await response.json()
+    choices = result.get("choices", [])
+    if len(choices) != 1:
+        raise ValueError(f"Expected exactly one response choice; got {len(choices)}")
+    content = choices[0].get("message", {}).get("content")
+    if not isinstance(content, str) or not content.strip():
+        raise ValueError("The server returned no nonempty text response; sample was not checkpointed")
+    return content
+
+
+async def generate_sequential(server_addresses, model_path, sampling_params, rows, checkpoint, prompt_key="prompt",
+                              request_fn=None):
+    """One in-flight sample. Persist each success BEFORE submitting the next."""
+    if not server_addresses:
+        raise ValueError("No generation servers are available")
+    request_fn = submit_request if request_fn is None else request_fn
+    for index, row in enumerate(rows):
+        request = dict(sampling_params)
+        request.update(model=str(model_path), messages=row[prompt_key], n=1, stream=False)
+        response = await request_fn(server_addresses[index % len(server_addresses)], **request)
+        record = dict(row)
+        record["responses"] = [response]
+        record["_generation"] = {
+            "upstream_commit": UPSTREAM_COMMIT,
+            "input_sha256": input_digest(row),
+            "model_path": str(model_path),
+            "sampling": sampling_params,
         }
-        for messages in chat_lst
-        for _ in range(n_samples)
-    ]
-
-    tasks = [submit_request(server_address, **req) for req in chat_complete_request]
-    results = await asyncio.gather(*tasks)
-    return results
-
-
-async def generate(
-    server_addresses: list, model_path: str, n_samples: int, sampling_params: dict, chat_numpy: np.ndarray
-):
-    num_replicas = len(server_addresses)
-    chat_sub_array = np.array_split(chat_numpy, num_replicas)
-    chat_sub_array = [chat.tolist() for chat in chat_sub_array]
-    assert len(server_addresses) == len(chat_sub_array)
-    results = await asyncio.gather(
-        *[
-            generate_per_replica(server_addresses[i], model_path, n_samples, sampling_params, chat_sub_array[i])
-            for i in range(num_replicas)
-        ]
-    )
-    return results
-
```

**verl/trainer/main_generation_server.py 差异（续）（原文件 472—561 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把上游整批并发 Parquet 生成替换为单请求顺序生成、带锁 JSONL 提交、selection/resume 校验、旧 TOPK/warmup 归档和正确的 TP×DP×PP 分配；完整目标代码在前述同目录历史生成器章。

```diff
-
-@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
-def main(config):
-    ray.init(runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN", "VLLM_USE_V1": "1"}})
-
-    pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
-    OmegaConf.resolve(config)
-
-    n_samples = config.actor_rollout_ref.rollout.n
-
-    if config.actor_rollout_ref.rollout.temperature == 0.0:
-        assert n_samples == 1, "When temperature=0, n_samples must be 1."
-    assert n_samples >= 1, "n_samples should always >= 1"
-
+        checkpoint.append(record)
+        print(f"saved id={row['id']} ({index + 1}/{len(rows)} pending samples)", flush=True)
+
+
+def prepare_checkpoint(rows, checkpoint, selection, resume_records, model_path, sampling_params, prompt_key="prompt"):
+    """Validate first, import prior results, then select pending original rows."""
+    by_id = validate_dataset(rows, prompt_key)
+    parse_selection(selection, len(rows))
+    _unique_results(resume_records)
+    validate_resume(checkpoint.records, by_id, model_path, sampling_params, prompt_key)
+    validate_resume(resume_records, by_id, model_path, sampling_params, prompt_key)
+    existing = {record["id"]: record for record in checkpoint.records}
+    for record in resume_records:
+        if record["id"] in existing and record["responses"] != existing[record["id"]]["responses"]:
+            raise ValueError(f"Conflicting saved responses for id={record['id']}")
+    for record in resume_records:
+        if record["id"] not in checkpoint.ids:
+            checkpoint.append(record)
+    return select_pending(rows, selection, checkpoint.ids)
+
+
+def run_generation(config):
+    import pandas as pd
+    from omegaconf import ListConfig
+
+    files = config.data.train_files
+    if not isinstance(files, (list, tuple, ListConfig)):
+        files = [files]
+    frames = [pd.read_parquet(path) for path in files]
+    rows = to_jsonable(pd.concat(frames, ignore_index=True).to_dict(orient="records"))
+    selection = config.data.get("selection", None)
+    if isinstance(selection, ListConfig):
+        selection = list(selection)
+    resume_path = config.data.get("resume_path", None)
+    output_path = Path(config.data.output_path).expanduser().resolve()
     sampling_params = {
         "temperature": config.actor_rollout_ref.rollout.temperature,
         "top_p": config.actor_rollout_ref.rollout.top_p,
-        # "top_k": config.actor_rollout_ref.rollout.top_k,
         "max_tokens": config.actor_rollout_ref.rollout.response_length,
     }
-
-    from omegaconf import ListConfig
-
-    train_files = config.data.train_files
-    if not isinstance(train_files, list | ListConfig):
-        train_files = [train_files]
-
-    # read dataset. Note that the dataset should directly contain chat template format (e.g., a list of dictionary)
-
-    datasets = []
-    for train_file in train_files:
-        dataset = pd.read_parquet(train_file)
-        datasets.append(dataset)
-
-    # concat dataset
-    dataset = pd.concat(datasets, axis=0, ignore_index=True)
-    chat_lst = dataset[config.data.prompt_key].tolist()
-    chat_lst = [chat.tolist() for chat in chat_lst]
-    chat_numpy = np.array(chat_lst)
-
-    # start native server
-    server_handles, server_addresses = asyncio.run(start_server(config))
-
-    # run generate
-    gen_results = asyncio.run(
-        generate(server_addresses, config.actor_rollout_ref.model.path, n_samples, sampling_params, chat_numpy)
-    )
-
-    # reshape results into a numpy array
-    import itertools
-
-    results = list(itertools.chain.from_iterable(gen_results))
-
-    # extract content from results
-    results = np.array([result.choices[0].message.content for result in results])
```

**verl/trainer/main_generation_server.py 差异（续）（原文件 562—642 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把上游整批并发 Parquet 生成替换为单请求顺序生成、带锁 JSONL 提交、selection/resume 校验、旧 TOPK/warmup 归档和正确的 TP×DP×PP 分配；完整目标代码在前述同目录历史生成器章。

```diff
-    results = np.reshape(results, (-1, n_samples))
-
-    assert results.shape == (len(chat_lst), n_samples)
-
-    results = results.tolist()
-
-    # add to the data frame
-    dataset["responses"] = results
-
-    # write to a new parquet
-    output_dir = os.path.dirname(config.data.output_path)
-    makedirs(output_dir, exist_ok=True)
-    print(f"Saving results to {config.data.output_path}")
-    dataset.to_parquet(config.data.output_path)
+    imported = []
+    if resume_path and Path(resume_path).expanduser().resolve() != output_path:
+        imported = read_results(resume_path)
+    with JsonlCheckpoint(output_path) as checkpoint:
+        pending = prepare_checkpoint(
+            rows, checkpoint, selection, imported, config.actor_rollout_ref.model.path,
+            sampling_params, config.data.prompt_key,
+        )
+        selected = parse_selection(selection, len(rows))
+        print(f"dataset={len(rows)}, selected={len(selected)}, already_done={len(selected) - len(pending)}, pending={len(pending)}")
+        if not pending:
+            print(f"Nothing to generate. Results: {output_path}", flush=True)
+            return
+
+        import ray
+
+        # Preserve earlier calibration logs before any new server warmup.
+        archive_topk_files("previous_capture")
+        env_vars = {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN", "VLLM_USE_V1": "1"}
+        ray.init(runtime_env={"env_vars": env_vars})
+
+        async def generate_remaining():
+            handles, addresses = await start_server(config)
+            archive_topk_files("warmup")
+            await generate_sequential(
+                addresses, config.actor_rollout_ref.model.path, sampling_params, pending,
+                checkpoint, config.data.prompt_key,
+            )
+            # Keep actor handles alive until every request has completed.
+            return handles
+
+        try:
+            asyncio.run(generate_remaining())
+        finally:
+            ray.shutdown()
+    print(f"Generation complete. Results: {output_path}", flush=True)
+
+
+def resolve_config_dir():
+    spec = importlib.util.find_spec("verl")
+    if spec is None or spec.origin is None:
+        raise RuntimeError("Install/use the matching verl v0.10.0 environment to run this entry")
+    config_dir = Path(spec.origin).resolve().parent / "trainer" / "config"
+    if not (config_dir / "ppo_trainer.yaml").is_file():
+        raise RuntimeError(f"Cannot find the installed verl trainer config: {config_dir}")
+    return str(config_dir)
+
+
+def cli():
+    import hydra
+    from omegaconf import OmegaConf
+
+    @hydra.main(config_path=resolve_config_dir(), config_name="ppo_trainer", version_base=None)
+    def main(config):
+        # Override even if the caller supplies rollout.n > 1.
+        if config.actor_rollout_ref.rollout.n != 1:
+            print("Forcing actor_rollout_ref.rollout.n=1 (one response per sample)", flush=True)
+        config.actor_rollout_ref.rollout.n = 1
+        OmegaConf.resolve(config)
+        run_generation(config)
+
+    main()
 
 
 if __name__ == "__main__":
-    main()
+    cli()
```

**verl/trainer/main_eval.py 差异（原文件 643—732 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把 Ray 平均候选评估替换为单响应已完成记录的串行评分，增加结构与有限分数检查、reward 配置兼容、摘要/详情和原子写出；完整目标代码在历史 main_eval.py 章。

```diff
diff --git a/verl/trainer/main_eval.py b/verl/trainer/main_eval.py
--- a/verl/trainer/main_eval.py
+++ b/verl/trainer/main_eval.py
@@ -11,69 +11,327 @@
 # WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 # See the License for the specific language governing permissions and
 # limitations under the License.
+"""Evaluate completed single-response JSONL/parquet records, without starting Ray.
+
+Adapted from verl v0.10.0 commit 769b3e600203af5257caad7b7cdb4588b75e4e2e.
+Run beside the adapted main_generation_server.py in a verl environment:
+
+    python3 main_eval.py data.path=/output/results.jsonl
+
+Optional Hydra additions: +data.details_path=... +data.summary_path=...
+The denominator is the completed records in this file, never an assumed full
+dataset. Shared read_results validates IDs and one nonempty response per row;
+an incomplete JSONL tail is ignored with a warning, without changing the input.
+Only standard-library modules are imported until execution, so helper tests do
+not require verl, pandas, Hydra, Ray, or an accelerator runtime.
 """
-Offline evaluate the performance of a generated file using reward model and ground truth verifier.
-The input is a parquet file that contains N generated sequences and (optional) the ground truth.
-
+
+from __future__ import annotations
+
+import asyncio
+import hashlib
+import importlib
+import inspect
+import json
+import math
+import os
+import tempfile
+import uuid
+import warnings
+from collections import defaultdict
+from collections.abc import Mapping
+from functools import partial
+from pathlib import Path
+from types import SimpleNamespace
+
+
+def _helpers():
+    if __package__:
+        return importlib.import_module(".main_generation_server", package=__package__)
+    return importlib.import_module("main_generation_server")
+
+
+def _get(config, key, default=None):
+    if hasattr(config, "get"):
+        return config.get(key, default)
+    return getattr(config, key, default)
+
+
+def reward_loader_config(config):
+    """Bridge the official evaluation YAML to the official reward loader.
+
+At the pinned commit evaluation.yaml has legacy top-level
+custom_reward_function, whereas get_custom_reward_fn reads
+config.reward.custom_reward_function. Preserve the reward section and use the
+legacy value when the nested custom path is not configured. Reject conflicting
+configured values rather than silently picking a different scorer.
 """
-
-from collections import defaultdict
-
-import hydra
-import numpy as np
-import pandas as pd
-import ray
-from omegaconf import OmegaConf
-from tqdm import tqdm
-
-from verl.trainer.ppo.reward import get_custom_reward_fn
-from verl.utils.fs import copy_to_local
-
-
-@ray.remote
-def process_item(config, data_source, response_lst, reward_data):
-    reward_fn = get_custom_reward_fn(config)
-    ground_truth = reward_data["ground_truth"]
-    score_lst = [reward_fn(data_source, r, ground_truth) for r in response_lst]
-    return data_source, np.mean(score_lst)
-
-
-@hydra.main(config_path="config", config_name="evaluation", version_base=None)
-def main(config):
-    local_path = copy_to_local(config.data.path, use_shm=config.data.get("use_shm", False))
```

**verl/trainer/main_eval.py 差异（续）（原文件 733—822 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把 Ray 平均候选评估替换为单响应已完成记录的串行评分，增加结构与有限分数检查、reward 配置兼容、摘要/详情和原子写出；完整目标代码在历史 main_eval.py 章。

```diff
-    dataset = pd.read_parquet(local_path)
-    responses = dataset[config.data.response_key]
-    data_sources = dataset[config.data.data_source_key]
-    reward_model_data = dataset[config.data.reward_model_key]
-
-    total = len(dataset)
-
-    # Initialize Ray
-    if not ray.is_initialized():
-        ray.init(**OmegaConf.to_container(config.ray_kwargs.get("ray_init", {})))
-
-    # evaluate test_score based on data source
-    data_source_reward = defaultdict(list)
-    # Create remote tasks
-    remote_tasks = [
-        process_item.remote(config, data_sources[i], responses[i], reward_model_data[i]) for i in range(total)
-    ]
-
-    # Process results as they come in
-    with tqdm(total=total) as pbar:
-        while len(remote_tasks) > 0:
-            # Use ray.wait to get completed tasks
-            done_ids, remote_tasks = ray.wait(remote_tasks)
-            for result_id in done_ids:
-                data_source, score = ray.get(result_id)
-                data_source_reward[data_source].append(score)
-                pbar.update(1)
-
-    metric_dict = {}
-    for data_source, rewards in data_source_reward.items():
-        metric_dict[f"test_score/{data_source}"] = np.mean(rewards)
-
-    print(metric_dict)
+    reward = dict(_get(config, "reward", {}) or {})
+    nested = dict(reward.get("custom_reward_function") or {})
+    legacy = dict(_get(config, "custom_reward_function", {}) or {})
+    if nested.get("path") and legacy.get("path") and nested != legacy:
+        raise ValueError("Conflicting reward.custom_reward_function and custom_reward_function")
+    reward["custom_reward_function"] = nested if nested.get("path") else legacy or nested
+    # The pinned loader accesses only .reward.get(...). No Hydra mutation is
+    # necessary, and all reward_kwargs still reach the official loader.
+    return SimpleNamespace(reward=reward)
+
+
+def load_reward_function(config):
+    from verl.trainer.ppo.reward import get_custom_reward_fn
+
+    loader_config = reward_loader_config(config)
+    reward_fn = get_custom_reward_fn(loader_config)
+    if reward_fn is not None:
+        if not callable(reward_fn):
+            raise TypeError("Configured custom reward is not callable")
+        custom = loader_config.reward["custom_reward_function"]
+        return reward_fn, {
+            "kind": "custom",
+            "path": custom.get("path"),
+            "name": custom.get("name"),
+            "reward_kwargs": dict(custom.get("reward_kwargs") or {}),
+        }
+    # The official loader explicitly returns None when no custom path is set.
+    # Import/load failures from a configured custom function are not swallowed.
+    from verl.utils.reward_score import default_compute_score
+
+    return default_compute_score, {
+        "kind": "default",
+        "callable": "verl.utils.reward_score.default_compute_score",
+    }
+
+
+def _accepts_extra_info(reward_fn):
+    # The pinned official loader wraps raw_fn using
+    # partial(_call_with_kwargs[_async], raw_fn, reward_kwargs). Its wrapper
+    # accepts arbitrary kwargs but the raw custom function might accept only
+    # the original evaluator's three positional arguments.
+    signature_target = reward_fn
+    if (
+        isinstance(reward_fn, partial)
+        and reward_fn.args
+        and getattr(reward_fn.func, "__name__", "") in ("_call_with_kwargs", "_call_with_kwargs_async")
+    ):
+        signature_target = reward_fn.args[0]
+    try:
+        parameters = inspect.signature(signature_target).parameters.values()
+    except (TypeError, ValueError):
+        return False
+    return any(
+        parameter.kind == inspect.Parameter.VAR_KEYWORD
+        or (
+            parameter.name == "extra_info"
+            and parameter.kind != inspect.Parameter.POSITIONAL_ONLY
```

**verl/trainer/main_eval.py 差异（续）（原文件 823—912 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把 Ray 平均候选评估替换为单响应已完成记录的串行评分，增加结构与有限分数检查、reward 配置兼容、摘要/详情和原子写出；完整目标代码在历史 main_eval.py 章。

```diff
+        )
+        for parameter in parameters
+    )
+
+
+def _numeric_score(result):
+    value = result.get("score") if isinstance(result, Mapping) else result
+    if isinstance(result, Mapping) and "score" not in result:
+        raise ValueError("A reward dictionary must contain a numeric 'score' field")
+    if not isinstance(value, (int, float)):
+        raise TypeError("Reward score must be numeric, got %r" % (value,))
+    score = float(value)
+    if not math.isfinite(score):
+        raise ValueError("Reward score must be finite")
+    return score
+
+
+def _statistics(scores):
+    if not scores:
+        return {"count": 0, "score_mean": None, "accuracy": None, "correct": None}
+    mean = math.fsum(scores) / len(scores)
+    binary = all(score in (0.0, 1.0) for score in scores)
+    return {
+        "count": len(scores),
+        "score_mean": mean,
+        "accuracy": mean if binary else None,
+        "correct": sum(score == 1.0 for score in scores) if binary else None,
+    }
+
+
+def validate_records(records, response_key="responses", data_source_key="data_source", reward_model_key="reward_model"):
+    """Validate all rows before invoking a potentially expensive/custom scorer."""
+    seen = set()
+    for position, row in enumerate(records):
+        if not isinstance(row, Mapping):
+            raise TypeError("Result row %d is not an object" % position)
+        sample_id = row.get("id")
+        if type(sample_id) is not int or sample_id < 0 or sample_id in seen:
+            raise ValueError("Result row %d has an invalid or duplicate id: %r" % (position, sample_id))
+        seen.add(sample_id)
+        responses = row.get(response_key)
+        if not isinstance(responses, (list, tuple)) or len(responses) != 1:
+            raise ValueError("id=%d must contain exactly one response" % sample_id)
+        if not isinstance(responses[0], str) or not responses[0].strip():
+            raise ValueError("id=%d response must be a nonempty string" % sample_id)
+        if not isinstance(row.get(data_source_key), str) or not row[data_source_key]:
+            raise ValueError("id=%d has no string data source" % sample_id)
+        reward_data = row.get(reward_model_key)
+        if not isinstance(reward_data, Mapping) or "ground_truth" not in reward_data:
+            raise ValueError("id=%d has no reward ground_truth" % sample_id)
+
+
+async def evaluate_records_async(
+    records,
+    reward_fn,
+    scorer=None,
+    response_key="responses",
+    data_source_key="data_source",
+    reward_model_key="reward_model",
+    to_jsonable=None,
+):
+    """Score rows serially and retain their existing stable IDs and order."""
+    to_jsonable = to_jsonable or (lambda value: value)
+    records = [to_jsonable(row) for row in records]
+    validate_records(records, response_key, data_source_key, reward_model_key)
+    evaluation_id = str(uuid.uuid4())
+    details = []
+    by_source = defaultdict(list)
+    extra_info_supported = _accepts_extra_info(reward_fn)
+    for row in records:
+        source = row[data_source_key]
+        response = row[response_key][0]
+        ground_truth = row[reward_model_key]["ground_truth"]
+        kwargs = {"extra_info": row.get("extra_info")} if extra_info_supported else {}
+        result = reward_fn(source, response, ground_truth, **kwargs)
+        if inspect.isawaitable(result):
+            result = await result
+        result = to_jsonable(result)
+        score = _numeric_score(result)
+        by_source[source].append(score)
+        details.append(
+            {
+                "evaluation_id": evaluation_id,
+                "id": row["id"],
+                "data_source": source,
+                "response": response,
+                "ground_truth": ground_truth,
+                "score": score,
+                "reward_result": result,
+                "_generation": row.get("_generation"),
```

**verl/trainer/main_eval.py 差异（续）（原文件 913—1002 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把 Ray 平均候选评估替换为单响应已完成记录的串行评分，增加结构与有限分数检查、reward 配置兼容、摘要/详情和原子写出；完整目标代码在历史 main_eval.py 章。

```diff
+            }
+        )
+    scores = [detail["score"] for detail in details]
+    record_bytes = json.dumps(records, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
+    summary = {
+        "evaluation_id": evaluation_id,
+        "status": "complete" if records else "no_completed_results",
+        "scope": "completed_results_only",
+        "full_dataset_size": None,
+        "full_dataset_coverage": None,
+        "ids": [row["id"] for row in records],
+        "input_records_sha256": hashlib.sha256(record_bytes).hexdigest(),
+        "scorer": scorer or {"kind": "injected"},
+        "execution": "serial; no Ray initialized by this script",
+        "accuracy_definition": "Mean of binary reward scores over evaluated records; null for nonbinary scores",
+        **_statistics(scores),
+        "by_data_source": {source: _statistics(values) for source, values in sorted(by_source.items())},
+        "metrics": {"test_score/" + source: _statistics(values)["score_mean"] for source, values in sorted(by_source.items())},
+    }
+    return details, summary
+
+
+def evaluate_records(records, reward_fn, **kwargs):
+    return asyncio.run(evaluate_records_async(records, reward_fn, **kwargs))
+
+
+def _atomic_write(path, text):
+    path = Path(path)
+    path.parent.mkdir(parents=True, exist_ok=True)
+    temporary = None
+    try:
+        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=str(path.parent), prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
+            temporary = Path(handle.name)
+            handle.write(text)
+            handle.flush()
+            os.fsync(handle.fileno())
+        os.replace(str(temporary), str(path))
+    finally:
+        if temporary is not None and temporary.exists():
+            temporary.unlink()
+
+
+def write_outputs(details, summary, details_path, summary_path, input_path=None):
+    details_path, summary_path = Path(details_path), Path(summary_path)
+    paths = [details_path.resolve(), summary_path.resolve()]
+    if paths[0] == paths[1] or (input_path is not None and Path(input_path).resolve() in paths):
+        raise ValueError("Evaluation details, summary, and input must use distinct paths")
+    detail_text = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in details)
+    summary_text = json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
+    # The summary is the final commit marker. Both files carry evaluation_id so
+    # a crash between replacements is detectable; this is not a two-file transaction.
+    _atomic_write(details_path, detail_text)
+    _atomic_write(summary_path, summary_text)
+
+
+def read_evaluation_records(path, helpers=None):
+    """Preserve canonical JSONL IDs, and accept original upstream parquet files.
+
+The upstream generator did not add an id column. For that legacy format only,
+synthetic IDs mean positions in this result file, not original dataset IDs.
+Generation checkpoint import must remain stricter about identity.
+"""
+    helpers = helpers or _helpers()
+    if Path(path).suffix.lower() != ".parquet":
+        return helpers.read_results(path), "file"
+    import pandas as pd
+
+    records = helpers.to_jsonable(pd.read_parquet(path).to_dict(orient="records"))
+    has_ids = ["id" in row for row in records]
+    if any(has_ids) and not all(has_ids):
+        raise ValueError("Parquet rows must either all contain id or all omit it")
+    if records and not any(has_ids):
+        warnings.warn(
+            "Legacy parquet has no id column; assigning result-row positions. "
+            "These IDs do not establish original dataset identity.",
+            RuntimeWarning,
+        )
+        return [dict(row, id=position) for position, row in enumerate(records)], "result_row_position"
+    return records, "file"
+
+
+def run(config):
+    from verl.utils.fs import copy_to_local
+
+    helpers = _helpers()
+    data = _get(config, "data")
+    input_path = str(_get(data, "path"))
+    if not input_path or input_path == "None":
+        raise ValueError("data.path is required")
+    if _get(data, "selection") is not None:
```

**verl/trainer/main_eval.py 差异（续）（原文件 1003—1034 行）**

这是 unified diff：diff/---/+++ 指明目标，@@ 标记旧、新行范围；- 开头删除，+ 开头新增，空格开头保留上下文。把 Ray 平均候选评估替换为单响应已完成记录的串行评分，增加结构与有限分数检查、reward 配置兼容、摘要/详情和原子写出；完整目标代码在历史 main_eval.py 章。

```diff
+        raise ValueError("Evaluation scores all completed records in data.path; select samples during generation")
+    local_path = copy_to_local(input_path, use_shm=_get(data, "use_shm", False))
+    records, id_source = read_evaluation_records(local_path, helpers)
+    # JSONL uses the adapted canonical schema. Parquet retains the original
+    # evaluator's configurable column names.
+    response_key = _get(data, "response_key", "responses")
+    reward_fn, scorer = load_reward_function(config)
+    details, summary = evaluate_records(
+        records,
+        reward_fn,
+        scorer=scorer,
+        response_key=response_key,
+        data_source_key=_get(data, "data_source_key", "data_source"),
+        reward_model_key=_get(data, "reward_model_key", "reward_model"),
+        to_jsonable=helpers.to_jsonable,
+    )
+    details_path = _get(data, "details_path") or str(local_path) + ".eval.details.jsonl"
+    summary_path = _get(data, "summary_path") or str(local_path) + ".eval.summary.json"
+    summary.update({"input_path": input_path, "id_source": id_source, "details_path": str(Path(details_path).resolve()), "summary_path": str(Path(summary_path).resolve())})
+    write_outputs(details, summary, details_path, summary_path, input_path=local_path)
+    print(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2))
+    return summary
+
+
+def main():
+    import hydra
+
+    configured_main = hydra.main(config_path=_helpers().resolve_config_dir(), config_name="evaluation", version_base=None)(run)
+    return configured_main()
 
 
 if __name__ == "__main__":
```

