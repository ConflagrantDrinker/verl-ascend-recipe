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

from tqdm import tqdm

UPSTREAM_COMMIT = "769b3e600203af5257caad7b7cdb4588b75e4e2e"
ARTIFACT_SCHEMA = "vllm-http-routed-experts-v1"


class LocalVllmService:
    """Own one local vLLM process group, including startup and failure cleanup.

    This Linux/Ascend lifecycle never attaches to an occupied port and never
    sends signals to processes outside the session created by this object.
    """

    def __init__(self, args, model_path, *, stop_timeout=30.0):
        self.args = args
        self.model_path = str(model_path)
        self.port = getattr(args, "server_port", 8000)
        self.url = f"http://127.0.0.1:{self.port}"
        self.start_timeout = getattr(args, "server_start_timeout", 1800)
        self.stop_timeout = stop_timeout
        explicit_log = getattr(args, "server_log", None)
        output = Path(args.output).expanduser().resolve()
        self.log_path = Path(explicit_log).expanduser().resolve() if explicit_log else output.with_name(
            f"{output.stem}.vllm.{time.strftime('%Y%m%d_%H%M%S')}.{time.time_ns()}.log"
        )
        self.process = None
        self.log_file = None
        self.previous_handlers = {}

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
        if pp != 1 or sizes["npu-count"] != tp * dp * pp:
            raise ValueError("Require pipeline-parallel-size=1 and npu-count=TP*DP*PP")
        visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
        if visible is not None:
            devices = [value.strip() for value in visible.split(",")]
            if (not all(value.isdecimal() for value in devices)
                    or len(set(map(int, devices))) != len(devices)
                    or len(devices) != sizes["npu-count"]):
                raise ValueError("ASCEND_RT_VISIBLE_DEVICES must list npu-count distinct nonnegative device IDs")
        if isinstance(self.port, bool) or not isinstance(self.port, int) or not 1 <= self.port <= 65535:
            raise ValueError("server-port must be in [1, 65535]")
        memory = getattr(self.args, "gpu_memory_utilization", 0.8)
        if not 0 < memory <= 1 or not 0 < self.start_timeout < float("inf"):
            raise ValueError("gpu-memory-utilization must be in (0, 1] and server-start-timeout must be finite and positive")
        # Reject a foreign listener before inspecting or launching vLLM. The
        # port is never used as a process-ownership identifier during cleanup.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            # A previous owned HTTP service may leave connections in TIME_WAIT;
            # an active listener still prevents this bind on Linux.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", self.port))
            except OSError as exc:
                raise RuntimeError(f"Cannot bind {self.url}; refusing to attach to an existing service") from exc

    def _command(self):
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
            if not match or tuple(map(int, match.groups())) != (0, 30, 0):
                raise RuntimeError(
                    f"Require {distribution} in the 0.30.0 distribution series; found {version}. "
                    "Use the prepared 130-image environment for this workflow"
                )
        # Distribution metadata identifies a release series, not a source
        # commit or correct row/token restoration in a parallel layout.
        result = subprocess.run(
            [executable, "serve", "--help=all"], stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=60, check=True,
        )
        # Prefix caching is a workflow choice, not a vLLM 0.30 requirement.
        flags = ["--enable-prefix-caching"]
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
                "Capture limitation: 0.30 includes the official capture patch but not all later "
                "Ascend row-restorer fixes; response validation does not prove token alignment.", flush=True,
            )
        command = [
            executable, "serve", self.model_path,
            "--host", "127.0.0.1", "--port", str(self.port),
            "--served-model-name", self.args.served_model_name,
            "--tensor-parallel-size", str(getattr(self.args, "tensor_parallel_size", 2)),
            "--data-parallel-size", str(getattr(self.args, "data_parallel_size", 8)),
            "--pipeline-parallel-size", str(getattr(self.args, "pipeline_parallel_size", 1)),
            "--enable-expert-parallel", "--dtype", "bfloat16",
            "--load-format", "safetensors", "--trust-remote-code",
            "--enforce-eager", "--enable-prefix-caching",
            "--max-model-len", str(getattr(self.args, "max_model_len", 1024)),
            "--max-num-batched-tokens", str(getattr(self.args, "max_num_batched_tokens", 1024)),
            "--max-num-seqs", str(getattr(self.args, "max_num_seqs", 48)),
            "--gpu-memory-utilization", str(getattr(self.args, "gpu_memory_utilization", 0.8)),
            "--seed", str(self.args.seed),
        ]
        if self.args.capture_routed_experts:
            command.append("--enable-return-routed-experts")
        return command

    @staticmethod
    def _handle_signal(signum, _frame):
        # Raising unwinds both generation and startup into the owned cleanup.
        raise SystemExit(128 + signum)

    def _wait_ready(self):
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
                print(f"vLLM ready at {self.url} (owned process group {self.process.pid})", flush=True)
                return
            time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))

    def _group_alive(self):
        if self.process is None:
            return False
        self.process.poll()  # Reap an exited leader before checking its group.
        try:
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
                    os.killpg(self.process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + self.stop_timeout
                while self._group_alive() and time.monotonic() < deadline:
                    time.sleep(0.1)
                if self._group_alive():
                    try:
                        os.killpg(self.process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            self.process.wait()
        finally:
            self.process = None

    def _cleanup(self):
        # A second Ctrl-C/TERM must not interrupt process-group cleanup.
        for signum in self.previous_handlers:
            signal.signal(signum, signal.SIG_IGN)
        try:
            self.stop()
        finally:
            if self.log_file is not None:
                self.log_file.close()
                self.log_file = None
            for signum, handler in self.previous_handlers.items():
                signal.signal(signum, handler)
            self.previous_handlers.clear()

    def __enter__(self):
        self._validate()
        command = self._command()
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_file = self.log_path.open("ab")
            for signum in (signal.SIGINT, signal.SIGTERM):
                self.previous_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, self._handle_signal)
            print(f"Starting: {shlex.join(command)}\nServer log: {self.log_path}", flush=True)
            self.process = subprocess.Popen(
                command, stdout=self.log_file, stderr=subprocess.STDOUT, start_new_session=True,
            )
            self._wait_ready()
            return self.url
        except BaseException:
            self._cleanup()
            raise

    def __exit__(self, *_):
        self._cleanup()


@contextmanager
def generation_server(args, model_path):
    """Start and clean up the local vLLM service used for generation."""
    with LocalVllmService(args, model_path) as server_url:
        yield server_url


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
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
                size += len(block)
        signatures.append({"sha256": digest.hexdigest(), "size_bytes": size})
    if not signatures:
        raise ValueError("At least one dataset file is required")
    if len(signatures) == 1:
        return signatures[0]["sha256"]
    manifest = {"schema": "verl-input-files-v1", "files": signatures}
    canonical = json.dumps(manifest, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def assign_sample_ids(rows):
    """Reuse GSM8K extra_info.index, validating the full input before selection.

    Selection uses Python row positions; checkpoint identity uses this index.
    Missing, invalid, or duplicate indices fail closed.
    The source parquet files and passed-in rows are never modified.
    """
    assigned, positions_by_id = [], {}
    for position, row in enumerate(rows):
        extra_info = row.get("extra_info")
        if not isinstance(extra_info, Mapping) or "index" not in extra_info:
            raise ValueError(f"Input row {position}: missing GSM8K extra_info.index")
        try:
            sample_id = _sample_id(extra_info["index"])
        except ValueError as error:
            raise ValueError(f"Input row {position}: invalid extra_info.index: {error}") from error
        if sample_id in positions_by_id:
            raise ValueError(
                f"Duplicate extra_info.index={sample_id} at input rows "
                f"{positions_by_id[sample_id]} and {position}; "
                "use one split or globally unique preprocessing indices"
            )
        positions_by_id[sample_id] = position
        assigned.append(dict(row, id=sample_id))
    return assigned


def validate_dataset_sha256(records, expected):
    """Fail closed before resume if any completed result has a different hash."""
    if not isinstance(expected, str) or len(expected) != 64 or any(
        char not in "0123456789abcdef" for char in expected
    ):
        raise ValueError("Current dataset_sha256 must be a 64-character lowercase hex SHA256")
    for record in records:
        saved = record.get("dataset_sha256")
        if not isinstance(saved, str) or len(saved) != 64 or any(
            char not in "0123456789abcdef" for char in saved
        ):
            raise ValueError(
                f"id={record.get('id')}: checkpoint has no valid dataset_sha256; refusing to resume"
            )
        if saved != expected:
            raise ValueError(
                f"id={record.get('id')}: dataset SHA256 mismatch: current={expected}, checkpoint={saved}; "
                "refusing to resume"
            )


def _sample_id(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Sample id must be a nonnegative integer, got {value!r}")
    return value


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
                fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another writer is using {self.path}") from exc
            self.file.seek(0)
            raw = self.file.read()
            self.records, valid_bytes, tail = _decode_jsonl(raw)
            # Hash mismatch must not even repair/truncate the result file.
            if dataset_sha256 is not None:
                validate_dataset_sha256(self.records, dataset_sha256)
            # In collection mode, reject missing/corrupt routing artifacts
            # before repairing even an incomplete JSONL tail.
            if records_validator is not None:
                records_validator(self.records)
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
        if self.dataset_sha256 is not None:
            validate_dataset_sha256([record], self.dataset_sha256)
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


def normalize_sampling_params(sampling_params):
    """Send and persist an explicit thinking mode, including for helper callers."""
    result = dict(sampling_params)
    template_kwargs = dict(result.get("chat_template_kwargs", {}))
    alias = template_kwargs.pop("thinking", None)
    if alias is not None and not isinstance(alias, bool):
        raise ValueError("chat_template_kwargs.thinking must be a boolean")
    template_kwargs.setdefault("enable_thinking", alias if alias is not None else False)
    if not isinstance(template_kwargs["enable_thinking"], bool):
        raise ValueError("chat_template_kwargs.enable_thinking must be a boolean")
    if alias is not None and alias != template_kwargs["enable_thinking"]:
        raise ValueError("Conflicting thinking and enable_thinking values")
    result["chat_template_kwargs"] = template_kwargs
    return result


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
        if require_explicit_thinking and (not isinstance(saved_template, dict)
                or not isinstance(saved_template.get("enable_thinking"), bool)):
            raise ValueError(
                f"id={sample_id}: checkpoint has no explicit thinking mode; "
                "use a new output path and keep the old results unchanged"
            )
        if (require_explicit_thinking
                and saved_template["enable_thinking"] != sampling_params["chat_template_kwargs"]["enable_thinking"]):
            raise ValueError(
                f"id={sample_id}: thinking mode differs from the checkpoint; use a new output path"
            )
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
        warnings.warn("Checkpoint dataset SHA256 matched, but generation metadata is absent; model identity unverified")


def select_pending(rows, selection, completed_ids):
    return [rows[position] for position in parse_selection(selection, len(rows))
            if rows[position]["id"] not in completed_ids]


def response_text(response):
    """Validate the single non-streaming choice without discarding raw data."""
    if not isinstance(response, dict):
        raise ValueError("The HTTP response must be a JSON object")
    choices = response.get("choices", [])
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("Expected exactly one response choice")
    if not isinstance(choices[0], dict):
        raise ValueError("The response choice must be an object")
    message = choices[0].get("message", {})
    content = message.get("content") if isinstance(message, dict) else None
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
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"usage.{key} must be a positive integer")
        values.append(value)
    return tuple(values)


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
        routes = np.load(stream, allow_pickle=False)
    except Exception as exc:
        raise ValueError("routed_experts is not a valid base64, non-pickled NPY array") from exc
    if not isinstance(routes, np.ndarray) or not np.issubdtype(routes.dtype, np.integer):
        raise ValueError("routed_experts must be an integer NPY array")
    if stream.tell() != len(payload):
        raise ValueError("Unexpected trailing data after routed_experts NPY array")
    expected = (prompt_tokens + completion_tokens - 1, layers, experts_per_token)
    if routes.shape != expected:
        raise ValueError(f"routed_experts shape {routes.shape} differs from expected {expected}")
    if routes.size == 0 or int(routes.min()) < 0 or int(routes.max()) >= experts:
        raise ValueError(f"routed_experts IDs must be in [0, {experts})")
    if not 0 <= hash_layers <= layers:
        raise ValueError("hash_layers must be in [0, layers]")
    if layers > hash_layers and experts_per_token > 1:
        sorted_learned = np.sort(routes[:, hash_layers:, :], axis=-1)
        if bool(np.any(sorted_learned[..., 1:] == sorted_learned[..., :-1])):
            raise ValueError("Learned-layer top-k contains repeated expert IDs; routing capture may be incomplete")
    return routes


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
    encoded = gzip.compress(_json(payload).encode("utf-8"), mtime=0)
    digest = hashlib.sha256(encoded).hexdigest()
    directory = Path(directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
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
            os.link(temporary, destination)
        except FileExistsError:
            if destination.is_symlink() or destination.read_bytes() != encoded:
                raise ValueError(f"Existing artifact differs from its content-addressed name: {destination}")
        _fsync_directory(directory)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "schema": ARTIFACT_SCHEMA,
        "path": str(destination),
        "sha256": digest,
        "shape": list(routes.shape),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "routed_experts_prompt_start": 0,
    }


def validate_routed_artifact(record, *, layers=43, experts=256, experts_per_token=6, hash_layers=3):
    """Return routes only after verifying committed identity, bytes and shape."""
    validate_result(record)
    validate_dataset_sha256([record], record.get("dataset_sha256"))
    reference = record.get("routed_experts_artifact")
    if not isinstance(reference, dict) or reference.get("schema") != ARTIFACT_SCHEMA:
        raise ValueError(f"id={record['id']}: missing native routed-expert artifact; old text-log results cannot resume collection")
    filename = reference.get("path")
    if not isinstance(filename, str) or not Path(filename).is_absolute():
        raise ValueError(f"id={record['id']}: routing artifact path must be absolute")
    path = Path(filename)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"id={record['id']}: routing artifact is missing or is not a regular file: {path}")
    raw = path.read_bytes()
    digest = reference.get("sha256")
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
    if _sample_id(payload.get("id")) != record["id"] or payload.get("dataset_sha256") != record.get("dataset_sha256"):
        raise ValueError(f"id={record['id']}: routing artifact sample/dataset identity mismatch")
    response = payload.get("response")
    routes = decode_routed_experts(
        response, layers=layers, experts=experts, experts_per_token=experts_per_token, hash_layers=hash_layers
    )
    prompt_tokens, completion_tokens = _usage_tokens(response)
    if (reference.get("shape") != list(routes.shape)
            or reference.get("prompt_tokens") != prompt_tokens
            or reference.get("completion_tokens") != completion_tokens):
        raise ValueError(f"id={record['id']}: routing artifact shape/usage differs from checkpoint")
    if response_text(response) != record["responses"][0]:
        raise ValueError(f"id={record['id']}: routing artifact answer differs from checkpoint")
    return routes


async def submit_request(server_address, *, session=None, **request):
    if session is None:
        import aiohttp

        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as owned_session:
            return await submit_request(server_address, session=owned_session, **request)
    async with session.post(
        f"{server_address.rstrip('/')}/v1/chat/completions",
        headers={"Authorization": "Bearer " + os.environ.get("VLLM_API_KEY", "token-abc123")},
        json=request,
    ) as response:
        response.raise_for_status()
        result = await response.json()
    response_text(result)
    return result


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
    if (isinstance(request_concurrency, bool) or not isinstance(request_concurrency, int)
            or request_concurrency < 1):
        raise ValueError("request_concurrency must be a positive integer")
    if capture_routed_experts and routes_dir is None:
        raise ValueError("--routes-dir is required when collecting native routed experts")
    validate_dataset_sha256([], dataset_sha256)
    sampling_params = normalize_sampling_params(sampling_params)

    async with AsyncExitStack() as stack:
        if request_fn is None:
            import aiohttp

            session = await stack.enter_async_context(aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None),
                connector=aiohttp.TCPConnector(limit=request_concurrency),
            ))

            async def request_fn(address, **request):
                return await submit_request(address, session=session, **request)

        completed = asyncio.Queue(maxsize=request_concurrency)
        in_flight = set()
        remaining = iter(enumerate(rows))
        request_failed = False

        async def request_one(index, row):
            nonlocal request_failed
            request = dict(sampling_params)
            request.update(model=served_model_name, messages=row[prompt_key], n=1, stream=False)
            if capture_routed_experts:
                request["routed_experts_prompt_start"] = 0
            try:
                response = await request_fn(server_addresses[index % len(server_addresses)], **request)
                return row, response
            except BaseException:
                # A failed task may be queued behind earlier successes. Stop
                # submitting new work as soon as the request itself fails.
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
            task.add_done_callback(completed.put_nowait)

        with tqdm(total=len(rows), desc="Generating", unit="sample", dynamic_ncols=True) as progress:
            try:
                for _ in range(min(request_concurrency, len(rows))):
                    refill_one()
                while in_flight:
                    task = await completed.get()
                    in_flight.remove(task)
                    row, response = task.result()
                    progress.set_postfix(id=row["id"], in_flight=len(in_flight))
                    record = dict(row)
                    record["dataset_sha256"] = dataset_sha256
                    record["responses"] = [response_text(response)]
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
                        record["routed_experts_artifact"] = save_routed_artifact(
                            routes_dir, row["id"], dataset_sha256, response,
                            layers=layers, experts=experts, experts_per_token=experts_per_token,
                            hash_layers=hash_layers,
                        )
                    checkpoint.append(record)
                    # Advance/refill only after routing and JSONL are durable.
                    progress.update(1)
                    refill_one()
            finally:
                for task in in_flight:
                    task.cancel()
                if in_flight:
                    await asyncio.gather(*in_flight, return_exceptions=True)


# Preserve the historical helper imported by downstream scripts and tests.
# Its default remains one request; new callers should use generate_samples.
generate_sequential = generate_samples


def prepare_checkpoint(rows, checkpoint, selection, resume_records, model_path, sampling_params, prompt_key="prompt",
                       *, dataset_sha256, records_validator=None):
    """Validate first, import prior results, then select pending original rows."""
    by_id = validate_dataset(rows, prompt_key)
    parse_selection(selection, len(rows))
    _unique_results(resume_records)
    validate_resume(checkpoint.records, by_id, model_path, sampling_params, prompt_key, dataset_sha256=dataset_sha256)
    validate_resume(resume_records, by_id, model_path, sampling_params, prompt_key, dataset_sha256=dataset_sha256)
    if records_validator is not None:
        records_validator(checkpoint.records)
        records_validator(resume_records)
    existing = {record["id"]: record for record in checkpoint.records}
    for record in resume_records:
        if record["id"] in existing and record["responses"] != existing[record["id"]]["responses"]:
            raise ValueError(f"Conflicting saved responses for id={record['id']}")
        if (records_validator is not None and record["id"] in existing
                and record.get("routed_experts_artifact") != existing[record["id"]].get("routed_experts_artifact")):
            raise ValueError(f"Conflicting saved routing artifacts for id={record['id']}")
    for record in resume_records:
        if record["id"] not in checkpoint.ids:
            checkpoint.append(record)
    return select_pending(rows, selection, checkpoint.ids)


def run_generation(args):
    import pandas as pd

    files = [Path(path).expanduser().resolve() for path in args.dataset]
    dataset_sha256 = dataset_fingerprint(files)
    frames = [pd.read_parquet(path) for path in files]
    rows = assign_sample_ids(to_jsonable(pd.concat(frames, ignore_index=True).to_dict(orient="records")))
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
        "chat_template_kwargs": {"enable_thinking": args.enable_thinking},
    })
    model_path = str(Path(args.model).expanduser().resolve())

    def validate_records(records):
        validate_resume(
            records, by_id, model_path, sampling_params, args.prompt_key,
            dataset_sha256=dataset_sha256,
        )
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
                        or metadata.get("routing") != routing):
                    raise ValueError(f"id={record['id']}: checkpoint lacks matching native routing metadata")
                validate_routed_artifact(
                    record, layers=args.layers, experts=args.experts,
                    experts_per_token=args.experts_per_token, hash_layers=args.hash_layers,
                )

    imported = []
    if resume_path and Path(resume_path).expanduser().resolve() != output_path:
        imported = read_results(resume_path)
    # Validate every identity and artifact before creating or repairing output.
    validate_records(imported)
    existing = read_results(output_path) if output_path.exists() else []
    validate_records(existing)
    existing_by_id = {record["id"]: record for record in existing}
    for record in imported:
        previous = existing_by_id.get(record["id"])
        if previous is not None and (previous["responses"] != record["responses"] or (
                args.capture_routed_experts
                and previous.get("routed_experts_artifact") != record.get("routed_experts_artifact"))):
            raise ValueError(f"Conflicting imported checkpoint for id={record['id']}")
    print(f"dataset_sha256={dataset_sha256}", flush=True)
    print(f"chat_template_kwargs={_json(sampling_params['chat_template_kwargs'])}", flush=True)
    with JsonlCheckpoint(
        output_path, dataset_sha256=dataset_sha256, records_validator=validate_records
    ) as checkpoint:
        pending = prepare_checkpoint(
            rows, checkpoint, selection, imported, model_path,
            sampling_params, args.prompt_key, dataset_sha256=dataset_sha256,
            records_validator=validate_records,
        )
        selected = parse_selection(selection, len(rows))
        print(f"dataset={len(rows)}, selected={len(selected)}, already_done={len(selected) - len(pending)}, pending={len(pending)}")
        if not pending:
            print(f"Nothing to generate. Results: {output_path}", flush=True)
            return

        # No service is launched until dataset/checkpoint validation succeeds
        # and there is pending work.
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
    print(f"Generation complete. Results: {output_path}", flush=True)


def resolve_config_dir():
    """Locate the installed verl evaluator config; generation does not use it."""
    spec = importlib.util.find_spec("verl")
    if spec is None or spec.origin is None:
        raise RuntimeError("Use a verl environment to run main_eval.py")
    directory = Path(spec.origin).resolve().parent / "trainer" / "config"
    if not (directory / "evaluation.yaml").is_file():
        raise RuntimeError(f"Cannot find the installed verl evaluation config: {directory}")
    return str(directory)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument("--request-concurrency", type=int, default=1,
                        help="Maximum in-flight HTTP samples; >1 commits results in completion order")
    parser.add_argument("--output", required=True, help="Incrementally committed JSONL checkpoint")
    parser.add_argument("--selection", default="null", help="Python row-position list or slice; negative indices supported, null selects all")
    parser.add_argument("--resume-path", help="Import an existing checkpoint, including its absolute artifact references")
    parser.add_argument("--capture-routed-experts", action="store_true")
    parser.add_argument("--routes-dir", help="Immutable native HTTP response archive")
    thinking = parser.add_mutually_exclusive_group()
    thinking.add_argument("--disable-thinking", dest="enable_thinking", action="store_false",
                          help="Explicitly disable thinking in each chat request (default)")
    thinking.add_argument("--enable-thinking", dest="enable_thinking", action="store_true",
                          help="Enable thinking; cannot resume results generated with thinking disabled")
    parser.set_defaults(enable_thinking=False)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prompt-key", default="prompt")
    parser.add_argument("--layers", type=int, default=43)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--experts-per-token", type=int, default=6)
    parser.add_argument("--hash-layers", type=int, default=3)
    return parser


def cli():
    parser = build_parser()
    args = parser.parse_args()
    if args.capture_routed_experts and not args.routes_dir:
        parser.error("--routes-dir is required with --capture-routed-experts")
    if args.request_concurrency < 1:
        parser.error("--request-concurrency must be positive")
    if args.layers < 1 or args.experts < 1 or not 1 <= args.experts_per_token <= args.experts:
        parser.error("routing dimensions must be positive and experts-per-token <= experts")
    if not 0 <= args.hash_layers <= args.layers:
        parser.error("--hash-layers must be in [0, layers]")
    if args.max_tokens < 1 or not 0 <= args.temperature or not 0 < args.top_p <= 1:
        parser.error("max-tokens must be positive, temperature nonnegative, and top-p in (0, 1]")
    run_generation(args)


if __name__ == "__main__":
    cli()
