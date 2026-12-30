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
The checkpoint is an append-only JSONL file. Each result has its original
dataset row position as id, the full dataset SHA256, original metadata, and
exactly one response. No model dependencies are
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
    """Assign positions in the full concatenated input, before any selection.

    Input id columns, if any, do not control generation/checkpoint identity.
    The source parquet files and passed-in rows are never modified.
    """
    return [dict(row, id=position) for position, row in enumerate(rows)]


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

    def __init__(self, path, dataset_sha256=None):
        import fcntl

        self.path = Path(path).expanduser().resolve()
        self.dataset_sha256 = dataset_sha256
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
            # Hash mismatch must not even repair/truncate the result file.
            if dataset_sha256 is not None:
                validate_dataset_sha256(self.records, dataset_sha256)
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


def validate_resume(records, by_id, model_path, sampling_params, prompt_key="prompt", *, dataset_sha256):
    validate_dataset_sha256(records, dataset_sha256)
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
        warnings.warn("Checkpoint dataset SHA256 matched, but generation metadata is absent; model identity unverified")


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
                              request_fn=None, *, dataset_sha256):
    """One in-flight sample. Persist each success BEFORE submitting the next."""
    if not server_addresses:
        raise ValueError("No generation servers are available")
    validate_dataset_sha256([], dataset_sha256)
    request_fn = submit_request if request_fn is None else request_fn
    for index, row in enumerate(rows):
        request = dict(sampling_params)
        request.update(model=str(model_path), messages=row[prompt_key], n=1, stream=False)
        response = await request_fn(server_addresses[index % len(server_addresses)], **request)
        record = dict(row)
        record["dataset_sha256"] = dataset_sha256
        record["responses"] = [response]
        record["_generation"] = {
            "upstream_commit": UPSTREAM_COMMIT,
            "input_sha256": input_digest(row),
            "model_path": str(model_path),
            "sampling": sampling_params,
        }
        checkpoint.append(record)
        print(f"saved id={row['id']} ({index + 1}/{len(rows)} pending samples)", flush=True)


def prepare_checkpoint(rows, checkpoint, selection, resume_records, model_path, sampling_params, prompt_key="prompt",
                       *, dataset_sha256):
    """Validate first, import prior results, then select pending original rows."""
    by_id = validate_dataset(rows, prompt_key)
    parse_selection(selection, len(rows))
    _unique_results(resume_records)
    validate_resume(checkpoint.records, by_id, model_path, sampling_params, prompt_key, dataset_sha256=dataset_sha256)
    validate_resume(resume_records, by_id, model_path, sampling_params, prompt_key, dataset_sha256=dataset_sha256)
    existing = {record["id"]: record for record in checkpoint.records}
    for record in resume_records:
        if record["id"] in existing and record["responses"] != existing[record["id"]]["responses"]:
            raise ValueError(f"Conflicting saved responses for id={record['id']}")
    for record in resume_records:
        if record["id"] not in checkpoint.ids:
            checkpoint.append(record)
    return select_pending(rows, selection, checkpoint.ids)


def run_generation(config):
    import pandas as pd
    from omegaconf import ListConfig

    files = config.data.train_files
    if not isinstance(files, (list, tuple, ListConfig)):
        files = [files]
    files = [Path(path).expanduser().resolve() for path in files]
    dataset_sha256 = dataset_fingerprint(files)
    frames = [pd.read_parquet(path) for path in files]
    rows = assign_sample_ids(to_jsonable(pd.concat(frames, ignore_index=True).to_dict(orient="records")))
    if dataset_fingerprint(files) != dataset_sha256:
        raise ValueError("Dataset files changed while being loaded; refusing to generate")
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
    # Validate imported results before creating/repairing the output file.
    validate_dataset_sha256(imported, dataset_sha256)
    print(f"dataset_sha256={dataset_sha256}", flush=True)
    with JsonlCheckpoint(output_path, dataset_sha256=dataset_sha256) as checkpoint:
        pending = prepare_checkpoint(
            rows, checkpoint, selection, imported, config.actor_rollout_ref.model.path,
            sampling_params, config.data.prompt_key, dataset_sha256=dataset_sha256,
        )
        selected = parse_selection(selection, len(rows))
        print(f"dataset={len(rows)}, selected={len(selected)}, already_done={len(selected) - len(pending)}, pending={len(pending)}")
        if not pending:
            print(f"Nothing to generate. Results: {output_path}", flush=True)
            return

        import ray

        # Preserve earlier calibration logs before any new server warmup.
        archive_topk_files("previous_capture")
        env_vars = {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN", "VLLM_USE_V1": "1"}
        ray.init(runtime_env={"env_vars": env_vars})

        async def generate_remaining():
            handles, addresses = await start_server(config)
            archive_topk_files("warmup")
            await generate_sequential(
                addresses, config.actor_rollout_ref.model.path, sampling_params, pending,
                checkpoint, config.data.prompt_key, dataset_sha256=dataset_sha256,
            )
            # Keep actor handles alive until every request has completed.
            return handles

        try:
            asyncio.run(generate_remaining())
        finally:
            ray.shutdown()
    print(f"Generation complete. Results: {output_path}", flush=True)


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
