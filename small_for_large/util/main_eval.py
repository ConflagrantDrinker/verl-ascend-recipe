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
Run beside the native HTTP generation client in a verl scoring environment:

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


def _id_ranges(ids):
    """Represent validated sample IDs as sorted inclusive ranges."""
    ranges = []
    for sample_id in sorted(ids):
        if ranges and sample_id == ranges[-1][1] + 1:
            ranges[-1][1] = sample_id
        else:
            ranges.append([sample_id, sample_id])
    return ranges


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


def declared_dataset_identity(records):
    """Check result declarations without claiming to have read source files.

Legacy files wholly without dataset_sha256 remain available for evaluation
only. A partially populated, malformed or conflicting declaration is an error.
"""
    if not records:
        return None, "no_completed_results"
    has_hash = ["dataset_sha256" in row for row in records]
    if not any(has_hash):
        warnings.warn(
            "Legacy results have no dataset_sha256; dataset identity is unverified. "
            "Evaluation only: these results cannot be used for generation resume.",
            RuntimeWarning,
        )
        return None, "unverified"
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
    return next(iter(hashes)), "consistent_declared_sha256"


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
                "dataset_sha256": row.get("dataset_sha256"),
                "data_source": source,
                "response": response,
                "ground_truth": ground_truth,
                "score": score,
                "reward_result": result,
                "_generation": row.get("_generation"),
                "routed_experts_artifact": row.get("routed_experts_artifact"),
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
        "ids": _id_ranges(row["id"] for row in records),
        "dataset_sha256": dataset_sha256,
        "dataset_identity_status": dataset_identity_status,
        "dataset_sha256_verified_against_input_files": False,
        "routed_experts_references": sum(isinstance(row.get("routed_experts_artifact"), dict) for row in records),
        "routed_experts_verified_by_evaluator": False,
        "input_records_sha256": hashlib.sha256(record_bytes).hexdigest(),
        "scorer": scorer or {"kind": "injected"},
        "execution": "serial; no Ray initialized by this script",
        "accuracy_definition": "Mean of binary reward scores over evaluated records; null for nonbinary scores",
        **_statistics(scores),
        "by_data_source": {source: _statistics(values) for source, values in sorted(by_source.items())},
        "metrics": {"test_score/" + source: _statistics(values)["score_mean"] for source, values in sorted(by_source.items())},
    }
    return details, summary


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


def main():
    import hydra

    configured_main = hydra.main(config_path=_helpers().resolve_config_dir(), config_name="evaluation", version_base=None)(run)
    return configured_main()


if __name__ == "__main__":
    main()
