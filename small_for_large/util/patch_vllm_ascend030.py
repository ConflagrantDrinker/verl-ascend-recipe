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


ORIGINAL_SHA256 = "7fdfedc44a328fde9913b281cca36b13f70c6777b9762857ed5ff07626a842cd"
PATCHED_SHA256 = "5de2a1aa8fbc66fb788b54f075457110c806e6eab1ee99fb0ed7997c3aa6a328"
PATCH_PATH = Path(__file__).resolve().parents[1] / "patches" / "vllm_ascend030_heterogeneous_experts.patch"
HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def apply_diff(source, patch, *, reverse=False):
    """Apply this single-file unified diff using exact lines, without a shell."""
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
        start = (new_start if reverse else old_start) - 1
        require(cursor <= start <= len(original), "Patch hunk position is invalid")
        result.extend(original[cursor:start])
        cursor, consumed, produced = start, 0, 0
        index += 1
        while index < len(lines) and lines[index][:1] in (" ", "+", "-"):
            operation, value = lines[index][0], lines[index][1:]
            if reverse:
                operation = {"+": "-", "-": "+", " ": " "}[operation]
            if operation in (" ", "-"):
                require(cursor < len(original) and original[cursor] == value,
                        "Patch context does not match the pinned source")
                cursor += 1
                consumed += 1
            if operation in (" ", "+"):
                result.append(value)
                produced += 1
            index += 1
        require(consumed == (new_count if reverse else old_count)
                and produced == (old_count if reverse else new_count),
                "Patch hunk line counts are invalid")
        hunks += 1
    require(hunks > 0, "Compatibility patch contains no hunks")
    result.extend(original[cursor:])
    return "".join(result).encode("utf-8")


def original_source(source_path):
    """Return audited original bytes from either accepted installation state."""
    data = Path(source_path).read_bytes()
    actual = digest(data)
    if actual == ORIGINAL_SHA256:
        return data
    require(actual == PATCHED_SHA256,
            f"Unknown vllm-ascend model source SHA256: {actual}; refusing to modify it")
    original = apply_diff(data, PATCH_PATH.read_bytes(), reverse=True)
    require(digest(original) == ORIGINAL_SHA256, "Reverse patch SHA256 mismatch")
    return original


def validate_model(model, ep_size, pipeline_parallel_size=1):
    require(isinstance(ep_size, int) and not isinstance(ep_size, bool) and ep_size > 0,
            "--ep-size must be a positive integer")
    require(pipeline_parallel_size == 1, "Pruned runtime requires PP1")
    root = Path(model).expanduser().resolve()
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    top_k = config.get("n_routed_experts")
    require(isinstance(top_k, int) and not isinstance(top_k, bool) and 6 <= top_k <= 256,
            "Model n_routed_experts must be an integer between 6 and 256")
    require(config.get("num_hidden_layers") == 43 and config.get("num_hash_layers") == 3
            and config.get("num_experts_per_tok") == 6,
            "Only the audited DeepSeek-V4 43-layer, 3-hash-layer, top-6 layout is supported")
    counts = config.get("num_experts_per_layer")
    require(isinstance(counts, list)
            and all(isinstance(n, int) and not isinstance(n, bool) for n in counts)
            and counts == [256] * 3 + [top_k] * 40,
            "Model must retain 256 experts in hash layers and TopN in learned layers")
    require(all(count % ep_size == 0 for count in counts),
            f"Every layer's expert count must divide evenly across EP={ep_size}")
    require(not config.get("quantization_config"), "This compatibility path requires dequantized weights")
    return {"model": str(root), "ep_size": ep_size, "num_experts_per_layer": counts}


def discover_source():
    # Find only the top-level package: do not import its GPU-dependent model.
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
    compile(patched, str(source_path), "exec")
    report = {"source": str(source_path), "source_sha256": actual,
              "patched_sha256": PATCHED_SHA256,
              "scope": "CPU source compatibility only; NPU serving and task accuracy require separate validation"}
    if check or actual == PATCHED_SHA256:
        report["status"] = "already_patched" if actual == PATCHED_SHA256 else "ready_to_patch"
        return report
    backup = source_path.with_name(source_path.name + ".before_pruning_" + ORIGINAL_SHA256[:12] + ".bak")
    try:
        with backup.open("xb") as handle:
            handle.write(original)
            handle.flush()
            os.fsync(handle.fileno())
        shutil.copystat(source_path, backup)
    except FileExistsError:
        require(digest(backup.read_bytes()) == ORIGINAL_SHA256, "Existing backup is not the audited original")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=source_path.parent, prefix=source_path.name + ".pruning_",
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(patched)
            handle.flush()
            os.fsync(handle.fileno())
        shutil.copystat(source_path, temporary)
        require(digest(source_path.read_bytes()) == actual, "Model source changed during patch installation")
        temporary.replace(source_path)
    finally:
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
    parser.add_argument("--check", action="store_true", help="Validate both inputs without modifying source")
    args = parser.parse_args()
    model = validate_model(args.model, args.ep_size, args.pipeline_parallel_size)
    report = install(args.source or discover_source(), check=args.check)
    print(json.dumps({**report, **model}, ensure_ascii=False))


if __name__ == "__main__":
    main()
