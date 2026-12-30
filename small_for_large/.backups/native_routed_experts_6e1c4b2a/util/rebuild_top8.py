#!/usr/bin/env python3
"""Recover pooled expert frequencies and rebuild a pruned DeepSeek V4 checkpoint."""

import argparse
import collections
import concurrent.futures
import datetime
import gc
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path


LOG_RE = re.compile(r"layer_(\d+)_(\d+)\.txt\Z")
EXPERT_RE = re.compile(
    r"(?P<prefix>.*layers\.(?P<layer>\d+)\.ffn\.experts\.)"
    r"(?P<expert>\d+)(?P<suffix>\.(?:w1|w2|w3)\.weight)\Z"
)
MTP_EXPERT_RE = re.compile(r"mtp\.\d+\.ffn\.experts\.\d+\.(?:w1|w2|w3)\.weight\Z")
BAD_BYTES_RE = re.compile(rb"[^0-9, \t\r\n]")
SPLIT_NUMBER_RE = re.compile(rb"[0-9][ \t\r]+[0-9]")
BLANK_ROWS_RE = re.compile(rb"\n+")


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


def discover_logs(directory, layers, ranks):
    result = {layer: {} for layer in range(layers)}
    files = sorted(Path(directory).glob("layer_*.txt"))
    require(files, "No layer_*.txt calibration logs found")
    for path in files:
        match = LOG_RE.fullmatch(path.name)
        require(match is not None, f"Malformed calibration log name: {path.name}")
        layer, rank = map(int, match.groups())
        require(layer in result, f"Unexpected layer {layer}: {path}")
        require(0 <= rank < ranks, f"Unexpected rank {rank}: {path}")
        require(rank not in result[layer], f"Duplicate layer/rank: {path}")
        result[layer][rank] = path
    expected = set(range(ranks))
    for layer, rank_files in result.items():
        require(set(rank_files) == expected,
                f"Layer {layer}: missing ranks {sorted(expected - set(rank_files))}")
    return result


def count_log(path, experts):
    import numpy as np

    counts = np.zeros(experts, dtype=np.int64)
    digest = hashlib.sha256()
    nbytes = 0
    before = path.stat()
    with path.open("rb") as handle:
        pending = b""
        while True:
            block = handle.read(8 * 1024 * 1024)
            if block:
                digest.update(block)
                nbytes += len(block)
                pending += block
                boundary = pending.rfind(b"\n")
                if boundary < 0:
                    continue
                batch, pending = pending[:boundary + 1], pending[boundary + 1:]
            elif pending:
                batch, pending = pending, b""
            else:
                break
            require(BAD_BYTES_RE.search(batch) is None,
                    f"Invalid nonnumeric bytes in calibration log: {path}")
            require(SPLIT_NUMBER_RE.search(batch) is None,
                    f"Whitespace splits an integer in calibration log: {path}")
            compact = batch.translate(None, b" \t\r")
            compact = BLANK_ROWS_RE.sub(b"\n", compact).strip(b"\n")
            compact = compact.replace(b",\n", b"\n").replace(b"\n", b",")
            if not compact:
                continue
            if compact.endswith(b","):
                compact = compact[:-1]
            require(compact and not compact.startswith(b",") and b",," not in compact,
                    f"Empty expert-id field in calibration log: {path}")
            values = np.fromstring(compact, dtype=np.int64, sep=",")
            require(values.size == compact.count(b",") + 1,
                    f"Incomplete integer parse in calibration log: {path}")
            require(values.size and values.min() >= 0 and values.max() < experts,
                    f"Expert ID outside 0..{experts - 1}: {path}")
            counts += np.bincount(values, minlength=experts)
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            f"Calibration log changed during reading: {path}")
    require(nbytes == before.st_size, f"Incomplete calibration read: {path}")
    require(int(counts.sum()) > 0, f"Empty calibration log: {path}")
    return counts, {
        "path": str(path), "bytes": nbytes, "sha256": digest.hexdigest(),
        "mtime_ns": before.st_mtime_ns, "expert_observations": int(counts.sum()),
    }


def count_layer(task):
    import numpy as np

    layer, ranked_files, experts = task
    counts = np.zeros(experts, dtype=np.int64)
    provenance = []
    for rank, filename in ranked_files:
        file_counts, record = count_log(Path(filename), experts)
        counts += file_counts
        record["rank"] = rank
        provenance.append(record)
    return layer, counts.tolist(), provenance


def choose_experts(counts, top_k):
    require(0 < top_k <= len(counts), "Invalid top-k")
    ranking = sorted(range(len(counts)), key=lambda expert: (-counts[expert], expert))
    return sorted(ranking[:top_k]), ranking


def make_plan(weight_map, selections, layers, experts, hash_layers):
    by_shard = collections.defaultdict(list)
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
            require(".ffn.experts." not in key or MTP_EXPERT_RE.fullmatch(key) is not None,
                    f"Unsupported expert tensor: {key}")
    for layer, missing in expected_experts.items():
        require(not missing, f"Layer {layer} is missing {len(missing)} expert tensors")
        gate_prefix = prefixes[layer].rsplit(".experts.", 1)[0] + ".gate."
        for suffix in (("weight",) if layer < hash_layers else ("weight", "bias")):
            gate_key = gate_prefix + suffix
            require(gate_key in weight_map, f"Missing gate tensor: {gate_key}")
            gate_rows[gate_key] = None if layer < hash_layers else selections[layer]
        if layer < hash_layers:
            require(gate_prefix + "tid2eid" in weight_map,
                    f"Missing hash routing table: {gate_prefix}tid2eid")

    for key, shard in weight_map.items():
        shard_path = Path(shard)
        require(not shard_path.is_absolute() and ".." not in shard_path.parts,
                f"Unsafe shard path: {shard}")
        match = EXPERT_RE.fullmatch(key)
        new_key = key
        if match:
            layer, expert = int(match["layer"]), int(match["expert"])
            selected = selections[layer]
            if expert not in selected:
                continue
            new_key = match["prefix"] + str(selected.index(expert)) + match["suffix"]
        require(new_key not in output_keys, f"Duplicate output tensor: {new_key}")
        output_keys.add(new_key)
        by_shard[shard].append((key, new_key, gate_rows.get(key)))
    removed = sum((experts - len(selections[layer])) * 3 for layer in range(layers))
    require(len(output_keys) == len(weight_map) - removed, "Incorrect output tensor count")
    return dict(by_shard), output_keys, set(gate_rows)


def copy_assets(source, output):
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


def rebuild(args):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    source, logs, output = [Path(p).resolve() for p in (args.model, args.logs, args.output)]
    require(source.is_dir(), f"Missing model directory: {source}")
    require(logs.is_dir(), f"Missing calibration directory: {logs}")
    require(output != source and source not in output.parents,
            "Output directory must be outside the source checkpoint")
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
    require(config["num_experts_per_tok"] <= args.top_k <= experts,
            "top-k must retain at least num_experts_per_tok experts")
    weight_map = index["weight_map"]
    rank_files = discover_logs(logs, layers, args.ranks)
    records = {}
    tasks = [(layer, [(rank, str(path)) for rank, path in sorted(files.items())], experts)
             for layer, files in sorted(rank_files.items())]
    print(f"Pooling {layers * args.ranks} logs with {args.workers} workers", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(count_layer, task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            layer, counts, provenance = future.result()
            selected, ranking = choose_experts(counts, args.top_k)
            require(layer < hash_layers or sum(count > 0 for count in counts) >= args.top_k,
                    f"Layer {layer} observed fewer than {args.top_k} distinct experts")
            records[layer] = {
                "counts_by_original_expert_id": counts,
                "expert_observations": sum(counts),
                "pooled_top_k_original_expert_ids": selected,
                "frequency_ranking_original_expert_ids": ranking,
                "retained_original_expert_ids": list(range(experts)) if layer < hash_layers else selected,
                "hash_layer_unchanged": layer < hash_layers,
                "calibration_files": provenance,
            }
            print(f"Layer {layer:02d}: observations={sum(counts)}, pooled_top_k={selected}", flush=True)
    require(set(records) == set(range(layers)), "Incomplete layer frequency coverage")
    selections = {layer: records[layer]["retained_original_expert_ids"] for layer in range(layers)}
    plan, expected_keys, gate_keys = make_plan(weight_map, selections, layers, experts, hash_layers)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1, "status": "building", "created_utc": utc_now(),
        "source_model": str(source), "output_model": str(output),
        "source_config_sha256": file_hash(config_path),
        "source_index_sha256": file_hash(index_path),
        "calibration_directory": str(logs), "calibration_ranks": args.ranks,
        "selection_rule": "Pool every recorded ID from all ranks per layer; sort by decreasing count, then increasing expert ID; retain top-k; remap retained IDs in increasing original-ID order.",
        "padding_policy": "No expert IDs or observations removed; logged zero IDs are counted as expert zero.",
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
        with safe_open(str(source / shard), framework="pt", device="cpu") as reader:
            shard_keys = set(reader.keys())
            for old_key, new_key, rows in entries:
                require(old_key in shard_keys, f"Indexed tensor missing from shard {shard}: {old_key}")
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
                    tensor = tensor.index_select(0, torch.tensor(rows, dtype=torch.long)).contiguous()
                tensors[new_key] = tensor
                output_map[new_key] = shard
                total_size += tensor.numel() * tensor.element_size()
            shard_metadata = reader.metadata()
            save_file(tensors, str(destination), metadata=shard_metadata)
        tensor_count = len(tensors)
        del tensor
        tensors.clear()
        gc.collect()
        manifest["written_shards"].append({
            "file": shard, "tensors": tensor_count, "bytes": destination.stat().st_size,
        })
        write_json(manifest_path, manifest)
        print(f"Wrote shard {shard_number}/{len(plan)}: {shard} ({tensor_count} tensors)", flush=True)
    require(set(output_map) == expected_keys, "Written tensor keys differ from pruning plan")
    config["n_routed_experts"] = args.top_k
    config["num_experts_per_layer"] = [len(selections[layer]) for layer in range(layers)]
    copy_assets(source, output)
    write_json(output / "config.json", config)
    metadata = dict(index.get("metadata") or {})
    metadata["total_size"] = total_size
    write_json(output / "model.safetensors.index.json", {
        "metadata": metadata, "weight_map": dict(sorted(output_map.items())),
    })
    manifest.update(status="complete", completed_utc=utc_now(),
                    tensor_count=len(output_map), total_tensor_bytes=total_size,
                    num_experts_per_layer=config["num_experts_per_layer"])
    write_json(manifest_path, manifest)
    print(json.dumps({"status": "complete", "output": str(output),
                      "tensor_count": len(output_map), "total_tensor_bytes": total_size}, indent=2), flush=True)


def self_test():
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
    assert remaps["model.layers.1.ffn.gate.bias"][1] == [1, 3]
    assert remaps["mtp.0.ffn.experts.0.w1.weight"] == ("mtp.0.ffn.experts.0.w1.weight", None)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "layer_0_0.txt"
        path.write_bytes(b"0,255,2,\n2, 0\n")
        counts, provenance = count_log(path, 256)
        assert counts[0] == 2 and counts[2] == 2 and counts[255] == 1
        assert provenance["expert_observations"] == 5
        assert discover_logs(root, 1, 1)[0][0] == path
        for bad in (b"1,,2", b"1 2", b"256", b"1x", b","):
            path.write_bytes(bad)
            try:
                count_log(path, 256)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Invalid log was accepted: {bad!r}")
        try:
            discover_logs(root, 2, 1)
        except ValueError:
            pass
        else:
            raise AssertionError("Missing layer accepted")
        (root / "layer_bad.txt").write_bytes(b"0")
        try:
            discover_logs(root, 1, 1)
        except ValueError:
            pass
        else:
            raise AssertionError("Malformed log name accepted")
    print("Self-test passed: pooled selection, tie order, remapping, unchanged hash layers, exact counts, malformed logs, and layer coverage.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/share/DeepSeek-V4-Flash-Bf16")
    parser.add_argument("--logs", default="/mnt/share/m00955517/project/scripts/logs/topk_ids_by_layer")
    parser.add_argument("--output")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--layers", type=int, default=43)
    parser.add_argument("--ranks", type=int, default=16)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--hash-layers", type=int, default=3)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        require(args.output, "--output is required")
        require(args.workers > 0 and args.ranks > 0, "workers and ranks must be positive")
        rebuild(args)


if __name__ == "__main__":
    main()
