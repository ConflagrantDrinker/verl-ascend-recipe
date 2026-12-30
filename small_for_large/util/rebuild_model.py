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


EXPERT_RE = re.compile(
    r"(?P<prefix>.*layers\.(?P<layer>\d+)\.ffn\.experts\.)"
    r"(?P<expert>\d+)(?P<suffix>\.(?:w1|w2|w3)\.weight)\Z"
)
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


def load_frequencies(path, layers, experts, hash_layers, experts_per_token, model_path=None):
    """Validate the native summary and its final publication manifest."""
    path = Path(path).expanduser().resolve()
    require(path.is_file(), f"Missing native expert frequencies: {path}")
    original_hash = file_hash(path)
    data = read_json(path)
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
    require(reference.get("sha256") == original_hash, "Frequency JSON SHA256 differs from its manifest")
    require(Path(reference.get("path", "")).expanduser().resolve() == path,
            "Frequency manifest references a different frequency file")
    for key, expected in (("num_hidden_layers", layers), ("original_experts", experts),
                          ("num_hash_layers", hash_layers), ("experts_per_token", experts_per_token),
                          ("moe_layer_ids", list(range(layers)))):
        require(data.get(key) == expected and manifest.get(key) == expected,
                f"Frequency dimensions do not match source model: {key}")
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
    sources = manifest.get("sources")
    require(isinstance(sources, list) and [item.get("id") for item in sources] == ids,
            "Frequency manifest does not identify each selected response artifact once")
    # Provenance must still refer to the exact immutable source bytes. A
    # standalone JSON edit cannot silently replace the collected responses.
    import pandas as pd
    from main_generation_server import (
        assign_sample_ids, dataset_fingerprint, parse_selection, read_results,
        to_jsonable, validate_dataset_sha256, validate_resume,
    )
    from merge_topk_logs import summarize_records
    dataset_path, results_path = Path(data.get("dataset", "")), Path(data.get("results", ""))
    require(dataset_path.is_file() and results_path.is_file(), "Frequency source dataset/checkpoint is missing")
    require(dataset_fingerprint([dataset_path]) == dataset_sha, "Frequency dataset SHA256 no longer matches")
    require(file_hash(results_path) == data.get("results_sha256"), "Frequency checkpoint SHA256 no longer matches")
    dataset_rows = assign_sample_ids(to_jsonable(pd.read_parquet(dataset_path).to_dict(orient="records")))
    dataset_by_id = {row["id"]: row for row in dataset_rows}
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
        require({key: value for key, value in source.items() if key != "id"}
                == record.get("routed_experts_artifact"), "Frequency source differs from committed artifact reference")
    replayed, _ = summarize_records([by_id[sample_id] for sample_id in ids], layers=layers,
                                    experts=experts, experts_per_token=experts_per_token,
                                    hash_layers=hash_layers)
    for key in ("model_path", "sampling", "sample_count", "selected_ids", "prompt_tokens",
                "completion_tokens", "routed_prefill_rows", "routed_decode_rows", "layers"):
        require(data.get(key) == replayed[key], f"Frequency JSON differs from replayed response artifacts: {key}")
    if model_path is not None:
        require(isinstance(data.get("model_path"), str)
                and Path(data["model_path"]).expanduser().resolve() == Path(model_path).resolve(),
                "Frequency collection model path differs from the checkpoint being pruned")
    require(isinstance(data.get("sampling"), dict), "Missing frequency sampling metadata")
    p, g = data.get("prompt_tokens"), data.get("completion_tokens")
    require(isinstance(p, int) and not isinstance(p, bool) and p >= len(ids)
            and isinstance(g, int) and not isinstance(g, bool) and g >= len(ids),
            "Invalid aggregate prompt/completion token counts")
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
        require(all(total == prefill + decode for total, prefill, decode in
                    zip(record["total"], record["prefill"], record["decode"])),
                f"Layer {layer}: total counts differ from prefill+decode")
        require(sum(record["prefill"]) == p * experts_per_token
                and sum(record["decode"]) == (g - len(ids)) * experts_per_token,
                f"Layer {layer}: token/expert-observation conservation failed")
        require(record.get("hash_layer_unchanged") == (layer < hash_layers),
                f"Layer {layer}: incorrect hash-layer policy")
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

    source, frequencies, output = [Path(p).resolve() for p in (args.model, args.frequencies, args.output)]
    require(source.is_dir(), f"Missing model directory: {source}")
    require(frequencies.is_file(), f"Missing native frequency JSON: {frequencies}")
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
    frequency_data, frequency_source = load_frequencies(
        frequencies, layers, experts, hash_layers, config["num_experts_per_tok"], source)
    records = {}
    print(f"Selecting experts from {frequency_data['sample_count']} committed request artifacts", flush=True)
    for layer in range(layers):
        layer_frequency = frequency_data["layers"][str(layer)]
        counts = layer_frequency["total"]
        selected, ranking = choose_experts(counts, args.top_k)
        require(layer < hash_layers or sum(count > 0 for count in counts) >= args.top_k,
                f"Layer {layer} observed fewer than {args.top_k} distinct experts")
        records[layer] = {
            "counts_by_original_expert_id": counts,
            "prefill_counts_by_original_expert_id": layer_frequency["prefill"],
            "decode_counts_by_original_expert_id": layer_frequency["decode"],
            "expert_observations": sum(counts),
            "pooled_top_k_original_expert_ids": selected,
            "frequency_ranking_original_expert_ids": ranking,
            "retained_original_expert_ids": list(range(experts)) if layer < hash_layers else selected,
            "hash_layer_unchanged": layer < hash_layers,
        }
        print(f"Layer {layer:02d}: observations={sum(counts)}, top_k={selected}", flush=True)
    require(set(records) == set(range(layers)), "Incomplete layer frequency coverage")
    selections = {layer: records[layer]["retained_original_expert_ids"] for layer in range(layers)}
    plan, expected_keys, gate_keys = make_plan(weight_map, selections, layers, experts, hash_layers)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 2, "status": "building", "created_utc": utc_now(),
        "source_model": str(source), "output_model": str(output),
        "source_config_sha256": file_hash(config_path),
        "source_index_sha256": file_hash(index_path),
        "calibration_method": "vllm-native-http-routed-experts",
        "frequency_source": frequency_source,
        "selection_rule": "Use total=prefill+decode logical expert counts from selected committed HTTP request artifacts; sort by decreasing count, then increasing expert ID; retain top-k; remap retained IDs in increasing original-ID order.",
        "padding_policy": "Require native response shape (P+G-1,L,K). No rank logs, warmup data or unreferenced response artifacts contribute. Expert ID zero remains a valid logical expert.",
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
    print("Self-test passed: frequency tie order, expert remapping, unchanged hash layers, gate bias rows, and MTP preservation.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/share/DeepSeek-V4-Flash-Bf16")
    parser.add_argument("--frequencies", help="Native expert_frequencies.json with its frequency_manifest.json")
    parser.add_argument("--output")
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8, help="Compatibility option; native frequencies are already pooled")
    parser.add_argument("--layers", type=int, default=43)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--hash-layers", type=int, default=3)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        require(args.output, "--output is required")
        require(args.frequencies, "--frequencies is required; rank TXT logs are unsupported")
        require(args.workers > 0, "workers must be positive")
        rebuild(args)


if __name__ == "__main__":
    main()
