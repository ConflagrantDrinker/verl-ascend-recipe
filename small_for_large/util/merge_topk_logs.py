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


FREQUENCY_SCHEMA = "native-routed-expert-frequencies-v1"
MANIFEST_SCHEMA = "native-routed-expert-frequency-manifest-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def count_routes(routes, prompt_tokens, completion_tokens, layers, experts, experts_per_token):
    """Return prefill/decode counts for an array with exact P+G-1 row coverage."""
    import numpy as np

    require(isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool)
            and prompt_tokens > 0, "prompt_tokens must be a positive integer")
    require(isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool)
            and completion_tokens > 0, "completion_tokens must be a positive integer")
    require(routes.shape == (prompt_tokens + completion_tokens - 1, layers, experts_per_token),
            "Routed-expert shape does not equal (P+G-1, layers, experts_per_token)")
    require(np.issubdtype(routes.dtype, np.integer), "Routed experts must have an integer dtype")
    require(routes.size > 0 and int(routes.min()) >= 0 and int(routes.max()) < experts,
            "Routed-expert ID is outside the configured logical expert range")
    counts = {phase: np.zeros((layers, experts), dtype=np.int64)
              for phase in ("prefill", "decode", "total")}
    for layer in range(layers):
        counts["prefill"][layer] = np.bincount(
            routes[:prompt_tokens, layer].reshape(-1).astype(np.int64), minlength=experts)
        counts["decode"][layer] = np.bincount(
            routes[prompt_tokens:, layer].reshape(-1).astype(np.int64), minlength=experts)
    counts["total"] = counts["prefill"] + counts["decode"]
    require(bool((counts["prefill"].sum(axis=1) == prompt_tokens * experts_per_token).all()),
            "Prefill expert-observation conservation failed")
    require(bool((counts["decode"].sum(axis=1) == (completion_tokens - 1) * experts_per_token).all()),
            "Decode expert-observation conservation failed")
    return counts


def summarize_records(records, *, layers=43, experts=256, experts_per_token=6, hash_layers=3):
    """Count each sample once and reject absent/tampered response artifacts."""
    import numpy as np
    from main_generation_server import validate_routed_artifact

    require(layers > 0 and experts > 0 and 0 < experts_per_token <= experts,
            "Invalid layer/expert dimensions")
    require(0 <= hash_layers < layers, "hash_layers must be in 0..layers-1")
    require(bool(records), "No committed selected samples to summarize")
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
        metadata = record.get("_generation")
        require(isinstance(metadata, dict) and isinstance(metadata.get("model_path"), str)
                and bool(metadata["model_path"]) and isinstance(metadata.get("sampling"), dict),
                f"id={sample_id}: native collection requires model/sampling metadata")
        if model_path is None:
            model_path, sampling = metadata["model_path"], metadata["sampling"]
        require(metadata["model_path"] == model_path and metadata["sampling"] == sampling,
                f"id={sample_id}: mixed model paths or sampling parameters")
        routes = validate_routed_artifact(record, layers=layers, experts=experts,
                                         experts_per_token=experts_per_token, hash_layers=hash_layers)
        artifact = record["routed_experts_artifact"]
        p, g = artifact["prompt_tokens"], artifact["completion_tokens"]
        counted = count_routes(routes, p, g, layers, experts, experts_per_token)
        for phase in counts:
            counts[phase] += counted[phase]
        prompt_tokens += p
        completion_tokens += g
        sources.append({"id": sample_id, **artifact})
    layer_records = {}
    for layer in range(layers):
        total = counts["total"][layer]
        ranking = sorted(range(experts), key=lambda expert: (-int(total[expert]), expert))
        observations = int(total.sum())
        layer_records[str(layer)] = {
            "prefill": counts["prefill"][layer].tolist(),
            "decode": counts["decode"][layer].tolist(),
            "total": total.tolist(),
            "observed_distinct_experts": int((total > 0).sum()),
            "expert_observations": observations,
            "hash_layer_unchanged": layer < hash_layers,
            "frequency_ranking_original_expert_ids": ranking,
            "coverage_by_top_n": {
                str(n): sum(int(total[expert]) for expert in ranking[:n]) / observations
                for n in (8, 16, 32) if n <= experts
            },
        }
    return {
        "model_path": model_path, "sampling": sampling,
        "sample_count": len(records), "selected_ids": [record["id"] for record in records],
        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
        "routed_prefill_rows": prompt_tokens,
        "routed_decode_rows": completion_tokens - len(records),
        "layers": layer_records,
    }, sources


def summarize_checkpoint(results, dataset, output, selection=None, *, layers=43, experts=256,
                         experts_per_token=6, hash_layers=3):
    import pandas as pd
    from main_generation_server import (
        assign_sample_ids, dataset_fingerprint, parse_selection, read_results,
        to_jsonable, validate_dataset_sha256, validate_resume,
    )

    results, dataset, output = [Path(path).expanduser().resolve() for path in (results, dataset, output)]
    require(results.suffix.lower() == ".jsonl", "--results must be a committed .jsonl checkpoint")
    require(not output.exists(), f"Output directory must not already exist: {output}")
    dataset_sha256 = dataset_fingerprint([dataset])
    dataset_frame = pd.read_parquet(dataset)
    dataset_rows = len(dataset_frame)
    dataset_records = assign_sample_ids(to_jsonable(dataset_frame.to_dict(orient="records")))
    dataset_by_id = {row["id"]: row for row in dataset_records}
    results_sha256 = file_hash(results)
    records = read_results(results)
    validate_dataset_sha256(records, dataset_sha256)
    require(all(record["id"] in dataset_by_id for record in records),
            "Checkpoint contains sample IDs outside the complete dataset")
    if selection is None or (isinstance(selection, str) and selection.strip() in ("null", "None")):
        selection = None
    selected = [dataset_records[position]["id"]
                for position in parse_selection(selection, dataset_rows)]
    require(bool(selected), "An empty selection cannot produce pruning frequencies")
    by_id = {record["id"]: record for record in records}
    missing = [sample_id for sample_id in selected if sample_id not in by_id]
    require(not missing, f"Selected samples are not all committed; missing IDs: {missing[:20]}")
    summary, sources = summarize_records([by_id[sample_id] for sample_id in selected], layers=layers,
                                        experts=experts, experts_per_token=experts_per_token,
                                        hash_layers=hash_layers)
    validate_resume(records, dataset_by_id, summary["model_path"], summary["sampling"],
                    dataset_sha256=dataset_sha256, require_explicit_thinking=False)
    require(dataset_fingerprint([dataset]) == dataset_sha256,
            "Dataset changed while summarizing; no frequencies published")
    require(file_hash(results) == results_sha256,
            "Checkpoint changed while summarizing; stop generation before summarizing")
    created = datetime.datetime.now(datetime.timezone.utc).isoformat()
    dimensions = {"num_hidden_layers": layers, "original_experts": experts,
                  "experts_per_token": experts_per_token, "num_hash_layers": hash_layers,
                  "moe_layer_ids": list(range(layers))}
    statistics = {
        "schema": FREQUENCY_SCHEMA, "status": "complete", "created_utc": created,
        "method": "vllm-native-http-routed-experts", "dataset_sha256": dataset_sha256,
        "dataset": str(dataset), "dataset_rows": dataset_rows,
        "results": str(results), "results_sha256": results_sha256,
        "selection": selection, **dimensions, **summary,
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
        "deduplication": "Dataset extra_info.index values must be unique. Selection uses Python row positions, then maps them to extra_info.index IDs; each selected committed ID is counted once. Unreferenced response files are ignored.",
        "warmup_policy": "Only request response artifacts referenced by committed JSONL contribute; engine startup, warmup and rank TXT files are not scanned.",
    }
    output.mkdir(parents=True, exist_ok=False)
    frequencies_path = output / "expert_frequencies.json"
    write_json(frequencies_path, statistics)
    manifest["frequencies"] = {"path": str(frequencies_path), "sha256": file_hash(frequencies_path)}
    write_json(output / "frequency_manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, help="Committed native-capture JSONL")
    parser.add_argument("--dataset", required=True, help="Complete original Parquet before selection")
    parser.add_argument("--output", required=True, help="New frequency directory; must not exist")
    parser.add_argument("--selection", default=None, help="Python row positions or slice; negative indices supported; null selects all")
    parser.add_argument("--layers", type=int, default=43)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--experts-per-token", type=int, default=6)
    parser.add_argument("--hash-layers", type=int, default=3)
    args = parser.parse_args()
    try:
        manifest = summarize_checkpoint(args.results, args.dataset, args.output, args.selection,
                                        layers=args.layers, experts=args.experts,
                                        experts_per_token=args.experts_per_token, hash_layers=args.hash_layers)
    except (ValueError, IndexError, OSError, KeyError) as error:
        parser.exit(2, f"Native routed-expert summary failed: {error}\n")
    print(json.dumps({"status": manifest["status"], "output": manifest["output"],
                      "sample_count": manifest["sample_count"],
                      "frequencies": manifest["frequencies"],
                      "manifest": str(Path(manifest["output"]) / "frequency_manifest.json")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
