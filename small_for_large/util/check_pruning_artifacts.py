#!/usr/bin/env python3
"""Validate the data, generated JSONL, and model used by the pruning README.

These checks read artifacts only. They neither start model inference nor prove
the numerical correctness of a pruned checkpoint.
"""

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_dataset(args):
    import pandas as pd
    from transformers import AutoTokenizer

    data_dir = Path(args.data_dir).expanduser().resolve()
    require(args.max_prompt_tokens > 0, "--max-prompt-tokens must be positive")
    tokenizer = AutoTokenizer.from_pretrained(
        str(Path(args.model).expanduser().resolve()), trust_remote_code=True
    )
    statistics = []
    for split, expected in (("train", 7473), ("test", 1319)):
        dataset_path = data_dir / (split + ".parquet")
        frame = pd.read_parquet(dataset_path)
        require(
            len(frame) == expected,
            "%s: expected %d rows, found %d" % (dataset_path, expected, len(frame)),
        )
        require("prompt" in frame.columns, "%s: missing prompt column" % dataset_path)
        max_tokens = 0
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
            encoded = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True
            )
            token_count = len(encoded)
            max_tokens = max(max_tokens, token_count)
            require(
                token_count <= args.max_prompt_tokens,
                "%s row %d: %d prompt tokens exceed budget %d"
                % (split, position, token_count, args.max_prompt_tokens),
            )
        statistics.append(
            {"split": split, "rows": len(frame), "max_prompt_tokens": max_tokens}
        )
    print(json.dumps({"dataset_checks": "passed", "splits": statistics}, ensure_ascii=False))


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
    expected_sha256 = dataset_fingerprint([dataset_path])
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
    selected_ids = [rows[position]["id"] for position in parse_selection(selection, len(rows))]
    records = read_results(results_path)
    # read_results also rejects duplicate/invalid IDs and anything other than
    # exactly one nonempty string response per completed record.
    validate_dataset_sha256(records, expected_sha256)
    result_ids = {record["id"] for record in records}
    outside = sorted(result_ids - dataset_ids)
    require(not outside, "Result IDs outside the complete dataset: %s" % outside[:20])
    for record in records:
        extra_info = record.get("extra_info")
        require(isinstance(extra_info, Mapping) and "index" in extra_info,
                "id=%s: checkpoint has no extra_info.index; keep legacy results unchanged and use a new output path"
                % record["id"])
        sample_index = extra_info["index"]
        require(type(sample_index) is int and sample_index >= 0 and sample_index == record["id"],
                "id=%s: checkpoint id differs from extra_info.index; keep legacy positional-ID results unchanged"
                % record["id"])
    missing = [sample_id for sample_id in selected_ids if sample_id not in result_ids]
    require(
        not missing,
        "%d selected samples have no completed result; first IDs: %s"
        % (len(missing), missing[:20]),
    )
    selected_set = set(selected_ids)
    checked_routes = 0
    if getattr(args, "require_routes", False):
        from main_generation_server import validate_routed_artifact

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
                "selected_completed": len(selected_ids),
                "total_completed_records": len(records),
                "completed_outside_selection": len(result_ids - selected_set),
                "dataset_sha256": expected_sha256,
                "validated_route_artifacts": checked_routes,
                "scope": "generation completeness, dataset identity and optional native route artifacts; no accuracy scoring",
            },
            ensure_ascii=False,
        )
    )


def read_json(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), "%s: expected a JSON object" % path)
    return value


def check_model(args):
    root = Path(args.model).expanduser().resolve()
    require(6 <= args.top_k <= 256, "--top-k must be between 6 and 256")
    manifest = read_json(root / "pruning_manifest.json")
    config = read_json(root / "config.json")
    index = read_json(root / "model.safetensors.index.json")
    expected = [256] * 3 + [args.top_k] * 40
    require(manifest.get("status") == "complete", "Pruning manifest status is not complete")
    require(
        config.get("num_experts_per_layer") == expected,
        "config.num_experts_per_layer must equal 3 layers of 256 and 40 layers of %d"
        % args.top_k,
    )
    weight_map = index.get("weight_map")
    require(isinstance(weight_map, dict) and bool(weight_map), "Weight index has no nonempty weight_map")
    require(
        all(isinstance(value, str) and bool(value) for value in weight_map.values()),
        "weight_map entries must name shard files",
    )
    shard_names = sorted(set(weight_map.values()))
    for name in shard_names:
        shard = (root / name).resolve()
        require(root in shard.parents, "Weight shard path is outside the model directory: %s" % name)
        require(shard.is_file(), "Missing weight shard: %s" % shard)
    print(
        json.dumps(
            {
                "model_structure_checks": "passed",
                "model": str(root),
                "top_k": args.top_k,
                "num_experts_per_layer": expected,
                "weight_shards": len(shard_names),
                "scope": "manifest, configuration, and shard presence only",
            },
            ensure_ascii=False,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    dataset = commands.add_parser("dataset", help="Check full train/test splits and actual prompt token lengths")
    dataset.add_argument("--data-dir", required=True)
    dataset.add_argument("--model", required=True, help="Local source-model/tokenizer directory")
    dataset.add_argument("--max-prompt-tokens", type=int, default=512)
    dataset.set_defaults(check=check_dataset)

    generation = commands.add_parser("generation", help="Check selected-ID completion and full-dataset SHA256")
    generation.add_argument("--dataset", required=True, help="Complete original Parquet, before selection")
    generation.add_argument("--results", required=True, help="Incremental .jsonl result file")
    generation.add_argument("--selection", default=None, help="Python row positions or slice; negative indices supported; null/default selects all")
    generation.add_argument("--require-routes", action="store_true", help="Validate every committed record's native HTTP route artifact")
    generation.add_argument("--layers", type=int, default=43)
    generation.add_argument("--experts", type=int, default=256)
    generation.add_argument("--experts-per-token", type=int, default=6)
    generation.add_argument("--hash-layers", type=int, default=3)
    generation.set_defaults(check=check_generation)

    model = commands.add_parser("model", help="Check the 43-layer pruned-model layout and indexed shard presence")
    model.add_argument("--model", required=True)
    model.add_argument("--top-k", type=int, default=16)
    model.set_defaults(check=check_model)

    args = parser.parse_args()
    try:
        args.check(args)
    except Exception as exc:
        print("%s check failed: %s" % (args.command, exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
