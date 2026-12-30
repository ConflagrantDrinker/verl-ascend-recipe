#!/usr/bin/env python3
"""Merge current and archived expert observations without modifying the inputs.

Only <capture>_previous_capture and <capture>_previous_capture_<digits> siblings
are included. Warmup directories are deliberately excluded. Run after all
generation workers have stopped writing their expert logs.
"""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import stat


LOG_RE = re.compile(r"layer_(\d+)_(\d+)\.txt\Z")
BLOCK_SIZE = 8 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def signature(info):
    return (
        info.st_dev, info.st_ino, info.st_mode, info.st_size,
        info.st_mtime_ns, info.st_ctime_ns,
    )


def regular_file_snapshot(path):
    info = path.lstat()
    require(not stat.S_ISLNK(info.st_mode), f"Symlink log is not allowed: {path}")
    require(stat.S_ISREG(info.st_mode), f"Expected a regular log file: {path}")
    return signature(info)


def scan_source(directory, layers, ranks):
    require(not directory.is_symlink(), f"Symlink capture directory is not allowed: {directory}")
    require(directory.is_dir(), f"Missing capture directory: {directory}")
    records = {}
    for path in sorted(directory.glob("*.txt"), key=lambda item: item.name):
        match = LOG_RE.fullmatch(path.name)
        require(match is not None, f"Malformed expert log name: {path}")
        key = tuple(map(int, match.groups()))
        require(0 <= key[0] < layers and 0 <= key[1] < ranks,
                f"Expert log layer/rank outside configured ranges: {path}")
        require(key not in records, f"Duplicate layer/rank in capture directory: {path}")
        records[key] = {"path": path, "signature": regular_file_snapshot(path)}
    return records


def copy_stable_file(record, destination, merged_digest):
    path = record["path"]
    expected = record["signature"]
    require(regular_file_snapshot(path) == expected, f"Log changed before reading: {path}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(str(path), flags)
    digest = hashlib.sha256()
    copied = 0
    has_content = False
    with os.fdopen(descriptor, "rb") as source:
        require(signature(os.fstat(source.fileno())) == expected,
                f"Log changed while opening: {path}")
        while True:
            block = source.read(BLOCK_SIZE)
            if not block:
                break
            destination.write(block)
            digest.update(block)
            merged_digest.update(block)
            copied += len(block)
            has_content = has_content or bool(block.strip(b" \t\r\n"))
        require(signature(os.fstat(source.fileno())) == expected,
                f"Log changed while reading: {path}")
    require(regular_file_snapshot(path) == expected, f"Log changed after reading: {path}")
    require(copied == expected[3], f"Incomplete log read: {path}")
    # Even an input without a terminating newline cannot merge its last ID with
    # the first ID from the next source. Existing newlines remain unchanged.
    destination.write(b"\n")
    merged_digest.update(b"\n")
    return {"path": str(path), "bytes": copied, "sha256": digest.hexdigest()}, has_content


def merge_logs(capture, output, layers=43, ranks=16):
    require(layers > 0 and ranks > 0, "layers and ranks must be positive")
    capture_input = Path(capture).expanduser()
    require(not capture_input.is_symlink(), f"Symlink capture directory is not allowed: {capture_input}")
    capture = capture_input.resolve(strict=True)
    require(capture.is_dir(), f"Missing capture directory: {capture}")
    output_input = Path(output).expanduser()
    require(not output_input.exists() and not output_input.is_symlink(),
            f"Output must not already exist: {output_input}")
    output = output_input.resolve()
    archive_re = re.compile(re.escape(capture.name) + r"_previous_capture(?:_[0-9]+)?\Z")
    archives = sorted(
        (path for path in capture.parent.iterdir() if archive_re.fullmatch(path.name)),
        key=lambda path: path.name,
    )
    sources = [capture] + archives
    for source in sources:
        require(output != source and source not in output.parents,
                f"Output must be outside all source capture directories: {source}")
    require(not (output.parent == capture.parent and archive_re.fullmatch(output.name)),
            "Output name must not match an input archive name")
    snapshots = [scan_source(source, layers, ranks) for source in sources]
    expected = {(layer, rank) for layer in range(layers) for rank in range(ranks)}
    covered = {
        key for snapshot in snapshots for key, record in snapshot.items()
        if record["signature"][3] > 0
    }
    missing = sorted(expected - covered)
    require(not missing, f"Missing nonempty layer/rank coverage before merging: {missing}")

    # Coverage is checked before creating any output. If a later stability
    # check fails, retain the partial directory for inspection; no complete
    # merge_manifest.json is published.
    output.mkdir(parents=True, exist_ok=False)
    source_manifests = [{"path": str(source), "files": []} for source in sources]
    merged_files = []
    for layer, rank in sorted(expected):
        key = (layer, rank)
        destination_path = output / f"layer_{layer}_{rank}.txt"
        merged_digest = hashlib.sha256()
        has_content = False
        source_paths = []
        with destination_path.open("xb") as destination:
            for source_index, snapshot in enumerate(snapshots):
                if key not in snapshot:
                    continue
                metadata, part_has_content = copy_stable_file(snapshot[key], destination, merged_digest)
                metadata.update({"layer": layer, "rank": rank})
                source_manifests[source_index]["files"].append(metadata)
                source_paths.append(metadata["path"])
                has_content = has_content or part_has_content
            destination.flush()
            os.fsync(destination.fileno())
        require(has_content, f"Merged log has no non-whitespace observations: {destination_path}")
        merged_files.append({
            "path": str(destination_path), "layer": layer, "rank": rank,
            "bytes": destination_path.stat().st_size,
            "sha256": merged_digest.hexdigest(), "source_paths": source_paths,
        })

    # Recheck source membership and all input file identities after the full
    # merge, catching logs changed after their own chunk had been copied.
    final_archives = sorted(
        (path for path in capture.parent.iterdir() if archive_re.fullmatch(path.name)),
        key=lambda path: path.name,
    )
    require(final_archives == archives, "Capture archive directories changed during merging")
    for source, initial in zip(sources, snapshots):
        final = scan_source(source, layers, ranks)
        require(set(final) == set(initial), f"Source log membership changed during merging: {source}")
        require(all(final[key]["path"] == initial[key]["path"]
                    and final[key]["signature"] == initial[key]["signature"] for key in initial),
                f"Source logs changed during merging: {source}")

    manifest = {
        "schema_version": 1, "status": "complete",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "capture": str(capture), "output": str(output), "layers": layers, "ranks": ranks,
        "source_order": "current capture first, then archive directory names in lexical order",
        "separator": "One newline byte appended after every source file; original bytes preserved",
        "warmup_policy": "Warmup directories are excluded",
        "deduplication": "None; all recorded observations are retained",
        "sources": source_manifests, "merged_files": merged_files,
    }
    manifest_path = output / "merge_manifest.json"
    with manifest_path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, help="Current TOPK_SAVE_PATH directory")
    parser.add_argument("--output", required=True, help="New merged directory; must not exist")
    parser.add_argument("--layers", type=int, default=43)
    parser.add_argument("--ranks", type=int, default=16)
    args = parser.parse_args()
    try:
        manifest = merge_logs(args.capture, args.output, args.layers, args.ranks)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Merge failed: {error}\n")
    print(json.dumps({
        "status": manifest["status"], "output": manifest["output"],
        "sources": len(manifest["sources"]), "merged_files": len(manifest["merged_files"]),
        "manifest": str(Path(manifest["output"]) / "merge_manifest.json"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
