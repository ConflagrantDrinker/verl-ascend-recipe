"""Native routing aggregation and pruning-provenance regression checks."""

import base64
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "util"))

from main_generation_server import (
    assign_sample_ids, dataset_fingerprint, input_digest, save_routed_artifact,
    to_jsonable,
)
from merge_topk_logs import count_routes, summarize_checkpoint, summarize_records
from rebuild_model import choose_experts, file_hash, load_frequencies


class NativeFrequencyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "train.parquet"
        rows = [{"prompt": [{"role": "user", "content": f"Question {i}"}],
                 "data_source": "openai/gsm8k",
                 "reward_model": {"ground_truth": str(i), "style": "rule"}}
                for i in range(4)]
        pd.DataFrame(rows).to_parquet(self.dataset, index=False)
        self.rows = assign_sample_ids(to_jsonable(pd.read_parquet(self.dataset).to_dict(orient="records")))
        self.digest = dataset_fingerprint([self.dataset])
        self.results = self.root / "results.jsonl"
        self.sampling = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 4, "seed": 0}
        self.model_path = str(self.root / "model")
        self.routes = np.array([
            [[0, 1], [1, 2]], [[1, 2], [1, 3]], [[2, 3], [2, 3]],
        ], dtype=np.int16)

    def tearDown(self):
        self.temporary.cleanup()

    def record(self, sample_id, routes=None, prompt_tokens=2, completion_tokens=2):
        routes = self.routes if routes is None else routes
        stream = io.BytesIO()
        np.save(stream, routes, allow_pickle=False)
        response = {
            "choices": [{"message": {"content": f"answer {sample_id}"},
                         "routed_experts": base64.b64encode(stream.getvalue()).decode("ascii")}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        }
        record = dict(self.rows[sample_id])
        record.update({"dataset_sha256": self.digest, "responses": [f"answer {sample_id}"],
                       "_generation": {"input_sha256": input_digest(self.rows[sample_id]),
                                       "model_path": self.model_path, "sampling": self.sampling}})
        record["routed_experts_artifact"] = save_routed_artifact(
            self.root / "routes", sample_id, self.digest, response,
            layers=2, experts=4, experts_per_token=2, hash_layers=1)
        return record

    def checkpoint(self, records):
        self.results.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

    def summarize(self, selection="[0,2]", output_name="frequencies"):
        return summarize_checkpoint(self.results, self.dataset, self.root / output_name, selection,
                                    layers=2, experts=4, experts_per_token=2, hash_layers=1)

    def test_exact_prefill_and_decode_counts(self):
        counted = count_routes(self.routes, 2, 2, 2, 4, 2)
        self.assertEqual(counted["prefill"].tolist(), [[1, 2, 1, 0], [0, 2, 1, 1]])
        self.assertEqual(counted["decode"].tolist(), [[0, 0, 1, 1], [0, 0, 1, 1]])
        self.assertEqual(counted["total"].tolist(), [[1, 2, 2, 1], [0, 2, 2, 2]])

    def test_one_generated_token_has_no_decode_route(self):
        counted = count_routes(self.routes[:2], 2, 1, 2, 4, 2)
        self.assertEqual(int(counted["decode"].sum()), 0)
        self.assertEqual(int(counted["total"].sum()), 8)

    def test_only_selected_committed_records_contribute(self):
        records = [self.record(i) for i in (0, 2, 3)]
        # An unreferenced successful attempt is intentionally left on disk.
        self.record(1)
        self.checkpoint(records)
        manifest = self.summarize()
        self.assertEqual(manifest["selected_ids"], [0, 2])
        self.assertEqual(len(manifest["sources"]), 2)
        data = json.loads((self.root / "frequencies" / "expert_frequencies.json").read_text())
        self.assertEqual(data["sample_count"], 2)
        self.assertEqual(data["prompt_tokens"], 4)
        self.assertEqual(data["routed_decode_rows"], 2)
        self.assertEqual(data["layers"]["1"]["total"], [0, 4, 4, 4])
        loaded, provenance = load_frequencies(self.root / "frequencies" / "expert_frequencies.json",
                                              2, 4, 1, 2, self.model_path)
        self.assertEqual(loaded["selected_ids"], [0, 2])
        self.assertEqual(provenance["sample_count"], 2)

    def test_duplicate_committed_id_is_rejected(self):
        record = self.record(0)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize_records([record, record], layers=2, experts=4, experts_per_token=2, hash_layers=1)

    def test_duplicate_selection_is_rejected(self):
        self.checkpoint([self.record(0)])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.summarize("[0,0]")

    def test_incomplete_selection_is_rejected_before_output(self):
        self.checkpoint([self.record(0)])
        with self.assertRaisesRegex(ValueError, "missing IDs"):
            self.summarize()
        self.assertFalse((self.root / "frequencies").exists())

    def test_absent_routing_reference_is_rejected(self):
        record = self.record(0)
        del record["routed_experts_artifact"]
        self.checkpoint([record])
        with self.assertRaisesRegex(ValueError, "artifact"):
            self.summarize("[0]")

    def test_artifact_tamper_is_rejected(self):
        record = self.record(0)
        artifact = Path(record["routed_experts_artifact"]["path"])
        artifact.write_bytes(artifact.read_bytes() + b"broken")
        self.checkpoint([record])
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.summarize("[0]")

    def test_shape_integer_dtype_and_range_are_checked(self):
        for invalid in (self.routes[:-1], self.routes.astype(np.float32),
                        np.full(self.routes.shape, 4, dtype=np.int16),
                        np.full(self.routes.shape, -1, dtype=np.int16)):
            with self.subTest(shape=invalid.shape, dtype=str(invalid.dtype)):
                with self.assertRaises(ValueError):
                    count_routes(invalid, 2, 2, 2, 4, 2)

    def test_dataset_hash_mismatch_stops_summary(self):
        record = self.record(0)
        record["dataset_sha256"] = "b" * 64
        self.checkpoint([record])
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            self.summarize("[0]")
        self.assertFalse((self.root / "frequencies").exists())

    def test_model_or_sampling_mixture_is_rejected(self):
        records = [self.record(0), self.record(2)]
        records[1]["_generation"]["model_path"] = "/another/model"
        self.checkpoint(records)
        with self.assertRaisesRegex(ValueError, "mixed model"):
            self.summarize()

    def test_input_metadata_mismatch_is_rejected(self):
        record = self.record(0)
        record["_generation"]["input_sha256"] = "0" * 64
        self.checkpoint([record])
        with self.assertRaisesRegex(ValueError, "dataset content"):
            self.summarize("[0]")

    def test_existing_frequency_directory_is_never_overwritten(self):
        self.checkpoint([self.record(0)])
        self.summarize("[0]")
        with self.assertRaisesRegex(ValueError, "must not already exist"):
            self.summarize("[0]")

    def test_changed_frequency_file_fails_manifest_hash(self):
        self.checkpoint([self.record(0)])
        self.summarize("[0]")
        path = self.root / "frequencies" / "expert_frequencies.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            load_frequencies(path, 2, 4, 1, 2)

    def test_replayed_artifacts_reject_internally_consistent_fake_counts(self):
        self.checkpoint([self.record(0)])
        self.summarize("[0]")
        path = self.root / "frequencies" / "expert_frequencies.json"
        data = json.loads(path.read_text())
        # Preserve phase sums and total conservation while changing expert IDs.
        data["layers"]["1"]["prefill"][0] += 1
        data["layers"]["1"]["prefill"][1] -= 1
        data["layers"]["1"]["total"][0] += 1
        data["layers"]["1"]["total"][1] -= 1
        path.write_text(json.dumps(data), encoding="utf-8")
        manifest_path = path.parent / "frequency_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["frequencies"]["sha256"] = file_hash(path)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "replayed"):
            load_frequencies(path, 2, 4, 1, 2)

    def test_tie_break_and_ascending_remap_are_stable(self):
        kept, ranking = choose_experts([0, 7, 7, 1], 2)
        self.assertEqual(kept, [1, 2])
        self.assertEqual(ranking, [1, 2, 3, 0])


if __name__ == "__main__":
    unittest.main()
