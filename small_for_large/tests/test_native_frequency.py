"""Native routing aggregation and pruning-provenance regression checks."""

import base64
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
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
from check_pruning_artifacts import check_generation


class NativeFrequencyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "train.parquet"
        self.write_dataset([0, 1, 2, 3])
        self.results = self.root / "results.jsonl"
        self.sampling = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 4, "seed": 0}
        self.model_path = str(self.root / "model")
        self.routes = np.array([
            [[0, 1], [1, 2]], [[1, 2], [1, 3]], [[2, 3], [2, 3]],
        ], dtype=np.int16)

    def tearDown(self):
        self.temporary.cleanup()

    def write_dataset(self, sample_ids):
        rows = [{"prompt": [{"role": "user", "content": f"Question {position}"}],
                 "data_source": "openai/gsm8k",
                 "reward_model": {"ground_truth": str(position), "style": "rule"},
                 "extra_info": {"split": "train", "index": sample_id}}
                for position, sample_id in enumerate(sample_ids)]
        pd.DataFrame(rows).to_parquet(self.dataset, index=False)
        self.rows = assign_sample_ids(to_jsonable(pd.read_parquet(self.dataset).to_dict(orient="records")))
        self.digest = dataset_fingerprint([self.dataset])

    def record(self, position, routes=None, prompt_tokens=2, completion_tokens=2, *, saved_id=None):
        # saved_id reproduces historical positional checkpoints in rejection tests.
        sample_id = self.rows[position]["id"] if saved_id is None else saved_id
        routes = self.routes if routes is None else routes
        stream = io.BytesIO()
        np.save(stream, routes, allow_pickle=False)
        response = {
            "choices": [{"message": {"content": f"answer {sample_id}"},
                         "routed_experts": base64.b64encode(stream.getvalue()).decode("ascii")}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        }
        source_row = dict(self.rows[position], id=sample_id)
        record = dict(source_row)
        record.update({"dataset_sha256": self.digest, "responses": [f"answer {sample_id}"],
                       "_generation": {"input_sha256": input_digest(source_row),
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

    def check_generation(self, selection="[0,2]", require_routes=False):
        output = io.StringIO()
        args = SimpleNamespace(dataset=self.dataset, results=self.results, selection=selection,
                               require_routes=require_routes, layers=2, experts=4,
                               experts_per_token=2, hash_layers=1)
        with redirect_stdout(output):
            check_generation(args)
        return json.loads(output.getvalue())

    def rewrite_frequency_bundle(self, records=None, selection=None):
        """Reproduce a self-consistent legacy bundle, including every stored hash."""
        path = self.root / "frequencies" / "expert_frequencies.json"
        manifest_path = path.parent / "frequency_manifest.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if records is not None:
            self.checkpoint(records)
            summary, sources = summarize_records(records, layers=2, experts=4,
                                                experts_per_token=2, hash_layers=1)
            data.update(summary)
            data["results_sha256"] = file_hash(self.results)
            manifest.update({key: summary[key] for key in (
                "selected_ids", "sample_count", "prompt_tokens", "completion_tokens",
                "routed_prefill_rows", "routed_decode_rows")})
            manifest["results_sha256"] = data["results_sha256"]
            manifest["sources"] = sources
        if selection is not None:
            data["selection"] = manifest["selection"] = selection
        path.write_text(json.dumps(data), encoding="utf-8")
        manifest["frequencies"]["sha256"] = file_hash(path)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return path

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

    def test_position_selection_preserves_sparse_indices_in_frequency_artifacts(self):
        self.write_dataset([101, 7, 55, 900])
        self.checkpoint([self.record(position) for position in (3, 0, 2)])
        manifest = self.summarize("[2,0]")
        self.assertEqual(manifest["selected_ids"], [55, 101])
        self.assertEqual([source["id"] for source in manifest["sources"]], [55, 101])
        loaded, provenance = load_frequencies(self.root / "frequencies" / "expert_frequencies.json",
                                              2, 4, 1, 2, self.model_path)
        self.assertEqual(loaded["selected_ids"], [55, 101])
        self.assertEqual(provenance["selected_ids"], [55, 101])
        self.assertEqual(loaded["layers"]["1"]["total"], [0, 4, 4, 4])
        checked = self.check_generation("[2,0]", require_routes=True)
        self.assertEqual(checked["selected_rows"], 2)
        self.assertEqual(checked["selected_completed"], 2)
        self.assertEqual(checked["total_completed_records"], 3)
        self.assertEqual(checked["completed_outside_selection"], 1)
        self.assertEqual(checked["validated_route_artifacts"], 3)

    def test_sparse_indices_report_missing_selected_id_instead_of_position(self):
        self.write_dataset([101, 7, 55, 900])
        self.checkpoint([self.record(0), self.record(2)])
        with self.assertRaisesRegex(ValueError, r"missing IDs: \[7\]"):
            self.summarize("[1]")
        with self.assertRaisesRegex(ValueError, r"first IDs: \[7\]"):
            self.check_generation("[1]")

    def test_checkpoint_membership_uses_index_set_instead_of_row_count(self):
        self.write_dataset([101, 7, 55, 900])
        for unknown_id in (1, 1000):
            with self.subTest(unknown_id=unknown_id):
                record = self.record(0)
                record["id"] = unknown_id
                self.checkpoint([record])
                with self.assertRaisesRegex(ValueError, "outside the complete dataset"):
                    self.summarize("[0]")
                with self.assertRaisesRegex(ValueError, "outside the complete dataset"):
                    self.check_generation("[0]")

    def test_empty_position_selection_passes_checker_but_does_not_publish_frequencies(self):
        self.write_dataset([101, 7, 55, 900])
        self.checkpoint([self.record(0)])
        checked = self.check_generation("[]")
        self.assertEqual(checked["selected_rows"], 0)
        self.assertEqual(checked["selected_completed"], 0)
        self.assertEqual(checked["completed_outside_selection"], 1)
        with self.assertRaisesRegex(ValueError, "empty selection"):
            self.summarize("[]")
        self.assertFalse((self.root / "frequencies").exists())

    def test_position_slices_preserve_dataset_order_and_reverse_it(self):
        self.write_dataset([101, 7, 55, 900])
        self.checkpoint([self.record(position) for position in (0, 1, 2)])
        forward = self.summarize("0:3", output_name="forward")
        self.assertEqual(forward["selected_ids"], [101, 7, 55])
        reverse = self.summarize("2::-1", output_name="reverse")
        self.assertEqual(reverse["selected_ids"], [55, 7, 101])

    def test_negative_positions_map_to_sparse_ids_before_frequency_validation(self):
        self.write_dataset([101, 7, 55, 900])
        self.checkpoint([self.record(0), self.record(2)])
        manifest = self.summarize("[-2,0]")
        self.assertEqual(manifest["selected_ids"], [55, 101])
        self.assertEqual(self.check_generation("[-2,0]")["selected_rows"], 2)

    def test_out_of_range_positions_fail_before_publishing_frequencies(self):
        self.write_dataset([101, 7, 55, 900])
        self.checkpoint([self.record(0)])
        for selection in ("[101]", "[-5]"):
            with self.subTest(selection=selection), self.assertRaises(IndexError):
                self.summarize(selection)
            with self.subTest(selection=selection), self.assertRaises(IndexError):
                self.check_generation(selection)
        self.assertFalse((self.root / "frequencies").exists())

    def test_null_selection_retains_dataset_id_order(self):
        self.write_dataset([101, 7, 55, 900])
        self.checkpoint([self.record(position) for position in (3, 2, 0, 1)])
        manifest = self.summarize(None)
        self.assertEqual(manifest["selected_ids"], [101, 7, 55, 900])

    def test_train_and_test_repeated_indices_are_rejected_before_summarizing(self):
        rows = to_jsonable(pd.read_parquet(self.dataset).to_dict(orient="records"))
        for position, row in enumerate(rows):
            row["extra_info"] = {"split": "train" if position < 2 else "test",
                                 "index": position % 2}
        pd.DataFrame(rows).to_parquet(self.dataset, index=False)
        self.checkpoint([])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.summarize("[0]")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.check_generation("[0]")

    def test_checker_rejects_id_index_mismatch_within_the_same_dataset_id_set(self):
        self.write_dataset([1, 0, 2, 3])
        self.checkpoint([self.record(0, saved_id=0)])
        with self.assertRaisesRegex(ValueError, "id differs from extra_info.index"):
            self.check_generation("[0]")

    def test_checker_rejects_legacy_checkpoint_without_index(self):
        for missing in ("extra_info", "index"):
            with self.subTest(missing=missing):
                record = self.record(0)
                if missing == "extra_info":
                    del record["extra_info"]
                else:
                    record["extra_info"] = {"split": "train"}
                self.checkpoint([record])
                with self.assertRaisesRegex(ValueError, "checkpoint has no extra_info.index"):
                    self.check_generation("[0]")

    def test_rebuild_rejects_self_consistent_legacy_positional_id_frequencies(self):
        self.write_dataset([101, 7, 55, 900])
        self.checkpoint([self.record(0)])
        self.summarize("[0]")
        path = self.rewrite_frequency_bundle([self.record(0, saved_id=0)])
        with self.assertRaisesRegex(ValueError, "selected IDs do not match dataset extra_info.index"):
            load_frequencies(path, 2, 4, 1, 2)

    def test_rebuild_rechecks_checkpoint_index_even_when_selected_ids_match(self):
        self.write_dataset([1, 0, 2, 3])
        self.checkpoint([self.record(1)])
        self.summarize("[1]")
        path = self.rewrite_frequency_bundle([self.record(0, saved_id=0)])
        with self.assertRaisesRegex(ValueError, "id differs from extra_info.index"):
            load_frequencies(path, 2, 4, 1, 2)

    def test_rebuild_selection_mapping_preserves_id_order(self):
        self.write_dataset([101, 7, 55, 900])
        self.checkpoint([self.record(0), self.record(2)])
        self.summarize("[2,0]")
        path = self.rewrite_frequency_bundle(selection="[0,2]")
        with self.assertRaisesRegex(ValueError, "values in selection order"):
            load_frequencies(path, 2, 4, 1, 2)

    def test_rebuild_rejects_legacy_id_selection_with_correct_checkpoint_indices(self):
        self.write_dataset([101, 7, 55, 900])
        self.checkpoint([self.record(0), self.record(2)])
        self.summarize("[2,0]")
        path = self.rewrite_frequency_bundle(selection="[55,101]")
        with self.assertRaises(IndexError):
            load_frequencies(path, 2, 4, 1, 2)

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
