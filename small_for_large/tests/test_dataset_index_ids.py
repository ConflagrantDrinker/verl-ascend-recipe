"""Preprocessing indices survive selection, durable resume, and native capture."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from test_native_generation import DIMS, generation, response


def source_row(index, *, split="train"):
    return {
        "id": 999,
        "prompt": [{"role": "user", "content": f"question-{split}-{index}"}],
        "extra_info": {"index": index, "split": split},
        "data_source": "openai/gsm8k",
        "reward_model": {"ground_truth": "2", "style": "rule"},
    }


class AssignIndexTests(unittest.TestCase):
    def test_sparse_reordered_indices_override_top_level_id_without_mutating_input(self):
        source = [source_row(index) for index in (10, 3, 42)]
        original = copy.deepcopy(source)
        assigned = generation.assign_sample_ids(source)
        self.assertEqual([row["id"] for row in assigned], [10, 3, 42])
        self.assertEqual(source, original)
        self.assertEqual([row["id"] for row in generation.select_pending(assigned, "[2,0]", {42})], [10])
        self.assertEqual([row["id"] for row in generation.select_pending(assigned, "[-1,0]", set())], [42, 10])
        self.assertEqual([row["id"] for row in generation.select_pending(assigned, "::-1", set())], [42, 3, 10])

    def test_missing_invalid_and_duplicate_indices_are_rejected(self):
        for extra_info in (None, {}, {"index": None}, {"index": True}, {"index": -1},
                           {"index": 1.5}, {"index": "3"}):
            with self.subTest(extra_info=extra_info), self.assertRaisesRegex(ValueError, "extra_info.index"):
                generation.assign_sample_ids([dict(source_row(0), extra_info=extra_info)])
        with self.assertRaisesRegex(ValueError, "Duplicate extra_info.index=0"):
            generation.assign_sample_ids([source_row(0), source_row(0, split="test")])


class PositionSelectionTests(unittest.TestCase):
    def test_none_and_null_select_all_row_positions_in_input_order(self):
        for selection in (None, "null", "None"):
            with self.subTest(selection=selection):
                self.assertEqual(generation.parse_selection(selection, 3), [0, 1, 2])

    def test_explicit_positions_preserve_order_and_normalize_negative_indices(self):
        cases = [
            ("[2,0]", [2, 0]),
            ([2, 0], [2, 0]),
            ((2, 0), [2, 0]),
            (2, [2]),
            ("2", [2]),
            ("[-1]", [2]),
            ("[-1,0]", [2, 0]),
            (-1, [2]),
            ("[-3]", [0]),
        ]
        for selection, expected in cases:
            with self.subTest(selection=selection):
                self.assertEqual(generation.parse_selection(selection, 3), expected)

    def test_slices_use_python_bounds_steps_and_input_order(self):
        cases = [
            (":", [0, 1, 2]),
            ("0:3:2", [0, 2]),
            ("[0:3:2]", [0, 2]),
            ("1:100", [1, 2]),
            ("-2:", [1, 2]),
            ("-100:2", [0, 1]),
            ("::-1", [2, 1, 0]),
            ("::-2", [2, 0]),
            ("1::-1", [1, 0]),
            ("2:0:-1", [2, 1]),
            ("2:-1:-1", []),
        ]
        for selection, expected in cases:
            with self.subTest(selection=selection):
                self.assertEqual(generation.parse_selection(selection, 3), expected)

    def test_empty_dataset_empty_list_and_empty_slice_return_empty_selection(self):
        for selection in (None, "null", "[]", ":", "::-1"):
            with self.subTest(selection=selection):
                self.assertEqual(generation.parse_selection(selection, 0), [])
        self.assertEqual(generation.parse_selection("[]", 3), [])
        self.assertEqual(generation.parse_selection("100:200", 3), [])
        with self.assertRaises(IndexError):
            generation.parse_selection("[0]", 0)

    def test_repeated_positions_are_rejected_after_negative_index_normalization(self):
        for selection in ("[0,0]", "[-1,2]", [1, 1]):
            with self.subTest(selection=selection), self.assertRaisesRegex(ValueError, "duplicate"):
                generation.parse_selection(selection, 3)

    def test_explicit_positions_outside_dataset_are_rejected(self):
        for selection in ("[42]", "[-4]", [3], -4):
            with self.subTest(selection=selection), self.assertRaises(IndexError):
                generation.parse_selection(selection, 3)

    def test_invalid_selector_values_and_zero_step_are_rejected(self):
        for selection in (True, [True], [1.5], ["10"], "1:10:0"):
            with self.subTest(selection=selection), self.assertRaises((ValueError, TypeError)):
                generation.parse_selection(selection, 3)


class IndexWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.dataset = self.root / "input.parquet"
        self.rows = [source_row(index) for index in (10, 3, 42)]
        pd.DataFrame(self.rows).to_parquet(self.dataset)
        self.original_bytes = self.dataset.read_bytes()
        self.requests = []

        async def fake(address, **request):
            self.requests.append(request)
            return response()

        submit = mock.patch.object(generation, "submit_request", side_effect=fake)
        submit.start()
        self.addCleanup(submit.stop)
        service = mock.patch.object(generation, "generation_server")
        self.service = service.start()
        self.service.return_value.__enter__.return_value = "http://test"
        self.addCleanup(service.stop)

    def arguments(self, name="results", *extra):
        return generation.build_parser().parse_args([
            "--dataset", str(self.dataset), "--model", str(self.root / "model"),
            "--output", str(self.root / f"{name}.jsonl"),
            "--layers", "2", "--experts", "4", "--experts-per-token", "2", "--hash-layers", "1",
            *extra,
        ])

    def test_capture_and_resume_reuse_indices_and_preserve_committed_bytes(self):
        args = self.arguments("capture", "--selection", "[2]", "--capture-routed-experts",
                              "--routes-dir", str(self.root / "routes"))
        generation.run_generation(args)
        first_bytes = Path(args.output).read_bytes()
        first = generation.read_results(args.output)[0]
        self.assertEqual(first["id"], 42)
        self.assertIn("id_42_", Path(first["routed_experts_artifact"]["path"]).name)
        generation.validate_routed_artifact(first, **DIMS)
        self.assertEqual(first["dataset_sha256"], hashlib.sha256(self.original_bytes).hexdigest())

        args.selection = "[2,0]"
        self.requests.clear()
        generation.run_generation(args)
        self.assertEqual([request["messages"][0]["content"] for request in self.requests], ["question-train-10"])
        self.assertEqual([row["id"] for row in generation.read_results(args.output)], [42, 10])
        self.assertTrue(Path(args.output).read_bytes().startswith(first_bytes))
        self.assertEqual(self.dataset.read_bytes(), self.original_bytes)

        self.service.reset_mock()
        generation.run_generation(args)
        self.service.assert_not_called()

    def test_imported_checkpoint_ids_are_subtracted_after_position_selection_in_order(self):
        initial = self.arguments("previous", "--selection", "[2]")
        generation.run_generation(initial)
        previous = Path(initial.output).read_bytes()
        self.requests.clear()
        resumed = self.arguments("resumed", "--selection", "[2,0]", "--resume-path", initial.output)
        generation.run_generation(resumed)
        self.assertEqual([row["id"] for row in generation.read_results(resumed.output)], [42, 10])
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(Path(initial.output).read_bytes(), previous)

    def test_explicit_out_of_range_position_fails_before_output_or_service(self):
        args = self.arguments("out_of_range", "--selection", "[42]")
        with self.assertRaises(IndexError):
            generation.run_generation(args)
        self.service.assert_not_called()
        self.assertEqual(self.requests, [])
        self.assertFalse(Path(args.output).exists())
        self.assertEqual(self.dataset.read_bytes(), self.original_bytes)

    def test_numeric_slice_selects_row_positions_then_preserves_sparse_indices(self):
        args = self.arguments("slice", "--selection", "0:3:2")
        generation.run_generation(args)
        self.assertEqual([row["id"] for row in generation.read_results(args.output)], [10, 42])
        self.assertEqual([request["messages"][0]["content"] for request in self.requests],
                         ["question-train-10", "question-train-42"])

    def test_old_positional_checkpoint_is_rejected_before_repair_or_service(self):
        args = self.arguments("old", "--selection", "[0]")
        generation.run_generation(args)
        saved = generation.read_results(args.output)[0]
        saved["id"] = 0  # Historical enumerate-based ID; preprocessing index is 10.
        original = (json.dumps(saved) + '\n{"id":').encode()
        Path(args.output).write_bytes(original)
        self.service.reset_mock()
        with self.assertRaisesRegex(ValueError, "checkpoint id differs from extra_info.index"):
            generation.run_generation(args)
        self.service.assert_not_called()
        self.assertEqual(Path(args.output).read_bytes(), original)

    def test_duplicate_index_in_unselected_rows_fails_before_output_or_service(self):
        duplicate = [source_row(10), source_row(3), source_row(3, split="test")]
        pd.DataFrame(duplicate).to_parquet(self.dataset)
        args = self.arguments("invalid", "--selection", "[0]")
        with self.assertRaisesRegex(ValueError, "Duplicate extra_info.index=3"):
            generation.run_generation(args)
        self.service.assert_not_called()
        self.assertFalse(Path(args.output).exists())

    def test_multiple_files_preserve_preprocessing_indices_and_reject_split_collisions(self):
        first, second = self.root / "first.parquet", self.root / "second.parquet"
        pd.DataFrame([source_row(10)]).to_parquet(first)
        pd.DataFrame([source_row(42)]).to_parquet(second)
        args = self.arguments("multi", "--selection", "[1,0]")
        args.dataset = [str(first), str(second)]
        generation.run_generation(args)
        self.assertEqual([row["id"] for row in generation.read_results(args.output)], [42, 10])

        pd.DataFrame([source_row(10, split="test")]).to_parquet(second)
        args.output = str(self.root / "collision.jsonl")
        self.service.reset_mock()
        with self.assertRaisesRegex(ValueError, "Duplicate extra_info.index=10"):
            generation.run_generation(args)
        self.service.assert_not_called()
        self.assertFalse(Path(args.output).exists())

    def test_standard_gsm8k_indices_keep_existing_checkpoint_compatible(self):
        pd.DataFrame([source_row(index) for index in range(3)]).to_parquet(self.dataset)
        args = self.arguments("standard", "--selection", "[1]")
        generation.run_generation(args)
        first = Path(args.output).read_bytes()
        # Reproduce the old enumerate path: it gives the same row and input digest.
        raw = generation.to_jsonable(pd.read_parquet(self.dataset).to_dict(orient="records"))
        old_row = dict(raw[1], id=1)
        saved = generation.read_results(args.output)[0]
        self.assertEqual(saved["_generation"]["input_sha256"], generation.input_digest(old_row))
        args.selection = "[1,2]"
        generation.run_generation(args)
        self.assertTrue(Path(args.output).read_bytes().startswith(first))
        self.assertEqual([row["id"] for row in generation.read_results(args.output)], [1, 2])


if __name__ == "__main__":
    unittest.main()
