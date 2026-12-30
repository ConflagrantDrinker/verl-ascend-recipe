"""Stdlib-only correctness tests; never invoke a model, Ray, or NPU runtime."""

import asyncio
import copy
import json
import sys
import tempfile
import types
import unittest
import warnings
from functools import partial
from pathlib import Path
from unittest import mock

import main_eval


def record(sample_id, response="answer", ground_truth="42", source="openai/gsm8k"):
    return {
        "id": sample_id,
        "dataset_sha256": "a" * 64,
        "prompt": [{"role": "user", "content": "question"}],
        "responses": [response],
        "data_source": source,
        "reward_model": {"ground_truth": ground_truth},
        "extra_info": {"index": sample_id},
        "_generation": {"input_sha256": "abc", "model_path": "/model", "sampling": {"n": 1}},
    }


class EvaluationTests(unittest.TestCase):
    def test_helpers_supports_direct_script_and_package_module(self):
        sentinel = object()
        with mock.patch.object(main_eval, "__package__", ""), mock.patch.object(main_eval.importlib, "import_module", return_value=sentinel) as importer:
            self.assertIs(main_eval._helpers(), sentinel)
            importer.assert_called_once_with("main_generation_server")
        with mock.patch.object(main_eval, "__package__", "verl.trainer"), mock.patch.object(main_eval.importlib, "import_module", return_value=sentinel) as importer:
            self.assertIs(main_eval._helpers(), sentinel)
            importer.assert_called_once_with(".main_generation_server", package="verl.trainer")

    def test_sparse_ids_order_and_completed_denominator(self):
        rows = [record(9, "yes"), record(2, "no")]
        original = copy.deepcopy(rows)
        calls = []

        def reward(source, response, truth, extra_info=None):
            calls.append((source, response, truth, extra_info))
            return float(response == "yes")

        details, summary = main_eval.evaluate_records(rows, reward)
        self.assertEqual([row["id"] for row in details], [9, 2])
        self.assertEqual(summary["ids"], [[2, 2], [9, 9]])
        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["accuracy"], 0.5)
        self.assertEqual(summary["correct"], 1)
        self.assertEqual(summary["scope"], "completed_results_only")
        self.assertIsNone(summary["full_dataset_size"])
        self.assertIsNone(summary["full_dataset_coverage"])
        self.assertEqual(calls[0][3], {"index": 9})
        self.assertEqual(rows, original)

    def test_summary_ids_merge_adjacent_values_without_reordering_details(self):
        cases = [
            ([1, 2, 3, 4], [[1, 4]]),
            ([1, 2, 3, 4, 6, 8, 9, 10], [[1, 4], [6, 6], [8, 10]]),
            ([10, 1, 3, 8, 4, 2, 6, 9], [[1, 4], [6, 6], [8, 10]]),
        ]
        for ids, expected in cases:
            with self.subTest(ids=ids):
                rows = [record(sample_id) for sample_id in ids]
                details, summary = main_eval.evaluate_records(rows, lambda *args: 1)
                self.assertEqual(summary["ids"], expected)
                self.assertEqual(summary["count"], len(ids))
                self.assertEqual([row["id"] for row in details], ids)

    def test_async_reward_runs_in_input_order_without_overlap(self):
        events = []

        async def reward(source, response, truth):
            events.append("start:" + response)
            await asyncio.sleep(0)
            events.append("end:" + response)
            return 1

        main_eval.evaluate_records([record(8, "a"), record(3, "b")], reward)
        self.assertEqual(events, ["start:a", "end:a", "start:b", "end:b"])

    def test_official_custom_partial_does_not_forward_unaccepted_extra_info(self):
        def _call_with_kwargs(raw_fn, extra_kwargs, *args, **kwargs):
            return raw_fn(*args, **{**kwargs, **extra_kwargs})

        calls = []

        def original_three_argument_scorer(source, response, truth):
            calls.append((source, response, truth))
            return 1

        wrapped = partial(_call_with_kwargs, original_three_argument_scorer, {})
        _, summary = main_eval.evaluate_records([record(2)], wrapped)
        self.assertEqual(summary["accuracy"], 1.0)
        self.assertEqual(len(calls), 1)

        def scorer_with_extra_info(source, response, truth, extra_info=None):
            return int(extra_info["index"] == 6)

        _, summary = main_eval.evaluate_records([record(6)], partial(_call_with_kwargs, scorer_with_extra_info, {}))
        self.assertEqual(summary["accuracy"], 1.0)

    def test_official_async_partial_accepts_three_argument_custom_scorer(self):
        async def _call_with_kwargs_async(raw_fn, extra_kwargs, *args, **kwargs):
            return await raw_fn(*args, **{**kwargs, **extra_kwargs})

        async def scorer(source, response, truth):
            await asyncio.sleep(0)
            return 1

        _, summary = main_eval.evaluate_records([record(3)], partial(_call_with_kwargs_async, scorer, {}))
        self.assertEqual(summary["accuracy"], 1.0)

    def test_dictionary_nonbinary_reward_is_not_called_accuracy(self):
        details, summary = main_eval.evaluate_records([record(7)], lambda *args: {"score": 0.25, "format": 1})
        self.assertEqual(details[0]["reward_result"], {"score": 0.25, "format": 1})
        self.assertEqual(summary["score_mean"], 0.25)
        self.assertIsNone(summary["accuracy"])
        self.assertIsNone(summary["correct"])

    def test_per_source_metrics(self):
        rows = [record(1, "yes", source="a"), record(4, "no", source="b"), record(8, "no", source="a")]
        _, summary = main_eval.evaluate_records(rows, lambda source, response, truth: response == "yes")
        self.assertEqual(summary["metrics"], {"test_score/a": 0.5, "test_score/b": 0.0})
        self.assertEqual(summary["by_data_source"]["a"]["count"], 2)

    def test_invalid_records_fail_before_reward_is_called(self):
        cases = [
            [record(True)],
            [record(-1)],
            [record(0), record(0)],
            [{**record(0), "responses": ["a", "b"]}],
            [{**record(0), "responses": [""]}],
            [{**record(0), "reward_model": {}}],
        ]
        for rows in cases:
            with self.subTest(rows=rows):
                reward = mock.Mock(return_value=1)
                with self.assertRaises((ValueError, TypeError)):
                    main_eval.evaluate_records(rows, reward)
                reward.assert_not_called()

    def test_bad_score_and_custom_exception_are_not_suppressed(self):
        for bad in [float("nan"), float("inf"), "1", {}, {"score": None}]:
            with self.subTest(bad=bad):
                with self.assertRaises((ValueError, TypeError)):
                    main_eval.evaluate_records([record(1)], lambda *args: bad)
        reward = mock.Mock(side_effect=TypeError("custom scorer bug"))
        with self.assertRaisesRegex(TypeError, "custom scorer bug"):
            main_eval.evaluate_records([record(1)], reward)
        self.assertEqual(reward.call_count, 1)

    def test_empty_results_have_no_accuracy(self):
        details, summary = main_eval.evaluate_records([], mock.Mock())
        self.assertEqual(details, [])
        self.assertEqual(summary["ids"], [])
        self.assertEqual(summary["count"], 0)
        self.assertEqual(summary["status"], "no_completed_results")
        self.assertIsNone(summary["accuracy"])
        self.assertIsNone(summary["dataset_sha256"])
        self.assertEqual(summary["dataset_identity_status"], "no_completed_results")

    def test_sparse_ids_preserve_declared_dataset_hash(self):
        rows = [record(0), record(3), record(10)]
        details, summary = main_eval.evaluate_records(rows, lambda *args: 1)
        self.assertEqual([row["id"] for row in details], [0, 3, 10])
        self.assertEqual([row["dataset_sha256"] for row in details], ["a" * 64] * 3)
        self.assertEqual(summary["dataset_sha256"], "a" * 64)
        self.assertEqual(summary["dataset_identity_status"], "consistent_declared_sha256")
        self.assertFalse(summary["dataset_sha256_verified_against_input_files"])

    def test_conflicting_or_partial_dataset_hashes_fail_before_scoring(self):
        missing = record(2)
        del missing["dataset_sha256"]
        cases = [
            [record(0), {**record(2), "dataset_sha256": "b" * 64}],
            [record(0), missing],
        ]
        for rows in cases:
            with self.subTest(rows=rows):
                reward = mock.Mock(return_value=1)
                with self.assertRaises(ValueError):
                    main_eval.evaluate_records(rows, reward)
                reward.assert_not_called()

    def test_malformed_dataset_hash_fails_before_scoring(self):
        for value in [None, 42, "abc", "z" * 64, "A" * 64]:
            with self.subTest(value=value):
                reward = mock.Mock(return_value=1)
                with self.assertRaisesRegex(ValueError, "dataset_sha256"):
                    main_eval.evaluate_records([{**record(0), "dataset_sha256": value}], reward)
                reward.assert_not_called()

    def test_legacy_results_are_eval_only_with_unverified_identity(self):
        rows = [record(1), record(7)]
        for row in rows:
            del row["dataset_sha256"]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            details, summary = main_eval.evaluate_records(rows, lambda *args: 1)
        self.assertTrue(any("cannot be used for generation resume" in str(item.message) for item in caught))
        self.assertEqual(summary["dataset_identity_status"], "unverified")
        self.assertIsNone(summary["dataset_sha256"])
        self.assertTrue(all(row["dataset_sha256"] is None for row in details))
        self.assertFalse(summary["dataset_sha256_verified_against_input_files"])
        self.assertEqual(summary["count"], 2)

    def test_result_snapshot_hash_is_distinct_from_dataset_identity(self):
        rows = [record(3, "first answer")]
        _, before = main_eval.evaluate_records(rows, lambda *args: 1)
        rows[0]["responses"] = ["changed answer"]
        _, after = main_eval.evaluate_records(rows, lambda *args: 1)
        self.assertEqual(before["dataset_sha256"], after["dataset_sha256"])
        self.assertNotEqual(before["input_records_sha256"], after["input_records_sha256"])

    def test_reward_config_bridge_preserves_kwargs_and_rejects_conflict(self):
        custom = {"path": "/reward.py", "name": "compute_score", "reward_kwargs": {"strict": True}}
        bridged = main_eval.reward_loader_config({"custom_reward_function": custom, "reward": {"other": 3}})
        self.assertEqual(bridged.reward["custom_reward_function"], custom)
        self.assertEqual(bridged.reward["other"], 3)
        with self.assertRaises(ValueError):
            main_eval.reward_loader_config({"custom_reward_function": custom, "reward": {"custom_reward_function": {"path": "/different.py"}}})

    def test_legacy_parquet_ids_are_explicit_result_positions(self):
        rows = [record(8), record(9)]
        for row in rows:
            del row["id"]
        frame = mock.Mock()
        frame.to_dict.return_value = rows
        pandas = types.ModuleType("pandas")
        pandas.read_parquet = mock.Mock(return_value=frame)
        helpers = types.SimpleNamespace(to_jsonable=lambda value: value)
        with mock.patch.dict(sys.modules, {"pandas": pandas}), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded, id_source = main_eval.read_evaluation_records("legacy.parquet", helpers)
        self.assertEqual([row["id"] for row in loaded], [0, 1])
        self.assertEqual(id_source, "result_row_position")
        self.assertTrue(caught)
        self.assertNotIn("id", rows[0])

    def test_parquet_existing_ids_are_preserved_and_partial_ids_rejected(self):
        frame = mock.Mock()
        frame.to_dict.return_value = [record(21), record(9)]
        pandas = types.ModuleType("pandas")
        pandas.read_parquet = mock.Mock(return_value=frame)
        helpers = types.SimpleNamespace(to_jsonable=lambda value: value)
        with mock.patch.dict(sys.modules, {"pandas": pandas}):
            loaded, id_source = main_eval.read_evaluation_records("results.parquet", helpers)
            self.assertEqual([row["id"] for row in loaded], [21, 9])
            self.assertEqual(id_source, "file")
            del frame.to_dict.return_value[1]["id"]
            with self.assertRaises(ValueError):
                main_eval.read_evaluation_records("results.parquet", helpers)

    def test_official_loader_none_uses_default_but_loader_error_is_not_swallowed(self):
        reward_module = types.ModuleType("verl.trainer.ppo.reward")
        score_module = types.ModuleType("verl.utils.reward_score")
        reward_module.get_custom_reward_fn = mock.Mock(return_value=None)
        score_module.default_compute_score = mock.Mock(return_value=1)
        with mock.patch.dict(sys.modules, {"verl.trainer.ppo.reward": reward_module, "verl.utils.reward_score": score_module}):
            scorer, metadata = main_eval.load_reward_function({})
            self.assertIs(scorer, score_module.default_compute_score)
            self.assertEqual(metadata["kind"], "default")
            reward_module.get_custom_reward_fn.side_effect = ImportError("custom dependency missing")
            with self.assertRaisesRegex(ImportError, "custom dependency missing"):
                main_eval.load_reward_function({"custom_reward_function": {"path": "/custom.py"}})

    def test_atomic_outputs_keep_ids_and_never_overwrite_input(self):
        details, summary = main_eval.evaluate_records([record(31)], lambda *args: 1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path, details_path, summary_path = root / "input.jsonl", root / "details.jsonl", root / "summary.json"
            input_path.write_text("original", encoding="utf-8")
            main_eval.write_outputs(details, summary, details_path, summary_path, input_path)
            self.assertEqual(json.loads(details_path.read_text(encoding="utf-8"))["id"], 31)
            saved_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_summary["ids"], [[31, 31]])
            self.assertEqual(saved_summary["evaluation_id"], details[0]["evaluation_id"])
            self.assertEqual(list(root.glob("*.tmp")), [])
            with self.assertRaises(ValueError):
                main_eval.write_outputs(details, summary, input_path, summary_path, input_path)
            self.assertEqual(input_path.read_text(encoding="utf-8"), "original")

    def test_run_delegates_reading_and_writes_completed_snapshot_without_ray(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            path.write_text("input placeholder", encoding="utf-8")
            helpers = types.SimpleNamespace(read_results=mock.Mock(return_value=[record(44)]), to_jsonable=lambda x: x)
            fs_module = types.ModuleType("verl.utils.fs")
            fs_module.copy_to_local = mock.Mock(return_value=str(path))
            with mock.patch.dict(sys.modules, {"verl.utils.fs": fs_module}), mock.patch.object(main_eval, "_helpers", return_value=helpers), mock.patch.object(main_eval, "load_reward_function", return_value=(lambda *args: 1, {"kind": "mock"})), mock.patch("builtins.print"):
                summary = main_eval.run({"data": {"path": str(path)}})
            self.assertEqual(summary["ids"], [[44, 44]])
            self.assertEqual(summary["scope"], "completed_results_only")
            helpers.read_results.assert_called_once_with(str(path))
            self.assertTrue(Path(str(path) + ".eval.details.jsonl").exists())
            self.assertTrue(Path(str(path) + ".eval.summary.json").exists())


class SharedReaderIntegrationTests(unittest.TestCase):
    def test_jsonl_incomplete_tail_is_ignored_readonly_and_middle_corruption_fails(self):
        from main_generation_server import read_results

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            original = (json.dumps(record(8)) + "\n" + '{"id":').encode("utf-8")
            path.write_bytes(original)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                rows = read_results(path)
            self.assertEqual([row["id"] for row in rows], [8])
            self.assertTrue(caught)
            self.assertEqual(path.read_bytes(), original)
            path.write_text(json.dumps(record(8)) + "\n{bad}\n" + json.dumps(record(9)) + "\n", encoding="utf-8")
            with self.assertRaises((ValueError, json.JSONDecodeError)):
                read_results(path)


if __name__ == "__main__":
    unittest.main()
