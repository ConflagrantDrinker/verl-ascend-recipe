"""Behavior checks for durable native vLLM routing collection; no model runs."""

import argparse
import asyncio
import base64
import copy
import gzip
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "util" / "main_generation_server.py"
SPEC = importlib.util.spec_from_file_location("native_generation", MODULE_PATH)
generation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(generation)

SHA = "a" * 64
DIMS = {"layers": 2, "experts": 4, "experts_per_token": 2, "hash_layers": 1}
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 8, "seed": 0}


def response(prompt=3, completion=2, routes=None):
    if routes is None:
        routes = np.arange((prompt + completion - 1) * 4, dtype=np.uint8).reshape(
            prompt + completion - 1, 2, 2
        ) % 4
    stream = io.BytesIO()
    np.save(stream, routes, allow_pickle=False)
    return {
        "id": "chatcmpl-test",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "#### 2"},
                     "routed_experts": base64.b64encode(stream.getvalue()).decode("ascii")}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
    }


def row(sample_id):
    return {"id": sample_id, "prompt": [{"role": "user", "content": str(sample_id)}]}


class DecodeTests(unittest.TestCase):
    def test_native_integer_round_trip_and_final_token_scope(self):
        routes = generation.decode_routed_experts(response(), **DIMS)
        self.assertEqual(routes.shape, (4, 2, 2))  # P=3, G=2: only one decode row.
        self.assertEqual(routes.dtype, np.uint8)

    def test_one_generated_token_has_only_prefill_rows(self):
        routes = generation.decode_routed_experts(response(completion=1), **DIMS)
        self.assertEqual(routes.shape[0], 3)

    def test_missing_field_does_not_silently_produce_empty_routes(self):
        body = response()
        del body["choices"][0]["routed_experts"]
        with self.assertRaisesRegex(ValueError, "enable-return-routed-experts"):
            generation.decode_routed_experts(body, **DIMS)

    def test_old_nested_list_format_is_rejected(self):
        body = response()
        body["choices"][0]["routed_experts"] = [[[0, 1]]]
        with self.assertRaises(ValueError):
            generation.decode_routed_experts(body, **DIMS)

    def test_float_ids_are_rejected(self):
        body = response(routes=np.zeros((4, 2, 2), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "integer"):
            generation.decode_routed_experts(body, **DIMS)

    def test_out_of_range_ids_are_rejected(self):
        body = response(routes=np.full((4, 2, 2), 4, dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "IDs"):
            generation.decode_routed_experts(body, **DIMS)

    def test_wrong_number_of_rows_or_prompt_offset_is_rejected(self):
        body = response(routes=np.zeros((3, 2, 2), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "shape"):
            generation.decode_routed_experts(body, **DIMS)

    def test_extra_npy_bytes_are_rejected(self):
        body = response()
        encoded = body["choices"][0]["routed_experts"]
        body["choices"][0]["routed_experts"] = base64.b64encode(
            base64.b64decode(encoded) + b"trailing bytes"
        ).decode("ascii")
        with self.assertRaisesRegex(ValueError, "trailing"):
            generation.decode_routed_experts(body, **DIMS)

    def test_missing_or_boolean_usage_is_rejected(self):
        for value in (None, True, 0):
            body = response()
            body["usage"]["prompt_tokens"] = value
            with self.assertRaises(ValueError):
                generation.decode_routed_experts(body, **DIMS)

    def test_repeated_learned_experts_are_rejected_but_hash_duplicates_are_allowed(self):
        valid = np.tile(np.array([[[0, 0], [0, 1]]], dtype=np.uint8), (4, 1, 1))
        generation.decode_routed_experts(response(routes=valid), **DIMS)
        invalid = valid.copy()
        invalid[0, 1] = [0, 0]
        with self.assertRaisesRegex(ValueError, "repeated expert IDs"):
            generation.decode_routed_experts(response(routes=invalid), **DIMS)


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.record = dict(row(3), dataset_sha256=SHA, responses=["#### 2"])
        self.record["routed_experts_artifact"] = generation.save_routed_artifact(
            self.root, 3, SHA, response(), **DIMS
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_artifact_identity_and_native_response_survive_round_trip(self):
        routes = generation.validate_routed_artifact(self.record, **DIMS)
        self.assertEqual(routes.shape, (4, 2, 2))
        reference = self.record["routed_experts_artifact"]
        payload = json.loads(gzip.decompress(Path(reference["path"]).read_bytes()))
        self.assertEqual(payload["response"], response())
        self.assertEqual(payload["routed_experts_prompt_start"], 0)

    def test_repeat_write_is_content_addressed_and_does_not_replace_existing_file(self):
        before = Path(self.record["routed_experts_artifact"]["path"]).stat().st_mtime_ns
        again = generation.save_routed_artifact(self.root, 3, SHA, response(), **DIMS)
        self.assertEqual(again, self.record["routed_experts_artifact"])
        self.assertEqual(Path(again["path"]).stat().st_mtime_ns, before)

    def test_changed_file_is_rejected(self):
        Path(self.record["routed_experts_artifact"]["path"]).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            generation.validate_routed_artifact(self.record, **DIMS)

    def test_different_sample_or_dataset_identity_is_rejected(self):
        for changed in ({"id": 4}, {"dataset_sha256": "b" * 64}):
            record = dict(self.record, **changed)
            with self.assertRaisesRegex(ValueError, "identity"):
                generation.validate_routed_artifact(record, **DIMS)

    def test_changed_answer_or_shape_is_rejected(self):
        changed = dict(self.record, responses=["different answer"])
        with self.assertRaisesRegex(ValueError, "answer"):
            generation.validate_routed_artifact(changed, **DIMS)
        changed = copy.deepcopy(self.record)
        changed["routed_experts_artifact"]["shape"] = [99, 2, 2]
        with self.assertRaisesRegex(ValueError, "shape/usage"):
            generation.validate_routed_artifact(changed, **DIMS)

    def test_missing_artifact_and_old_text_log_checkpoint_are_rejected(self):
        changed = dict(self.record)
        del changed["routed_experts_artifact"]
        with self.assertRaisesRegex(ValueError, "old text-log"):
            generation.validate_routed_artifact(changed, **DIMS)
        Path(self.record["routed_experts_artifact"]["path"]).unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            generation.validate_routed_artifact(self.record, **DIMS)


class IncrementalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_routes_commit_before_jsonl_and_request_keeps_full_prompt_routes(self):
        requests = []

        async def fake(address, **request):
            requests.append(request)
            return response()

        class Checkpoint:
            records = []

            def append(self, record):
                generation.validate_routed_artifact(record, **DIMS)
                self.records.append(record)

        checkpoint = Checkpoint()
        asyncio.run(generation.generate_sequential(
            ["http://test"], "/model", SAMPLING, [row(0), row(3), row(10)], checkpoint,
            request_fn=fake, dataset_sha256=SHA, capture_routed_experts=True,
            routes_dir=self.root, **DIMS,
        ))
        self.assertEqual([record["id"] for record in checkpoint.records], [0, 3, 10])
        self.assertTrue(all(request["routed_experts_prompt_start"] == 0 for request in requests))
        self.assertTrue(all(request["n"] == 1 and request["stream"] is False for request in requests))
        self.assertTrue(all(request["model"] == "pruning-model" for request in requests))

    def test_invalid_routes_never_commit_a_result(self):
        async def fake(address, **request):
            body = response()
            body["choices"][0]["routed_experts"] = None
            return body

        checkpoint = mock.Mock()
        with self.assertRaises(ValueError):
            asyncio.run(generation.generate_sequential(
                ["http://test"], "/model", SAMPLING, [row(3)], checkpoint,
                request_fn=fake, dataset_sha256=SHA, capture_routed_experts=True,
                routes_dir=self.root, **DIMS,
            ))
        checkpoint.append.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_selection_then_checkpoint_subtraction_preserves_requested_order(self):
        rows = [row(index) for index in range(10)]
        selected = generation.select_pending(rows, "[1,3,4,5,8]", {4, 7})
        self.assertEqual([item["id"] for item in selected], [1, 3, 5, 8])
        self.assertEqual(generation.parse_selection("1:10:2", 10), [1, 3, 5, 7, 9])
        self.assertEqual(generation.parse_selection("null", 10), list(range(10)))

    def test_position_selection_maps_sparse_ids_before_checkpoint_subtraction(self):
        rows = [row(sample_id) for sample_id in (10, 3, 42)]
        pending = generation.select_pending(rows, "[2,0]", set())
        self.assertEqual([item["id"] for item in pending], [42, 10])
        pending = generation.select_pending(rows, "[2,0]", {42})
        self.assertEqual([item["id"] for item in pending], [10])
        pending = generation.select_pending(rows, "0:3:2", set())
        self.assertEqual([item["id"] for item in pending], [10, 42])
        pending = generation.select_pending(rows, "::-1", {10})
        self.assertEqual([item["id"] for item in pending], [42, 3])
        with self.assertRaises(IndexError):
            generation.select_pending(rows, "[42]", set())

    def test_hash_mismatch_does_not_repair_incomplete_checkpoint(self):
        path = self.root / "results.jsonl"
        record = dict(row(3), dataset_sha256=SHA, responses=["#### 2"])
        original = (json.dumps(record) + '\n{"id":').encode()
        path.write_bytes(original)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            generation.JsonlCheckpoint(path, dataset_sha256="b" * 64)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(self.root.glob("*.bak")), [])

    def test_missing_routes_validator_does_not_repair_incomplete_checkpoint(self):
        path = self.root / "results.jsonl"
        record = dict(row(3), dataset_sha256=SHA, responses=["#### 2"])
        original = (json.dumps(record) + '\n{"id":').encode()
        path.write_bytes(original)

        def validate(records):
            for item in records:
                generation.validate_routed_artifact(item, **DIMS)

        with self.assertRaisesRegex(ValueError, "old text-log"):
            generation.JsonlCheckpoint(path, dataset_sha256=SHA, records_validator=validate)
        self.assertEqual(path.read_bytes(), original)

    def test_committed_results_survive_later_request_failure_and_resume(self):
        path = self.root / "results.jsonl"
        calls = []

        async def fake(address, **request):
            calls.append(request["messages"][0]["content"])
            if len(calls) == 2:
                raise RuntimeError("connection interrupted")
            return response()

        with generation.JsonlCheckpoint(path, dataset_sha256=SHA) as checkpoint:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                asyncio.run(generation.generate_sequential(
                    ["http://test"], "/model", SAMPLING, [row(0), row(3)], checkpoint,
                    request_fn=fake, dataset_sha256=SHA, capture_routed_experts=True,
                    routes_dir=self.root / "routes", **DIMS,
                ))
        records = generation.read_results(path)
        self.assertEqual([item["id"] for item in records], [0])
        generation.validate_routed_artifact(records[0], **DIMS)
        pending = generation.select_pending([row(index) for index in range(4)], "[0,3]", {0})
        self.assertEqual([item["id"] for item in pending], [3])


if __name__ == "__main__":
    unittest.main()
