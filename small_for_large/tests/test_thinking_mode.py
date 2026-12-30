"""CPU checks for explicit request modes and incompatible checkpoint isolation."""

import asyncio
import copy
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from test_native_generation import DIMS, SAMPLING, SHA, generation, response, row


class HelperModeTests(unittest.TestCase):
    def test_thinking_alias_is_normalized_or_conflicts_are_rejected(self):
        enabled = generation.normalize_sampling_params({"chat_template_kwargs": {"thinking": True}})
        self.assertEqual(enabled["chat_template_kwargs"], {"enable_thinking": True})
        with self.assertRaisesRegex(ValueError, "Conflicting thinking"):
            generation.normalize_sampling_params({"chat_template_kwargs": {
                "thinking": True, "enable_thinking": False,
            }})

    def test_direct_helper_sends_and_records_non_thinking_by_default(self):
        requests, records = [], []

        async def fake(address, **request):
            requests.append(request)
            return response()

        asyncio.run(generation.generate_samples(
            ["http://test"], "/model", SAMPLING, [row(0)],
            types.SimpleNamespace(append=records.append), request_fn=fake,
            dataset_sha256=SHA,
        ))
        self.assertIs(requests[0]["chat_template_kwargs"]["enable_thinking"], False)
        self.assertEqual(records[0]["_generation"]["sampling"]["chat_template_kwargs"],
                         requests[0]["chat_template_kwargs"])
        self.assertNotIn("chat_template_kwargs", SAMPLING)  # Caller-owned dict stays unchanged.


@unittest.skipUnless(os.name == "posix", "Durable JSONL locking uses Linux fcntl")
class WorkflowModeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root / "input.parquet"
        self.dataset.write_bytes(b"stable-parquet-fixture")
        self.rows = [{"prompt": row(index)["prompt"], "extra_info": {"index": index}} for index in range(2)]
        frame = types.SimpleNamespace(to_dict=lambda **kwargs: copy.deepcopy(self.rows))
        pandas = types.SimpleNamespace(read_parquet=lambda path: frame, concat=lambda *a, **kw: frame)
        self.pandas = mock.patch.dict(sys.modules, {"pandas": pandas})
        self.pandas.start()
        self.addCleanup(self.pandas.stop)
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

    def test_collection_and_evaluation_default_off_and_can_explicitly_enable(self):
        for capture in (False, True):
            for enabled in (False, True):
                with self.subTest(capture=capture, enabled=enabled):
                    extra = ["--enable-thinking"] if enabled else []
                    if capture:
                        extra += ["--capture-routed-experts", "--routes-dir", str(self.root / "routes")]
                    args = self.arguments(f"result-{capture}-{enabled}", *extra)
                    generation.run_generation(args)
                    records = generation.read_results(args.output)
                    self.assertEqual(len(records), 2)
                    self.assertIs(self.requests[-1]["chat_template_kwargs"]["enable_thinking"], enabled)
                    self.assertIs(records[0]["_generation"]["sampling"]["chat_template_kwargs"]
                                  ["enable_thinking"], enabled)
                    if capture:
                        generation.validate_routed_artifact(records[0], **DIMS)

    def test_same_mode_resume_skips_committed_ids_and_does_not_launch_when_done(self):
        args = self.arguments("resume", "--selection", "[0]")
        generation.run_generation(args)
        original = Path(args.output).read_bytes()
        self.requests.clear()
        args.selection = "null"
        generation.run_generation(args)
        self.assertEqual([item["messages"][0]["content"] for item in self.requests], ["1"])
        self.assertTrue(Path(args.output).read_bytes().startswith(original))
        self.service.reset_mock()
        self.requests.clear()
        generation.run_generation(args)
        self.service.assert_not_called()
        self.assertEqual(self.requests, [])

    def test_unknown_or_changed_mode_is_rejected_before_service_or_checkpoint_repair(self):
        args = self.arguments("seed", "--selection", "[0]")
        generation.run_generation(args)
        saved = generation.read_results(args.output)[0]
        for variant in ("missing-mode", "enabled", "no-generation"):
            for imported in (False, True):
                with self.subTest(variant=variant, imported=imported):
                    record = copy.deepcopy(saved)
                    if variant == "missing-mode":
                        del record["_generation"]["sampling"]["chat_template_kwargs"]
                    elif variant == "enabled":
                        record["_generation"]["sampling"]["chat_template_kwargs"]["enable_thinking"] = True
                    else:
                        del record["_generation"]
                    path = self.root / f"{variant}-{imported}.jsonl"
                    original = (json.dumps(record) + '\n{"id":').encode()
                    path.write_bytes(original)
                    extra = ["--resume-path", str(path)] if imported else []
                    check = self.arguments(f"target-{variant}-{imported}", *extra)
                    if not imported:
                        check.output = str(path)
                    self.service.reset_mock()
                    with self.assertRaisesRegex(ValueError, "thinking mode"):
                        generation.run_generation(check)
                    self.service.assert_not_called()
                    self.assertEqual(path.read_bytes(), original)
                    if imported:
                        self.assertFalse(Path(check.output).exists())


if __name__ == "__main__":
    unittest.main()
