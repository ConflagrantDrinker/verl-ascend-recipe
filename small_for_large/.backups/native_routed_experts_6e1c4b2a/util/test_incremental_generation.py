"""Stdlib-only generation/checkpoint tests; never launch a model or Ray worker.

Run on Linux with Python 3.9+: python3 -m unittest -v test_incremental_generation
"""

import asyncio
import copy
import hashlib
import importlib.util
import json
import os
import runpy
import sys
import tempfile
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("incremental_generation_under_test", HERE / "main_generation_server.py")
generation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(generation)
MODEL = "/models/example"
SAMPLING = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 32}
INPUT_BYTES = b"PAR1\x00stdlib-test-input\x01PAR1"
DATASET_SHA256 = hashlib.sha256(INPUT_BYTES).hexdigest()
try:
    import fcntl  # noqa: F401
except ImportError:
    HAVE_FCNTL = False
else:
    HAVE_FCNTL = True


def dataset(count=10, ids=None):
    return [
        {
            "id": sample_id,
            "prompt": [{"role": "user", "content": "question {}".format(sample_id)}],
            "data_source": "openai/gsm8k",
            "reward_model": {"style": "rule", "ground_truth": str(sample_id)},
            "extra_info": {"index": position, "split": "test"},
        }
        for position, sample_id in enumerate(range(count) if ids is None else ids)
    ]


def result(row, response="answer", provenance=True, dataset_sha256=DATASET_SHA256):
    record = copy.deepcopy(row)
    record["responses"] = [response]
    record["dataset_sha256"] = dataset_sha256
    if provenance:
        record["_generation"] = {
            "upstream_commit": generation.UPSTREAM_COMMIT,
            "input_sha256": generation.input_digest(row),
            "model_path": MODEL,
            "sampling": copy.deepcopy(SAMPLING),
        }
    return record


def jsonl(records):
    return b"".join((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8") for record in records)


class AttrDict(dict):
    __getattr__ = dict.__getitem__


def configuration(output_path, selection=None, resume_path=None):
    return types.SimpleNamespace(
        data=AttrDict(
            train_files=str(Path(output_path).with_name("input.parquet")), prompt_key="prompt", output_path=str(output_path),
            selection=selection, resume_path=None if resume_path is None else str(resume_path),
        ),
        actor_rollout_ref=types.SimpleNamespace(
            model=types.SimpleNamespace(path=MODEL),
            rollout=types.SimpleNamespace(temperature=0.0, top_p=1.0, response_length=32, n=8),
        ),
    )


class FakeFrame:
    def __init__(self, rows):
        self.rows = copy.deepcopy(rows)

    def to_dict(self, orient):
        if orient != "records":
            raise AssertionError("Unexpected DataFrame conversion")
        return copy.deepcopy(self.rows)


def runtime_modules(rows, parquet_results=None, file_rows=None):
    pandas = types.ModuleType("pandas")

    def read_parquet(path):
        if parquet_results is not None and str(path).endswith("resume.parquet"):
            return FakeFrame(parquet_results)
        if file_rows is not None:
            return FakeFrame(file_rows[str(path)])
        return FakeFrame(rows)

    def concat(frames, ignore_index):
        if ignore_index is not True:
            raise AssertionError("Dataset positions must use a fresh concatenated index")
        return FakeFrame([row for frame in frames for row in frame.rows])

    pandas.read_parquet = mock.Mock(side_effect=read_parquet)
    pandas.concat = mock.Mock(side_effect=concat)
    omegaconf = types.ModuleType("omegaconf")
    omegaconf.ListConfig = type("ListConfig", (list,), {})
    ray = types.ModuleType("ray")
    ray.init = mock.Mock()
    ray.shutdown = mock.Mock()
    return {"pandas": pandas, "omegaconf": omegaconf, "ray": ray}


class SelectionTests(unittest.TestCase):
    def test_assigned_ids_are_full_input_positions_and_original_rows_are_unchanged(self):
        rows = dataset(count=12)
        for index, row in enumerate(rows):
            if index % 2:
                row["id"] = "old-{}".format(index)
            else:
                row.pop("id")
        original = copy.deepcopy(rows)
        assigned = generation.assign_sample_ids(rows)
        self.assertEqual([row["id"] for row in assigned], list(range(12)))
        self.assertEqual(rows, original)
        self.assertTrue(all(before is not after for before, after in zip(rows, assigned)))
        selected = generation.select_pending(assigned, [0, 3, 10], set())
        self.assertEqual([row["id"] for row in selected], [0, 3, 10])
        self.assertEqual([row["extra_info"]["index"] for row in selected], [0, 3, 10])

    def test_slice_and_index_list_follow_original_python_positions(self):
        cases = [
            (None, list(range(10))), (":", list(range(10))), ("2:9:2", [2, 4, 6, 8]),
            ("[1:8:3]", [1, 4, 7]), ("::-1", list(reversed(range(10)))),
            ("-4:-1", [6, 7, 8]), ("20:30", []), ("[]", []),
            ("[8, 1, -1]", [8, 1, 9]), ((3, 0), [3, 0]), (-1, [9]),
        ]
        for selection, expected in cases:
            with self.subTest(selection=selection):
                self.assertEqual(generation.parse_selection(selection, 10), expected)
        rows = dataset(ids=[90, 30, 70, 10])
        self.assertEqual([row["id"] for row in generation.select_pending(rows, [2, 0, -1], {90})], [70, 10])

    def test_mandatory_select_before_completed_filter_example(self):
        pending = generation.select_pending(dataset(), [1, 3, 4, 5, 8], {4, 7})
        self.assertEqual([row["id"] for row in pending], [1, 3, 5, 8])

    def test_invalid_and_repeated_positions_fail(self):
        for selection in ([0, 0], [0, -10], [True], [1.0], True, "abc", "1:2:3:4", "::0"):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                generation.parse_selection(selection, 10)
        for selection in ([10], [-11]):
            with self.subTest(selection=selection), self.assertRaises(IndexError):
                generation.parse_selection(selection, 10)

    def test_dataset_requires_unique_integer_ids_and_chat_prompts(self):
        invalid_rows = [
            [{"id": True, "prompt": [{"role": "user", "content": "q"}]}],
            [{"id": -1, "prompt": [{"role": "user", "content": "q"}]}],
            [{"id": "0", "prompt": [{"role": "user", "content": "q"}]}],
            dataset(ids=[0, 0]), [{"id": 0, "prompt": []}],
            [{"id": 0, "prompt": "question"}], [{"id": 0, "prompt": [{"content": "q"}]}],
        ]
        for rows in invalid_rows:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                generation.validate_dataset(rows)


class DatasetFingerprintTests(unittest.TestCase):
    def test_single_file_sha_is_raw_bytes_and_independent_of_path_and_mtime(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.parquet"
            renamed = Path(directory) / "different-name.parquet"
            first.write_bytes(INPUT_BYTES)
            renamed.write_bytes(INPUT_BYTES)
            os.utime(renamed, (1000000000, 1000000000))
            self.assertEqual(generation.dataset_fingerprint([first]), DATASET_SHA256)
            self.assertEqual(generation.dataset_fingerprint([renamed]), DATASET_SHA256)
            first.write_bytes(INPUT_BYTES + b"changed")
            self.assertNotEqual(generation.dataset_fingerprint([first]), DATASET_SHA256)

    def test_multiple_files_digest_is_ordered_content_manifest_without_paths_or_mtime(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "a.parquet"
            second = Path(directory) / "b.parquet"
            copied_first = Path(directory) / "copied-a.parquet"
            copied_second = Path(directory) / "copied-b.parquet"
            first_bytes, second_bytes = b"PAR1-first-PAR1", b"PAR1-second-PAR1"
            for path, raw in ((first, first_bytes), (copied_first, first_bytes), (second, second_bytes), (copied_second, second_bytes)):
                path.write_bytes(raw)
            os.utime(copied_first, (1000000000, 1000000000))
            os.utime(copied_second, (1100000000, 1100000000))
            manifest = {"schema": "verl-input-files-v1", "files": [
                {"sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}
                for raw in (first_bytes, second_bytes)
            ]}
            encoded = json.dumps(
                manifest, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")
            expected = hashlib.sha256(encoded).hexdigest()
            self.assertEqual(generation.dataset_fingerprint([first, second]), expected)
            self.assertEqual(generation.dataset_fingerprint([copied_first, copied_second]), expected)
            self.assertNotEqual(generation.dataset_fingerprint([second, first]), expected)
            self.assertNotEqual(generation.dataset_fingerprint([first, first]), expected)

    def test_resume_sha_is_required_lowercase_hex_and_consistent_for_every_record(self):
        valid = result(dataset()[0])
        generation.validate_dataset_sha256([valid], DATASET_SHA256)
        cases = []
        missing = copy.deepcopy(valid)
        missing.pop("dataset_sha256")
        cases.append([missing])
        for value in (None, "", "f" * 63, "z" * 64, DATASET_SHA256.upper(), "0" * 64):
            invalid = copy.deepcopy(valid)
            invalid["dataset_sha256"] = value
            cases.append([invalid])
        mixed = result(dataset()[1], dataset_sha256="0" * 64)
        cases.append([valid, mixed])
        for records in cases:
            with self.subTest(records=records), self.assertRaises(ValueError):
                generation.validate_dataset_sha256(records, DATASET_SHA256)


@unittest.skipUnless(HAVE_FCNTL, "Durable checkpoint implementation targets Linux fcntl")
class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "results.jsonl"
        self.rows = dataset()

    def test_append_is_readable_and_rejects_duplicate_id(self):
        with generation.JsonlCheckpoint(self.path) as checkpoint:
            checkpoint.append(result(self.rows[3]))
            self.assertEqual(generation.read_results(self.path), [result(self.rows[3])])
            before = self.path.read_bytes()
            with self.assertRaises(ValueError):
                checkpoint.append(result(self.rows[3], "different"))
            self.assertEqual(self.path.read_bytes(), before)
        self.assertTrue(self.path.read_bytes().endswith(b"\n"))

    def test_second_writer_is_rejected(self):
        with generation.JsonlCheckpoint(self.path):
            with self.assertRaises(RuntimeError):
                generation.JsonlCheckpoint(self.path)

    def test_incomplete_final_record_is_backed_up_then_repaired(self):
        committed = result(self.rows[4])
        tail = b'{"id": 7, "responses": ["incomplete'
        self.path.write_bytes(jsonl([committed]) + tail)
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always")
            with generation.JsonlCheckpoint(self.path) as checkpoint:
                self.assertEqual(checkpoint.ids, {4})
                checkpoint.append(result(self.rows[7]))
        backups = list(self.path.parent.glob("results.jsonl.incomplete.*.bak"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), tail)
        self.assertTrue(any("repaired" in str(item.message) for item in observed))
        self.assertEqual([row["id"] for row in generation.read_results(self.path)], [4, 7])

    def test_read_results_ignores_incomplete_tail_without_mutation(self):
        raw = jsonl([result(self.rows[1])]) + b'{"id":2'
        self.path.write_bytes(raw)
        with self.assertWarns(RuntimeWarning):
            self.assertEqual([row["id"] for row in generation.read_results(self.path)], [1])
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_valid_final_record_without_newline_survives_append(self):
        self.path.write_bytes(jsonl([result(self.rows[1])]).rstrip(b"\n"))
        self.assertEqual([row["id"] for row in generation.read_results(self.path)], [1])
        with generation.JsonlCheckpoint(self.path) as checkpoint:
            checkpoint.append(result(self.rows[2]))
        self.assertEqual([row["id"] for row in generation.read_results(self.path)], [1, 2])
        self.assertEqual(len(self.path.read_bytes().splitlines()), 2)
        self.assertFalse(list(self.path.parent.glob("*.bak")))

    def test_complete_corrupt_duplicate_or_invalid_records_are_never_repaired(self):
        valid = jsonl([result(self.rows[0])])
        cases = [
            valid + b"bad json\n", b"bad json\n" + valid,
            valid + valid, b'{"id":1,"responses":[]}\n',
            b'{"id":1,"responses":["a","b"]}',
            b'{"id":true,"responses":["a"]}',
            b'{"id":1,"responses":[" "]}',
        ]
        for raw in cases:
            with self.subTest(raw=raw):
                self.path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    generation.read_results(self.path)
                with self.assertRaises(ValueError):
                    generation.JsonlCheckpoint(self.path)
                self.assertEqual(self.path.read_bytes(), raw)
                self.assertFalse(list(self.path.parent.glob("*.bak")))

    def test_incremental_output_requires_jsonl(self):
        with self.assertRaises(ValueError):
            generation.JsonlCheckpoint(self.path.with_suffix(".parquet"))
        with self.assertRaises(ValueError):
            generation.read_results(self.path.with_suffix(".json"))

    def test_sha_validation_precedes_tail_repair_or_newline_insertion(self):
        missing = result(self.rows[0])
        missing.pop("dataset_sha256")
        mismatch = result(self.rows[0], dataset_sha256="0" * 64)
        mixed = [result(self.rows[0]), result(self.rows[1], dataset_sha256="0" * 64)]
        for records in ([missing], [mismatch], mixed):
            for incomplete_tail in (False, True):
                raw = jsonl(records)
                raw = raw + b'{"id":5' if incomplete_tail else raw.rstrip(b"\n")
                with self.subTest(records=records, incomplete_tail=incomplete_tail):
                    self.path.write_bytes(raw)
                    with self.assertRaises(ValueError):
                        generation.JsonlCheckpoint(self.path, dataset_sha256=DATASET_SHA256)
                    self.assertEqual(self.path.read_bytes(), raw)
                    self.assertFalse(list(self.path.parent.glob("*.bak")))

    def test_import_preserves_full_ids_and_selects_original_positions(self):
        imported = [result(self.rows[4]), result(self.rows[7])]
        with generation.JsonlCheckpoint(self.path) as checkpoint:
            pending = generation.prepare_checkpoint(
                self.rows, checkpoint, [1, 3, 4, 5, 8], imported, MODEL, SAMPLING,
                dataset_sha256=DATASET_SHA256,
            )
            self.assertEqual([row["id"] for row in pending], [1, 3, 5, 8])
            self.assertEqual(checkpoint.ids, {4, 7})
        self.assertEqual([row["id"] for row in generation.read_results(self.path)], [4, 7])

    def test_resume_conflicts_fail_before_any_import(self):
        changed_dataset = result(self.rows[2])
        changed_dataset["_generation"]["input_sha256"] = "wrong"
        changed_model = result(self.rows[2])
        changed_model["_generation"]["model_path"] = "/other/model"
        changed_sampling = result(self.rows[2])
        changed_sampling["_generation"]["sampling"]["temperature"] = 1.0
        changed_prompt = result(self.rows[2], provenance=False)
        changed_prompt["prompt"][0]["content"] = "different question"
        malformed_metadata = result(self.rows[2])
        malformed_metadata["_generation"] = "invalid"
        cases = [changed_dataset, changed_model, changed_sampling, changed_prompt, malformed_metadata,
                 result(dataset(ids=[100])[0]), result(self.rows[0], "conflicting response")]
        for invalid in cases:
            with self.subTest(invalid=invalid):
                self.path.write_bytes(jsonl([result(self.rows[0])]))
                before = self.path.read_bytes()
                with generation.JsonlCheckpoint(self.path) as checkpoint:
                    with self.assertRaises(ValueError):
                        generation.prepare_checkpoint(
                            self.rows, checkpoint, None, [result(self.rows[1]), invalid], MODEL, SAMPLING,
                            dataset_sha256=DATASET_SHA256,
                        )
                    self.assertEqual(checkpoint.ids, {0})
                self.assertEqual(self.path.read_bytes(), before)

    def test_existing_checkpoint_provenance_is_validated(self):
        self.path.write_bytes(jsonl([result(self.rows[0])]))
        changed_rows = copy.deepcopy(self.rows)
        changed_rows[0]["reward_model"]["ground_truth"] = "changed"
        with generation.JsonlCheckpoint(self.path) as checkpoint:
            with self.assertRaises(ValueError):
                generation.prepare_checkpoint(
                    changed_rows, checkpoint, [], [], MODEL, SAMPLING, dataset_sha256=DATASET_SHA256,
                )

    def test_sequential_requests_force_one_and_commit_before_next_request(self):
        events = []
        active = 0
        max_active = 0
        real_fsync = os.fsync
        supplied = dict(SAMPLING, n=9)
        original = copy.deepcopy(self.rows[:3])

        def fsync(fd):
            real_fsync(fd)
            # Reading a second handle here proves the buffered record was flushed.
            ids = [record["id"] for record in generation.read_results(self.path)]
            events.append(("fsync", ids))

        async def request(address, **kwargs):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            self.assertEqual(kwargs["n"], 1)
            self.assertFalse(kwargs["stream"])
            self.assertEqual(kwargs["model"], MODEL)
            sample_id = int(kwargs["messages"][0]["content"].split()[-1])
            events.append(("request", sample_id, address))
            await asyncio.sleep(0)
            active -= 1
            return "response {}".format(sample_id)

        with generation.JsonlCheckpoint(self.path) as checkpoint:
            with mock.patch.object(generation.os, "fsync", side_effect=fsync):
                asyncio.run(generation.generate_sequential(
                    ["server-a", "server-b"], MODEL, supplied, self.rows[:3], checkpoint, request_fn=request,
                    dataset_sha256=DATASET_SHA256,
                ))
        self.assertEqual(max_active, 1)
        self.assertEqual(events, [
            ("request", 0, "server-a"), ("fsync", [0]),
            ("request", 1, "server-b"), ("fsync", [0, 1]),
            ("request", 2, "server-a"), ("fsync", [0, 1, 2]),
        ])
        records = generation.read_results(self.path)
        for row, saved in zip(original, records):
            self.assertEqual(saved["responses"], ["response {}".format(row["id"])])
            self.assertEqual(saved["dataset_sha256"], DATASET_SHA256)
            self.assertEqual(saved["_generation"]["input_sha256"], generation.input_digest(row))
            for key in row:
                self.assertEqual(saved[key], row[key])
        self.assertEqual(self.rows[:3], original)
        self.assertEqual(supplied["n"], 9)


@unittest.skipUnless(HAVE_FCNTL, "Durable checkpoint implementation targets Linux fcntl")
class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "results.jsonl"
        self.input_path = self.path.with_name("input.parquet")
        self.input_path.write_bytes(INPUT_BYTES)
        self.rows = dataset()
        # Keep every filesystem mutation inside the test's temporary directory,
        # even when the invoking shell has an active capture path configured.
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("TOPK_SAVE_PATH", None)

    def assert_sha_failure_preserves_state(self, config, modules):
        capture = self.path.parent / "capture"
        capture.mkdir(exist_ok=True)
        routing_log = capture / "layer_3_0.txt"
        routing_log.write_text("must remain untouched", encoding="utf-8")
        before_output = self.path.read_bytes() if self.path.exists() else None
        before_entries = set(self.path.parent.iterdir())
        with mock.patch.dict(os.environ, {"TOPK_SAVE_PATH": str(capture)}), mock.patch.dict(
            sys.modules, modules
        ), mock.patch.object(generation, "start_server", new=mock.AsyncMock()) as start, mock.patch.object(
            generation.JsonlCheckpoint, "append"
        ) as append:
            with self.assertRaises(ValueError):
                generation.run_generation(config)
        if before_output is None:
            self.assertFalse(self.path.exists())
        else:
            self.assertEqual(self.path.read_bytes(), before_output)
        self.assertEqual(routing_log.read_text(encoding="utf-8"), "must remain untouched")
        self.assertEqual(set(self.path.parent.iterdir()), before_entries)
        self.assertFalse(list(self.path.parent.glob("*.bak")))
        modules["ray"].init.assert_not_called()
        modules["ray"].shutdown.assert_not_called()
        start.assert_not_called()
        append.assert_not_called()

    def test_missing_or_existing_input_ids_are_replaced_after_full_concatenation(self):
        rows = dataset(count=12)
        for index, row in enumerate(rows):
            if index % 2:
                row["id"] = 999
            else:
                row.pop("id")
        original = copy.deepcopy(rows)
        second_path = self.path.with_name("second.parquet")
        second_path.write_bytes(b"PAR1-second-file-PAR1")
        for multiple in (False, True):
            with self.subTest(multiple=multiple):
                output = self.path.with_name("multiple.jsonl" if multiple else "single.jsonl")
                config = configuration(output, [0, 3, 10])
                files = [self.input_path, second_path] if multiple else [self.input_path]
                config.data.train_files = [str(path) for path in files] if multiple else str(files[0])
                file_rows = {str(self.input_path): rows[:6], str(second_path): rows[6:]} if multiple else None
                modules = runtime_modules(rows, file_rows=file_rows)
                requested = []

                async def request(address, **kwargs):
                    requested.append(int(kwargs["messages"][0]["content"].split()[-1]))
                    return "answer"

                with mock.patch.dict(sys.modules, modules), mock.patch.object(
                    generation, "start_server", new=mock.AsyncMock(return_value=([], ["server"]))
                ), mock.patch.object(generation, "submit_request", side_effect=request):
                    generation.run_generation(config)
                self.assertEqual(requested, [0, 3, 10])
                saved = generation.read_results(output)
                self.assertEqual([row["id"] for row in saved], [0, 3, 10])
                self.assertEqual({row["dataset_sha256"] for row in saved}, {generation.dataset_fingerprint(files)})
                self.assertEqual([row["extra_info"]["index"] for row in saved], [0, 3, 10])
        self.assertEqual(rows, original)

    def test_changes_outside_selected_or_completed_rows_reject_resume_without_side_effects(self):
        changed_rows = copy.deepcopy(self.rows)
        changed_rows[9]["prompt"][0]["content"] = "unselected row has changed"
        self.input_path.write_bytes(INPUT_BYTES + b"changed-unselected-row")
        for selection in ([0], [3]):
            for incomplete_tail in (False, True):
                with self.subTest(selection=selection, incomplete_tail=incomplete_tail):
                    raw = jsonl([result(self.rows[0])])
                    raw = raw + b'{"id":2' if incomplete_tail else raw.rstrip(b"\n")
                    self.path.write_bytes(raw)
                    self.assert_sha_failure_preserves_state(
                        configuration(self.path, selection), runtime_modules(changed_rows),
                    )

    def test_missing_mismatched_or_mixed_import_hash_never_repairs_output_or_imports_records(self):
        missing = result(self.rows[1])
        missing.pop("dataset_sha256")
        cases = [
            [missing], [result(self.rows[1], dataset_sha256="0" * 64)],
            [result(self.rows[1]), result(self.rows[2], dataset_sha256="0" * 64)],
        ]
        resume_path = self.path.with_name("resume.jsonl")
        for imported in cases:
            for incomplete_tail in (False, True):
                with self.subTest(imported=imported, incomplete_tail=incomplete_tail):
                    raw = jsonl([result(self.rows[0])])
                    raw = raw + b'{"id":8' if incomplete_tail else raw.rstrip(b"\n")
                    self.path.write_bytes(raw)
                    resume_path.write_bytes(jsonl(imported))
                    self.assert_sha_failure_preserves_state(
                        configuration(self.path, [1, 2], resume_path), runtime_modules(self.rows),
                    )
                    self.assertEqual(resume_path.read_bytes(), jsonl(imported))

    def test_missing_hash_in_existing_output_or_legacy_parquet_is_rejected(self):
        missing = result(self.rows[0], provenance=False)
        missing.pop("dataset_sha256")
        self.path.write_bytes(jsonl([missing]).rstrip(b"\n"))
        self.assert_sha_failure_preserves_state(configuration(self.path, [1]), runtime_modules(self.rows))
        self.path.write_bytes(jsonl([result(self.rows[0])]).rstrip(b"\n"))
        self.assert_sha_failure_preserves_state(
            configuration(self.path, [1], self.path.with_name("resume.parquet")),
            runtime_modules(self.rows, parquet_results=[missing]),
        )

    def test_input_file_replaced_during_dataframe_read_is_rejected_before_checkpoint_mutation(self):
        self.path.write_bytes(jsonl([result(self.rows[0])]).rstrip(b"\n"))
        modules = runtime_modules(self.rows)

        def mutate_during_read(path):
            self.input_path.write_bytes(INPUT_BYTES + b"replacement-during-read")
            return FakeFrame(self.rows)

        modules["pandas"].read_parquet.side_effect = mutate_during_read
        self.assert_sha_failure_preserves_state(configuration(self.path, [1]), modules)

    def test_same_input_bytes_with_new_selection_path_and_mtime_resume_successfully(self):
        modules = runtime_modules(self.rows)
        requested = []

        async def request(address, **kwargs):
            sample_id = int(kwargs["messages"][0]["content"].split()[-1])
            requested.append(sample_id)
            return "answer {}".format(sample_id)

        with mock.patch.dict(sys.modules, modules), mock.patch.object(
            generation, "start_server", new=mock.AsyncMock(return_value=([], ["server"]))
        ), mock.patch.object(generation, "submit_request", side_effect=request):
            generation.run_generation(configuration(self.path, [0]))
            identical_copy = self.path.with_name("relocated.parquet")
            identical_copy.write_bytes(INPUT_BYTES)
            os.utime(identical_copy, (1000000000, 1000000000))
            config = configuration(self.path, [0, 3])
            config.data.train_files = str(identical_copy)
            generation.run_generation(config)
        self.assertEqual(requested, [0, 3])
        saved = generation.read_results(self.path)
        self.assertEqual([row["id"] for row in saved], [0, 3])
        self.assertEqual({row["dataset_sha256"] for row in saved}, {DATASET_SHA256})

    def test_empty_or_all_completed_selection_never_initializes_ray_or_server(self):
        for selection, completed in (([], []), ([4, 7], [4, 7])):
            with self.subTest(selection=selection):
                self.path.write_bytes(jsonl([result(self.rows[index]) for index in completed]))
                modules = runtime_modules(self.rows)
                modules["ray"].init.side_effect = AssertionError("Ray must not initialize")
                with mock.patch.dict(sys.modules, modules), mock.patch.object(
                    generation, "start_server", new=mock.AsyncMock(side_effect=AssertionError("No server needed"))
                ) as start:
                    generation.run_generation(configuration(self.path, selection))
                modules["ray"].init.assert_not_called()
                modules["ray"].shutdown.assert_not_called()
                start.assert_not_called()

    def test_failure_keeps_prior_records_and_restart_requests_only_remaining_ids(self):
        modules = runtime_modules(self.rows)
        first_calls = []
        second_calls = []

        async def first_request(address, **kwargs):
            sample_id = int(kwargs["messages"][0]["content"].split()[-1])
            first_calls.append(sample_id)
            if sample_id == 0:
                raise RuntimeError("injected network failure")
            return "answer {}".format(sample_id)

        async def second_request(address, **kwargs):
            sample_id = int(kwargs["messages"][0]["content"].split()[-1])
            second_calls.append(sample_id)
            return "answer {}".format(sample_id)

        config = configuration(self.path, [2, 0, 1])
        with mock.patch.dict(sys.modules, modules), mock.patch.object(
            generation, "start_server", new=mock.AsyncMock(return_value=([object()], ["server"]))
        ) as start:
            with mock.patch.object(generation, "submit_request", side_effect=first_request):
                with self.assertRaisesRegex(RuntimeError, "injected network failure"):
                    generation.run_generation(config)
            self.assertEqual([row["id"] for row in generation.read_results(self.path)], [2])
            with mock.patch.object(generation, "submit_request", side_effect=second_request):
                generation.run_generation(config)
        self.assertEqual(first_calls, [2, 0])
        self.assertEqual(second_calls, [0, 1])
        self.assertEqual([row["id"] for row in generation.read_results(self.path)], [2, 0, 1])
        self.assertEqual(start.await_count, 2)
        self.assertEqual(modules["ray"].init.call_count, 2)
        self.assertEqual(modules["ray"].shutdown.call_count, 2)

    def test_jsonl_resume_imported_without_requesting_completed_ids(self):
        resume_path = self.path.with_name("resume.jsonl")
        resume_path.write_bytes(jsonl([result(self.rows[4]), result(self.rows[7])]))
        modules = runtime_modules(self.rows)
        calls = []

        async def request(address, **kwargs):
            calls.append(int(kwargs["messages"][0]["content"].split()[-1]))
            return "answer"

        with mock.patch.dict(sys.modules, modules), mock.patch.object(
            generation, "start_server", new=mock.AsyncMock(return_value=([], ["server"]))
        ), mock.patch.object(generation, "submit_request", side_effect=request):
            generation.run_generation(configuration(self.path, [1, 3, 4, 5, 8], resume_path))
        self.assertEqual(calls, [1, 3, 5, 8])
        self.assertEqual([row["id"] for row in generation.read_results(self.path)], [4, 7, 1, 3, 5, 8])
        self.assertEqual([row["id"] for row in generation.read_results(resume_path)], [4, 7])

    def test_legacy_parquet_import_warns_and_skips_server_when_selection_done(self):
        legacy = [result(self.rows[4], provenance=False), result(self.rows[7], provenance=False)]
        modules = runtime_modules(self.rows, parquet_results=legacy)
        resume_path = self.path.with_name("resume.parquet")
        with mock.patch.dict(sys.modules, modules), mock.patch.object(
            generation, "start_server", new=mock.AsyncMock()
        ) as start, self.assertWarnsRegex(UserWarning, "dataset SHA256 matched.*metadata is absent"):
            generation.run_generation(configuration(self.path, [7, 4], resume_path))
        self.assertEqual(generation.read_results(self.path), legacy)
        modules["ray"].init.assert_not_called()
        start.assert_not_called()

    def test_duplicate_legacy_parquet_results_are_rejected(self):
        duplicate = [result(self.rows[4], provenance=False)] * 2
        modules = runtime_modules(self.rows, parquet_results=duplicate)
        with mock.patch.dict(sys.modules, modules), self.assertRaisesRegex(ValueError, "Duplicate"):
            generation.read_results(self.path.with_name("resume.parquet"))

    def test_resume_archives_history_before_startup_and_warmup_before_requests(self):
        capture = self.path.parent / "capture"
        capture.mkdir()
        routing_log = capture / "layer_3_0.txt"
        routing_log.write_text("historical", encoding="utf-8")
        (capture / "metadata.json").write_text("keep metadata", encoding="utf-8")
        # Existing archive names must survive both runs without replacement.
        for phase in ("previous_capture", "warmup"):
            reserved = self.path.parent / ("capture_" + phase)
            reserved.mkdir()
            (reserved / "reserved.txt").write_text("reserved", encoding="utf-8")
        modules = runtime_modules(self.rows)
        events = []
        server_starts = []

        def init(**kwargs):
            self.assertFalse(list(capture.glob("*.txt")))
            self.assertNotIn("TOPK_SAVE_PATH", kwargs["runtime_env"]["env_vars"])
            events.append("ray.init")

        async def start(config):
            self.assertEqual(events[-1], "ray.init")
            self.assertFalse(list(capture.glob("*.txt")))
            server_starts.append(len(server_starts) + 1)
            events.append("start_server")
            routing_log.write_text("warmup-{}".format(server_starts[-1]), encoding="utf-8")
            return [object()], ["server"]

        async def request(address, **kwargs):
            self.assertEqual(events[-1], "start_server")
            self.assertFalse(list(capture.glob("*.txt")), "Warmup must be moved before the first dataset request")
            sample_id = int(kwargs["messages"][0]["content"].split()[-1])
            events.append("request-{}".format(sample_id))
            routing_log.write_text("dataset-{}".format(sample_id), encoding="utf-8")
            return "answer {}".format(sample_id)

        modules["ray"].init.side_effect = init
        with mock.patch.dict(os.environ, {"TOPK_SAVE_PATH": str(capture)}), mock.patch.dict(
            sys.modules, modules
        ), mock.patch.object(generation, "start_server", side_effect=start), mock.patch.object(
            generation, "submit_request", side_effect=request
        ):
            generation.run_generation(configuration(self.path, [3]))
            generation.run_generation(configuration(self.path, [3, 5]))
        self.assertEqual(events, ["ray.init", "start_server", "request-3", "ray.init", "start_server", "request-5"])
        self.assertEqual([row["id"] for row in generation.read_results(self.path)], [3, 5])
        history = list(self.path.parent.glob("capture_previous_capture*"))
        warmup = list(self.path.parent.glob("capture_warmup*"))
        self.assertEqual(len(history), 3)
        self.assertEqual(len(warmup), 3)
        history_text = sorted(path.read_text(encoding="utf-8") for archive in history for path in archive.glob("*.txt"))
        warmup_text = sorted(path.read_text(encoding="utf-8") for archive in warmup for path in archive.glob("*.txt"))
        self.assertEqual(history_text, ["dataset-3", "historical", "reserved"])
        self.assertEqual(warmup_text, ["reserved", "warmup-1", "warmup-2"])
        self.assertEqual(routing_log.read_text(encoding="utf-8"), "dataset-5")
        self.assertEqual((capture / "metadata.json").read_text(encoding="utf-8"), "keep metadata")
        self.assertEqual(modules["ray"].shutdown.call_count, 2)

    def test_empty_or_done_selection_does_not_move_existing_capture(self):
        capture = self.path.parent / "capture"
        capture.mkdir()
        log = capture / "layer_3_0.txt"
        log.write_text("historical", encoding="utf-8")
        modules = runtime_modules(self.rows)
        self.path.write_bytes(jsonl([result(self.rows[4])]))
        with mock.patch.dict(os.environ, {"TOPK_SAVE_PATH": str(capture)}), mock.patch.dict(sys.modules, modules):
            generation.run_generation(configuration(self.path, []))
            generation.run_generation(configuration(self.path, [4]))
        self.assertEqual(log.read_text(encoding="utf-8"), "historical")
        self.assertFalse(list(self.path.parent.glob("capture_*")))
        modules["ray"].init.assert_not_called()


class CliAndPreprocessingTests(unittest.TestCase):
    def test_server_replica_allocation_counts_tp_dp_and_pp(self):
        replicas = []

        class Replica:
            def __init__(self, **kwargs):
                self.arguments = kwargs
                self.initialized = False
                self._server_handle = object()
                self._server_address = "server-{}".format(kwargs["replica_rank"])
                replicas.append(self)

            async def init_standalone(self):
                await asyncio.sleep(0)
                self.initialized = True

        replica_module = types.ModuleType("verl.workers.rollout.replica")
        replica_module.get_rollout_replica_class = mock.Mock(return_value=Replica)
        config = configuration("results.jsonl")
        rollout = config.actor_rollout_ref.rollout
        rollout.name = "vllm"
        for tp, dp, pp, nodes, expected in ((2, 8, 1, 1, 1), (2, 4, 2, 2, 2)):
            with self.subTest(tp=tp, dp=dp, pp=pp, nodes=nodes):
                replicas[:] = []
                rollout.tensor_model_parallel_size = tp
                rollout.data_parallel_size = dp
                rollout.pipeline_model_parallel_size = pp
                config.trainer = types.SimpleNamespace(n_gpus_per_node=16, nnodes=nodes)
                with mock.patch.dict(sys.modules, {"verl.workers.rollout.replica": replica_module}):
                    handles, addresses = asyncio.run(generation.start_server(config))
                self.assertEqual(len(replicas), expected)
                self.assertTrue(all(replica.initialized for replica in replicas))
                self.assertEqual([replica.arguments["replica_rank"] for replica in replicas], list(range(expected)))
                self.assertEqual(addresses, ["server-{}".format(index) for index in range(expected)])
                self.assertEqual(handles, [replica._server_handle for replica in replicas])
                for replica in replicas:
                    self.assertIs(replica.arguments["config"], rollout)
                    self.assertIs(replica.arguments["model_config"], config.actor_rollout_ref.model)
                    self.assertEqual(replica.arguments["gpus_per_node"], 16)

    def test_invalid_device_allocation_fails_before_creating_replicas(self):
        replica_module = types.ModuleType("verl.workers.rollout.replica")
        replica_module.get_rollout_replica_class = mock.Mock()
        for tp, dp, pp, devices, nodes in ((0, 1, 1, 16, 1), (2, 2, 2, 0, 1), (2, 4, 2, 8, 1)):
            with self.subTest(tp=tp, dp=dp, pp=pp, devices=devices, nodes=nodes):
                config = configuration("results.jsonl")
                rollout = config.actor_rollout_ref.rollout
                rollout.name = "vllm"
                rollout.tensor_model_parallel_size = tp
                rollout.data_parallel_size = dp
                rollout.pipeline_model_parallel_size = pp
                config.trainer = types.SimpleNamespace(n_gpus_per_node=devices, nnodes=nodes)
                with mock.patch.dict(sys.modules, {"verl.workers.rollout.replica": replica_module}):
                    with self.assertRaises(ValueError):
                        asyncio.run(generation.start_server(config))
        replica_module.get_rollout_replica_class.assert_not_called()

    def test_cli_forces_configured_rollout_n_to_one(self):
        config = configuration("results.jsonl")
        hydra = types.ModuleType("hydra")

        def main(**kwargs):
            self.assertEqual(kwargs["config_name"], "ppo_trainer")
            return lambda fn: lambda: fn(config)

        hydra.main = main
        omegaconf = types.ModuleType("omegaconf")
        omegaconf.OmegaConf = types.SimpleNamespace(resolve=mock.Mock())
        with mock.patch.dict(sys.modules, {"hydra": hydra, "omegaconf": omegaconf}), mock.patch.object(
            generation, "resolve_config_dir", return_value="/config"
        ), mock.patch.object(generation, "run_generation") as run:
            generation.cli()
        self.assertEqual(config.actor_rollout_ref.rollout.n, 1)
        omegaconf.OmegaConf.resolve.assert_called_once_with(config)
        run.assert_called_once_with(config)

    def test_official_gsm8k_preprocessor_retains_split_indices_without_top_level_ids(self):
        raw = {
            "train": [
                {"question": "Train question zero", "answer": "reasoning #### 1,234"},
                {"question": "Train question one", "answer": "reasoning #### -2"},
                {"question": "Train question two", "answer": "reasoning #### 3.5"},
            ],
            "test": [
                {"question": "Test question zero", "answer": "reasoning #### 42"},
                {"question": "Test question one", "answer": "reasoning #### 7"},
            ],
        }
        original = copy.deepcopy(raw)
        saved = {}
        mapping_calls = []

        class FakeDataset:
            def __init__(self, rows, split):
                self.rows, self.split = rows, split

            def map(self, function, with_indices):
                mapping_calls.append((self.split, with_indices))
                if not with_indices:
                    raise AssertionError("Stable IDs require original split indices")
                return FakeDataset([function(copy.deepcopy(row), index) for index, row in enumerate(self.rows)], self.split)

            def to_parquet(self, path):
                saved[Path(path).name] = copy.deepcopy(self.rows)

        datasets = types.ModuleType("datasets")
        datasets.load_dataset = mock.Mock(return_value={
            split: FakeDataset(rows, split) for split, rows in raw.items()
        })
        verl = types.ModuleType("verl")
        verl.__path__ = []
        utils = types.ModuleType("verl.utils")
        utils.__path__ = []
        hdfs = types.ModuleType("verl.utils.hdfs_io")
        hdfs.copy, hdfs.makedirs = mock.Mock(), mock.Mock()
        modules = {"datasets": datasets, "verl": verl, "verl.utils": utils, "verl.utils.hdfs_io": hdfs}
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, modules), mock.patch.object(
            sys, "argv", ["gsm8k.py", "--local_save_dir", directory]
        ):
            runpy.run_path(str(HERE / "gsm8k.py"), run_name="__main__")
        datasets.load_dataset.assert_called_once_with("openai/gsm8k", "main")
        self.assertEqual(mapping_calls, [("train", True), ("test", True)])
        self.assertEqual([row["extra_info"]["index"] for row in saved["train.parquet"]], [0, 1, 2])
        self.assertEqual([row["extra_info"]["index"] for row in saved["test.parquet"]], [0, 1])
        for split in ("train", "test"):
            for index, row in enumerate(saved[split + ".parquet"]):
                self.assertNotIn("id", row)
                self.assertIs(type(row["extra_info"]["index"]), int)
                self.assertEqual(row["extra_info"]["index"], index)
                self.assertEqual(row["extra_info"]["split"], split)
                self.assertEqual(row["extra_info"]["question"], raw[split][index]["question"])
                self.assertEqual(row["extra_info"]["answer"], raw[split][index]["answer"])
                self.assertEqual(row["data_source"], "openai/gsm8k")
                self.assertTrue(row["prompt"][0]["content"].startswith(raw[split][index]["question"]))
                self.assertIn('final answer after "####"', row["prompt"][0]["content"])
        self.assertEqual([row["reward_model"]["ground_truth"] for row in saved["train.parquet"]], ["1234", "-2", "3.5"])
        self.assertEqual(raw, original)
        hdfs.copy.assert_not_called()
        hdfs.makedirs.assert_not_called()


if __name__ == "__main__":
    unittest.main()
