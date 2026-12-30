"""Bounded HTTP dispatch, durable commit and failure cleanup; no model runs.

Run with: python3 -m unittest discover -s tests -p 'test_*generation*.py' -v
These CPU fixtures verify client orchestration, not Ascend routed-token alignment.
"""

import asyncio
import importlib.util
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


FIXTURES_SPEC = importlib.util.spec_from_file_location(
    "native_generation_fixtures", Path(__file__).with_name("test_native_generation.py")
)
fixtures = importlib.util.module_from_spec(FIXTURES_SPEC)
FIXTURES_SPEC.loader.exec_module(fixtures)
generation = fixtures.generation
SHA, DIMS, SAMPLING = fixtures.SHA, fixtures.DIMS, fixtures.SAMPLING
row, response = fixtures.row, fixtures.response


class RecordingCheckpoint:
    def __init__(self):
        self.records = []
        self.committed = asyncio.Queue()

    def append(self, record):
        # This also proves the raw artifact is present and valid BEFORE JSONL.
        generation.validate_routed_artifact(record, **DIMS)
        self.records.append(record)
        self.committed.put_nowait(record["id"])


class ConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.progress = mock.MagicMock()
        self.progress_context = mock.patch.object(generation, "tqdm")
        self.progress_context.start().return_value.__enter__.return_value = self.progress

    def tearDown(self):
        self.progress_context.stop()
        self.temp.cleanup()

    async def take(self, queue):
        return await asyncio.wait_for(queue.get(), timeout=3)

    async def generate(self, rows, request_fn, checkpoint, concurrency=1):
        await generation.generate_samples(
            ["http://test"], "/model", SAMPLING, rows, checkpoint,
            request_fn=request_fn, dataset_sha256=SHA,
            capture_routed_experts=True, routes_dir=self.root / "routes",
            request_concurrency=concurrency, **DIMS,
        )

    async def test_default_retains_sequential_commit_before_next_request(self):
        checkpoint = RecordingCheckpoint()
        trace = []

        async def fake(address, **request):
            sample_id = int(request["messages"][0]["content"])
            trace.append(sample_id)
            self.assertEqual(len(checkpoint.records), len(trace) - 1)
            await asyncio.sleep(0)
            return response()

        await self.generate([row(9), row(3), row(8)], fake, checkpoint)
        self.assertEqual(trace, [9, 3, 8])
        self.assertEqual([record["id"] for record in checkpoint.records], trace)
        self.assertEqual(self.progress.update.call_count, 3)

    async def test_bounded_overlap_refills_and_commits_completion_order(self):
        checkpoint = RecordingCheckpoint()
        selected = [9, 3, 8, 1, 7]
        released = {sample_id: asyncio.Event() for sample_id in selected}
        started = asyncio.Queue()
        requests = []
        active = 0
        max_active = 0

        async def fake(address, **request):
            nonlocal active, max_active
            sample_id = int(request["messages"][0]["content"])
            active += 1
            max_active = max(active, max_active)
            requests.append(request)
            started.put_nowait(sample_id)
            try:
                await released[sample_id].wait()
                return response()
            finally:
                active -= 1

        task = asyncio.create_task(self.generate(
            [row(sample_id) for sample_id in selected], fake, checkpoint, concurrency=2
        ))
        try:
            self.assertEqual([await self.take(started), await self.take(started)], [9, 3])
            self.assertTrue(started.empty())  # The client did not enqueue all rows.
            released[3].set()
            self.assertEqual(await self.take(checkpoint.committed), 3)
            self.assertEqual(await self.take(started), 8)  # Slow ID 9 does not block refill.
            released[8].set()
            self.assertEqual(await self.take(checkpoint.committed), 8)
            self.assertEqual(await self.take(started), 1)
            released[9].set()
            self.assertEqual(await self.take(checkpoint.committed), 9)
            self.assertEqual(await self.take(started), 7)
            released[1].set()
            self.assertEqual(await self.take(checkpoint.committed), 1)
            released[7].set()
            await asyncio.wait_for(task, timeout=3)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(max_active, 2)
        self.assertEqual(active, 0)
        self.assertEqual([int(item["messages"][0]["content"]) for item in requests], selected)
        self.assertEqual([record["id"] for record in checkpoint.records], [3, 8, 9, 1, 7])
        self.assertTrue(all(item["n"] == 1 and item["stream"] is False for item in requests))
        self.assertTrue(all(item["routed_experts_prompt_start"] == 0 for item in requests))
        self.assertEqual(self.progress.update.call_count, 5)

    async def test_request_failure_stops_refill_and_awaits_cancelled_requests(self):
        started = asyncio.Queue()
        released = {sample_id: asyncio.Event() for sample_id in range(5)}
        running, cancelled, calls = set(), set(), []
        path = self.root / "results.jsonl"

        async def fake(address, **request):
            sample_id = int(request["messages"][0]["content"])
            calls.append(sample_id)
            running.add(sample_id)
            started.put_nowait(sample_id)
            try:
                await released[sample_id].wait()
                if sample_id == 1:
                    raise RuntimeError("connection interrupted")
                return response()
            except asyncio.CancelledError:
                cancelled.add(sample_id)
                raise
            finally:
                running.remove(sample_id)

        with generation.JsonlCheckpoint(path, dataset_sha256=SHA) as checkpoint:
            task = asyncio.create_task(self.generate(
                [row(sample_id) for sample_id in range(5)], fake, checkpoint, concurrency=3
            ))
            try:
                self.assertEqual([await self.take(started) for _ in range(3)], [0, 1, 2])
                released[0].set()
                self.assertEqual(await self.take(started), 3)  # ID 0 committed, one slot refilled.
                self.assertEqual(checkpoint.ids, {0})
                released[1].set()
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    await asyncio.wait_for(task, timeout=3)
                self.assertEqual(running, set())  # Cleanup completed before checkpoint closes.
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(calls, [0, 1, 2, 3])
        self.assertEqual(cancelled, {2, 3})
        records = generation.read_results(path)
        self.assertEqual([record["id"] for record in records], [0])
        generation.validate_routed_artifact(records[0], **DIMS)
        self.assertEqual(self.progress.update.call_count, 1)

    async def test_invalid_routing_cancels_other_request_without_commit_or_progress(self):
        both_started = asyncio.Event()
        cancelled = set()
        started = []

        async def fake(address, **request):
            sample_id = int(request["messages"][0]["content"])
            started.append(sample_id)
            if len(started) == 2:
                both_started.set()
            try:
                await both_started.wait()
                if sample_id == 0:
                    bad = response()
                    del bad["choices"][0]["routed_experts"]
                    return bad
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.add(sample_id)
                raise

        checkpoint = RecordingCheckpoint()
        with self.assertRaisesRegex(ValueError, "routed_experts"):
            await asyncio.wait_for(self.generate(
                [row(0), row(1), row(2)], fake, checkpoint, concurrency=2
            ), timeout=3)
        self.assertEqual(started, [0, 1])
        self.assertEqual(cancelled, {1})
        self.assertEqual(checkpoint.records, [])
        self.progress.update.assert_not_called()

    async def test_checkpoint_failure_does_not_update_progress_and_awaits_cleanup(self):
        both_started = asyncio.Event()
        started, cancelled = [], set()

        async def fake(address, **request):
            sample_id = int(request["messages"][0]["content"])
            started.append(sample_id)
            if len(started) == 2:
                both_started.set()
            try:
                await both_started.wait()
                if sample_id == 0:
                    return response()
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.add(sample_id)
                raise

        checkpoint = mock.Mock()
        checkpoint.append.side_effect = OSError("disk full")
        with self.assertRaisesRegex(OSError, "disk full"):
            await asyncio.wait_for(self.generate(
                [row(0), row(1), row(2)], fake, checkpoint, concurrency=2
            ), timeout=3)
        self.assertEqual(started, [0, 1])
        self.assertEqual(cancelled, {1})
        checkpoint.append.assert_called_once()
        generation.validate_routed_artifact(checkpoint.append.call_args.args[0], **DIMS)
        self.progress.update.assert_not_called()

    async def test_external_cancellation_awaits_all_owned_requests(self):
        started = asyncio.Queue()
        cancelled = set()

        async def fake(address, **request):
            sample_id = int(request["messages"][0]["content"])
            started.put_nowait(sample_id)
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.add(sample_id)
                raise

        checkpoint = RecordingCheckpoint()
        task = asyncio.create_task(self.generate([row(4), row(7), row(8)], fake, checkpoint, concurrency=2))
        try:
            self.assertEqual([await self.take(started), await self.take(started)], [4, 7])
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(cancelled, {4, 7})
        self.assertEqual(checkpoint.records, [])
        self.progress.update.assert_not_called()

    async def test_completion_order_checkpoint_resumes_in_original_selection_order(self):
        second_started = asyncio.Event()
        committed_three = asyncio.Event()

        async def fake(address, **request):
            sample_id = int(request["messages"][0]["content"])
            if sample_id == 3:
                second_started.set()
            else:
                await second_started.wait()
                await committed_three.wait()
            return response()

        path = self.root / "resume.jsonl"
        with generation.JsonlCheckpoint(path, dataset_sha256=SHA) as checkpoint:
            original_append = checkpoint.append

            def append(record):
                original_append(record)
                if record["id"] == 3:
                    committed_three.set()

            checkpoint.append = append
            await asyncio.wait_for(self.generate([row(1), row(3)], fake, checkpoint, concurrency=2), timeout=3)
        records = generation.read_results(path)
        self.assertEqual([record["id"] for record in records], [3, 1])
        with generation.JsonlCheckpoint(path, dataset_sha256=SHA) as checkpoint:
            pending = generation.prepare_checkpoint(
                [row(index) for index in range(10)], checkpoint, "[1,3,4,5,8]", [],
                "/model", SAMPLING, dataset_sha256=SHA,
            )
            self.assertEqual([record["id"] for record in pending], [4, 5, 8])

    async def test_http_session_and_connection_pool_are_shared_for_all_requests(self):
        bodies = []

        class HttpResponse:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def raise_for_status(self):
                pass

            async def json(self):
                await asyncio.sleep(0)
                return response()

        class Session:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def post(self, url, **kwargs):
                bodies.append(kwargs["json"])
                return HttpResponse()

        fake_aiohttp = types.SimpleNamespace(
            ClientSession=mock.Mock(return_value=Session()),
            ClientTimeout=mock.Mock(return_value=mock.sentinel.timeout),
            TCPConnector=mock.Mock(return_value=mock.sentinel.connector),
        )
        checkpoint = RecordingCheckpoint()
        with mock.patch.dict("sys.modules", {"aiohttp": fake_aiohttp}):
            await self.generate([row(0), row(1), row(2)], None, checkpoint, concurrency=2)
        fake_aiohttp.ClientSession.assert_called_once_with(
            timeout=mock.sentinel.timeout, connector=mock.sentinel.connector,
        )
        fake_aiohttp.TCPConnector.assert_called_once_with(limit=2)
        self.assertEqual(len(bodies), 3)
        self.assertTrue(all(body["n"] == 1 for body in bodies))

    async def test_invalid_concurrency_is_rejected_before_submitting(self):
        for concurrency in (0, -1, True, 1.5):
            request = mock.AsyncMock()
            with self.assertRaisesRegex(ValueError, "positive integer"):
                await self.generate([row(0)], request, RecordingCheckpoint(), concurrency=concurrency)
            request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
