"""CPU-only lifecycle checks for generation-owned vLLM services.

Tiny HTTP/sleep processes replace vLLM; these tests do not exercise NPU
kernels, model loading or the correctness of routed-expert capture.
"""

import io
import os
import signal
import socket
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock
import importlib.util


MODULE_PATH = Path(__file__).resolve().parents[1] / "util" / "main_generation_server.py"
SPEC = importlib.util.spec_from_file_location("service_generation", MODULE_PATH)
generation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(generation)


def arguments(root, *extra):
    return generation.build_parser().parse_args([
        "--dataset", str(root / "input.parquet"), "--model", str(root / "model"),
        "--output", str(root / "results.jsonl"), "--npu-count", "1",
        "--tensor-parallel-size", "1", "--data-parallel-size", "1",
        "--server-start-timeout", "3", *extra,
    ])


def unused_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def http_command(port, ignore_term=False):
    code = "\n".join([
        "import signal",
        "from http.server import BaseHTTPRequestHandler, HTTPServer",
        "class Handler(BaseHTTPRequestHandler):",
        "    def do_GET(self):",
        "        self.send_response(200)",
        "        self.end_headers()",
        "    def log_message(self, *args): pass",
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)" if ignore_term else "",
        f"HTTPServer(('127.0.0.1', {port}), Handler).serve_forever()",
    ])
    return [sys.executable, "-u", "-c", code]


class ParserAndCommandTests(unittest.TestCase):
    def test_defaults_start_local_tp2_dp8_and_log_beside_output(self):
        args = generation.build_parser().parse_args([
            "--dataset", "/input.parquet", "--model", "/model", "--output", "/tmp/results.jsonl"
        ])
        self.assertEqual((args.npu_count, args.tensor_parallel_size, args.data_parallel_size,
                          args.pipeline_parallel_size), (16, 2, 8, 1))
        service = generation.LocalVllmService(args, "/model")
        self.assertEqual(service.log_path.parent, Path(args.output).resolve().parent)
        self.assertTrue(service.log_path.name.startswith("results.vllm."))

    def test_server_url_argument_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch("sys.stderr", new_callable=io.StringIO) as error_output:
                with self.assertRaises(SystemExit) as caught:
                    arguments(Path(directory), "--server-url", "http://foreign:8123")
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("unrecognized arguments: --server-url", error_output.getvalue())

    def test_command_accepts_actual_development_suffixes_and_preserves_serving_options(self):
        with tempfile.TemporaryDirectory() as directory:
            args = arguments(Path(directory), "--capture-routed-experts")
            service = generation.LocalVllmService(args, "/model")
            help_result = types.SimpleNamespace(stdout="--enable-prefix-caching --enable-return-routed-experts")
            versions = {"vllm": "0.30.0+empty", "vllm-ascend": "0.30.0.post3.dev16+g7ca06f1da"}
            with mock.patch.object(generation.shutil, "which", return_value="/bin/vllm"), \
                    mock.patch.object(generation.importlib.metadata, "version", side_effect=versions.__getitem__) as metadata, \
                    mock.patch.object(generation.subprocess, "run", return_value=help_result), \
                    mock.patch("builtins.print") as printed:
                command = service._command()
            self.assertEqual(metadata.call_args_list, [mock.call("vllm"), mock.call("vllm-ascend")])
            output = "\n".join(str(call.args[0]) for call in printed.call_args_list)
            for distribution, version in versions.items():
                self.assertIn(f"{distribution}={version}", output)
            self.assertIn("do not verify source commits or routed-row/token alignment", output)
            self.assertIn("0.30 includes the official capture patch", output)
            self.assertIn("response validation does not prove token alignment", output)
            self.assertEqual(command[:3], ["/bin/vllm", "serve", "/model"])
            for flag in ("--enable-expert-parallel", "--trust-remote-code", "--enforce-eager",
                         "--enable-prefix-caching", "--enable-return-routed-experts"):
                self.assertIn(flag, command)
            self.assertEqual(command[command.index("--dtype") + 1], "bfloat16")
            self.assertEqual(command[command.index("--load-format") + 1], "safetensors")

    def test_other_distribution_series_reject_before_cli_probe(self):
        cases = (
            ("vllm", "0.35.0"), ("vllm-ascend", "0.35.0"),
            ("vllm", "0.30.1"), ("vllm-ascend", "0.29.0.post1"),
            ("vllm", "unknown"),
        )
        with tempfile.TemporaryDirectory() as directory:
            service = generation.LocalVllmService(arguments(Path(directory)), "/model")
            for distribution, version in cases:
                with self.subTest(distribution=distribution, version=version):
                    versions = {"vllm": "0.30.0", "vllm-ascend": "0.30.0"}
                    versions[distribution] = version
                    with mock.patch.object(generation.shutil, "which", return_value="/bin/vllm"), \
                            mock.patch.object(generation.importlib.metadata, "version", side_effect=versions.__getitem__), \
                            mock.patch.object(generation.subprocess, "run") as cli_probe:
                        with self.assertRaisesRegex(RuntimeError, f"Require {distribution} in the 0[.]30[.]0"):
                            service._command()
                        cli_probe.assert_not_called()

    def test_missing_distribution_rejects_before_cli_probe(self):
        with tempfile.TemporaryDirectory() as directory:
            service = generation.LocalVllmService(arguments(Path(directory)), "/model")
            for distribution in ("vllm", "vllm-ascend"):
                with self.subTest(distribution=distribution):
                    missing = generation.importlib.metadata.PackageNotFoundError(distribution)
                    values = [missing] if distribution == "vllm" else ["0.30.0", missing]
                    with mock.patch.object(generation.shutil, "which", return_value="/bin/vllm"), \
                            mock.patch.object(generation.importlib.metadata, "version", side_effect=values), \
                            mock.patch.object(generation.subprocess, "run") as cli_probe:
                        with self.assertRaisesRegex(RuntimeError, f"Cannot identify the installed {distribution}"):
                            service._command()
                        cli_probe.assert_not_called()


@unittest.skipUnless(os.name == "posix", "Local service ownership uses Linux/POSIX process groups")
class ServiceLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.args = arguments(self.root, "--server-port", str(unused_port()))
        self.environment = mock.patch.dict(os.environ)
        self.environment.start()
        os.environ.pop("ASCEND_RT_VISIBLE_DEVICES", None)
        self.spawned = []
        real_popen = subprocess.Popen

        def record_process(*args, **kwargs):
            child = real_popen(*args, **kwargs)
            self.spawned.append(child)
            return child

        self.popen_patch = mock.patch.object(generation.subprocess, "Popen", side_effect=record_process)
        self.popen = self.popen_patch.start()

    def tearDown(self):
        # Guard against leaks even when a test assertion fails.
        for child in self.spawned:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
        self.popen_patch.stop()
        self.environment.stop()
        self.temp.cleanup()

    def service(self, command=None, stop_timeout=0.3):
        service = generation.LocalVllmService(self.args, "/model", stop_timeout=stop_timeout)
        service._command = mock.Mock(return_value=command or http_command(self.args.server_port))
        return service

    def test_occupied_port_rejects_without_starting_or_stopping_foreign_service(self):
        with socket.socket() as foreign:
            foreign.bind(("127.0.0.1", self.args.server_port))
            foreign.listen()
            service = self.service()
            with self.assertRaisesRegex(RuntimeError, "refusing to attach"), \
                    mock.patch.object(generation.os, "killpg") as killpg:
                with service:
                    self.fail("An occupied port must not become ready")
            service._command.assert_not_called()
            self.popen.assert_not_called()
            killpg.assert_not_called()
            self.assertEqual(foreign.getsockname()[1], self.args.server_port)

    def test_early_exit_is_reported_and_reaped(self):
        service = self.service([sys.executable, "-c", "raise SystemExit(7)"])
        with self.assertRaisesRegex(RuntimeError, "exit=7"):
            with service:
                self.fail("An exited child must not become ready")
        self.assertEqual(self.spawned[0].returncode, 7)
        self.assertIsNone(service.process)
        self.assertIsNone(service.log_file)

    def test_timeout_cleans_up_owned_process(self):
        self.args.server_start_timeout = 0.1
        service = self.service([sys.executable, "-c", "import time; time.sleep(30)"])
        with self.assertRaisesRegex(TimeoutError, "readiness timeout"):
            with service:
                self.fail("A sleeping child must not become ready")
        self.assertIsNotNone(self.spawned[0].poll())
        self.assertIsNone(service.log_file)

    def test_readiness_ignores_http_proxy_and_normal_exit_stops_owned_group(self):
        os.environ["HTTP_PROXY"] = "http://127.0.0.1:1"
        os.environ["HTTPS_PROXY"] = "http://127.0.0.1:1"
        service = self.service()
        with service as url:
            self.assertEqual(url, f"http://127.0.0.1:{self.args.server_port}")
            child = service.process
            self.assertIsNone(child.poll())
        self.assertIsNotNone(child.poll())
        self.assertTrue(service.log_path.is_file())
        with self.assertRaises(ProcessLookupError):
            os.killpg(child.pid, 0)

    def test_generation_exception_stops_owned_service(self):
        service = self.service()
        with mock.patch.object(generation, "LocalVllmService", return_value=service):
            with self.assertRaisesRegex(RuntimeError, "generation failed"):
                with generation.generation_server(self.args, "/model"):
                    raise RuntimeError("generation failed")
        self.assertIsNotNone(self.spawned[0].poll())

    def test_sigint_and_sigterm_unwind_cleanup_and_restore_original_handlers(self):
        for signum in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signum=signum):
                self.args.server_port = unused_port()
                service = self.service()
                previous = {value: signal.getsignal(value) for value in (signal.SIGINT, signal.SIGTERM)}
                with self.assertRaises(SystemExit) as caught:
                    with service:
                        signal.getsignal(signum)(signum, None)
                self.assertEqual(caught.exception.code, 128 + signum)
                self.assertIsNotNone(self.spawned[-1].poll())
                for value, handler in previous.items():
                    self.assertEqual(signal.getsignal(value), handler)

    def test_unresponsive_service_is_killed_after_term_grace(self):
        service = self.service(http_command(self.args.server_port, ignore_term=True), stop_timeout=0.05)
        with service:
            child = service.process
        self.assertEqual(child.returncode, -signal.SIGKILL)

    def test_popen_failure_closes_log_and_restores_handlers(self):
        service = self.service()
        previous = {value: signal.getsignal(value) for value in (signal.SIGINT, signal.SIGTERM)}
        self.popen.side_effect = OSError("spawn failed")
        with self.assertRaisesRegex(OSError, "spawn failed"):
            with service:
                self.fail("Failed Popen must not become ready")
        self.assertIsNone(service.log_file)
        for value, handler in previous.items():
            self.assertEqual(signal.getsignal(value), handler)

    def test_invalid_topology_and_visible_devices_fail_before_spawn(self):
        self.args.data_parallel_size = 2
        with self.assertRaisesRegex(ValueError, "TP\\*DP\\*PP"):
            with self.service():
                self.fail("Invalid topology must not launch")
        self.args.data_parallel_size = 1
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "0,1"
        with self.assertRaisesRegex(ValueError, "ASCEND_RT_VISIBLE_DEVICES"):
            with self.service():
                self.fail("Invalid visible device count must not launch")
        self.popen.assert_not_called()


class EntryPointOwnershipTests(unittest.TestCase):
    def test_generation_manages_local_service(self):
        args = types.SimpleNamespace()
        with mock.patch.object(generation, "LocalVllmService") as service:
            owned_service = service.return_value
            owned_service.__enter__.return_value = "http://127.0.0.1:8123"
            with generation.generation_server(args, "/model") as url:
                self.assertEqual(url, "http://127.0.0.1:8123")
            service.assert_called_once_with(args, "/model")
            owned_service.__enter__.assert_called_once_with()
            owned_service.__exit__.assert_called_once_with(None, None, None)

    @unittest.skipUnless(os.name == "posix", "JSONL writer locking uses Linux fcntl")
    def test_empty_selection_and_invalid_checkpoint_do_not_start_service(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = arguments(root, "--selection", "[]")
            Path(args.dataset[0]).write_bytes(b"fixture-parquet-bytes")
            frame = types.SimpleNamespace(to_dict=lambda **kwargs: [
                {"prompt": [{"role": "user", "content": "1+1?"}], "extra_info": {"index": 0}}
            ])
            pandas = types.SimpleNamespace(read_parquet=lambda path: frame, concat=lambda *a, **kw: frame)
            with mock.patch.dict(sys.modules, {"pandas": pandas}), \
                    mock.patch.object(generation, "generation_server") as server:
                generation.run_generation(args)
                server.assert_not_called()
                # A mismatched checkpoint must fail before touching service lifecycle.
                args.selection = "null"
                original = ('{"id":0,"responses":["2"],"dataset_sha256":"' + "b" * 64 + '"}\n').encode()
                Path(args.output).write_bytes(original)
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    generation.run_generation(args)
                server.assert_not_called()
                self.assertEqual(Path(args.output).read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
