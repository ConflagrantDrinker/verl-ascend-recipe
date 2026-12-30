#!/usr/bin/env bash
# CPU-only integration tests: mocked vLLM/help/health, real sessions and sockets.
set -euo pipefail

SERVICE_FILE="${1:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../script" && pwd)/_vllm_service.sh}"
REAL_PYTHON="$(command -v python3)"
command -v setsid >/dev/null
test -f "$SERVICE_FILE"
TEST_STATE="$(mktemp -d "${TMPDIR:-/tmp}/model-pruning-service.XXXXXXXX")"
export SERVICE_FILE REAL_PYTHON TEST_STATE
sentinel_pid=
listener_pid=

cleanup() {
  local owned_pid
  for owned_pid in "$listener_pid" "$sentinel_pid"; do
    [[ -n "$owned_pid" ]] || continue
    kill -TERM -- "-$owned_pid" 2>/dev/null || true
    wait "$owned_pid" 2>/dev/null || true
  done
  rm -rf -- "$TEST_STATE"
}
trap cleanup EXIT
mkdir -p "$TEST_STATE/bin"

cat >"$TEST_STATE/bin/python3" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
if [[ "${2:-}" == *importlib.metadata* ]]; then
  [[ "${MOCK_SCENARIO:-}" != version-failure ]] || exit 6
  printf 'vllm=0.22.0\n'
else
  exec "$REAL_PYTHON" "$@"
fi
MOCK

cat >"$TEST_STATE/bin/vllm" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
if [[ "${2:-}" == --help=all ]]; then
  if [[ "${MOCK_SCENARIO:-}" == help-failure ]]; then
    printf '%s\n' '--enable-prefix-caching'
  else
    printf '%s\n' '--enable-return-routed-experts --enable-prefix-caching'
  fi
  exit 0
fi
exec "$REAL_PYTHON" "$TEST_STATE/mock_server.py" "$@"
MOCK

cat >"$TEST_STATE/bin/curl" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
[[ "${MOCK_SCENARIO:-}" != timeout && "${MOCK_SCENARIO:-}" != early-exit ]] || exit 22
[[ -f "$CASE_DIR/server.ready" ]]
MOCK

cat >"$TEST_STATE/mock_server.py" <<'MOCK'
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

root = Path(os.environ["CASE_DIR"])
(root / "server.pid").write_text(str(os.getpid()))
(root / "server.args.json").write_text(json.dumps(sys.argv[1:]))
if os.environ.get("MOCK_SCENARIO") == "early-exit":
    raise SystemExit(7)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
(root / "child.pid").write_text(str(child.pid))

def stop(*_):
    child.terminate()
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
    raise SystemExit(0)

signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
(root / "server.ready").touch()
while True:
    time.sleep(1)
MOCK

cat >"$TEST_STATE/driver.sh" <<'DRIVER'
#!/usr/bin/env bash
set -euo pipefail
source "$SERVICE_FILE"
start_vllm_service '/fake/model with spaces' "$CAPTURE_ROUTES" "$CASE_DIR/service.log"
if [[ "$MOCK_SCENARIO" == client-failure ]]; then
  exit 23
fi
stop_vllm_service
stop_vllm_service
DRIVER
chmod +x "$TEST_STATE/bin/"*
export PATH="$TEST_STATE/bin:$PATH"
export NPU_COUNT=16 TP_SIZE=2 DP_SIZE=8 PP_SIZE=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export MAX_MODEL_LEN=1024 MAX_NUM_SEQS=48 MAX_NUM_BATCHED_TOKENS=1024
export GPU_MEMORY_UTILIZATION=0.8 SEED=0 SERVER_START_TIMEOUT=2
export SERVED_MODEL_NAME=mock-pruning-model

# This unrelated process group is still owned by the test, but never by service.
setsid "$REAL_PYTHON" -c 'import time; time.sleep(300)' &
sentinel_pid=$!

free_port() {
  "$REAL_PYTHON" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'
}

assert_gone() {
  local pidfile="$1" owned_pid
  [[ -f "$pidfile" ]] || return 0
  owned_pid="$(cat -- "$pidfile")"
  if kill -0 "$owned_pid" 2>/dev/null; then
    printf 'FAIL: owned process %s is still alive (%s)\n' "$owned_pid" "$pidfile" >&2
    return 1
  fi
}

run_case() {
  local name="$1" expected_status="$2" capture="$3" actual_status
  export MOCK_SCENARIO="$name" CAPTURE_ROUTES="$capture"
  export CASE_DIR="$TEST_STATE/$name"
  mkdir -p "$CASE_DIR"
  export VLLM_PORT="$(free_port)"
  if [[ "$name" == occupied-port ]]; then
    setsid "$REAL_PYTHON" -c 'import pathlib,socket,sys,time; s=socket.socket(); s.bind(("127.0.0.1",int(sys.argv[1]))); s.listen(); pathlib.Path(sys.argv[2]).touch(); time.sleep(300)' "$VLLM_PORT" "$CASE_DIR/listener.ready" &
    listener_pid=$!
    for ((attempt=0; attempt<100; attempt++)); do
      [[ -f "$CASE_DIR/listener.ready" ]] && break
      sleep 0.05
    done
    test -f "$CASE_DIR/listener.ready"
  fi
  set +e
  bash "$TEST_STATE/driver.sh" >"$CASE_DIR/driver.log" 2>&1
  actual_status=$?
  set -e
  if [[ "$actual_status" != "$expected_status" ]]; then
    cat "$CASE_DIR/driver.log" >&2
    printf 'FAIL: %s returned %s, expected %s\n' "$name" "$actual_status" "$expected_status" >&2
    return 1
  fi
  assert_gone "$CASE_DIR/server.pid"
  assert_gone "$CASE_DIR/child.pid"
  kill -0 "$sentinel_pid"
  if [[ "$name" == occupied-port ]]; then
    test ! -f "$CASE_DIR/server.pid"
    kill -0 "$listener_pid"
    kill -TERM -- "-$listener_pid"
    wait "$listener_pid" 2>/dev/null || true
    listener_pid=
  fi
  if [[ -f "$CASE_DIR/server.args.json" ]]; then
    "$REAL_PYTHON" - "$CASE_DIR/server.args.json" "$capture" <<'VERIFY'
import json
from pathlib import Path
import sys
args = json.loads(Path(sys.argv[1]).read_text())
assert args[:2] == ["serve", "/fake/model with spaces"], args
assert ("--enable-return-routed-experts" in args) == (sys.argv[2] == "true"), args
assert "--enable-prefix-caching" in args
assert "--enable-expert-parallel" in args
assert args[args.index("--tensor-parallel-size") + 1] == "2"
assert args[args.index("--data-parallel-size") + 1] == "8"
assert args[args.index("--pipeline-parallel-size") + 1] == "1"
assert args[args.index("--host") + 1] == "127.0.0.1"
VERIFY
  fi
  printf 'PASS %s (status=%s, foreign group preserved)\n' "$name" "$actual_status"
}

run_case success-capture 0 true
run_case success-test 0 false
run_case early-exit 1 true
run_case timeout 1 true
run_case occupied-port 1 true
run_case client-failure 23 true
run_case version-failure 6 true
run_case help-failure 2 true
printf 'PASS 8 CPU-only service lifecycle cases; no models or NPUs used.\n'
