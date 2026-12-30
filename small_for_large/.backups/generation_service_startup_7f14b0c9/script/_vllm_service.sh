#!/usr/bin/env bash
# Sourced by stages 02 and 04; never attach to or stop an existing service.

stop_vllm_service() {
  local service_pid="${_VLLM_SERVICE_PID:-}"
  [[ -n "$service_pid" ]] || return 0
  _VLLM_SERVICE_PID=
  if kill -0 -- "-$service_pid" 2>/dev/null; then
    kill -TERM -- "-$service_pid" 2>/dev/null || true
    for ((attempt = 0; attempt < 30; attempt++)); do
      kill -0 -- "-$service_pid" 2>/dev/null || break
      sleep 1
    done
    if kill -0 -- "-$service_pid" 2>/dev/null; then
      kill -KILL -- "-$service_pid" 2>/dev/null || true
    fi
  fi
  wait "$service_pid" 2>/dev/null || true
}

start_vllm_service() {
  local model_path="$1" capture_routes="$2" service_log="$3"
  local topology=$((TP_SIZE * DP_SIZE * PP_SIZE))
  [[ "$PP_SIZE" == 1 && "$NPU_COUNT" -gt 0 && "$NPU_COUNT" -eq "$topology" ]] || {
    echo 'Require PP_SIZE=1 and NPU_COUNT=TP_SIZE*DP_SIZE*PP_SIZE.' >&2
    return 2
  }
  local visible="${ASCEND_RT_VISIBLE_DEVICES//[^,]/}"
  [[ "$NPU_COUNT" -eq "$((${#visible} + 1))" ]] || {
    echo 'ASCEND_RT_VISIBLE_DEVICES count differs from NPU_COUNT.' >&2
    return 2
  }
  command -v vllm >/dev/null
  command -v setsid >/dev/null
  command -v curl >/dev/null
  python3 -c 'import importlib.metadata,re; v=importlib.metadata.version("vllm"); m=re.match(r"(\d+)\.(\d+)\.(\d+)",v); assert m and tuple(map(int,m.groups())) >= (0,22,0), "Need vLLM >=0.22.0 for base64 NPY HTTP routed_experts; found "+v; print("vllm="+v)'
  local service_help
  service_help="$(vllm serve --help=all)"
  [[ "$service_help" == *--enable-return-routed-experts* && "$service_help" == *--enable-prefix-caching* ]] || {
    echo 'Installed vLLM does not expose the required native route/prefix-cache flags.' >&2
    return 2
  }
  python3 -c 'import socket,sys; s=socket.socket(); s.bind(("127.0.0.1",int(sys.argv[1]))); s.close()' "$VLLM_PORT"
  export SERVER_URL="http://127.0.0.1:$VLLM_PORT"
  local -a service_args=(
    serve "$model_path" --host 127.0.0.1 --port "$VLLM_PORT"
    --served-model-name "$SERVED_MODEL_NAME"
    --tensor-parallel-size "$TP_SIZE" --data-parallel-size "$DP_SIZE"
    --pipeline-parallel-size "$PP_SIZE" --enable-expert-parallel
    --dtype bfloat16 --load-format safetensors --trust-remote-code
    --enforce-eager --enable-prefix-caching
    --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS"
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --seed "$SEED"
  )
  if [[ "$capture_routes" == true ]]; then
    service_args+=(--enable-return-routed-experts)
  fi
  mkdir -p "$(dirname -- "$service_log")"
  printf 'Starting:'
  printf ' %q' vllm "${service_args[@]}"
  printf '\nServer log: %s\n' "$service_log"
  setsid vllm "${service_args[@]}" >"$service_log" 2>&1 &
  _VLLM_SERVICE_PID=$!
  trap 'stop_vllm_service' EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  local deadline=$((SECONDS + SERVER_START_TIMEOUT))
  until curl --noproxy '*' --silent --fail --max-time 2 "$SERVER_URL/health" >/dev/null; do
    if ! kill -0 "$_VLLM_SERVICE_PID" 2>/dev/null; then
      echo "vLLM exited before readiness; inspect $service_log" >&2
      return 1
    fi
    if (( SECONDS >= deadline )); then
      echo "vLLM readiness timeout; inspect $service_log" >&2
      return 1
    fi
    sleep 1
  done
  kill -0 "$_VLLM_SERVICE_PID"
  printf 'vLLM ready at %s (owned process group %s)\n' "$SERVER_URL" "$_VLLM_SERVICE_PID"
}
