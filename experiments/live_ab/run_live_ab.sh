#!/usr/bin/env bash
# live A/B：绑核隔离 vs 未绑定 + stress-ng 同核抢占。
# 产出 docs/evidence/live_*.out 与 live_*.ndjson（trace）。
# 用法：bash experiments/live_ab/run_live_ab.sh [model.onnx] [seconds]
set -euo pipefail
cd "$(dirname "$0")/../.."

MODEL="${1:-${ACT_BASELINE_DIR:-../act-baseline}/export/act_aloha_fp32.onnx}"
SECONDS_PER_RUN="${2:-8}"
BIN="${ACT_RUNNER:-./build-act-linux/det_rt_act_runner}"
FIXTURES="${ACT_FIXTURES:-tests/fixtures/act}"
CTRL_CPU="${CTRL_CPU:-2}"
INFER_CPU="${INFER_CPU:-3}"
OUT="${OUT_DIR:-docs/evidence}"
mkdir -p "$OUT"

if [ ! -x "$BIN" ]; then
  echo "runner not found: $BIN (build with ./build_act.sh)" >&2
  exit 2
fi
if [ ! -f "$MODEL" ]; then
  echo "model not found: $MODEL (pass as argument or set ACT_BASELINE_DIR)" >&2
  exit 2
fi

COMMON=(--backend ort --model "$MODEL" --fixtures "$FIXTURES" --live --seconds "$SECONDS_PER_RUN" --threads 1)

run_case() {
  local name="$1" stress_cpu="$2"; shift 2
  if [ -n "$stress_cpu" ] && command -v stress-ng >/dev/null 2>&1; then
    stress-ng --cpu 1 --taskset "$stress_cpu" --timeout "$((SECONDS_PER_RUN + 1))s" --quiet >/dev/null 2>&1 &
    local stress_pid=$!
    sleep 0.5
  fi
  "$BIN" "${COMMON[@]}" "$@" --export-trace "$OUT/${name}.ndjson" > "$OUT/${name}.out" 2>&1
  if [ -n "${stress_pid:-}" ]; then wait "$stress_pid" 2>/dev/null || true; fi
  echo "[$name] $(grep '^LIVE' "$OUT/${name}.out" | cut -c1-160)"
}

run_case live_bound_idle "" --ctrl-cpu "$CTRL_CPU" --infer-cpu "$INFER_CPU" --mlock
run_case live_unbound_idle "" --mlock
run_case live_bound_stress_infer "$INFER_CPU" --ctrl-cpu "$CTRL_CPU" --infer-cpu "$INFER_CPU" --mlock
run_case live_bound_stress_ctrl "$CTRL_CPU" --ctrl-cpu "$CTRL_CPU" --infer-cpu "$INFER_CPU" --mlock
run_case live_unbound_stress "$CTRL_CPU" --mlock
