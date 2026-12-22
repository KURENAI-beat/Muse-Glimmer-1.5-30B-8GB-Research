#!/usr/bin/env bash
set -euo pipefail

# Phase 8 Turnkey Benchmark Script for bazzite (C-Q4KJA raw vs SBSBv2-both raw vs C-Q4KJA SafeHarness)
# Assumes KDE primary rendering is on Intel iGPU (~109 MiB idle VRAM on RTX 4060).
# Does NOT touch sddm, KDE GPU configs, or ACE Music.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${LLAMA_SERVER:-}" ]]; then
  if command -v llama-server >/dev/null 2>&1; then
    LLAMA_SERVER="$(command -v llama-server)"
  elif [[ -f "$HOME/models/start-glimmer-quality16k.sh" ]]; then
    LLAMA_SERVER="$(grep -Eo '(/[^[:space:]"'"'"']+)?llama-server' "$HOME/models/start-glimmer-quality16k.sh" | head -n1 || true)"
  fi
  LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}"
fi
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
PORT="${PORT:-18080}"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/results_phase8}"

CQ4KJA_GGUF="$MODELS_DIR/candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB.gguf"
SBSB_GGUF="$MODELS_DIR/candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB-SBSBv2-both.gguf"

# off4 (blk.24,25,26,28 FFN + token_embd on CPU) + KV q8_0 + c16384 -> ~12.5 tok/s, ~317 MiB free VRAM
OT_OFF4='token_embd\.weight=CPU,blk\.(24|25|26|28)\.ffn_(gate|up|down)\.weight=CPU'

cleanup_server() {
  if [[ -n "${SRV_PID:-}" ]] && kill -0 "$SRV_PID" 2>/dev/null; then
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
}
trap cleanup_server EXIT

wait_health() {
  for _ in $(seq 1 60); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
      return 0
    fi
    sleep 1
  done
  echo "ERROR: llama-server failed healthcheck on port ${PORT}" >&2
  exit 1
}

run_model_arms() {
  local gguf="$1"
  local tag="$2"
  local modes="$3"

  echo "=== Starting llama-server for ${tag} (off4, c16384, KV q8_0) ==="
  "$LLAMA_SERVER" \
    -m "$gguf" \
    --port "$PORT" \
    -ngl 99 \
    -ot "$OT_OFF4" \
    -t 16 -tb 16 \
    -fa on -b 256 -ub 256 \
    -ctk q8_0 -ctv q8_0 \
    -c 16384 -np 1 --fit off \
    >"$MODELS_DIR/phase8-server-${tag}.log" 2>&1 &
  SRV_PID=$!
  wait_health

  python3 "$SCRIPT_DIR/run_phase8_blind24.py" \
    --server "http://127.0.0.1:${PORT}" \
    --model-tag "$tag" \
    --modes "$modes" \
    --out-dir "$OUT_DIR"

  cleanup_server
  unset SRV_PID
  sleep 2
}

mkdir -p "$OUT_DIR"
run_model_arms "$CQ4KJA_GGUF" "C-Q4KJA" "raw,harness"
if [[ -f "$SBSB_GGUF" ]]; then
  run_model_arms "$SBSB_GGUF" "SBSBv2-both" "raw,harness"
fi

python3 "$SCRIPT_DIR/run_phase8_blind24.py" --merge-only --out-dir "$OUT_DIR"
echo "=== Phase 8 Complete! Summary: $OUT_DIR/phase8_summary_report.md ==="
