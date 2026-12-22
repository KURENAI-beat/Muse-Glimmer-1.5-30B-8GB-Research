#!/usr/bin/env bash
set -euo pipefail

# Phase 8 v2 Audit-Compliant Turnkey Runner for bazzite
# 1. Inspects llama-server --help to detect & pass supported --jinja / --reasoning-format flags explicitly.
# 2. Runs mandatory live preflight (/tokenize + reasoning separation + Muse peg-native tool_calls parse) BEFORE 24-task runs.
# 3. Does NOT modify any Phase 1-7 GGUFs, scripts, sddm, KDE GPU configs, or ACE Music.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
PORT="${PORT:-18080}"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/results_phase8}"
MODES="${MODES:-raw,prompt_only,harness}"

if [[ -z "${LLAMA_SERVER:-}" ]]; then
  if command -v llama-server >/dev/null 2>&1; then
    LLAMA_SERVER="$(command -v llama-server)"
  elif [[ -f "$MODELS_DIR/start-glimmer-quality16k.sh" ]]; then
    LLAMA_SERVER="$(grep -Eo '(/[^[:space:]"'"'"']+)?llama-server' "$MODELS_DIR/start-glimmer-quality16k.sh" | head -n1 || true)"
  fi
  LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}"
fi

CQ4KJA_GGUF="$MODELS_DIR/candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB.gguf"
SBSB_GGUF="$MODELS_DIR/candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB-SBSBv2-both.gguf"
OT_OFF4='token_embd\.weight=CPU,blk\.(24|25|26|28)\.ffn_(gate|up|down)\.weight=CPU'

mkdir -p "$OUT_DIR"

# Probe exact CLI capabilities of installed llama-server b13559 and record them verbatim
HELP_TXT="$("$LLAMA_SERVER" --help 2>&1 || true)"
EXTRA_PARSER_FLAGS=()
if grep -q -- '--jinja' <<<"$HELP_TXT"; then
  EXTRA_PARSER_FLAGS+=(--jinja)
fi
if grep -q -- '--reasoning-format' <<<"$HELP_TXT"; then
  if grep -q -- 'auto' <<<"$HELP_TXT"; then
    EXTRA_PARSER_FLAGS+=(--reasoning-format auto)
  elif grep -q -- 'deepseek' <<<"$HELP_TXT"; then
    EXTRA_PARSER_FLAGS+=(--reasoning-format deepseek)
  fi
fi
echo "Detected llama-server: $LLAMA_SERVER"
echo "Explicit template/parser flags: ${EXTRA_PARSER_FLAGS[*]:-(built-in default)}"
{
  echo "llama_server_bin=$LLAMA_SERVER"
  "$LLAMA_SERVER" --version 2>&1 || true
  echo "extra_parser_flags=${EXTRA_PARSER_FLAGS[*]:-none}"
} >"$OUT_DIR/server_cli_manifest.txt"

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
  local srv_log="$OUT_DIR/server-${tag}.log"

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
    "${EXTRA_PARSER_FLAGS[@]}" \
    >"$srv_log" 2>&1 &
  SRV_PID=$!
  wait_health

  echo "--- Mandatory Live Preflight Smoke Check (${tag}) ---"
  python3 "$SCRIPT_DIR/run_phase8_blind24.py" --server "http://127.0.0.1:${PORT}" --preflight-only

  python3 "$SCRIPT_DIR/run_phase8_blind24.py" \
    --server "http://127.0.0.1:${PORT}" \
    --model-tag "$tag" \
    --modes "$modes" \
    --out-dir "$OUT_DIR"

  cleanup_server
  unset SRV_PID
  sleep 2
}

run_model_arms "$CQ4KJA_GGUF" "C-Q4KJA" "$MODES"
if [[ -f "$SBSB_GGUF" ]]; then
  run_model_arms "$SBSB_GGUF" "SBSBv2-both" "raw,harness"
fi

python3 "$SCRIPT_DIR/run_phase8_blind24.py" --merge-only --out-dir "$OUT_DIR"
echo "=== Phase 8 v2 Complete! Summary: $OUT_DIR/phase8_summary_report.md ==="
