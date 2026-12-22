#!/usr/bin/env bash
set -euo pipefail
LLAMA_DIR="${1:-/content/llama.cpp}"
LLAMA_BUILD="${2:-$LLAMA_DIR/build}"
g++ -O3 -shared -fPIC -fopenmp \
  -I"$LLAMA_DIR/ggml/include" \
  "$(dirname "$0")/ggml_deq_omp.cpp" \
  -L"$LLAMA_BUILD/bin" -Wl,-rpath,"$LLAMA_BUILD/bin" \
  -lggml-base -lggml-cpu \
  -o "$(dirname "$0")/libggml_deq_omp.so"
echo "[OK] Built $(dirname "$0")/libggml_deq_omp.so"
