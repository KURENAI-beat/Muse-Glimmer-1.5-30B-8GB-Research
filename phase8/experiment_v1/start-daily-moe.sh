#!/bin/bash
# Qwen3-30B-A3B-Instruct-2507 Q4_K_M daily MoE profile
# Attention/shared + last 15 layers experts on GPU, first 33 layers experts on CPU (--n-cpu-moe 33)
# KV q8_0, ctx 16384, t16. Measured 2026-12-22: VRAM ~7,387MiB (free ~463MiB), bench pp512 290.35 / tg128 12.14 tok/s
# Requires KDE on iGPU / RTX 4060 idle ~109MiB. RAM: model mmap ~17.3GiB in page cache, swap unchanged in measurement.
# Usage: start-daily-moe.sh [port] [ctx]
cd ~/llama.cpp-bin/llama-b13559 || exit 1
export LD_LIBRARY_PATH=$PWD
PORT=${1:-18099}; CTX=${2:-16384}
exec ./llama-server -m ~/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf \
  --port "$PORT" --host 127.0.0.1 --jinja -c "$CTX" -fa on -b 512 -ub 512 \
  --fit off -np 1 -ngl 99 --n-cpu-moe 33 -t 16 -tb 16 -ctk q8_0 -ctv q8_0
