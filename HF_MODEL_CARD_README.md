---
license: apache-2.0
base_model:
  - meta-models/Muse-Glimmer-1.5-30B
library_name: gguf
pipeline_tag: text-generation
language:
  - ja
  - en
tags:
  - gguf
  - llama.cpp
  - quantization
  - 8gb-vram
  - hybrid-offload
  - sbsb
  - speculative-decoding
---

# Muse-Glimmer-1.5-30B — Practical 8GB VRAM Desktop GGUF Suite (JA-Aware imatrix & Zero-Byte SBSB-v2)

> **クイックガイド（日本語）**
> - **速度＋品質の第一推奨（全層 GPU `off0`・7.31 GiB）**: **`candidateD-FULLGPU-JA-Muse-Glimmer-1.5-30B-8GB-SBSBv2-both.gguf`**
>   - RTX 4060 Laptop 8GB（Bazzite `performance` プロファイル `~76–78W`、iGPU 描画分離、16K コンテキスト）で **単発 `20.69 tok/s`**、追加 VRAM ゼロの自己投機（`ngram` コールド初回）で **ツール `45.08` / 要約 `36.59` / コード `26.82 tok/s`**、凍結 KLD **`0.3059`**（`C-Q4KJA`・`Ristretto` をフル GPU のまま逆転）。
> - **ツール安定性最優先（24/24 完全一致・8.21 GiB `off4`）**: **`candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB.gguf`**
> - **運用上の注意**: 内部推論トークンによる `finish=length` 途中切れを防ぐため、`llama-server` 利用時は **`max_tokens >= 1024`（推奨 `1024〜2048` 以上）** と `reasoning_effort: "low"` を指定してください。固有名詞・型番などの事実確認は検索ツール併用が前提です。
>
> **Engineering Highlight**: Zero-byte post-quantization Super-Block Scale Baking (`SBSB-v2`) cut `D-FULLGPU-JA` (`7.31 GiB`, 52/52 layers on GPU) unseen `Q8_0`-reference KLD by **23.6%** (`0.4003 -> 0.3059`, 95% CI `[-0.1156, -0.0738]`) at **`+0` bytes** and zero speed penalty — overtaking both the `0.90 GiB`-larger hybrid `C-Q4KJA` (`0.3107`) and `noMasGPUs Ristretto` (`0.3349`) while running 100% on GPU (`off0`). Lifting Linux's default `45W quiet` power cap to `performance` (`~78W`, no `sudo` needed) adds **`+28.4%`** single-token throughput (`16.11 -> 20.69 tok/s`), and zero-VRAM `ngram` self-speculation reaches **`36.59–45.08 tok/s`** on cold first runs.
>
> **Full Research Repository (Recipes, SBSB-v2 Linux Code, Harness, 24-Task Eval & Raw Logs)**: [github.com/KURENAI-beat/Muse-Glimmer-1.5-30B-8GB-Research](https://github.com/KURENAI-beat/Muse-Glimmer-1.5-30B-8GB-Research)

![Pareto Frontier & Throughput Progression](glimmer_8gb_pareto_frontier.png)

Independent empirical quantization, hybrid CPU/GPU layer-offload, zero-byte post-quantization scale-baked (`SBSB-v2`), and zero-VRAM self-speculative decoding study of **`meta-models/Muse-Glimmer-1.5-30B`** (Apache-2.0), benchmarked on a real **8 GB VRAM Linux laptop** (`RTX 4060 Laptop 8GB` + `Core i9-13900HX` + `31 GiB DDR5-4800`, KDE Wayland moved to Intel iGPU + external HDMI monitor active, `llama.cpp b13559` / commit `6a72ead81`).

> **Scope & Positioning**
> These models compress a `55.73 GB` BF16 dense 30B model down to **`7.31–8.21 GiB` (`2.25–2.53` effective bpw)**. They are **not** lossless replacements for BF16 or official INT4 QAT weights on unassisted long-tail trivia recall. They perform well on **grounded Japanese/English reading comprehension, 13.7K long-context extraction (16K context), and structured tool calling (`<atem:function_calls>`) when paired with lookup tools**.

## Recommended Model Lineup (All Uploaded)

All Frozen PPL, Mean KLD, and Same top-p (Top-1) metrics below are measured via `llama-perplexity --kl-divergence` against the **`unsloth Q8_0` (29.61 GB, base PPL `2.039865`) reference model** on an unseen, document-separated **`32 × 512` token (`16,384` tok) frozen test set** (separate from the Colab distillation holdout set).

> **Fairness Note on Power Profiles & Speculation**: Earlier measurements on this laptop ran under Bazzite's default `45W quiet` power cap (`GDDR6 7001 MHz`), while the latest `D-FULLGPU-JA-SBSBv2-both` benchmarks were measured under `performance` (`~76–78W`, `GDDR6 8001 MHz`). Both conditions — and **cold 1st-run** vs. **warm** `ngram` speculation — are explicitly labeled below and never mixed.

| Variant File | Size (Eff. bpw) | Offload (`16K`, KV `q8_0`) | Single Decode (`tg`) | Cold 1st-Run `+ ngram (match=4)` | Min Free VRAM | Frozen PPL / Mean KLD / Top-1 (vs `Q8_0`) | Phase 8 24-Task `raw` (Audit) | Recommended Role |
|---|---:|---|---|---|---|---|---|---|
| *Reference: `unsloth Q8_0`* | *29.61 GB (8.50)* | *Reference only* | *—* | *—* | *—* | *`2.0399` / `0.0000` / `100.00%`* | *—* | *Fidelity reference* |
| **`candidateD-FULLGPU-JA-Muse-Glimmer-1.5-30B-8GB-SBSBv2-both.gguf`** | `7.85 GB` / `7.31 GiB` (`2.25 bpw`, `+0 B`) | **`off0`** (52/52 GPU, `token_embd` CPU) | **`20.69` bench / `19.97` srv** (`~78W perf`) | **Tool `45.08` / Sum `36.59` / Code `26.82`** (`~78W perf`) | `425 MiB` (`409` w/ ngram) | **`2.5566` / `0.3059` (`-23.6%`) / `83.53%`** | **`23/24`** (v1 auto `22/24`, `0` hall., `18.9s/task`) | **Fast Full-GPU Recommended** (best overall speed + full-GPU quality) |
| **`candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB.gguf`** | `8.82 GB` / `8.21 GiB` (`2.53 bpw`) | `off4` (48/52 GPU) / `off9` (dGPU KDE) | `12.53` srv / `12.62` bench (`45W quiet`) | **Tool `21.60` / Sum `17.83`** (`45W quiet`) | `317 MiB` (`309` w/ ngram) | `2.5434` / `0.3107` / `83.51%` | **`24/24`** (v1 auto `23/24`, `0` hall., `29.7s/task`) | **Default Tool-Stable (24/24)** (zero empty-response / tool misses) |
| **`candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB-SBSBv2-both.gguf`** | `8.82 GB` / `8.21 GiB` (`2.53 bpw`, `+0 B`) | `off4` (48/52 GPU) / `off9` (dGPU KDE) | `12.59` srv (`45W quiet`) | — | `317 MiB` | **`2.462` / `0.2615` (`-15.8%`) / `84.83%`** | `23/24` raw (`24/24` w/ harness, `0` hall.) | **Lowest KLD Hybrid** (research / promotion-held due to 1 raw loop) |

Also included in this repository:
- **`Muse-Glimmer-1.5-30B-ja-merged-imatrix.gguf`** (`26.8 MB`, 867 chunks = `bartowski` 667 + Japanese/tool 200) — used to quantize both `C-Q4KJA` and `D-FULLGPU-JA`.
- **`glimmer_8gb_pareto_frontier.png`** — updated 8GB Pareto & throughput chart.

### Deep-Dive Verification of `D-FULLGPU-JA-SBSBv2-both` (`7.31 GiB`, `off0`)

- **Frozen `32 × 512` KLD vs. Pre-Bake `D-FULLGPU-JA` (`0.400291`)**:
  - Mean KLD: **`0.305894 ± 0.007231`** (**`-23.6%`**, paired bootstrap `ΔKLD = -0.094400`, 95% CI `[-0.115583, -0.073823]`)
  - Mean PPL: **`2.556582`** (`ln(PPL ratio) = -0.072940`, 95% CI `[-0.090122, -0.056351]`; `Q8_0` baseline `2.039865`)
  - Same top-p (Top-1): **`83.529 ± 0.411%`** (**`+2.647 pt`**, 95% CI `[+2.024, +3.270]`)
  - Colab 65-bin holdout (`32 × 512`): `tail_KL 0.5946 -> 0.3443 (-42.1%)`, `PPL 9.2157 -> 7.5448`, `top1 72.62% -> 79.55%`, Stage 1→2 FP16 bake drift `-0.00038`.
- **Phase 8 24-Task `raw` Simulated-Tool Audit (`~78W perf`, `off0`, `reasoning_effort="low"`)**:
  - Auto-grader `22/24` → synonym-corrected **`23/24`** (`tool_multi_06` `"確認不能"` verified valid; sole failure is `fact_03` empty response), **`0` hallucinations**, **`35` total tool calls** (no search loops), avg **`18.9s/task`**.
- **13.7K Long-Context Extraction Audit (`13,676` prompt tokens)**:
  - Extracted **3/3 passphrases** (head / middle / tail) + **1/1 numeric value** with 100% accuracy; **`prefill 515.1 tok/s`**, **`decode 18.16 tok/s`**, min free VRAM **`435 MiB`** (`35.8s` total, `76.9W` peak).
- **Throughput under `performance` (`~76–78W`, GDDR6 `8001 MHz`, `-c 16384 -ctk q8_0 -ctv q8_0 -fa on --backend-sampling`)**:
  - `llama-bench`: `tg128` **`20.69 ± 0.52 tok/s`** (`+28.4%` vs `45W quiet` `16.11 ± 0.04`), `pp512` **`581.65 ± 16.31 tok/s`** (`+10.2%` vs `528.01 ± 12.40`).
  - Real-task server single decode (unseen 384-tok prompts): Summary `19.97` / Tool `19.96` / Code `19.88 tok/s` (min free VRAM `425 MiB`).
  - Real-task server **cold 1st-run** `+ ngram-map-k,ngram-mod (match=4, min=4, max=16)`: **Tool `45.08 tok/s`** (`67.2%` accept) / **Summary `36.59 tok/s`** (`54.8%` accept) / **Code `26.82 tok/s`** (`28.2%` accept), min free VRAM `409 MiB`.

## Quickstart (`llama-server b13559+`)

> **Important `max_tokens` Note**: Muse Glimmer 1.5 emits internal reasoning tokens before the user-facing body. Even with `--reasoning-effort low`, set **`max_tokens >= 1024` (recommended `1024–2048+`)** on client requests to avoid `finish=length` truncation before the final answer completes. Never commit an empty assistant turn to multi-turn chat history.

### 1. Fast Full-GPU Recommended: `D-FULLGPU-JA-SBSBv2-both` (`off0` / 16K / `~20 tok/s` single, `36.6–45.1 tok/s` cold `ngram`)
```bash
llama-server \
  -m candidateD-FULLGPU-JA-Muse-Glimmer-1.5-30B-8GB-SBSBv2-both.gguf \
  -ngl 99 -ot 'token_embd\.weight=CPU' \
  -t 16 -tb 16 -fa on -b 256 -ub 256 \
  -ctk q8_0 -ctv q8_0 -c 16384 -np 1 --fit off --jinja \
  --backend-sampling --reasoning-effort low \
  --spec-type ngram-map-k,ngram-mod \
  --spec-ngram-mod-n-match 4 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 16
```
*(In `llama.cpp b13559+`, `--spec-ngram-mod-n-match / -n-min / -n-max` replace the removed `--spec-ngram-size-n / --draft-min / --draft-max` flags. Requires desktop rendering off the dGPU, e.g. Intel iGPU Reverse PRIME with `~100–200 MiB` idle dGPU VRAM.)*

### 2. Default Tool-Stable (24/24): `C-Q4KJA` (`off4` iGPU desktop: `12.5 tok/s` single / `17.8–21.6 tok/s` cold `ngram` @45W)
```bash
llama-server \
  -m candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB.gguf \
  -ngl 99 \
  -ot 'token_embd\.weight=CPU,blk\.(24|25|26|28)\.ffn_(gate|up|down)\.weight=CPU' \
  -t 16 -tb 16 -fa on -b 256 -ub 256 \
  -ctk q8_0 -ctv q8_0 -c 16384 -np 1 --fit off --jinja \
  --reasoning-effort low \
  --spec-type ngram-map-k,ngram-mod \
  --spec-ngram-mod-n-match 4 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 16
```
- **If KDE/desktop rendering runs on the 8GB NVIDIA GPU** (`~1.0–1.2 GiB` idle dGPU VRAM), expand `-ot` to `blk\.(20|21|22|24|25|26|28|29|30)` (`off9`) for `~8.3 tok/s` with `>= 320 MiB` free VRAM at 16K context.

### 3. Linux Laptop `45W quiet` Power Cap Fix (No `sudo` Required on Bazzite / `tuned-ppd`)
On Linux laptops running `tuned-ppd` / `nvidia-powerd`, `UPower.PowerProfiles` can silently default to `power-saver` (`ACPI platform_profile = quiet`), capping GPU power at `45.0W` and locking GDDR6 at `7001 MHz` (`16.11 tok/s`) even when idle `nvidia-smi` reports `115W`. Switching to `performance` unlocks `140W` limit (`~76–78W` actual draw, GDDR6 `8001 MHz`, **`+28.4%`** to `20.69 tok/s`):
```bash
# Via D-Bus (works without sudo on Bazzite / tuned-ppd):
busctl set-property org.freedesktop.UPower.PowerProfiles \
  /org/freedesktop/UPower/PowerProfiles \
  org.freedesktop.UPower.PowerProfiles ActiveProfile s performance

# Or on distributions with powerprofilesctl installed:
powerprofilesctl set performance
```

## SBSB-v2 Component Ablation (`C-Q4KJA`, Stratified Holdout `32 × 512 = 16,384` tok)

> **Metric Distinction**: `65-bin tail_KL` and `Holdout PPL` below are computed in PyTorch on the **4-category distillation holdout set** (JA / EN / Code / Tool) — a harder corpus than the `llama-perplexity` frozen test set (`PPL 2.040–2.557`) reported in the lineup table above.

| Condition | Tuned Parameters | Size Delta | 65-bin `tail_KL` | `ΔKL` vs PTQ | Share of KL Gain | Holdout `PPL` | Top-1 Agree | Stage 1→2 Drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Stage 0 (`C-Q4KJA` PTQ)** | None | `0 B` | `0.5101` | — | — | `8.7039` | `75.10%` | — |
| **`norms_only`** | 313 F32 RMSNorms only | `+0 B` | `0.3767` | `-0.1333` (`-26.1%`) | `68.9%` | `7.7455` | `78.68%` | `+0.00000` |
| **`both` (`SBSBv2-both`)** | 313 RMSNorms + 312 matrix FP16 super-block scales | **`+0 B`** | **`0.3164`** | **`-0.1936` (`-38.0%`)** | **`100.0%` (`+31.1%` from SBSB)** | **`7.3083`** | **`80.69%`** | `+0.00011` |

*Ablation caveat*: `scales_only` was not completed within the Colab session budget, so standalone scale-only effect vs. norm+scale synergy is not isolated.

## Controlled Comparisons & Documented Negative Results (Same 8GB Host)

### Unified 16K + KV `q8_0` Comparison (`45W quiet`, iGPU Desktop)
| Model | Size | Offload | Decode `tg` (`45W quiet`) | Frozen Mean KLD (vs `Q8_0`) | Min Free VRAM | Notes |
|---|---:|---|---:|---:|---:|---|
| **`D-FULLGPU-JA-SBSBv2-both`** *(ours)* | `7.31 GiB` | `off0` | `16.1–17.0` (`20.69` @`~78W perf`) | **`0.3059`** | `425–441 MiB` | Best full-GPU balance; beats `C-Q4KJA` & `Ristretto` in KLD |
| **`C-Q4KJA`** *(ours)* | `8.21 GiB` | `off4` | `12.53` | `0.3107` | `317 MiB` | `24/24` Phase 8 `raw` (tool-stable default) |
| **`C-Q4KJA-SBSBv2-both`** *(ours)* | `8.21 GiB` | `off4` | `12.59` | **`0.2615`** | `317 MiB` | Lowest KLD hybrid (`24/24` w/ harness) |
| `noMasGPUs Ristretto` | `7.49 GiB` | `off0` | `16.08` | `0.3349` | — | Fast, lower fidelity than `D-SBSBv2` |
| `ISTA-DASLab GSQ-RCO IQ2_XS` | `8.30 GiB` | `off7` (floor) | `9.83–10.16` | `0.2239` | **`41 MiB`** | Best KLD, but `off1/off2` OOM at load; `41 MiB` free is tight |
| `bartowski IQ2_XXS` | — | — | `9.97` | `0.4450` | — | Lowest speed and fidelity on 16K 8GB |
| `Qwen3-30B-A3B-Instruct-2507 Q4_K_M` *(MoE)* | `17.28 GiB` | `--n-cpu-moe 33` | `12.14` bench | *N/A (diff. base)* | `463 MiB` | Phase 8 `raw` manual audit `22/24` (v1 auto `19/24`, `22.63s` non-thinking, `~27.5 GiB` RAM) |

### Additional Controls & Negative Results
- **Runtime comparison (`llama.cpp b13559` vs `ik_llama.cpp PR #2293` `c8044cd`, `D` `off0` `@45W`)**: `llama.cpp b13559` achieved **`16.30 tok/s` (`445 MiB` free)** vs `ik_llama.cpp`'s **`14.42 tok/s` (`-12%`, `49 MiB` free)** — stock `llama.cpp` wins on both speed and VRAM headroom.
- **Static `ngram-cache` (`78,912 B`, `-lcs`, `D` `off0` `@45W`)**: Pre-built 2-gram static cache boosted unseen Python code generation by **`+26.1%`** (`15.84 -> 19.97 tok/s`, TypeScript `+9.2%` `15.93 -> 17.39 tok/s`, `445 MiB` free).
- **Warm vs. Cold `ngram` Caution**: Repeating the same prompt on a live server reuses the shared `ngram-mod` hash pool (`70–96 tok/s` on `D`); all headline numbers above report **cold first-run** speeds on unseen prompts.
- **`DFlash-2` Speculative Decoding**: Phase 2 (`888 MB` drafter) degraded to `1.85 tok/s` (`0.36x`); CPU drafter (`-ngld 0`) still slowed to `6.72–12.78 tok/s` (`0.41–0.78x`); `-otd` GPU hybrid OOM'd at startup.
- **`IQ1_S / IQ1_M` FFN Quantization**: Collapsed to PPL `10.76` (KLD `1.517`) and caused `+284 MiB` dequant workspace OOM under `-ub 256`.
- **52-Layer Block Pruning Diagnosis**: Zero-shot 4-layer block drop (`il % 4 == 3` preserved) showed `B3 (L12..15)` best at `ΔKL +0.1155`, while mid-to-late blocks `B5..B11 (L20..47)` collapsed (`ΔKL +0.62 to +2.42`, non-prunable).
- **`tools=[]` Negative Control (`fact_01..04`, 8 trials across `C-Q4KJA` & `SBSBv2-both`)**: Removing tools dropped factual answers `6/6 -> 0/6` with **`0/8` fabricated numbers** (all 6 factual trials shifted to abstention).
- **`KV q8_0` vs `KV f16` (`C-Q4KJA`, frozen `32×512`)**: Mean KLD shift is only `+0.0024` (`0.3107 -> 0.3130`, `+0.77%`).
- **Long-Form Creative Writing Repetition**: Enable DRY (`dry_multiplier=0.8, dry_base=1.75, dry_allowed_length=2, dry_penalty_last_n=1024`) **only** on long creative-writing requests (OFF for tools/code). Host-RAM measurements were conducted on `31 GiB` RAM (`16 GiB` RAM hosts are unverified).

## Reproduction Links & Verified SHA-256 Checksums

- **Quantization Recipes & BF16 Rebuild Guide**: [`recipes/reproduce_quantize.md`](https://github.com/KURENAI-beat/Muse-Glimmer-1.5-30B-8GB-Research/blob/main/recipes/reproduce_quantize.md)
- **Linux SBSB-v2 Distillation Code & Ablation JSONs**: [`sbsb_v2/`](https://github.com/KURENAI-beat/Muse-Glimmer-1.5-30B-8GB-Research/tree/main/sbsb_v2)
- **Stateful Harness, 24-Task Suite & Sanitized Logs**: [`phase8/experiment_v1/`](https://github.com/KURENAI-beat/Muse-Glimmer-1.5-30B-8GB-Research/tree/main/phase8/experiment_v1) and [`phase8/harness_v2/`](https://github.com/KURENAI-beat/Muse-Glimmer-1.5-30B-8GB-Research/tree/main/phase8/harness_v2)
- **Verified SHA-256 Checksums (All Uploaded Files)**:
  - `candidateD-FULLGPU-JA-Muse-Glimmer-1.5-30B-8GB-SBSBv2-both.gguf` (`7,848,894,336` B): `99cfa8ac0c0da65381e61f69ef9ce00ab745242e5e44bbdcc2cedf0d1d8cb8fe`
  - `candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB.gguf` (`8,820,776,832` B): `2cae7294f2cc97708f58173d6209dd10c55c57eb75b6e9059737388b168fb4bb`
  - `candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB-SBSBv2-both.gguf` (`8,820,776,832` B): `78bcde0657424484fb3fbc31248df19987c05c877add0d08d26109a951d1bd0a`
  - `Muse-Glimmer-1.5-30B-ja-merged-imatrix.gguf` (`26,804,768` B): `2169a27e6bbc6a07713bf5862e1af84b01a1a5a5e31183c5c5db22258890c14b`

## License & Credits

- **License**: Apache-2.0 (inherits from [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)).
- **Credits**: Meta Superintelligence Labs (base model), `ggml-org/llama.cpp`, `bartowski` (base 667-chunk `imatrix`), `unsloth` (`Q8_0` reference model), and `noMasGPUs` (original Windows SBSB methodology, adapted here to Linux with 65-bin projected Forward-KL and stratified validation).
