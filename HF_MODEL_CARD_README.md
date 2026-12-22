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
---

# Muse-Glimmer-1.5-30B — Practical 8GB VRAM Desktop GGUF Suite (JA-Aware imatrix & SBSB-v2)

> **クイックガイド（日本語）**
> 迷ったら **`candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB.gguf`** を使ってください。VRAM 8GB + RAM 31 GiB の Linux ノート（RTX 4060 Laptop）で検証済みです。一部の層を CPU に退避する設計のため、下の Quickstart コマンドで起動してください。固有名詞・型番などの事実確認は検索ツール併用が前提です。
>
> **Engineering Highlight**: Post-quantization scale baking (`SBSBv2-both`) reduced unseen `Q8_0`-reference KLD by **15.8%** (`0.3107 -> 0.2615`) at **`+0` bytes**, but caused **1 multi-step tool-stopping regression** in raw unharnessed evaluation — so we intentionally kept **`C-Q4KJA`** as the default release and published `SBSBv2-both` as a promotion-held research variant.
>
> **Full Reproduction Kit (Recipes, Harness, 24-Task Eval & Raw Logs)**: [github.com/KURENAI-beat/Muse-Glimmer-1.5-30B-8GB-Research](https://github.com/KURENAI-beat/Muse-Glimmer-1.5-30B-8GB-Research)

![Pareto Frontier & Throughput Progression](glimmer_8gb_pareto_frontier.png)

Empirical quantization, hybrid CPU/GPU layer-offload, and zero-byte post-quantization scale-baked (`SBSB-v2`) GGUF variants of **`meta-models/Muse-Glimmer-1.5-30B`** (Apache-2.0), engineered and benchmarked on a real **8 GB VRAM Linux laptop** (`RTX 4060 Laptop 8GB` + `Core i9-13900HX` + `31 GiB DDR5-4800`, KDE Wayland + external HDMI monitor active, `llama.cpp b13559` / commit `6a72ead81`).

> **Scope & Positioning**
> The currently uploaded models compress a `55.73 GB` BF16 dense 30B model down to **`8.21 GiB` (`2.53` effective bpw)**. They are **not** lossless replacements for BF16 or official INT4 QAT weights on unassisted long-tail trivia recall. They perform well on **grounded Japanese/English reading comprehension, summarization (tested up to 13.1K prompt tokens / 16K context), and structured tool calling (`<atem:function_calls>`) when paired with lookup tools**.

## Currently Uploaded GGUF Variants

All Frozen PPL, Mean KLD, and Top-1 agreement metrics below are measured via `llama-perplexity --kl-divergence` against the **`unsloth Q8_0` (29.61 GB) reference model** on an unseen, document-separated **`32 × 512` token (`16,384` tok) frozen test set** (separate from the distillation holdout set used in the ablation table below).

| Variant File | Size | Eff. bpw | Recommended Offload (iGPU Desktop / dGPU Desktop) | Server `tg` (`c16384`, KV `q8_0`, **Intel iGPU desktop**) | Free VRAM at Peak | Frozen PPL | Frozen Mean KLD (vs `Q8_0`) | Top-1 Agree | Recommended Role |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| *Reference: `unsloth Q8_0`* | *29.61 GB* | *8.50* | *Reference baseline (not included)* | *—* | *—* | *`2.040`* | *`0.0000`* | *`100.00%`* | *Fidelity reference* |
| **`candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB.gguf`** | `8.82 GB` (`8.21 GiB`) | `2.53` | `off4` (`12.5 tok/s`) / `off9` (`8.3 tok/s`) | **12.53 tok/s** | `~317 MiB` | `2.543` | `0.3107` | `83.51%` | **Default Recommended** (best tool stability & general QA/reading) |
| **`candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB-SBSBv2-both.gguf`** | `8.82 GB` (`+0 B`) | `2.53` | `off4` (`12.6 tok/s`) / `off9` (`8.3 tok/s`) | **12.59 tok/s** (`+0.5%` / within measurement noise) | `~317 MiB` | **`2.462`** | **`0.2615`** (`-15.8%`, 95% CI `[-0.0651, -0.0346]`) | **`84.83%`** | **Research / Promotion Held** (lowest KLD, but 1 raw tool-stopping regression; pair with stateful harness) |

Also included in this repo:
- **`Muse-Glimmer-1.5-30B-ja-merged-imatrix.gguf`** (`26.8 MB`, 867 chunks = `bartowski` 667 + Japanese 200) — used to quantize `C-Q4KJA`.

### Planned / Upcoming Release (Not Yet Uploaded)
- **`candidateD-FULLGPU-JA-Muse-Glimmer-1.5-30B-8GB.gguf`** (`7.85 GB` / `7.31 GiB`, `2.25 bpw`, `off0` full 52/52 GPU: `17.02 tok/s` at 16K / `17.11 tok/s` at 8K / `pp512: 550.7`, `~441 MiB` free VRAM on iGPU desktop, Frozen PPL `2.750` / Mean KLD `0.4003` / Top-1 `80.88%`). Planned for a later upload as a speed-specialized variant with lower quality than `C-Q4KJA`.

## SBSB-v2 Component Ablation: F32 RMSNorms vs. Zero-Byte Super-Block Scale Baking

To verify that modifying FP16 super-block scales inside the 312 quantized matrices (`IQ2_XXS`: 265, `Q4_K`: 24, `IQ3_XXS`: 15, `IQ2_XS`: 8) contributes genuine gains beyond F32 RMSNorm tuning (313 vectors), we ran a **3-condition partial ablation** (`Stage 0 PTQ`, `norms_only`, `both`; matched schedule: `28` steps, `rank=2`, `clamp=[-0.40, 0.40]`).

> **Metric Distinction**: Both `65-bin tail_KL` and `Holdout PPL` below are computed in PyTorch on the **4-category distillation document-end holdout set** (`32 × 512 = 16,384` tok: JA / EN / Code / Tool) — a different, harder corpus than the `llama-perplexity` frozen test set (`PPL 2.040–2.543`) reported in the variant table above.

| Condition | Tuned Parameters | Size Delta | 65-bin `tail_KL` | `ΔKL` vs PTQ | Share of KL Gain | Holdout `PPL` | Top-1 Agree | Stage 1→2 Bake Drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Stage 0 (`C-Q4KJA` PTQ)** | None | `0 B` | `0.5101` | — | — | `8.7039` | `75.10%` | — |
| **`norms_only`** | 313 F32 RMSNorms only | `+0 B` | `0.3767` | `-0.1333` (`-26.1%`) | `68.9%` | `7.7455` | `78.68%` | `+0.00000` |
| **`both` (`SBSBv2-both`)** | 313 RMSNorms + 312 matrix FP16 super-block scales | **`+0 B`** | **`0.3164`** | **`-0.1936` (`-38.0%`)** | **`100.0%` (`+31.1%` from SBSB)** | **`7.3083`** | **`80.69%`** | `+0.00011` |

*Ablation caveat*: `scales_only` was not completed within the Colab session budget, so standalone scale-only effect vs. norm+scale synergy is not yet isolated.

## Documented Negative Results (Same 8GB Host)

- **`DFlash-2` Speculative Decoding**: On this 8GB VRAM host, loading the 888 MB drafter increased target-layer CPU offload due to VRAM contention, yielding only `27.1%` acceptance and **`1.85 tok/s` (`0.36x` slowdown vs. standalone)**.
- **`IQ1_S / IQ1_M` FFN Quantization**: Collapsed to **PPL `10.76`** (KLD `1.517`) with severe repetition loops, and triggered `+284 MiB` dequantization workspace overhead causing OOM under `-ub 256`.
- **Offload Layer Placement (`off4`)**: Offloading front (`blk.8,9,10,12`) or rear (`blk.36,37,38,40`) `IQ2_XXS` FFN layers caused startup OOM; offloading the larger middle `Q4_K` FFN layers (`blk.24,25,26,28`) is structurally required to fit 16K context on 8GB VRAM.

## Quickstart (`llama-server b13559+`)

### Case A: Desktop Display Rendered on Integrated iGPU (`~100–200 MiB` idle dGPU VRAM) — `12.5 tok/s` at 16K Context
```bash
llama-server \
  -m candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB.gguf \
  -ngl 99 \
  -ot 'token_embd\.weight=CPU,blk\.(24|25|26|28)\.ffn_(gate|up|down)\.weight=CPU' \
  -t 16 -tb 16 -fa on -b 256 -ub 256 \
  -ctk q8_0 -ctv q8_0 -c 16384 -np 1 --fit off --jinja
```

### Case B: Desktop Display Rendered on the 8GB NVIDIA GPU (`~1.0–1.2 GiB` idle dGPU VRAM) — `8.3 tok/s` Safe 16K Profile
```bash
llama-server \
  -m candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB.gguf \
  -ngl 99 \
  -ot 'token_embd\.weight=CPU,blk\.(20|21|22|24|25|26|28|29|30)\.ffn_(gate|up|down)\.weight=CPU' \
  -t 16 -tb 16 -fa on -b 256 -ub 256 \
  -ctk q8_0 -ctv q8_0 -c 16384 -np 1 --fit off --jinja
```

## Operational Notes & Known Limitations (日本語 / English)

1. **Unassisted Low-Frequency Fact Recall & `tools=[]` Negative Control (`検索なしの固有名詞暗記と tools=[] 対照結果`)**: At `2.53 bpw`, rare proper nouns and exact SKUs should not be queried from weight memory alone. We ran a 4-question negative control (`fact_01..04`) across 2 models (`C-Q4KJA` & `SBSBv2-both`, **8 trials total**; `fact_01` is an unanswerable abstention item, and `fact_02..04` are 3 factual-lookup items = **6 factual trials**). Removing lookup tools dropped exact factual answers from **`6/6 -> 0/6`** while shifting all **`6/6`** to abstention (**`0/8` fabricated numbers** across all 8 trials), though raw unharnessed generation showed 1 incomplete `"検索しています"` stop (`SBSBv2-both`) and 1 tail-repetition delay (`C-Q4KJA`, `81.9s`) when DRY/harness guards were off.
2. **Thinking-Budget Exhaustion & Empty-Turn History Poisoning (`思考枯渇と履歴汚染`)**: Muse Glimmer 1.5 defaults to `reasoning_effort: xhigh`. On ~12 tok/s hardware, default to `reasoning_effort: "low"`. If internal reasoning exhausts `max_tokens` and produces an empty assistant body, **never commit that empty assistant turn to multi-turn chat history** (doing so triggers Turn-2 repetition collapse).
3. **Long-Form Creative Writing Repetition (`日本語長文創作の反復対策`)**: Long open-ended Japanese fiction can hit quantization-induced phrase loops (confirmed absent in the `Q8_0` reference model). Enable DRY (`dry_multiplier=0.8, dry_base=1.75, dry_allowed_length=2, dry_penalty_last_n=1024`) **only** on creative-writing requests.
4. **Why `C-Q4KJA` Is Default Despite `SBSBv2-both`'s Lower KLD**: Although `SBSBv2-both` significantly reduced `Q8_0`-reference Mean KLD (`0.3107 -> 0.2615`) with no measurable latency penalty (`12.59` vs `12.53 tok/s`), our 24-task local simulated-tool suite showed 1 multi-step tool-stopping regression in raw unharnessed evaluation (`SBSBv2-both`: **manual audit `23/24`**, v1 auto-grader `22/24`, recovering to `24/24` under our stateful harness; `C-Q4KJA`: **manual audit `24/24`**, v1 auto-grader `23/24`). We therefore keep `SBSBv2-both` on **promotion hold** and recommend **`C-Q4KJA`** as the default standalone model.

## Reproduction Links, Checksums & Reference Controls

- **Quantization Recipes & BF16 Rebuild Guide**: [`recipes/reproduce_quantize.md`](https://github.com/KURENAI-beat/Muse-Glimmer-1.5-30B-8GB-Research/blob/main/recipes/reproduce_quantize.md) (416-line `.types` files & `llama.cpp b13559` commands)
- **Stateful Harness, 24-Task Suite & Raw Sanitized Logs**: [`phase8/experiment_v1/`](https://github.com/KURENAI-beat/Muse-Glimmer-1.5-30B-8GB-Research/tree/main/phase8/experiment_v1) and [`phase8/harness_v2/`](https://github.com/KURENAI-beat/Muse-Glimmer-1.5-30B-8GB-Research/tree/main/phase8/harness_v2)
- **Linux SBSB-v2 Distillation Code & Ablation JSONs**: [`sbsb_v2/`](https://github.com/KURENAI-beat/Muse-Glimmer-1.5-30B-8GB-Research/tree/main/sbsb_v2)
- **Verified SHA-256 Checksums (Uploaded Files)**:
  - `candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB.gguf` (`8,820,776,832` B): `2cae7294f2cc97708f58173d6209dd10c55c57eb75b6e9059737388b168fb4bb`
  - `candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB-SBSBv2-both.gguf` (`8,820,776,832` B): `78bcde0657424484fb3fbc31248df19987c05c877add0d08d26109a951d1bd0a`
  - `Muse-Glimmer-1.5-30B-ja-merged-imatrix.gguf` (`26,804,768` B): `2169a27e6bbc6a07713bf5862e1af84b01a1a5a5e31183c5c5db22258890c14b`
- **`KV q8_0` vs `KV f16` Impact (`C-Q4KJA`, frozen 32×512 set)**: Switching KV cache from `f16` to `q8_0` shifts Mean KLD by only `+0.0024` (`0.3107 -> 0.3130`, `+0.77%`, Top-1 `83.51% -> 83.58%`).
- **Same-Laptop Sparse MoE Reference (`Qwen3-30B-A3B-Instruct-2507 Q4_K_M`, `17.28 GiB`, `--n-cpu-moe 33`)**: Tested as a same-host reference under identical `c16384` + `KV q8_0` conditions (`tg128: 12.14 tok/s`, `pp512: 290.4 tok/s`, ~`27.5 GiB` host RAM). On our small 24-task local simulated-tool suite, symmetric manual audit scored `22/24` (v1 auto-grader `19/24`, `0` fabrications, `22.63s` avg non-thinking) vs `C-Q4KJA`'s `24/24` (v1 auto-grader `23/24`, `29.72s` avg with `reasoning_effort="low"`). Because this is a small 24-task simulated benchmark, it is provided as a reference data point rather than a general ranking; all tasks, grading criteria, and raw outputs are published in the GitHub repository above. Host-RAM measurements were conducted on `31 GiB` RAM (`16 GiB` RAM hosts are unverified).

## License & Credits

- **License**: Apache-2.0 (inherits from [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)).
- **Credits**: Meta Superintelligence Labs (base model), `ggml-org/llama.cpp`, `bartowski` (base 667-chunk `imatrix`), `unsloth` (`Q8_0` reference model), and `noMasGPUs` (original Windows SBSB methodology, adapted here to Linux with 65-bin projected Forward-KL and stratified validation).
