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

![Pareto Frontier & Throughput Progression](glimmer_8gb_pareto_frontier.png)

Empirical quantization, hybrid CPU/GPU layer-offload, and zero-byte post-quantization scale-baked (`SBSB-v2`) GGUF variants of **`meta-models/Muse-Glimmer-1.5-30B`** (Apache-2.0), engineered and benchmarked on a real **8 GB VRAM Linux laptop** (`RTX 4060 Laptop 8GB` + `Core i9-13900HX` + `31 GiB DDR5-4800`, KDE Wayland + external HDMI monitor active, `llama.cpp b13559`).

> **Scope & Positioning (Honest Engineering Summary)**
> These models compress a `55.73 GB` BF16 dense 30B model down to `7.31–8.21 GiB` (`2.25–2.53` effective bits-per-weight). They are **not** lossless replacements for BF16 or official INT4 QAT weights on unassisted long-tail trivia recall. They perform well on **grounded Japanese/English reading comprehension, summarization (tested up to 13.1K prompt tokens / 16K context), and structured tool calling (`<atem:function_calls>`) when paired with lookup tools**, while explicitly documenting negative results (`DFlash-2` contention, `IQ1` collapse, and KLD-vs-task divergence).

## Included GGUF Variants

All KLD and Top-1 agreement metrics below measure fidelity against the **`unsloth Q8_0` (29.61 GB) reference model** on an unseen, document-separated `32 × 512` token (`16,384` tok) frozen test set (`llama-perplexity --kl-divergence`).

| Variant File | Size | Eff. bpw | Recommended Offload (iGPU Desktop / dGPU Desktop) | Server `tg` (`c16384`, KV `q8_0`, **Intel iGPU desktop**) | Free VRAM at Peak | Frozen PPL | Frozen Mean KLD (vs `Q8_0`) | Top-1 Agree | Recommended Role |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| **`candidateC-Q4KJA-...-8GB.gguf`** | `8.82 GB` (`8.21 GiB`) | `2.53` | `off4` (`12.5 tok/s`) / `off9` (`8.3 tok/s`) | **12.53 tok/s** | `~317 MiB` | `2.543` | `0.3107` | `83.51%` | **Default Recommended** (best tool stability & general QA/reading) |
| **`candidateC-Q4KJA-...-SBSBv2-both.gguf`** | `8.82 GB` (`+0 B`) | `2.53` | `off4` (`12.6 tok/s`) / `off9` (`8.3 tok/s`) | **12.59 tok/s** (`+0.5%` / within measurement noise vs `12.53 tok/s`) | `~317 MiB` | **`2.462`** | **`0.2615`** (`-15.8%`, 95% CI `[-0.0651, -0.0346]`) | **`84.83%`** | **Best Distribution Fidelity — Promotion Held** (`hard5` tool-stopping regression in raw eval; pair with stateful harness) |
| **`candidateD-FULLGPU-JA-...-8GB.gguf`** | `7.85 GB` (`7.31 GiB`) | `2.25` | `off0` (52/52 FFN on GPU, requires `<250 MiB` idle VRAM) | **17.02 tok/s** (8K: `17.11`, `pp512: 550.7`) | `~441 MiB` | `2.750` | `0.4003` | `80.88%` | **Speed-Specialized — Future release (not yet uploaded)** (short chat & lightweight local tasks) |

## SBSB-v2 Component Ablation: F32 RMSNorms vs. Zero-Byte Super-Block Scale Baking

To verify that modifying FP16 super-block scales inside the 312 quantized matrices (`IQ2_XXS`: 265, `Q4_K`: 24, `IQ3_XXS`: 15, `IQ2_XS`: 8) contributes genuine gains beyond simple F32 RMSNorm tuning (313 vectors), we ran a **3-condition partial ablation** (`Stage 0 PTQ`, `norms_only`, `both`; matched schedule: `28` steps, `rank=2`, `clamp=[-0.40, 0.40]`) measuring PyTorch **65-bin projected Forward-KL (`tail_KL`)** on the internal stratified `32 × 512` (`16,384` tok) document-end holdout set (note: this distillation holdout metric is distinct from the independent `llama-perplexity --kl-divergence` Mean KLD reported in the variant table above):

| Condition | Tuned Parameters | Size Delta | 65-bin `tail_KL` | `ΔKL` vs PTQ | Share of KL Gain | Holdout `PPL` | Top-1 Agree | Stage 1→2 Bake Drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Stage 0 (`C-Q4KJA` PTQ)** | None | `0 B` | `0.5101` | — | — | `8.7039` | `75.10%` | — |
| **`norms_only`** | 313 F32 RMSNorms only | `+0 B` | `0.3767` | `-0.1333` (`-26.1%`) | `68.9%` | `7.7455` | `78.68%` | `+0.00000` |
| **`both` (`SBSBv2-both`)** | 313 RMSNorms + 312 matrix FP16 super-block scales | **`+0 B`** | **`0.3164`** | **`-0.1936` (`-38.0%`)** | **`100.0%` (`+31.1%` from SBSB)** | **`7.3083`** | **`80.69%`** | `+0.00011` |

While F32 RMSNorm adaptation accounts for `68.9%` of the holdout KL reduction, adding rank-2 row/super-block scale baking into existing FP16 block headers yields a further **`-0.0603` `tail_KL` reduction (`+2.01 pt` Top-1, `-0.44` PPL — `31.1%` of total gain)** at strictly **`+0` bytes** and no measurable inference slowdown (`12.59` vs `12.53 tok/s` under identical `off4` `c16384` conditions). *Ablation caveat*: `scales_only` was not completed within the Colab session budget, so standalone scale-only effect vs. norm+scale synergy is not yet isolated.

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

1. **Unassisted Low-Frequency Fact Recall & Tool-Off Control (`検索なしの固有名詞暗記と tools=[] 対照結果`)**: At ~2.25–2.53 bpw, rare proper nouns and exact SKUs should not be queried from weight memory alone. In our 4-question `tools=[]` negative control (`fact_01..04`), removing lookup tools dropped exact-fact answers from `6/6 -> 0/6` while shifting `6/6` responses to abstention (`0/6` fabricated numbers), though raw unharnessed generation showed 1 incomplete `"検索しています"` stop (`SBSBv2-both`) and 1 tail-repetition delay (`C-Q4KJA`, `81.9s`) when DRY/harness guards were off. Connect retrieval tools and pair with a lightweight stop/repetition harness.
2. **Thinking-Budget Exhaustion & Empty-Turn History Poisoning (`思考枯渇と履歴汚染`)**: Muse Glimmer 1.5 defaults to `reasoning_effort: xhigh`. On ~12–17 tok/s hardware, default to `reasoning_effort: "low"`. If internal reasoning exhausts `max_tokens` and produces an empty assistant body, **never commit that empty assistant turn to multi-turn chat history** (doing so triggers Turn-2 repetition collapse).
3. **Long-Form Creative Writing Repetition (`日本語長文創作の反復対策`)**: Long open-ended Japanese fiction can hit quantization-induced phrase loops (confirmed absent in the `Q8_0` reference model). Enable DRY (`dry_multiplier=0.8, dry_base=1.75, dry_allowed_length=2, dry_penalty_last_n=1024`) **only** on creative-writing requests.
4. **Why `C-Q4KJA` Is Default Despite `SBSBv2-both`'s Lower KLD**: Although `SBSBv2-both` significantly reduced `Q8_0`-reference Mean KLD (`0.3107 -> 0.2615`) with no measurable latency penalty (`12.59` vs `12.53 tok/s`), manual audit of our 24-task simulated-tool suite showed 1 multi-step tool-stopping regression in raw unharnessed evaluation (**manual audit: `23/24`**, v1 auto-grader: `22/24`, vs `C-Q4KJA` **manual audit: `24/24`**, v1 auto-grader: `23/24`; `SBSBv2-both` recovers to `24/24` under our stateful harness — note: all 24 tasks are evaluated in a local simulated-tool environment and should not be over-generalized to open-web search or broad trivia). We therefore keep `SBSBv2-both` on **promotion hold** and recommend **`C-Q4KJA`** as the default standalone model.

## Verified SHA-256 Checksums & Reference Controls

- **`candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB.gguf`** (`8,820,776,832` bytes):
  `2cae7294f2cc97708f58173d6209dd10c55c57eb75b6e9059737388b168fb4bb`
- **`candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB-SBSBv2-both.gguf`** (`8,820,776,832` bytes):
  `78bcde0657424484fb3fbc31248df19987c05c877add0d08d26109a951d1bd0a`
- **`candidateD-FULLGPU-JA-Muse-Glimmer-1.5-30B-8GB.gguf`** (`7,848,894,336` bytes):
  `cbc42fdcf0089e791ff570387130626267e009e1063e26bd775feb9dec846046`
- **`KV q8_0` vs `KV f16` Impact (`C-Q4KJA`, frozen 32×512 set)**: Switching KV cache from `f16` to `q8_0` shifts Mean KLD by only `+0.0024` (`0.3107 -> 0.3130`, `+0.77%`, Top-1 `83.51% -> 83.58%`), making `KV q8_0` a practical default for 16K context on 8GB VRAM.
- **Same-Laptop Sparse MoE Reference (`Qwen3-30B-A3B-Instruct-2507 Q4_K_M`, `17.28 GiB`, `--n-cpu-moe 33`)**: Under identical `c16384` + `KV q8_0` conditions (`tg128: 12.14 tok/s`, `pp512: 290.4 tok/s`, ~`27.5 GiB` host RAM footprint), symmetric manual audit of our 24-task local simulated-tool suite yielded **`22/24`** (v1 auto-grader: `19/24`) (`0` factual fabrications; `22.63s` avg non-thinking latency) vs `C-Q4KJA`'s **`24/24`** (v1 auto-grader: `23/24`; `29.72s` avg with `reasoning_effort="low"`, at half the model footprint `8.21 GiB`; host-RAM testing was performed on `31 GiB` RAM, so `16 GiB` RAM hosts remain unverified).

## License & Credits

- **License**: Apache-2.0 (inherits from [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)).
- **Credits**: Meta Superintelligence Labs (base model), `ggml-org/llama.cpp`, `bartowski` (base 667-chunk `imatrix`), `unsloth` (`Q8_0` reference model), and `noMasGPUs` (original Windows SBSB methodology, adapted here to Linux with 65-bin projected Forward-KL and stratified validation).
