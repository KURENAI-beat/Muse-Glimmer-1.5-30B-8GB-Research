# Practical Optimization of a Dense 30B LLM on an 8GB VRAM Laptop

**実効 8GB VRAM ノート PC 環境における Dense 30B 言語モデル（`Meta Muse Glimmer 1.5 30B`）の実用化実証研究：フル GPU / ハイブリッド配置、日本語適応量子化、`+0 byte` 事後スケール最適化（SBSB-v2）、描画 GPU 分離、電力制限解除、および追加 VRAM ゼロ自己投機的デコード**

[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-kuxxnai%2FMuse--Glimmer--1.5--30B--8GB--JA--GGUF-yellow)](https://huggingface.co/kuxxnai/Muse-Glimmer-1.5-30B-8GB-JA-GGUF)

![Pareto Frontier & Throughput Progression](assets/glimmer_8gb_pareto_frontier.png)

## Overview / 研究概要

名目 8GB VRAM のゲーミングノート PC（RTX 4060 Laptop 8GB + Core i9-13900HX + 31 GiB DDR5 RAM、Linux Bazzite / KDE Wayland + 外部モニター常駐）において、BF16 で `55.73 GB` ある密（Dense）な 30B モデル **`Meta Muse Glimmer 1.5 30B`**（2026-12-18 公開、Apache-2.0）をどこまで高速・安定・高品質に運用できるかを体系的に実測・検証した個人技術研究・OSS 公開リポジトリです。

本リポジトリでは以下をすべて再現可能なコード・レシピ・匿名化済み実測ログとともに公開しています：
- **全層 GPU 収容（`off0`, `7.31 GiB`）× `+0 byte` SBSB-v2 によるパレート逆転**: `D-FULLGPU-JA-SBSBv2-both` が凍結 `32×512` Mean KLD を **`0.4003 → 0.3059`（`-23.6%`）** へ改善し、`0.90 GiB` 大きい `C-Q4KJA`（`0.3107`）や `noMasGPUs Ristretto`（`0.3349`）をフル GPU のまま逆転。
- **電力キャップ発見・解除（`45W quiet` → `~78W performance`）と追加 VRAM ゼロ自己投機（`ngram`）**: Linux ノート既定の `45W` 制限を sudo 不要で解除して単発 **`20.69 tok/s`（`+28.4%`）**、さらにコールド初回 `ngram` 併用で **ツール `45.08` / 要約 `36.59` / コード `26.82 tok/s`**（最小空き VRAM `409 MiB`）を達成。
- **厳密な条件分離と陰性結果の公開**: `45W quiet` と `~78W performance`、`ngram` のコールド初回とウォーム（ハッシュプール共有）を明確に分離し、`DFlash-2`・`IQ1`・`GSQ-RCO off1/off2`・`ik_llama.cpp`・52層プルーニング診断などの対照・否定的結果もすべて記録。

## Recommended Model Lineup / 配布モデル一覧（Hugging Face 公開済み）

配布先: [kuxxnai/Muse-Glimmer-1.5-30B-8GB-JA-GGUF](https://huggingface.co/kuxxnai/Muse-Glimmer-1.5-30B-8GB-JA-GGUF)

※すべての凍結 PPL / Mean KLD / Same top-p（Top-1）は **`unsloth Q8_0`（29.61 GB、基準 PPL `2.039865`）に対する忠実度** です。電力条件（`45W quiet` vs `~78W performance`）と `ngram` 条件（コールド初回のみ）を明示区別しています。

| モデル名 | サイズ（実効 bpw） | 推奨配置 (`16K`, KV `q8_0`) | 単発生成 (`tg`) | コールド初回 `+ ngram (match=4)` | 最小空き VRAM | 凍結 `32×512` PPL / Mean KLD / Top-1 | Phase 8 24問 `raw`（監査後） | 位置づけ |
|---|---:|---|---|---|---|---|---|---|
| *Reference: `unsloth Q8_0`* | *29.61 GB (8.50)* | *参照教師* | *—* | *—* | *—* | *`2.0399` / `0.0000` / `100.00%`* | *—* | *品質基準* |
| **`D-FULLGPU-JA-SBSBv2-both`** | `7,848,894,336 B` (`7.31 GiB`, `2.25 bpw`, `+0 B`) | **`off0`**（全52層 GPU、`token_embd` CPU） | **`20.69` bench / `19.97` srv** (`~78W perf`) | **Tool `45.08` / Sum `36.59` / Code `26.82`** (`~78W perf`) | `425 MiB`（`409` w/ ngram） | **`2.5566` / `0.3059` (`-23.6%`) / `83.53%`** | **`23/24`**（自動 `22/24`、捏造 `0`、平均 `18.9s`） | **Fast Full-GPU 推奨**（速度×フルGPU品質の最良解） |
| **`C-Q4KJA`** | `8,820,776,832 B` (`8.21 GiB`, `2.53 bpw`) | `off4`（48層 GPU） / `off9`（dGPU KDE時） | `12.53` srv / `12.62` bench (`45W quiet`) | **Tool `21.60` / Sum `17.83`** (`45W quiet`) | `317 MiB`（`309` w/ ngram） | `2.5434` / `0.3107` / `83.51%` | **`24/24`**（自動 `23/24`、捏造 `0`、平均 `29.7s`） | **Default Tool-Stable (24/24)**（ツール安定性最優先） |
| **`C-Q4KJA-SBSBv2-both`** | `8,820,776,832 B` (`8.21 GiB`, `2.53 bpw`, `+0 B`) | `off4`（48層 GPU） / `off9`（dGPU KDE時） | `12.59` srv (`45W quiet`) | — | `317 MiB` | **`2.462` / `0.2615` (`-15.8%`) / `84.83%`** | `23/24` raw（ハーネス込 `24/24`、捏造 `0`） | **Lowest KLD Hybrid**（最高分布忠実度・研究用） |

## Key Empirical Findings / 主な実測結果

### 1. `D-FULLGPU-JA-SBSBv2-both`（`7.31 GiB`, `off0`）の公開前フル検証（コミット `7b447e6`）
- **凍結 `32×512` KLD（対 `unsloth Q8_0`, 基準 PPL `2.039865`）**:
  - 焼き込み前 `D-FULLGPU-JA`（`0.400291`）→ **`0.305894 ± 0.007231`**（**`-23.6%`**, 対応ありブートストラップ `ΔKLD = -0.094400`, 95% CI `[-0.115583, -0.073823]`）、Mean PPL **`2.556582`**（`ln(PPL比) -0.072940`）、Same top-p **`83.529 ± 0.411%`**（`+2.647 pt`, 95% CI `[+2.024, +3.270]`）。
  - Colab 65枠ホールドアウト（`32×512`）: `tail_KL 0.5946 → 0.3443 (-42.1%)`、`PPL 9.2157 → 7.5448`、`top1 72.62% → 79.55%`、Stage 1→2 FP16 焼き込みドリフト `-0.00038`。
- **Phase 8 模擬検索 24 問 `raw` 監査（`performance` + `off0`）**:
  - 自動採点 `22/24` → 同義語補正後 **`23/24`**（`tool_multi_06` の「確認不能」正答を確認。唯一の未達は `fact_03` 空応答1件）、**ハルシネーション `0` 件**、総ツール呼び出し `35` 回（ループなし）、平均 **`18.9s/問`**。
- **13.7K 長文脈情報抽出監査（`13,676` prompt tokens）**:
  - 冒頭・中盤・末尾のパスフレーズ **`3/3`** ＋ 数値 **`1/1`** を 100% 抽出成功。`prefill 515.1 tok/s`、`decode 18.16 tok/s`、最小空き VRAM **`435 MiB`**（所要 `35.8s`、最大電力 `76.9W`）。
- **速度実測（`performance` `~76–78W` / GDDR6 `8001 MHz` / `-c 16384 -ctk q8_0 -ctv q8_0 -fa on --backend-sampling`）**:
  - 投機なし単発: `llama-bench tg128` **`20.69 ± 0.52 tok/s`**（45W 制限時 `16.11 ± 0.04` 比 **`+28.4%`**）、`pp512` **`581.65 ± 16.31 tok/s`**（`+10.2%`）。実タスク単発 Summary `19.97` / Tool `19.96` / Code `19.88 tok/s`（最小空き VRAM `425 MiB`）。
  - 追加 VRAM ゼロ自己投機（`ngram-map-k,ngram-mod`, `match=4, min=4, max=16`, **コールド初回実行**）: **Tool `45.08 tok/s`**（採択率 `67.2%`） / **Summary `36.59 tok/s`**（`54.8%`） / **Code `26.82 tok/s`**（`28.2%`）、最小空き VRAM `409 MiB`。

### 2. Linux ノート `45W quiet` 電力キャップの発見と sudo 不要の解除手順
- Bazzite（`tuned-ppd` + `nvidia-powerd`）環境では、アイドル時 `nvidia-smi` が `115W` と表示されていても、`UPower.PowerProfiles` が `power-saver`（`ACPI platform_profile = quiet`）になっていると負荷開始直後に `Current Power Limit` が **`45.00W`** へ低下し、GDDR6 メモリクロックも `8001 MHz → 7001 MHz` に制限されます（`pviol 99–100%`）。
- ローカル KDE セッションから D-Bus API で `performance` へ切り替えるだけで（**sudo 不要**・既存設定無変更）、`Current Power Limit = 140W`（実消費 `~76–78W`）・GDDR6 `8001 MHz` 固定へ移行し、`tg128` が **`16.11 → 20.69 tok/s`（`+28.4%`）** に向上します。

```bash
# Bazzite / tuned-ppd 環境（sudo 不要）:
busctl set-property org.freedesktop.UPower.PowerProfiles \
  /org/freedesktop/UPower/PowerProfiles \
  org.freedesktop.UPower.PowerProfiles ActiveProfile s performance

# powerprofilesctl 導入済み環境:
powerprofilesctl set performance
```

### 3. 描画 GPU 分離・ハイブリッド配置・KV `q8_0`・SBSB-v2 アブレーション
- **KDE Wayland の Intel iGPU 分離（Reverse PRIME）**: RTX 4060 のアイドル VRAM を `1,137 MiB → 109 MiB`（約 `1.03 GiB` 解放）へ削減し、`C-Q4KJA` 16K 構成を `off9` (`8.33 tok/s`) → `off4` (`12.53 tok/s`, `@45W`) へ、`D-FULLGPU-JA` を全52層 GPU（`off0`）へ収容可能にしました。
- **退避位置の構造的必然性（`off4`）**: 前方（`blk.8,9,10,12`）や後方（`blk.36,37,38,40`）の小さい `IQ2_XXS` FFN 4層退避では計算バッファ確保時に起動 OOM となり、容量の大きい中盤 `Q4_K` FFN（`blk.24,25,26,28`）退避が構造的に必須です。
- **KV `f16` vs `q8_0`（凍結 `32×512`）**: `C-Q4KJA` で Mean KLD 差は `+0.0024`（`0.3107 → 0.3130`, `+0.77%`）と軽微。
- **`C-Q4KJA` SBSB-v2 成分分離アブレーション（層化ホールドアウト `32 × 512 = 16,384` tok）**:

| 条件 | 最適化対象 | 65-bin `tail_KL` | ベース比 `ΔKL` | 総改善への寄与 | Holdout `PPL` | Top-1 一致率 | Stage 1→2 ドリフト |
|---|---|---:|---:|---:|---:|---:|---:|
| **Stage 0 (`C-Q4KJA` PTQ)** | なし | `0.5101` | — | — | `8.7039` | `75.10%` | — |
| **`SBSBv2-norms_only`** | F32 RMSNorm 313 本のみ | `0.3767` | `-0.1333` (`-26.1%`) | **68.9%** | `7.7455` | `78.68%` | `+0.00000` |
| **`SBSBv2-both`** | RMSNorm 313 本 + 312 行列 FP16 スケール | **`0.3164`** | **`-0.1936` (`-38.0%`)** | **100.0%** (SBSB 上乗せ **+31.1%**) | **`7.3083`** | **`80.69%`** | `+0.00011` |

*※`scales_only` 単体条件は計算枠の都合で未実施。*

### 4. 対照実験・外部モデル統一比較・陰性結果の要約
- **16K + KV `q8_0` 統一条件での外部モデル比較（`45W quiet`, iGPU 描画）**:
  - `C-Q4KJA` (`12.53 tok/s`, KLD `0.3107`, 空き `317 MiB`) / `D-FULLGPU-JA-SBSBv2-both` (`20.69 tok/s` @`~78W perf`, KLD **`0.3059`**, 空き `425 MiB`)
  - `bartowski IQ2_XXS`: `9.97 tok/s`, KLD `0.4450`
  - `noMasGPUs Ristretto`: `16.08 tok/s`, KLD `0.3349`
  - `ISTA-DASLab GSQ-RCO IQ2_XS`: `off1/off2` はモデルロード時 OOM、`off7` が収容下限で `9.83–10.16 tok/s`、KLD `0.2239`（空き `41 MiB`）
  - `Qwen3-30B-A3B-Instruct-2507 Q4_K_M`（Sparse MoE, `17.28 GiB`, `--n-cpu-moe 33`, RAM 約 `27.5 GiB`）: `tg128 12.14 tok/s`, 空き `463 MiB`, Phase 8 24問 `raw` 人手監査 `22/24`（v1 自動 `19/24`, 捏造 `0`, 非思考平均 `22.63s`）対 `C-Q4KJA` `24/24`（平均 `29.72s`）
- **ランタイム比較（`llama.cpp b13559` vs `ik_llama.cpp PR #2293`, `D` `off0` `@45W`）**: `llama.cpp b13559` が **`16.30 tok/s`（空き `445 MiB`）** に対し、`ik_llama.cpp`（`c8044cd`）は **`14.42 tok/s`（`-12%`, 空き `49 MiB`）** で本家優位。
- **静的 `ngram-cache`（`78,912 B`, `-lcs`, `D` `off0` `@45W`）**: 未知 Python コード生成を **`+26.1%`** 高速化（`15.84 → 19.97 tok/s`, TypeScript `+9.2%` `15.93 → 17.39 tok/s`, 空き `445 MiB`）。
- **`ngram` ウォーム汚染への注意**: 同一サーバーへの反復入力では共有ハッシュプールにより `70–96 tok/s` が出るため、本リポジトリの代表速度はすべて **コールド初回実行** の値を掲載しています。
- **`DFlash-2` / `IQ1` / 52層プルーニング / `tools=[]` 対照**:
  - `DFlash-2`: VRAM 競合（Phase 2 `1.85 tok/s` `0.36x`）、CPU ドラフタ `-ngld 0`（`6.72–12.78 tok/s` `0.41–0.78x`）、`-otd` ハイブリッド（起動 OOM）のいずれも 8GB では不成立。
  - `IQ1_S / IQ1_M`: PPL `10.76`（KLD `1.52`）へ崩壊し、`+284 MiB` ワークスペースで `-ub 256` 起動 OOM。
  - 52層 4層ブロック削除診断（`il % 4 == 3` 維持・ゼロショット）: 最良は `B3 (L12..15)` の `ΔKL +0.1155`、中後半 `B5..B11 (L20..47)` は `ΔKL +0.62〜+2.42` で削除不可。
  - `tools=[]` 負例対照（`fact_01〜04`, 2モデル計8試行）: 事実3問の正答 `6/6 → 0/6`、数値捏造 **`0/8`**（全6試行が棄権へ移行）。

## Quickstart / 推奨起動コマンド (`llama.cpp b13559+`)

> **重要な運用注意**: 内部推論トークンによる `finish=length` 途中切れを防ぐため、`llama-server` へリクエストする際は **`max_tokens >= 1024`（推奨 `1024〜2048` 以上）** を設定し、`reasoning_effort: "low"` を既定にしてください。また、トークン枯渇で本文が空になった応答は次ターンの会話履歴に残さないでください（`phase8/harness_v2/glimmer_safe_harness.py` 参照）。実測環境は 31 GiB RAM であり、16GB RAM 機での動作は未検証です。

### 1. Fast Full-GPU 推奨：`D-FULLGPU-JA-SBSBv2-both`（`off0` / 16K / 単発 `~20 tok/s`, `ngram` `36.6–45.1 tok/s`）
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

### 2. Default Tool-Stable (24/24)：`C-Q4KJA`（`off4` / 16K / `@45W` 単発 `12.5 tok/s`, `ngram` `17.8–21.6 tok/s`）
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
- **KDE が NVIDIA dGPU 側で約 1.1 GiB 消費している環境**（iGPU 未分離）では、`-ot` を `blk\.(20|21|22|24|25|26|28|29|30)`（`off9`）に増やすことで 16K コンテキスト・空き VRAM 320 MiB 以上（約 `8.3 tok/s`）で安定動作します。
- 長文創作時のみリクエスト側で `dry_multiplier: 0.8, dry_base: 1.75, dry_allowed_length: 2, dry_penalty_last_n: 1024` を有効化してください（通常対話・ツール利用時は OFF）。

## Repository Structure / ディレクトリ構成

```text
Muse-Glimmer-1.5-30B-8GB-Research/
├── README.md                        # 本ドキュメント（研究全体サマリ）
├── LICENSE                          # Apache-2.0 License & Attribution Notice
├── HF_MODEL_CARD_README.md          # Hugging Face モデル配布用 README (YAML frontmatter 付)
├── X_POST_DRAFTS.md                 # X (Twitter) 公開スレッド案（日本語・英語）
├── assets/
│   └── glimmer_8gb_pareto_frontier.png
├── recipes/                         # 量子化テンソル配分 (.txt) と BF16 再現手順
│   ├── candidateC-q4kja-tensor-types.txt
│   ├── candidateC-mixcpu-tensor-types.txt
│   ├── candidateD-fullgpu-tensor-types.txt
│   └── reproduce_quantize.md
├── sbsb_v2/                         # Linux 移植・65-bin 射影 Forward-KL 版 SBSB-v2 実装
│   ├── build_bridge.sh
│   ├── ggml_deq_omp.cpp
│   ├── gguf_surgeon.py
│   ├── sbsb_bake.py
│   ├── train_sbsb_v2_linux.py
│   └── ablation_results/
├── phase8/
│   ├── experiment_v1/               # 96 試行で使用した v1 コードと匿名化済み生ログ
│   └── harness_v2/                  # 監査修正済みの安全ハーネス・24問評価スクリプト
└── scripts/
    └── sanitize_public_logs.py      # 生ログ匿名化スクリプト
```

## Checksums (SHA-256)

- `candidateD-FULLGPU-JA-Muse-Glimmer-1.5-30B-8GB-SBSBv2-both.gguf` (`7,848,894,336 B`):
  `99cfa8ac0c0da65381e61f69ef9ce00ab745242e5e44bbdcc2cedf0d1d8cb8fe`
- `candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB.gguf` (`8,820,776,832 B`):
  `2cae7294f2cc97708f58173d6209dd10c55c57eb75b6e9059737388b168fb4bb`
- `candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB-SBSBv2-both.gguf` (`8,820,776,832 B`):
  `78bcde0657424484fb3fbc31248df19987c05c877add0d08d26109a951d1bd0a`
- `Muse-Glimmer-1.5-30B-ja-merged-imatrix.gguf` (`26,804,768 B`):
  `2169a27e6bbc6a07713bf5862e1af84b01a1a5a5e31183c5c5db22258890c14b`
- `candidateD-FULLGPU-JA-Muse-Glimmer-1.5-30B-8GB.gguf`（蒸留前素体, `7,848,894,336 B`）:
  `cbc42fdcf0089e791ff570387130626267e009e1063e26bd775feb9dec846046`

## Credits & License

- **Base Model**: [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) by Meta Superintelligence Labs, licensed under **Apache-2.0**.
- **Reference Q8_0 & GGUF Tooling**: `ggml-org/llama.cpp` (`b13559`), `unsloth/Muse-Glimmer-1.5-30B-GGUF`, and `bartowski/Muse-Glimmer-1.5-30B-GGUF` (667-chunk base `imatrix` merged with our 200-chunk Japanese/tool calibration `imatrix`).
- **SBSB Concept & Prior 8GB Work**: Inspired by [`noMasGPUs/Muse-Glimmer-1.5-30B-CoffeyRoast-Ristretto-8GB-GGUF`](https://huggingface.co/noMasGPUs/Muse-Glimmer-1.5-30B-CoffeyRoast-Ristretto-8GB-GGUF); ported to Linux with 65-bin projected Forward-KL, `Q4_0` support, stratified document-end holdout validation, and 3-stage bake verification.

## 量子化レシピ（BF16 からの再構築）
- [`recipes/reproduce_quantize.md`](recipes/reproduce_quantize.md) および `recipes/*.txt`（416 行テンソル配分）を参照してください。
