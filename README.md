# Practical Optimization of a Dense 30B LLM on an 8GB VRAM Laptop

**実効 8GB VRAM ノート PC 環境における Dense 30B 言語モデル（`Meta Muse Glimmer 1.5 30B`）の実用化実証研究：ハイブリッド CPU/GPU オフロード、日本語適応量子化、事後スケール最適化（SBSB-v2）、および描画 GPU 分離**

![Pareto Frontier & Throughput Progression](assets/glimmer_8gb_pareto_frontier.png)

## Overview / 研究概要

名目 8GB VRAM のゲーミングノート PC（RTX 4060 Laptop 8GB + 31 GiB DDR5 RAM、Linux KDE Wayland + 外部モニター常駐）において、BF16 で `55.73 GB` ある密（Dense）な 30B モデル **`Meta Muse Glimmer 1.5 30B`**（2026-12-18 公開、Apache-2.0）をどこまで高速・安定・高品質に運用できるかを Phase 1〜8 にわたり実測・検証したリポジトリです。

「単に動いた」という報告ではなく、**デスクトップ常駐下での既存 8GB 向けモデルの OOM 破綻、投機的デコード（`DFlash-2`）や 1-bit 台量子化（`IQ1`）の否定的結果、65 カテゴリ射影 Forward-KL による `+0 byte` スケール焼き込み（`SBSB-v2`）の分布忠実度改善とタスク退行の乖離、KDE 描画の Intel iGPU 分離による約 1 GiB の VRAM 解放、および模擬検索ツール環境での 24 問評価（天井効果と自動採点器の自己監査を含む）**までを再現可能な形で公開しています。

## Key Empirical Findings / 主な実測結果

1. **名目 8GB と実効 VRAM のギャップ、および描画 GPU 分離の効果（Phase 1, 7）**
   - 外部 HDMI モニター接続・KDE Wayland 稼働下では、デスクトップ合成等が RTX 4060 の VRAM を約 `1,137〜1,236 MiB` 占有し、先行 8GB 向け GGUF（`7.49 GiB`）は全層 GPU ロード時に OOM となりました。
   - KDE Wayland のプライマリ描画を内蔵 Intel iGPU へ分離（Reverse PRIME、外部モニター出力維持）することで、RTX 4060 のアイドル VRAM を **`1,137 MiB → 109 MiB`（約 1.03 GiB 解放）** に削減し、16K コンテキスト常用構成で **`8.33 → 12.53 tok/s`（+50%）**、全 52 層 GPU 載せ（`off0`）で **`17.02〜17.11 tok/s`（`pp512 = 550.71 tok/s`）** に到達しました（当該 Bazzite / Dell G15 5530 構成での実測値）。

2. **ハイブリッド退避・CPU 側精度の飽和・KV `q8_0` と退避位置の検証（Phase 3〜5, 9）**
   - 13 層の Global Attention（NoPE, `il % 4 == 3`）をすべて GPU に残し、中盤 SWA 層の `Q4_K` FFN と `token_embd` のみを `-ot` でシステム RAM へ退避する構成を設計しました（i9-13900HX では `-t 16` が最適）。`off4` で前方（`blk.8,9,10,12`）や後方（`blk.36,37,38,40`）の `IQ2_XXS` FFN を退避すると計算バッファ確保時に起動時 OOM となるため、**容量の大きい中盤 `Q4_K` FFN（`blk.24,25,26,28`、`pp512 = 393.35±7.52 / tg128 = 12.62±0.07 tok/s`）を退避する現行配置が構造的に必須**であることを確認しました。
   - 退避 8 層を `Q8_0` まで引き上げた上限テスト（10.42 GB）では、`Q4_K`（`C-Q4KJA`）に対する選抜 KLD 改善が `-0.0044` に留まる一方、速度が `-33%`（`9.13 → 6.12 tok/s`）低下したため、**CPU 退避層の精度は `Q4_K` でほぼ飽和し、残差の主因は GPU 側 2-bit 層にある**ことを特定しました。
   - **KV キャッシュ `f16` vs `q8_0` 比較（凍結 32×512 tok）**: `C-Q4KJA` における `KV q8_0` 化の影響は Mean PPL `2.5434 → 2.5497`（`+0.25%`）、Mean KLD `0.3107 → 0.3130`（`+0.0024` / `+0.77%`）、Top-1 `83.51% → 83.58%` と軽微であり、16K コンテキストを 8GB VRAM 内に収めるトレードオフとして妥当であることを確認しました（※`c512` チャンク内注意での測定）。

3. **`+0 byte` 事後スケール最適化（`SBSB-v2`）の有意改善・成分分離アブレーション・タスク退行の分離判断（Phase 6）**
   - `noMasGPUs` 氏の Super-Block Scale Baking（SBSB）を Linux に移植し、**65 カテゴリ射影 Forward-KL（65-bin projected Forward-KL：Top-64 + 残余確率バケット）**・層化ホールドアウト検証（`32×512 = 16,384 tok`）・`rank=2` 正則化を導入して 313 本の F32 RMSNorm と 312 本の量子化行列スケール（`IQ2_XXS`: 265, `Q4_K`: 24, `IQ3_XXS`: 15, `IQ2_XS`: 8）を最適化しました。
   - **成分分離アブレーション（`norms_only` vs `both`、同一層化ホールドアウト `32×512 = 16,384 tok`）**: F32 RMSNorm 313 本のみの調整（`norms_only`）でも 65 枠 `tail_KL` は `0.5101 → 0.3767`（`-26.1%`、総改善量の **68.9%**、`val PPL 8.7039 → 7.7455`、`top1 75.10% → 78.68%`）まで改善しますが、**312 行列の Super-Block Scale Baking を併用（`both`）することでさらに `tail_KL 0.3767 → 0.3164`（追加 `-0.0603`、総改善量の残り **31.1%** を上乗せ、`val PPL 7.7455 → 7.3083`、`top1 78.68% → 80.69%`、Stage 1→2 FP16 焼き込みドリフト `+0.00011`）を `+0 byte` で達成**できることを確認しました。
   - 独立した実機凍結テストセット（`bazzite` Stage 3、`32×512 tok`、`Q8_0` 参照モデル基準）においても、Mean KLD を **`0.3107 → 0.2615`（約 15.8% 削減、対応ありブートストラップ 95% CI `[-0.0651, -0.0346]`）**、Top-1 一致率を **`83.51% → 84.83%`（`+1.32 pt`）** へ有意改善し、ファイルサイズ増分 **`+0 byte`**・測定範囲では明確な速度低下を観測しませんでした（`off4` 16K: `12.59` vs `12.53 tok/s`、`off8` 同一条件: `tg 0.0% / pp -0.01%`）。
   - 一方、回帰タスクではツール選択（`hard5`）と低頻度製品名（`ja5`）で退行が観測されたため、事前登録基準に従い**実用既定モデルは `C-Q4KJA` を維持し、`SBSBv2-both` は教師分布近似の研究用モデルとして分離**しました。

4. **明確な否定的結果（Phase 2）**
   - **`DFlash-2` 投機的デコード**: 当該 8GB 構成ではドラフタ（888 MB）との VRAM 競合でターゲット退避が増え、受容率 `27.1%`・生成速度 **`1.85 tok/s`（単独比 `0.36x` に減速）** となり利得が得られませんでした。
   - **`IQ1_S / IQ1_M` FFN（1-bit 台）**: `batch > 8` 時に逆量子化ワークスペース `+284 MiB` が発生して `ub256` で OOM となり、選抜 PPL も `10.76`（KLD `1.52`）へ崩壊しました。

5. **模擬検索・照会ツール環境での 24 問評価・`tools=[]` 対照実験・評価器自己監査（Phase 8）**
   - ローカル模擬 DB・照会ツールを接続した新規 24 問（読解要約 8・固有名詞/棄権 4・単発ツール 4・多段ツール 8）では、生ログ精査により自動採点器の同義語漏れ（`tool_multi_06` の「確認不能」表記）を訂正した結果、**`C-Q4KJA` はハーネスなし（`raw`）でも 24/24 を完了（天井効果）** しました（ハーネス適用時は平均完了時間が `29.72s → 32.78s` へ約 3 秒増加）。
   - `SBSBv2-both` は `raw` 条件で 1 問（`tool_multi_05`）において過剰検索ループによりステップ上限に達して未完了（23/24）となりましたが、状態管理を含むハーネス一式の適用条件では 24/24 を完了（平均 `29.52s`）し、多段ツール完了を支援する可能性を示唆する結果が得られました（※1 問差のため統計的有意差を主張するものではなく、また実 Web 検索環境の性能を直接保証するものではありません）。
   - **補足対照実験（`tools=[]` ツール無効化・`fact_01〜04`）**: ツールでしか取得できない事実照会 3 問（`fact_02〜04`）と架空製品 1 問（`fact_01`）からツール定義を外した対照実験では、両モデル合計で **正答 `6/6 → 0/6`、数値・仕様の捏造（幻覚）`0/6`、棄権への切り替え `6/6`** となり、ツール接続時の正答が内部知識の暗記ではなくツール照会によるものであることを裏付けました（ただし `raw` DRY 無効条件のため、`SBSBv2` の `fact_03` は「社内資料を検索しています」で途中終了、`C-Q4KJA` の `fact_02` は棄権成立後に末尾反復（`81.93s`）と和暦・西暦換算誤りが発生する劣化も併せて記録しています）。
   - **同一実機での Sparse MoE 対照群（`Qwen3-30B-A3B-Instruct-2507 Q4_K_M`、`17.28 GiB`）との公平比較**: 同一ハード・`c16384`・`KV q8_0` 環境で `--n-cpu-moe 33`（後段 15 層 Expert GPU、空き VRAM `463〜477 MiB`、`pp512 = 290.35 / tg128 = 12.14±0.25 tok/s`）を構成し、同じ 24 問 `raw` 条件で比較しました。v1 自動採点では `C-Q4KJA_raw 23/24` 対 `Qwen3-30B-A3B_raw 19/24` でしたが、**両モデルに同一基準の人手生ログ監査を適用した結果、`Qwen3-30B-A3B` の失点 5 問中 3 問（`tool_multi_06`「確認不能」、`read_08`「記述は一切ありません」、`fact_01`「登録されていません」）も v1 辞書漏れによる偽陰性であり、実質スコアは `C-Q4KJA_raw 24/24` 対 `Qwen3-30B-A3B_raw 22/24`（事実捏造はいずれも `0` 件）** でした。`Qwen3-30B-A3B` は非思考応答のため平均完了秒が `22.63s`（対 `29.72s`、`-24%`）と速い一方、除外製品名の不記載制約違反（`read_05`）と単発長文クエリ空振り後の早期探索打ち切り（`fact_03`）で 2 問を取りこぼし、さらにファイルサイズ `17.28 GiB`（ページキャッシュ込み RAM 約 `27.5 GiB` 使用）を要するのに対し、**`C-Q4KJA` は半分の `8.21 GiB`（モデル容量は 8.21 GiB だが、実測環境は 31 GiB RAM であり 16GB RAM 機での動作は未検証・要実測）で `pp512`・`tg128` 実測速度と 24 問完遂率の両面で対等に渡り合える**ことを実証しました。

## Model Lineup & Effective Bits-Per-Weight / 配布モデルと実効 bpw 内訳

※すべての KLD / Top-1 指標は **BF16 ではなく `unsloth Q8_0`（29.61 GB）参照モデルに対する忠実度** です。

| モデル名 | ファイルサイズ (Bytes) | 実効 bpw (対 ~27.86B LM) | 推奨プロファイル (iGPU 分離後) | server `tg` / bench `pp512` | ピーク空き VRAM | 凍結32チャンク PPL / Mean KLD / Top-1 | 用途・位置づけ |
|---|---:|---:|---|---|---:|---|---|
| **`C-Q4KJA`** (Default) | `8,820,776,832` (8.21 GiB) | **2.53 bpw** | `off4` + KV `q8_0` + `c16384` | **12.53** / 378.25 tok/s | **約 317 MiB** | `2.543` / `0.3107` / `83.51%` | **標準推奨**（読解・対話・ツール実行のバランス最良） |
| **`SBSBv2-both`** (Research) | `8,820,776,832` (8.21 GiB) | **2.53 bpw** (+0 B) | `off4` + KV `q8_0` + `c16384` | **12.59** / 413.35* tok/s | **約 317 MiB** | **`2.462` / `0.2615` / `84.83%`** | **分布忠実度最良**（`Q8_0` 近似研究用・`raw` 多段ツール時はハーネス推奨） |
| **`D-FULLGPU-JA`** (Fast, *HF 後日追加予定*) | `7,848,894,336` (7.31 GiB) | **2.25 bpw** | `off0` (全52層GPU) + `c16384` | **17.02** (8K: **17.11**) / **550.71** | **約 441 MiB** | `2.750` / `0.4003` / `80.88%` | **速度特化**（短文応答・軽量補助用。KLD 劣化と `ja6`/`hard5` 退行あり） |

*\*SBSBv2-both の bench pp512 は off3/c8k 測定値。off8 同一条件比較での C-Q4KJA との速度差は tg 0.0% / pp -0.01%。*

### Tensor Quantization Breakdown / テンソル別の量子化配分

- **共通基盤（GPU 常駐）**:
  - `output.weight`: `IQ3_S`（約 577.9 MB）
  - 全 52 層 Attention（`attn_q`, `attn_k`, `attn_v`, `attn_gate`, `attn_output`）: Global 13 層（`blk.3,7,...,51`）を含め GPU 常駐（`IQ2_XS` / `IQ3_XXS` / `Q4_K` 等）
  - 全 313 本の RMSNorm（`attn_norm`, `post_attention_norm`, `attn_q_norm`, `attn_k_norm`, `ffn_norm`, `post_ffw_norm`, `output_norm`）: `F32`
  - 非退避 44 層 FFN（`ffn_gate`, `ffn_up`, `ffn_down`, `19968 × 6656`）: `IQ2_XXS`（2.0625 bpw、`98.0 MiB/層`）
- **`token_embd.weight`**: `-ot "token_embd\.weight=CPU"` によりシステム RAM 常駐
- **中盤 SWA 8 層 FFN（`blk.20,21,22,24,25,26,28,29`、計 24 行列 = 12,460,032 super-blocks）の差分**:
  - `D-FULLGPU-JA`: 全 24 行列 `IQ2_XXS`（66 B/block = `822,362,112 B`）→ `off0` で全 52 層 GPU 常駐
  - `C-Q4KJA` / `SBSBv2-both`: 全 24 行列 `Q4_K`（144 B/block = `1,794,244,608 B`、`D-FULLGPU-JA` 比きっちり `+971,882,496 B`）→ `off4` ではうち 4 層（`blk.24,25,26,28`）のみ CPU 退避、残り 48 層 GPU 常駐

### SBSB-v2 Component Ablation (`norms_only` vs `both`, Stratified Holdout `32 × 512 = 16,384` tok)

| 条件 | 最適化対象 | 65-bin `tail_KL` | ベース比 `ΔKL` | 総改善への寄与 | Holdout `PPL` | Top-1 一致率 | Stage 1→2 焼き込みドリフト |
|---|---|---:|---:|---:|---:|---:|---:|
| **Stage 0 (`C-Q4KJA` PTQ)** | なし（蒸留前ベース） | `0.5101` | — | — | `8.7039` | `75.10%` | — |
| **`SBSBv2-norms_only`** | F32 RMSNorm 313 本のみ | `0.3767` | `-0.1333` (`-26.1%`) | **68.9%** | `7.7455` (`-0.96`) | `78.68%` (`+3.58 pt`) | `+0.00000` |
| **`SBSBv2-both`** | RMSNorm 313 本 + 量子化 312 行列 FP16 スケール | **`0.3164`** | **`-0.1936` (`-38.0%`)** | **100.0%** (SBSB 上乗せ **+31.1%**) | **`7.3083` (`-1.40`)** | **`80.69%` (`+5.60 pt`)** | `+0.00011` |

*※同一スケジュール（28 steps / `--eval-every 4`）で比較。`scales_only` 単体条件は計算枠の都合で未実施（今後 Drive 上の教師 Top-64 キャッシュから追加検証可能）。*

## Repository Structure / ディレクトリ構成（v1 実測記録と v2 実装の分離）

```text
Muse-Glimmer-1.5-30B-8GB-Research/
├── README.md                        # 本ドキュメント（研究全体サマリ）
├── LICENSE                          # Apache-2.0 License & Attribution Notice
├── HF_MODEL_CARD_README.md          # Hugging Face モデル配布用 README (YAML frontmatter 付)
├── X_POST_DRAFTS.md                 # X (Twitter) 公開スレッド案（日本語・英語）
├── assets/
│   └── glimmer_8gb_pareto_frontier.png
├── sbsb_v2/                         # Linux 移植・65-bin 射影 Forward-KL 版 SBSB-v2 実装
│   ├── build_bridge.sh
│   ├── ggml_deq_omp.cpp
│   ├── gguf_surgeon.py
│   ├── sbsb_bake.py
│   └── train_sbsb_v2_linux.py
├── phase8/
│   ├── experiment_v1/               # 実際に 96 試行で使用した v1 コードと匿名化済み生ログ配置先
│   │   ├── README_EXPERIMENT_V1.md
│   │   └── ... (sanitize_public_logs.py で muse-memory/glimmer-phase8 からコピー)
│   └── harness_v2/                  # コード監査 10 項目＋「確認不能」辞書修正済みの推奨実装 (12/12 PASS)
│       ├── glimmer_safe_harness.py
│       ├── phase8_blind24_tasks.json
│       ├── run_phase8_blind24.py
│       ├── run_all_bazzite.sh
│       ├── test_safe_harness.py
│       └── CHANGELOG_AUDIT_FIXES.md
└── scripts/
    └── sanitize_public_logs.py      # 生ログ内のローカルユーザー名パス等を匿名化してコピーするスクリプト
```

## Reproducible Launch Commands / 推奨起動コマンド (`llama.cpp b13559+`)

### 1. 標準推奨：`C-Q4KJA`（`off4` / 16K context / KV `q8_0` / `~12.5 tok/s`）
```bash
llama-server \
  -m candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB.gguf \
  -ngl 99 \
  -ot 'token_embd\.weight=CPU,blk\.(24|25|26|28)\.ffn_(gate|up|down)\.weight=CPU' \
  -t 16 -tb 16 -fa on -b 256 -ub 256 \
  -ctk q8_0 -ctv q8_0 -c 16384 -np 1 --fit off --jinja
```
- **KDE が NVIDIA dGPU 側で約 1.1 GiB 消費している環境**（iGPU 未分離）では、`-ot` の退避層を `blk\.(20|21|22|24|25|26|28|29|30)`（`off9`）に増やすことで 16K コンテキストのまま空き VRAM 320 MiB 以上（約 `8.3 tok/s`）で安定動作します。
- 長文創作時のみリクエスト側で `dry_multiplier: 0.8, dry_base: 1.75, dry_allowed_length: 2, dry_penalty_last_n: 1024` を有効化することを推奨します（通常対話・ツール利用時は OFF、既定 `reasoning_effort: "low"` 推奨）。
- クライアント実装時は、内部思考によるトークン枠枯渇で本文が空になった応答を次ターンの会話履歴に残さないでください（`phase8/harness_v2/glimmer_safe_harness.py` 参照）。

### 2. Full-GPU 速度特化：`D-FULLGPU-JA`（`off0` / 16K context / `~17.0 tok/s`）
```bash
llama-server \
  -m candidateD-FULLGPU-JA-Muse-Glimmer-1.5-30B-8GB.gguf \
  -ngl 99 -ot 'token_embd\.weight=CPU' \
  -t 16 -tb 16 -fa on -b 256 -ub 256 \
  -ctk q8_0 -ctv q8_0 -c 16384 -np 1 --fit off --jinja
```

## Checksums (SHA-256)

- `candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB-SBSBv2-both.gguf` (`8,820,776,832 B`):
  `78bcde0657424484fb3fbc31248df19987c05c877add0d08d26109a951d1bd0a`
- `candidateD-FULLGPU-JA-Muse-Glimmer-1.5-30B-8GB.gguf` (`7,848,894,336 B`):
  `cbc42fdcf0089e791ff570387130626267e009e1063e26bd775feb9dec846046`
- `phase5-frozen-test.txt` (`32 × 512 tok` frozen evaluation set):
  `1afa25e8...79092` (full hash recorded in `bazzite` logs; document-disjoint from 12-chunk selection set)
- `candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB.gguf` (`8,820,776,832 B`):
  `2cae7294f2cc97708f58173d6209dd10c55c57eb75b6e9059737388b168fb4bb`

## Credits & License

- **Base Model**: [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) by Meta Superintelligence Labs, licensed under **Apache-2.0**.
- **Reference Q8_0 & GGUF Tooling**: `ggml-org/llama.cpp` (`b13559`), `unsloth/Muse-Glimmer-1.5-30B-GGUF`, and `bartowski/Muse-Glimmer-1.5-30B-GGUF` (667-chunk base `imatrix` merged with our 200-chunk Japanese/tool calibration `imatrix`).
- **SBSB Concept & Prior 8GB Work**: Inspired by [`noMasGPUs/Muse-Glimmer-1.5-30B-CoffeyRoast-Ristretto-8GB-GGUF`](https://huggingface.co/noMasGPUs/Muse-Glimmer-1.5-30B-CoffeyRoast-Ristretto-8GB-GGUF); ported to Linux with 65-bin projected Forward-KL, `Q4_0` support, stratified document-end holdout validation, and 3-stage bake verification.


## 量子化レシピ（BF16 からの再構築）
- [`recipes/reproduce_quantize.md`](recipes/reproduce_quantize.md) および `recipes/*.txt`（416 行テンソル配分）を参照してください。
