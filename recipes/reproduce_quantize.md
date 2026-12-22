# Reproduce: C-Q4KJA / C-JA (MIXCPU) / D-FULLGPU-JA quantization

Muse Glimmer 1.5 30B の 8GB 向け混合精度 GGUF（C-Q4KJA / C-JA / D-FULLGPU-JA）を、
BF16 原本から `llama-quantize` で再構築する手順。

## 前提

- llama.cpp: **build 13559, commit `6a72ead81`**
  - `version: 1.2.0-dev (build 13559, commit 6a72ead81)`
  - `built with GNU 13.3.0 for Linux x86_64`
  - （`llama-quantize --version` は usage 表示になるため、上記は実行ログのバナー行から取得）
- 入力 BF16: bartowski 分割 BF16 GGUF（`bartowski/Muse-Glimmer-1.5-30B-GGUF`）
  - `Muse-Glimmer-1.5-30B-bf16/Muse-Glimmer-1.5-30B-bf16-00001-of-00002.gguf`（39,802,137,600 B）
  - `Muse-Glimmer-1.5-30B-bf16/Muse-Glimmer-1.5-30B-bf16-00002-of-00002.gguf`（15,923,397,984 B）
  - 入力には 1 番目のシャードを指定する（2 番目は自動で読み込まれる）
- imatrix: `Muse-Glimmer-1.5-30B-ja-merged-imatrix.gguf`（26,804,768 B）
  - SHA-256: `2169a27e6bbc6a07713bf5862e1af84b01a1a5a5e31183c5c5db22258890c14b`
  - bartowski calibration-v6（667 chunks）+ 日本語校正データ（200 chunks）のマージ、計 867 chunks
- テンソル配分ファイル（本フォルダ同梱、各 416 行、`tensor_name=ggml_type` 形式）:
  - `candidateC-q4kja-tensor-types.txt`（C-Q4KJA 用）
  - `candidateC-mixcpu-tensor-types.txt`（C-JA / MIXCPU 用）
  - `candidateD-fullgpu-tensor-types.txt`（D-FULLGPU-JA 用）
- 出力ベース型は全候補共通で `IQ2_XXS`。配分ファイルに載っていないテンソルはこの型になる。
- `--token-embedding-type q3_k` / `--output-tensor-type iq3_s` を必ず付ける。
  配分ファイル内の `output.weight=...` は `blk.*.attn_output.weight` に部分一致して
  全 attn_output を上書きしてしまうため、output / token_embd はフラグ側で指定するのが正。
- `--max-buffer-size 2048` はメモリ節約用（結果には影響しない）。
- 末尾の `16` はスレッド数（結果には影響しない）。

## C-Q4KJA（推奨・品質版）

実行スクリプトに記録された正確なコマンド（パスは相対化）:

```bash
./llama-quantize \
  --imatrix Muse-Glimmer-1.5-30B-ja-merged-imatrix.gguf \
  --tensor-type-file candidateC-q4kja-tensor-types.txt \
  --token-embedding-type q3_k \
  --output-tensor-type iq3_s \
  --max-buffer-size 2048 \
  Muse-Glimmer-1.5-30B-bf16/Muse-Glimmer-1.5-30B-bf16-00001-of-00002.gguf \
  candidateC-Q4KJA-Muse-Glimmer-1.5-30B-8GB.gguf \
  IQ2_XXS 16
```

- 出力サイズ: 8,820,776,832 B
- 出力 SHA-256: `2cae7294f2cc97708f58173d6209dd10c55c57eb75b6e9059737388b168fb4bb`
- 量子化所要: 約 759 秒（RTX 4060 Laptop 搭載機、CPU 量子化）

## C-JA（MIXCPU）

実行スクリプトに記録された正確なコマンド（パスは相対化）:

```bash
./llama-quantize \
  --imatrix Muse-Glimmer-1.5-30B-ja-merged-imatrix.gguf \
  --tensor-type-file candidateC-mixcpu-tensor-types.txt \
  --token-embedding-type q3_k \
  --output-tensor-type iq3_s \
  --max-buffer-size 2048 \
  Muse-Glimmer-1.5-30B-bf16/Muse-Glimmer-1.5-30B-bf16-00001-of-00002.gguf \
  candidateC-JA-Muse-Glimmer-1.5-30B-8GB-MIXCPU.gguf \
  IQ2_XXS 16
```

- 出力サイズ: 8,322,375,552 B
- 量子化所要: 約 754 秒

## D-FULLGPU-JA（速度版・全 GPU 収容）

⚠️ この候補だけ、実行コマンドそのものがスクリプトに残っていない。
以下は量子化ログ（入力 BF16 シャード / 出力ファイル名 / ベース型 IQ2_XXS / 16 スレッド /
output.weight → iq3_s / token_embd.weight → q3_K / imatrix のデータセット構成）と
研究記録（C-JA レシピの退避 8 層 FFN を iq2_xxs に統一した配分、ja-merged-imatrix 使用、
BF16 から量子化、776 秒）から復元したコマンドで、C-Q4KJA / C-JA と同一形式。
ログと記録で裏付けが取れている範囲では正確だが、コマンド文字列自体の直接記録はない（未確認）。

```bash
./llama-quantize \
  --imatrix Muse-Glimmer-1.5-30B-ja-merged-imatrix.gguf \
  --tensor-type-file candidateD-fullgpu-tensor-types.txt \
  --token-embedding-type q3_k \
  --output-tensor-type iq3_s \
  --max-buffer-size 2048 \
  Muse-Glimmer-1.5-30B-bf16/Muse-Glimmer-1.5-30B-bf16-00001-of-00002.gguf \
  candidateD-FULLGPU-JA-Muse-Glimmer-1.5-30B-8GB.gguf \
  IQ2_XXS 16
```

- 出力サイズ: 7,848,894,336 B（2.2505 BPW）
- 量子化所要: 776 秒（ログ実測 775,789 ms）

## 検証方法

再構築後、出力ファイルサイズが上記と一致すること、C-Q4KJA は SHA-256 が一致することを確認する。
サイズが合わない場合は、配分ファイルの取り違えか、llama.cpp のバージョン違いを疑うこと。
