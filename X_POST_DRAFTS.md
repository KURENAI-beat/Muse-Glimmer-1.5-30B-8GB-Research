# X (Twitter) 投稿案（画像 `glimmer_8gb_pareto_frontier.png` 添付用）

## パターンA：日本語スレッド（3連投・エンジニア／ローカルLLM界隈向け・誇張なしの実測重視）

### 1投稿目（画像 `glimmer_8gb_pareto_frontier.png` を添付）
公開されたばかりの Dense 30B「Meta Muse Glimmer 1.5 30B」(BF16 55.7GB) を、普段使いの 8GB VRAM ノートPC (RTX 4060 Laptop + 31GB RAM / Linux KDE外部モニター常駐) でどこまで実用化できるか徹底検証しました。

・KDE描画のIntel iGPU分離で約1GB VRAM解放 (アイドル1,137→109MiB)
・全52層GPU載せ(off0): 17.1 tok/s (pp512: 550.7)
・実用標準16K(off4, Q4_K退避+日本語imatrix): 12.5 tok/s・空き317MiB
・+0バイト事後スケール焼き込み(SBSB-v2): 明確な速度低下なし(12.59 vs 12.53 tok/s)で凍結KLD 0.3107→0.2615 (-15.8%)

GGUF・再現コード・否定的結果も全て公開しました🧵↓

### 2投稿目（技術ディテール・アブレーション・否定的結果の共有）
面白かった知見と「ダメだった結果」のまとめ：

1. 65枠射影Forward-KLでの3条件段階アブレーション（scales_only未完）では、F32 RMSNorm調整が改善の68.9%を担い、312行列のFP16ブロックヘッダ焼き込み(SBSB)追加で+0バイトのまま残り31.1% (tail_KL 0.3767→0.3164, Top-1 +2.01pt) を上乗せ
2. 退避8層をQ8_0にしてもKLD改善は-0.004のみで速度-33% → CPU退避層はQ4_Kで飽和、KV q8_0化のKLD劣化も+0.0024 (+0.8%) のみ
3. DFlash-2投機的デコードは8GBではVRAM競合で0.36倍へ減速、IQ1系FFNはPPL 10.76に崩壊＋逆量子化バッファ+284MiBでOOM
4. 思考枯渇で空になった応答を履歴に残すと2ターン目が反復崩壊する（履歴ロールバック必須）

### 3投稿目（KLD改善と実タスクの乖離・MoE比較・リンク）
SBSB-v2 は凍結テストセット(16,384 tok)で95%CI有意にKLD・PPL・Top-1を改善した一方、素の多段ツール課題では1問だけ過剰検索退行が出たため、標準推奨は安定の C-Q4KJA (8.21GiB)、分布近似研究用に SBSBv2、速度特化に D-FULLGPU-JA と役割を分けています。

同一実機での Qwen3-30B-A3B (Q4_K_M, 17.28GiB) との模擬ツール24問対称監査でも、半分のモデルサイズ（8.21 GiB vs 17.28 GiB）で 24/24 vs 22/24・tg128速度も同等以上(12.6 vs 12.1 tok/s)、tools=[]対照実験でも数値捏造0/8で棄権に切り替わることを確認済みです。

GitHub: https://github.com/KURENAI-beat/Muse-Glimmer-1.5-30B-8GB-Research
Hugging Face: https://huggingface.co/kuxxnai/Muse-Glimmer-1.5-30B-8GB-JA-GGUF

## パターンB：英語単発ポスト（海外 `llama.cpp` / LocalLLaMA コミュニティ向け・画像添付）

Benchmarked & optimized Meta's dense 30B **Muse Glimmer 1.5 30B** (55.7 GB BF16) on a real **8 GB VRAM Linux laptop** (RTX 4060 Laptop + 31 GiB DDR5, KDE Wayland + external HDMI active, `llama.cpp b13559`):

- **Display separation (KDE -> Intel iGPU)** freed ~1.03 GiB VRAM (`1,137 -> 109 MiB` idle), unlocking **17.1 tok/s** (`pp512: 550.7`) at 52/52 Full-GPU (`off0`) and **12.5 tok/s** at 16K context (`off4`, >315 MiB free VRAM, `KV q8_0` KLD cost only `+0.0024`).
- **+0-byte 65-bin projected Forward-KL Scale Baking (`SBSB-v2`)** cut unseen 16K-token `Q8_0`-reference KLD by **15.8%** (`0.3107 -> 0.2615`, 95% CI `[-0.0651, -0.0346]`) with **no measurable slowdown** (`12.59` vs `12.53 tok/s`); 3-condition partial ablation (`scales_only` not yet run) shows F32 RMSNorms drive `68.9%` of holdout KL gain while adding 312-matrix FP16 super-block scale baking yields the remaining **`31.1%` (`+2.01 pt` Top-1)** at `+0` bytes.
- Full negative results (`DFlash-2` `0.36x`, `IQ1` `+284 MiB` workspace OOM, KLD-vs-tool divergence) + symmetric 24-task comparison vs `Qwen3-30B-A3B Q4_K_M` (`8.21 GiB` vs `17.28 GiB`).

Code, logs & GGUFs (Apache-2.0):
GitHub: https://github.com/KURENAI-beat/Muse-Glimmer-1.5-30B-8GB-Research
HF: https://huggingface.co/kuxxnai/Muse-Glimmer-1.5-30B-8GB-JA-GGUF
