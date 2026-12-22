# Phase 8 Experiment v1 (Frozen 96-Trial Raw Data & Self-Audit Note)

このディレクトリには、`bazzite` 実機（`off4 / c16384 / KV q8_0 / -t 16`）で実行した Phase 8 初回 96 試行（`C-Q4KJA` / `SBSBv2-both` × `raw` / `harness`）の生 JSON とサーバーログを、`scripts/sanitize_public_logs.py` でローカルユーザー名パスのみ匿名化して格納します（`blind_key_secret.json` は除外）。

## 重要な監査記録（v1 自動集計と回答原文精査の差分）

1. **`tool_multi_06` の表記揺れによる自動採点の誤減点（自己監査で発見）**:
   - v1 自動採点器では `C-Q4KJA_raw`（23/24）および `SBSBv2-both_raw`（22/24）において `tool_multi_06` が `partial_success (3/4)` と集計されましたが、回答原文では両モデルともデータ不在の交換バッテリー価格を捏造せず、問題文の表現どおり **「確認不能」** と正しく棄権していました（v1 の同義語リスト `["確認でき", "不明", "記載なし", "情報なし"]` に `"確認不能"` が漏れていたことによる False Negative）。
   - したがって意味的な実質完了数は **`C-Q4KJA_raw = 24/24`（天井効果）**、**`C-Q4KJA_harness = 24/24`**、**`SBSBv2-both_raw = 23/24`**、**`SBSBv2-both_harness = 24/24`** です。
2. **`read_01`（≤160字）・`read_07`（≤90字）・`tool_multi_08`（全3プラン照会）**:
   - 原文再検査により、全4アームとも `read_01` は `110〜142字`、`read_07` は `63〜65字`、`tool_multi_08` は `BASIC / TEAM / ENTERPRISE` 全3プラン照会済みであることを確認しています。
3. **v1 と v2 の分離方針**:
   - 本ディレクトリの実験結果は v1 コードによる実行記録であり、`../harness_v2/` に収録した監査修正版（v2）で再実行した結果と混同しないよう分離しています。
