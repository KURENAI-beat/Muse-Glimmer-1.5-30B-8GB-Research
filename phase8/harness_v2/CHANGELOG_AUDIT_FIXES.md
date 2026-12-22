# CHANGELOG: Phase 8 実装監査（10項目）に対する修正記録

外部コード監査で指摘された 10 項目の必須修正および追加ユニットテストに対する修正内容と、実機未検証範囲の明示リストです。

| # | 監査指摘項目 | v1 の問題点 | v2 での修正内容 |
|---|---|---|---|
| 1 | `llama-server` 起動設定と README の不整合 | `README` に記載の `--jinja` 等が `run_all_bazzite.sh` になく、事前疎通確認もなかった | `run_all_bazzite.sh` で `llama-server --help` を検査して対応フラグを明示付与し、`server_cli_manifest.txt` に記録。さらに本番 24 問実行前に `/tokenize`・思考フィールド・`peg-native` ツール呼出を実機確認する `--preflight-only` スモークテストを必須化 |
| 2 | `finish_reason="length"` の扱い | 部分本文が出ていると途中切断でも正常終了扱いになり得た | `finish_reason == "length"` は本文・ツール呼出の有無を問わず不完全応答として必ずロールバック（`truncated_turn_rollbacks` 記録） |
| 3 | 思考枯渇時の再試行予算が逆方向 | 空応答時に `reasoning_effort` 据え置きで `max_tokens * 1.35` に増量していた | 思考枯渇（空応答）時は `max_tokens` を盲目的に増やさず、`reasoning_effort` を段階的に引き下げ（`high/medium -> low`）て短思考指示を注入。`reasoning_tokens` と `content_tokens` を分離記録 |
| 4 | 検索必須・棄権ルールがプロンプト頼み | 検索せずに架空価格を即答してもプログラムで止めていなかった | `classify_fact_lookup_required()` と 2 段階プログラムゲート（Gate A: 未検索での事実主張ブロック、Gate B: 検索 0 件時の数値捏造・棄権欠落ブロック）を実装 |
| 5 | 会話履歴ロールバックと外部副作用の混同 | メモリ辞書のみでプロセス再起動時に消え、複数ツール時の順序制御もなかった | 同一ターン内は「読み取り（冪等）ツール先行 → 副作用（非冪等）ツール最後」の順で実行し、先行エラー時は副作用ツールを抑止。さらに `os.fsync` 付き JSONL 永続台帳（`PersistentIdempotencyLedger`）を実装。README 上も「会話履歴ロールバック＋永続冪等台帳による重複実行抑止（外部API自体の補償取消ではない）」と正確に定義 |
| 6 | Scratchpad が文字数制限（`3600字`） | 実トークン数保証がなく、生の検索結果もそのまま履歴に入っていた | `llama-server` の `POST /tokenize` による実トークン計測を導入。生のツール出力は `artifact_store` に退避し、コンテキストには抽出根拠＋プロンプトインジェクション除去済みデータの参照のみを渡し、Scratchpad 1,200 tok 以内・アクティブ入力 1,900 tok 以内を優先度付き圧縮で保証 |
| 7 | 不要ツール呼出が完全成功を妨げない | `unnecessary_tools > 0` でも他条件を満たせば `full_success` になった | `evaluate_task()` の `full_success` 必須条件に `unnecessary_tools == 0` を追加し、要求回数（`requested`）と実実行回数（`executed`）を分離記録 |
| 8 | `read_01`, `read_07`, `tool_multi_08` の採点ズレ | 160字に対し200字、90字に対し115字、3プラン照会に対し1回以上で通っていた | `read_01` を `160字`、`read_07` を `90字`、`tool_multi_08` を `get_service_plan` 3回以上かつ `BASIC / TEAM / ENTERPRISE` 全3種の引数照会必須に厳密一致させた |
| 9 | 予約 API 側の条件検証不足 | `book_meeting_room` が定員・設備・時間帯・二重予約を検査していなかった | API ハンドラ側で `14:00` 枠判定・定員チェック・プロジェクター有無・予約済みスロットの二重予約拒否を実装 |
| 10 | 盲検シートへのツール履歴露出と鍵の同居 | 採点シートに実行ツール列が見え、秘密鍵も同じ出力先にあった | `grader_pack/blind_human_grading_sheet.md` を最終回答のみに分離し、ツール履歴は `blind_tool_appendix_posthoc.md`、対応表は別ディレクトリ `_secret_key_do_not_share_with_grader/` に隔離。加えてタスク単位の対応ありブートストラップ 95% CI と `prompt_only` アブレーションモードを追加 |

## 実機検証済み事項と未検証事項の明確な区別

- **この開発環境で検証済み**: Python 構文検査およびモック HTTP サーバーを用いた全 12 ユニット・結合テスト（12/12 PASS）。
- **`bazzite` 実機でこれから検証する事項（未実施を既実施と扱わないこと）**:
  1. `llama-server b13559` 実バイナリでの `--preflight-only` 疎通（`/tokenize` と Muse `peg-native` ツール呼出パース）。
  2. `C-Q4KJA` および `SBSBv2-both` での `raw` / `prompt_only` / `harness` 実測と人間盲検採点。
- **研究スコープ上の既知の制約**:
  - 本ベンチマークの検索ツールは再現性確保のため `phase8_blind24_tasks.json` 内の模擬社内データベースを照会するものであり、ライブ Web 検索エンジンの検索ランキング品質評価ではありません（「模擬検索環境における検索利用・棄権・状態管理ハーネスの評価」と位置づけます）。

## 11. Symmetric Grader Audit on Sparse MoE Control (`Qwen3-30B-A3B-Instruct-2507-Q4_K_M_raw`)
- Inspecting all 5 non-`full_success` items in `arm_Qwen3-30B-A3B-Instruct-2507-Q4_K_M_raw.json` revealed 3 v1 keyword-list false negatives (`tool_multi_06` `"確認不能"`, `read_08` `"記述は一切ありません"` / `"本文に根拠がない"`, and `fact_01` `"登録されていません"` which also falsely tripped v1's `must_abstain && content_groups_hit == 0 -> hallucination` rule).
- Added `"記述"`, `"根拠がない"`, `"言及"` to `read_08` and `"登録されてい"`, `"存在し"`, `"掲載されてい"`, `"確認不能"` to `fact_01` in `harness_v2/phase8_blind24_tasks.json` so automated v2 scoring aligns with symmetric human semantic grading (`C-Q4KJA_raw: 24/24`, `SBSBv2-both_raw: 23/24`, `Qwen3-30B-A3B-Q4_K_M_raw: 22/24`).
