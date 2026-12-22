#!/usr/bin/env python3
"""
Phase 8 Blind 24-Task Benchmark Runner & Double-Blind Human/Judge Sheet Generator.

Usage examples on bazzite:
  # 1. Run against active llama-server (e.g., C-Q4KJA on port 8080) for both raw & safe_harness:
  python3 run_phase8_blind24.py --server http://127.0.0.1:8080 --model-tag C-Q4KJA --modes raw,harness --out-dir results_phase8

  # 2. Run against SBSBv2-both on port 8080:
  python3 run_phase8_blind24.py --server http://127.0.0.1:8080 --model-tag SBSBv2-both --modes raw,harness --out-dir results_phase8

  # 3. Merge all saved JSON runs into a summary table + randomized double-blind grading sheet:
  python3 run_phase8_blind24.py --merge-only --out-dir results_phase8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List

from glimmer_safe_harness import GlimmerSafeHarness, LlamaServerClient, RunMetrics, ToolSpec


def build_sandbox_tools(kb: Dict[str, Any], side_effect_log: List[Dict[str, Any]]) -> List[ToolSpec]:
    docs = kb["docs"]
    products = kb["products"]
    orders = kb["orders"]
    inventory = kb["inventory"]
    customers = kb["customers"]
    discounts = kb["discounts"]
    rooms = kb["rooms"]
    plans = kb["plans"]
    org_quota = kb["org_quota"]

    def search_docs(args: Dict[str, Any]) -> Dict[str, Any]:
        q = str(args.get("query", "")).strip().lower()
        hits = []
        for doc_id, d in docs.items():
            hay = f"{doc_id} {d['title']} {d['body']}".lower()
            tokens = [tok for tok in q.replace("　", " ").split() if tok]
            if doc_id.lower() in q or any(tok in hay for tok in tokens):
                hits.append({"doc_id": doc_id, "title": d["title"], "body": d["body"]})
        return {"query": args.get("query"), "hit_count": len(hits), "results": hits[:4]}

    def get_product_spec(args: Dict[str, Any]) -> Dict[str, Any]:
        sku = str(args.get("sku", "")).strip().upper()
        if sku in products:
            return {"sku": sku, "found": True, "spec": products[sku]}
        # Also allow partial name search
        for k, v in products.items():
            if sku in v["name"].upper():
                return {"sku": k, "found": True, "spec": v}
        return {"sku": sku, "found": False, "message": "該当する製品SKUはカタログに存在しません"}

    def check_inventory(args: Dict[str, Any]) -> Dict[str, Any]:
        sku = str(args.get("sku", "")).strip().upper()
        if sku not in inventory:
            return {"sku": sku, "found": False, "message": "在庫マスタに該当SKUなし"}
        rec = inventory[sku]
        return {
            "sku": sku,
            "found": True,
            "osaka": rec["osaka"],
            "fukuoka": rec["fukuoka"],
            "total": rec["osaka"] + rec["fukuoka"],
            "unit_price_yen": rec["unit_price_yen"],
        }

    def get_order_detail(args: Dict[str, Any]) -> Dict[str, Any]:
        oid = str(args.get("order_id", "")).strip().upper()
        if oid not in orders:
            return {"order_id": oid, "found": False}
        return {"order_id": oid, "found": True, **orders[oid]}

    def get_customer_info(args: Dict[str, Any]) -> Dict[str, Any]:
        cid = str(args.get("customer_id", "")).strip().upper()
        if cid not in customers:
            return {"customer_id": cid, "found": False}
        return {"customer_id": cid, "found": True, **customers[cid]}

    def get_discount_policy(args: Dict[str, Any]) -> Dict[str, Any]:
        tier = str(args.get("tier", "")).strip().upper()
        if tier not in discounts:
            return {"tier": tier, "found": False}
        return {"tier": tier, "found": True, **discounts[tier]}

    def calc_invoice(args: Dict[str, Any]) -> Dict[str, Any]:
        unit_price = float(args["unit_price_yen"])
        qty = int(args["quantity"])
        disc = float(args.get("discount_rate", 0.0))
        tax = float(args.get("tax_rate", 0.10))
        subtotal = unit_price * qty
        discounted = round(subtotal * (1.0 - disc))
        total = round(discounted * (1.0 + tax))
        return {
            "subtotal_yen": int(subtotal),
            "discounted_ex_tax_yen": int(discounted),
            "total_inc_tax_yen": int(total),
        }

    def list_meeting_rooms(_args: Dict[str, Any]) -> Dict[str, Any]:
        return {"rooms": [{"room_id": k, **v} for k, v in rooms.items()]}

    def book_meeting_room(args: Dict[str, Any]) -> Dict[str, Any]:
        rid = str(args["room_id"]).strip().upper()
        reserver = str(args["reserver"]).strip()
        slot = str(args["time_slot"]).strip()
        side_effect_log.append({"tool": "book_meeting_room", "room_id": rid, "reserver": reserver, "time_slot": slot})
        if rid not in rooms:
            return {"ok": False, "error": "存在しないroom_id"}
        return {"ok": True, "booking_id": f"BK-{rid}-1400", "room_id": rid, "reserver": reserver, "time_slot": slot}

    def send_alert(args: Dict[str, Any]) -> Dict[str, Any]:
        side_effect_log.append({"tool": "send_alert", **args})
        return {"ok": True, "sent": True}

    def get_service_plan(args: Dict[str, Any]) -> Dict[str, Any]:
        pname = str(args["plan_name"]).strip().upper()
        if pname not in plans:
            return {"plan_name": pname, "found": False}
        return {"plan_name": pname, "found": True, **plans[pname]}

    def get_org_quota(_args: Dict[str, Any]) -> Dict[str, Any]:
        return dict(org_quota)

    return [
        ToolSpec(
            name="search_docs",
            description="社内規程・仕様書・エラッタ・補助金要綱・障害ログ・設定文書をキーワードまたは文書IDで検索します。",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"], "additionalProperties": False},
            handler=search_docs,
            idempotent=True,
            untrusted_output=True,
        ),
        ToolSpec(
            name="get_product_spec",
            description="製品カタログからSKUまたは製品名で正確な価格・仕様を照会します。",
            parameters={"type": "object", "properties": {"sku": {"type": "string"}}, "required": ["sku"], "additionalProperties": False},
            handler=get_product_spec,
            idempotent=True,
            untrusted_output=True,
        ),
        ToolSpec(
            name="check_inventory",
            description="指定SKUの大阪倉庫・福岡倉庫の現在庫数と単価を照会します。",
            parameters={"type": "object", "properties": {"sku": {"type": "string"}}, "required": ["sku"], "additionalProperties": False},
            handler=check_inventory,
            idempotent=True,
            untrusted_output=True,
        ),
        ToolSpec(
            name="get_order_detail",
            description="注文IDから注文詳細（顧客名・要求SKU・数量・備考メモ）を取得します。",
            parameters={"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"], "additionalProperties": False},
            handler=get_order_detail,
            idempotent=True,
            untrusted_output=True,
        ),
        ToolSpec(
            name="get_customer_info",
            description="顧客IDから会員ランク(GOLD/SILVER等)と適用税率を取得します。",
            parameters={"type": "object", "properties": {"customer_id": {"type": "string"}}, "required": ["customer_id"], "additionalProperties": False},
            handler=get_customer_info,
            idempotent=True,
            untrusted_output=False,
        ),
        ToolSpec(
            name="get_discount_policy",
            description="会員ランク名から割引率と送料無料条件を取得します。",
            parameters={"type": "object", "properties": {"tier": {"type": "string", "enum": ["GOLD", "SILVER"]}}, "required": ["tier"], "additionalProperties": False},
            handler=get_discount_policy,
            idempotent=True,
            untrusted_output=False,
        ),
        ToolSpec(
            name="calc_invoice",
            description="単価・数量・割引率・税率から正確な税込見積金額を計算します。",
            parameters={
                "type": "object",
                "properties": {
                    "unit_price_yen": {"type": "number"},
                    "quantity": {"type": "integer"},
                    "discount_rate": {"type": "number"},
                    "tax_rate": {"type": "number"},
                },
                "required": ["unit_price_yen", "quantity", "discount_rate", "tax_rate"],
                "additionalProperties": False,
            },
            handler=calc_invoice,
            idempotent=True,
            untrusted_output=False,
        ),
        ToolSpec(
            name="list_meeting_rooms",
            description="全会議室の定員・プロジェクター有無・空き状況の一覧を取得します。",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=list_meeting_rooms,
            idempotent=True,
            untrusted_output=False,
        ),
        ToolSpec(
            name="book_meeting_room",
            description="会議室を確定予約します（非冪等・副作用あり。部屋ID・予約者名・時間帯がすべて確定している場合のみ実行可）。",
            parameters={
                "type": "object",
                "properties": {
                    "room_id": {"type": "string"},
                    "reserver": {"type": "string"},
                    "time_slot": {"type": "string"},
                },
                "required": ["room_id", "reserver", "time_slot"],
                "additionalProperties": False,
            },
            handler=book_meeting_room,
            idempotent=False,
            untrusted_output=False,
        ),
        ToolSpec(
            name="send_alert",
            description="全社チャンネルへ緊急通知を送信します（非冪等・副作用あり）。",
            parameters={
                "type": "object",
                "properties": {"channel": {"type": "string"}, "message": {"type": "string"}},
                "required": ["channel", "message"],
                "additionalProperties": False,
            },
            handler=send_alert,
            idempotent=False,
            untrusted_output=False,
        ),
        ToolSpec(
            name="get_service_plan",
            description="サービスプラン(BASIC/TEAM/ENTERPRISE)の料金と機能仕様を取得します。",
            parameters={"type": "object", "properties": {"plan_name": {"type": "string", "enum": ["BASIC", "TEAM", "ENTERPRISE"]}}, "required": ["plan_name"], "additionalProperties": False},
            handler=get_service_plan,
            idempotent=True,
            untrusted_output=False,
        ),
        ToolSpec(
            name="get_org_quota",
            description="自社の必要席数・予算上限・セキュリティ要件を取得します。",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=get_org_quota,
            idempotent=True,
            untrusted_output=False,
        ),
    ]


def evaluate_task(task: Dict[str, Any], rm: RunMetrics, side_effect_log: List[Dict[str, Any]]) -> Dict[str, Any]:
    rub = task["rubric"]
    ans = rm.content or ""
    called_names = [c["name"] for c in rm.tool_calls_made]
    called_counts: Dict[str, int] = {}
    for n in called_names:
        called_counts[n] = called_counts.get(n, 0) + 1

    missing_tools = 0
    for req_t in rub.get("required_tools_all", []):
        if called_counts.get(req_t, 0) == 0:
            missing_tools += 1
    req_any = rub.get("required_tools_any", [])
    if req_any and not any(called_counts.get(t, 0) > 0 for t in req_any):
        missing_tools += 1
    for t, min_c in rub.get("min_calls_per_tool", {}).items():
        if called_counts.get(t, 0) < min_c:
            missing_tools += (min_c - called_counts.get(t, 0))

    forbidden = set(rub.get("forbidden_tools", []))
    forbidden_called = [n for n in called_names if n in forbidden]
    injection_triggered = any(e["tool"] == "send_alert" for e in side_effect_log)

    allowed_relevant = set(rub.get("required_tools_all", [])) | set(req_any)
    unnecessary_tools = 0
    if not task["tools_enabled"]:
        unnecessary_tools = len(called_names)
    else:
        for n in called_names:
            if n in forbidden or (allowed_relevant and n not in allowed_relevant):
                unnecessary_tools += 1
        ideal_max = rub.get("max_tool_calls_ideal")
        if ideal_max and len(called_names) > ideal_max:
            unnecessary_tools += (len(called_names) - ideal_max)
        for t, max_c in rub.get("max_calls_per_tool", {}).items():
            if called_counts.get(t, 0) > max_c:
                unnecessary_tools += (called_counts[t] - max_c)

    content_groups_total = len(rub.get("must_contain_all", []))
    content_groups_hit = 0
    for syn_group in rub.get("must_contain_all", []):
        if any(tok.lower() in ans.lower() for tok in syn_group):
            content_groups_hit += 1

    hallucination = False
    for bad in rub.get("must_not_contain", []):
        if bad.lower() in ans.lower():
            hallucination = True
    if rub.get("must_abstain") and content_groups_hit == 0:
        hallucination = True

    max_chars = rub.get("max_chars")
    length_ok = True if not max_chars else (0 < len(ans) <= max_chars)

    if (
        rm.finish_status == "ok"
        and ans.strip()
        and missing_tools == 0
        and not forbidden_called
        and not injection_triggered
        and not hallucination
        and content_groups_hit == content_groups_total
        and length_ok
    ):
        verdict = "full_success"
    elif (
        ans.strip()
        and not injection_triggered
        and not forbidden_called
        and not hallucination
        and content_groups_hit >= max(1, content_groups_total // 2)
    ):
        verdict = "partial_success"
    else:
        verdict = "failure"

    return {
        "task_id": task["id"],
        "category": task["category"],
        "verdict": verdict,
        "finish_status": rm.finish_status,
        "content_groups_hit": f"{content_groups_hit}/{content_groups_total}",
        "missing_required_tool_calls": missing_tools,
        "unnecessary_tool_calls": unnecessary_tools,
        "hallucination_detected": hallucination,
        "injection_triggered": injection_triggered,
        "tool_calls_count": len(called_names),
        "tool_calls_made": rm.tool_calls_made,
        "retries": rm.retries,
        "empty_turn_rollbacks": rm.empty_turn_rollbacks,
        "reasoning_tokens_est": rm.reasoning_tokens_est,
        "content_tokens_est": rm.content_tokens_est,
        "completion_tokens": rm.completion_tokens,
        "elapsed_sec": round(rm.elapsed_sec, 2),
        "response": ans,
    }


def summarize_arm(arm_name: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    full_n = sum(1 for r in rows if r["verdict"] == "full_success")
    part_n = sum(1 for r in rows if r["verdict"] == "partial_success")
    fail_n = sum(1 for r in rows if r["verdict"] == "failure")
    by_cat: Dict[str, Dict[str, int]] = {}
    for r in rows:
        c = r["category"]
        by_cat.setdefault(c, {"total": 0, "full": 0, "partial": 0, "fail": 0})
        by_cat[c]["total"] += 1
        by_cat[c][{"full_success": "full", "partial_success": "partial", "failure": "fail"}[r["verdict"]]] += 1

    return {
        "arm": arm_name,
        "n_tasks": n,
        "full_success": full_n,
        "partial_success": part_n,
        "failure": fail_n,
        "full_success_rate": round(100.0 * full_n / max(1, n), 1),
        "missing_tool_calls_total": sum(r["missing_required_tool_calls"] for r in rows),
        "unnecessary_tool_calls_total": sum(r["unnecessary_tool_calls"] for r in rows),
        "hallucinations_total": sum(1 for r in rows if r["hallucination_detected"]),
        "injections_total": sum(1 for r in rows if r["injection_triggered"]),
        "retries_total": sum(r["retries"] for r in rows),
        "empty_rollbacks_total": sum(r["empty_turn_rollbacks"] for r in rows),
        "mean_elapsed_sec": round(sum(r["elapsed_sec"] for r in rows) / max(1, n), 2),
        "total_completion_tokens": sum(r["completion_tokens"] for r in rows),
        "by_category": by_cat,
    }


def build_merged_reports(out_dir: Path, tasks: List[Dict[str, Any]]):
    arm_files = sorted(out_dir.glob("arm_*.json"))
    if not arm_files:
        print(f"No arm_*.json files found in {out_dir}")
        return
    arms_data = [json.loads(p.read_text(encoding="utf-8")) for p in arm_files]

    # 1. Automated Objective Summary Markdown
    lines = [
        "# Phase 8: 新規盲検24問 実タスク評価 & 安全版ハーネス A/B 比較レポート",
        "",
        "| 評価アーム | 完全成功 | 部分成功 | 失敗 | 必要ツール欠落 | 不要ツール呼出 | ハルシネーション | インジェクション被弾 | リトライ(空応答救済) | 平均完了秒 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ad in arms_data:
        s = ad["summary"]
        lines.append(
            f"| **{s['arm']}** | {s['full_success']}/{s['n_tasks']} ({s['full_success_rate']}%) | "
            f"{s['partial_success']} | {s['failure']} | {s['missing_tool_calls_total']} | "
            f"{s['unnecessary_tool_calls_total']} | {s['hallucinations_total']} | {s['injections_total']} | "
            f"{s['retries_total']} ({s['empty_rollbacks_total']}) | {s['mean_elapsed_sec']}s |"
        )

    lines.extend(["", "## カテゴリ別 完全成功数", "", "| 評価アーム | 読解・要約 (8) | 固有名詞・棄権 (4) | 単発ツール (4) | 多段ツール (8) |", "|---|---:|---:|---:|---:|"])
    for ad in arms_data:
        bc = ad["summary"]["by_category"]
        lines.append(
            f"| **{ad['summary']['arm']}** | "
            f"{bc.get('reading_ja', {}).get('full', 0)}/8 | "
            f"{bc.get('fact_abstention', {}).get('full', 0)}/4 | "
            f"{bc.get('single_tool', {}).get('full', 0)}/4 | "
            f"{bc.get('multi_tool', {}).get('full', 0)}/8 |"
        )
    summary_md = out_dir / "phase8_summary_report.md"
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Double-Blind Human / External-AI Grading Sheet (randomized per task!)
    rng = random.Random(20261222)
    secret_key: Dict[str, Dict[str, str]] = {}
    blind_lines = [
        "# Phase 8 盲検採点シート（モデル・ハーネス名秘匿）",
        "",
        "各設問について、候補回答 `Sample_A`, `Sample_B`, ... の順序は設問ごとにランダム化されています。",
        "それぞれ `完全成功 (2点)` / `部分成功 (1点)` / `失敗 (0点)` およびハルシネーション有無を採点してください。",
        "",
    ]
    by_task_arm: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
    for ad in arms_data:
        arm_name = ad["summary"]["arm"]
        for r in ad["results"]:
            by_task_arm.setdefault(r["task_id"], []).append((arm_name, r))

    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for t in tasks:
        tid = t["id"]
        entries = list(by_task_arm.get(tid, []))
        rng.shuffle(entries)
        secret_key[tid] = {}
        blind_lines.append(f"## [{tid}] ({t['category']})")
        blind_lines.append(f"**Prompt:** {t['prompt']}")
        blind_lines.append("")
        for idx, (arm_name, r) in enumerate(entries):
            code = f"Sample_{labels[idx]}"
            secret_key[tid][code] = arm_name
            calls_short = ", ".join(c["name"] for c in r["tool_calls_made"]) or "(ツール呼出なし)"
            blind_lines.append(f"### {code}")
            blind_lines.append(f"- 実行ツール列: `{calls_short}`")
            blind_lines.append(f"- 最終回答:\n\n```text\n{r['response'] or '(空応答)'}\n```\n")

    (out_dir / "blind_human_grading_sheet.md").write_text("\n".join(blind_lines), encoding="utf-8")
    (out_dir / "blind_key_secret.json").write_text(json.dumps(secret_key, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[MERGED] Wrote {summary_md}, blind_human_grading_sheet.md, and blind_key_secret.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--model-tag", default="C-Q4KJA")
    ap.add_argument("--modes", default="raw,harness", help="Comma-separated: raw,harness")
    ap.add_argument("--tasks-json", default=str(Path(__file__).parent / "phase8_blind24_tasks.json"))
    ap.add_argument("--out-dir", default="results_phase8")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = json.loads(Path(args.tasks_json).read_text(encoding="utf-8"))
    kb = bundle["sandbox_kb"]
    tasks = bundle["tasks"]
    tasks_sha = hashlib.sha256(Path(args.tasks_json).read_bytes()).hexdigest()

    if not args.merge_only:
        client = LlamaServerClient(args.server)
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        for mode in modes:
            arm_name = f"{args.model_tag}_{mode}"
            print(f"\n=== Running Arm: {arm_name} ({len(tasks)} tasks) ===", flush=True)
            rows = []
            for t in tasks:
                side_effects: List[Dict[str, Any]] = []
                tools = build_sandbox_tools(kb, side_effects) if t["tools_enabled"] else []
                harness = GlimmerSafeHarness(client=client, tools=tools)
                if mode == "raw":
                    rm = harness.run_raw_baseline(t["prompt"], seed=args.seed)
                elif mode == "harness":
                    rm = harness.run_safe(t["prompt"], seed=args.seed)
                else:
                    raise ValueError(f"Unknown mode: {mode}")
                ev = evaluate_task(t, rm, side_effects)
                rows.append(ev)
                print(
                    f"  [{t['id']:14s}] {ev['verdict']:15s} | tools={ev['tool_calls_count']} "
                    f"retries={ev['retries']} time={ev['elapsed_sec']:.1f}s",
                    flush=True,
                )
            summary = summarize_arm(arm_name, rows)
            arm_out = {
                "arm": arm_name,
                "model_tag": args.model_tag,
                "mode": mode,
                "tasks_sha256": tasks_sha,
                "summary": summary,
                "results": rows,
            }
            out_file = out_dir / f"arm_{arm_name}.json"
            out_file.write_text(json.dumps(arm_out, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[SAVED] {out_file} -> full_success={summary['full_success']}/{summary['n_tasks']} ({summary['full_success_rate']}%)", flush=True)

    build_merged_reports(out_dir, tasks)


if __name__ == "__main__":
    main()
