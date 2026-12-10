"""60 笔退货记录回放与验收口径核对。

内置数据集（:func:`build_dataset`，固定种子）恰好 60 条记录，覆盖：

- 三件同款逐件退一件（T001 L4，qty=3）与该笔的重复扫码；
- 多件行部分退 + 末件退清，保证整行累计退款逐分等于票面实付；
- 10 组“原扫 + 重复扫”（相同幂等键，必须回原回执）；
- 一组两台柜机并发抢同一单最后一件（``parallel_group``，只允许成功一次）；
- 超件数、未知行号两类拒绝记录；
- 20 笔普通单笔退货补足 60 笔。

回放引擎也接受外部 JSON（验收方自带的 60 笔记录）：
``{"records": [...], "sales_overlay": {...}}`` 或裸列表。

报告给出：每笔结果、P95 提交确认耗时（仅计 ``confirm_return`` 事务）、
幂等/并发/逐分扣合检查，以及错序双进程混批相对单读的置信度最大偏移。
"""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import config
from .pipeline import reconcile, run_mixed_batch, run_single
from .returns import ReturnError, ReturnRequest, ReturnService
from .returns_fixtures import (
    BASE_TS,
    CORRECTION_LINE,
    CORRECTION_NEW_CENTS,
    CORRECTION_OLD_CENTS,
    CORRECTION_TICKET,
    HAPPY_LINE,
    HAPPY_TICKET,
    OTHER_LINE,
    OTHER_TICKET,
    RECORDS_PATH,
    REPLAY_RECORD_COUNT,
    REPLAY_SEED,
    SUPPLEMENT_DIR,
    build_sales_overlay,
    render_correction_supplement,
)
from .validate import load_fixtures


# ---------------------------------------------------------------------------
# 内置 60 笔数据集
# ---------------------------------------------------------------------------

def build_dataset() -> dict[str, Any]:
    """构造恰好 60 笔带重复扫码/并发/异常的退货记录。"""
    import random
    _gt, catalog = load_fixtures()
    overlay = build_sales_overlay()
    rng = random.Random(REPLAY_SEED)

    # 候选行（按票号、行号排序后再用固定种子均匀抽样，保证覆盖全量票库）
    multi: list[tuple[str, str, int]] = []
    single: list[tuple[str, str]] = []
    for tid in sorted(overlay):
        for key, sale in sorted(overlay[tid].items(), key=lambda kv: int(kv[0][1:])):
            q = int(sale["qty"])
            reserved = (
                (tid == HAPPY_TICKET and key == HAPPY_LINE)
                or (tid == CORRECTION_TICKET and key == CORRECTION_LINE)
                or (tid == OTHER_TICKET and key == OTHER_LINE)
            )
            if reserved:
                continue
            if q >= 2:
                multi.append((tid, key, q))
            else:
                single.append((tid, key))
    rng.shuffle(multi)
    rng.shuffle(single)

    records: list[dict[str, Any]] = []

    def add(tid: str, key: str, qty: int, counter: str, *,
            idem: str | None = None, scan: str | None = None,
            group: str | None = None, duplicate_of: str | None = None,
            note: str = "") -> dict:
        rid = f"RR{len(records) + 1:03d}"
        rec = {
            "record_id": rid,
            "ticket_id": tid,
            "line_key": key,
            "qty": qty,
            "counter_id": counter,
            "idempotency_key": idem or f"IDEM-{rid}",
            "scan_id": scan or f"SCAN-{rid}",
            "parallel_group": group,
            "duplicate_of": duplicate_of,
            "ts": BASE_TS + len(records) * 13,
            "note": note,
        }
        records.append(rec)
        return rec

    # A. 三件同款只退一件：T001 L4（21.09 = 3 × 7.03），逐件退 3 次 + 首笔重复扫码
    a1 = add(HAPPY_TICKET, HAPPY_LINE, 1, "C01",
             idem="IDEM-T001-L4-U1", scan="SCAN-T001-L4-01", note="三件同款退第1件")
    add(HAPPY_TICKET, HAPPY_LINE, 1, "C01",
        idem="IDEM-T001-L4-U2", scan="SCAN-T001-L4-02", note="三件同款退第2件")
    add(HAPPY_TICKET, HAPPY_LINE, 1, "C01",
        idem="IDEM-T001-L4-U3", scan="SCAN-T001-L4-03", note="三件同款退第3件")
    add(HAPPY_TICKET, HAPPY_LINE, 1, "C02",
        idem=a1["idempotency_key"], scan=a1["scan_id"],
        duplicate_of=a1["record_id"], note="重复扫码回放，必须回原回执")

    # B. 6 条多件行：先退 1 件（部分退货），再退清剩余件数
    used: set[tuple[str, str]] = {(HAPPY_TICKET, HAPPY_LINE)}
    for idx, (tid, key, q) in enumerate(multi[:6], start=1):
        used.add((tid, key))
        add(tid, key, 1, f"C{10 + idx:02d}",
            idem=f"IDEM-PART-{idx}-1", scan=f"SCAN-PART-{idx}-1",
            note=f"{key} 共{q}件，部分退1件")
        add(tid, key, q - 1, f"C{10 + idx:02d}",
            idem=f"IDEM-PART-{idx}-DONE", scan=f"SCAN-PART-{idx}-2",
            note=f"{key} 退清剩余{q - 1}件，累计须等于票面实付")

    # C. 10 组普通单行 + 重复扫码
    single_pool = [c for c in single if c not in used]
    for idx, (tid, key) in enumerate(single_pool[:10], start=1):
        used.add((tid, key))
        orig = add(tid, key, 1, f"C20",
                   idem=f"IDEM-DUP-{idx:02d}", scan=f"SCAN-DUP-{idx:02d}-A",
                   note="原扫退货")
        add(tid, key, 1, f"C21",
            idem=orig["idempotency_key"], scan=orig["scan_id"],
            duplicate_of=orig["record_id"], note="同一次扫码重复推送")

    # D. 两台柜机并发抢同一单最后一件
    race_tid, race_key = next(c for c in single_pool[10:] if c not in used)
    used.add((race_tid, race_key))
    add(race_tid, race_key, 1, "C31",
        idem="IDEM-RACE-A", scan="SCAN-RACE-A", group="CG-LAST-01",
        note="柜机A抢最后一件")
    add(race_tid, race_key, 1, "C32",
        idem="IDEM-RACE-B", scan="SCAN-RACE-B", group="CG-LAST-01",
        note="柜机B同时抢最后一件")

    # E. 异常请求：超件数、未知行号
    over_tid, over_key = next(c for c in single_pool[11:] if c not in used)
    used.add((over_tid, over_key))
    add(over_tid, over_key, 2, "C40",
        idem="IDEM-BAD-QTY", scan="SCAN-BAD-QTY",
        note="单行仅1件却申请退2件，必须拒绝")
    add(HAPPY_TICKET, "L99", 1, "C40",
        idem="IDEM-BAD-LINE", scan="SCAN-BAD-LINE",
        note="模型输出中不存在的行号，必须拒绝")

    # F. 补足 20 笔普通单笔
    fillers = [c for c in single_pool[12:] if c not in used][:20]
    assert len(fillers) == 20, f"普通补量行不足：{len(fillers)}"
    for idx, (tid, key) in enumerate(fillers, start=1):
        used.add((tid, key))
        add(tid, key, 1, f"C50",
            idem=f"IDEM-FILL-{idx:02d}", scan=f"SCAN-FILL-{idx:02d}",
            note="常规单笔退货")

    assert len(records) == REPLAY_RECORD_COUNT, len(records)
    return {
        "schema": "receiptbench-returns-replay/1",
        "seed": REPLAY_SEED,
        "record_count": len(records),
        "description": "60 笔带重复扫码、双柜机抢最后一件、超件/错行异常的退货回放",
        "sales_overlay": overlay,
        "race_target": {"ticket_id": race_tid, "line_key": race_key},
        "over_qty_target": {"ticket_id": over_tid, "line_key": over_key},
        "records": records,
    }


def write_builtin_dataset(path: Path | str = RECORDS_PATH) -> Path:
    from .returns_fixtures import write_overlay
    write_overlay(build_sales_overlay())
    render_correction_supplement()
    dataset = build_dataset()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_dataset(path: Path | str | None = None) -> dict[str, Any]:
    path = Path(path) if path else RECORDS_PATH
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        data = {"records": data, "sales_overlay": build_sales_overlay()}
    data.setdefault("sales_overlay", build_sales_overlay())
    return data


# ---------------------------------------------------------------------------
# 回放引擎
# ---------------------------------------------------------------------------

def _percentile_nearest_rank(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, int(__import__("math").ceil(pct * len(ordered))))
    return ordered[rank - 1]


def _execute_one(svc: ReturnService, rec: dict, snapshot_ids: dict[str, str],
                 overlay: dict) -> dict[str, Any]:
    tid = rec["ticket_id"]
    if tid not in snapshot_ids:
        scan = svc.scan_ticket(
            tid, sales=overlay.get(tid), counter_id="REPLAY",
            now=BASE_TS,
        )
        snapshot_ids[tid] = scan["snapshot"]["snapshot_id"]
    req = ReturnRequest(
        ticket_id=tid,
        line_key=rec["line_key"],
        qty=int(rec.get("qty", 1)),
        counter_id=str(rec.get("counter_id", "COUNTER-01")),
        idempotency_key=rec.get("idempotency_key"),
        scan_id=rec.get("scan_id"),
        request_id=rec.get("request_id"),
        snapshot_id=rec.get("snapshot_id") or snapshot_ids.get(tid),
        note=rec.get("note", ""),
        now=rec.get("ts"),
    )
    t0 = time.perf_counter()
    try:
        receipt = svc.confirm_return(req)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "record_id": rec["record_id"],
            "ok": True,
            "reused": bool(receipt.get("reused")),
            "return_id": receipt["return_id"],
            "receipt_no": receipt["receipt_no"],
            "ticket_id": tid,
            "line_key": rec["line_key"],
            "qty": req.qty,
            "refund_cents": receipt["refund_cents"],
            "latency_ms": round(latency_ms, 3),
        }
    except ReturnError as exc:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "record_id": rec["record_id"],
            "ok": False,
            "reused": False,
            "code": exc.code,
            "message": exc.message,
            "ticket_id": tid,
            "line_key": rec["line_key"],
            "qty": req.qty,
            "latency_ms": round(latency_ms, 3),
        }


def run_replay(dataset: dict[str, Any], *, store_path: Path | str | None = None,
               mixed_check: bool = False) -> dict[str, Any]:
    """按记录顺序回放；``parallel_group`` 记录用屏障对齐后并发提交。"""
    records = dataset["records"]
    overlay = dataset.get("sales_overlay") or {}
    if store_path is None:
        store_path = Path(tempfile.mkdtemp(prefix="rb-returns-replay-")) / "ledger.json"
    svc = ReturnService(store_path)

    snapshot_ids: dict[str, str] = {}
    results: list[dict[str, Any]] = []
    done_groups: set[str] = set()
    i = 0
    while i < len(records):
        rec = records[i]
        group = rec.get("parallel_group")
        if group and group not in done_groups:
            members = [r for r in records if r.get("parallel_group") == group]
            done_groups.add(group)
            barrier = threading.Barrier(len(members))

            def worker(r: dict) -> dict:
                barrier.wait(timeout=15)
                return _execute_one(svc, r, snapshot_ids, overlay)

            with ThreadPoolExecutor(max_workers=len(members)) as pool:
                group_results = list(pool.map(worker, members))
            results.extend(group_results)
            i += len(members)
            continue
        results.append(_execute_one(svc, rec, snapshot_ids, overlay))
        i += 1

    by_id = {r["record_id"]: r for r in results}
    latencies = [r["latency_ms"] for r in results]
    p95 = _percentile_nearest_rank(latencies, 0.95)
    p50 = statistics.median(latencies) if latencies else 0.0
    max_lat = max(latencies, default=0.0)

    recon = svc.ledger_reconciliation()

    # -- 验收检查 ----------------------------------------------------------
    checks: dict[str, Any] = {}
    checks["record_count"] = len(records)
    checks["record_count_ok"] = len(records) == REPLAY_RECORD_COUNT or dataset.get("strict_count", False) is False

    # 幂等：同一幂等键的多次记录必须映射到同一张回执，且只有一次退款
    idem_groups: dict[str, list[dict]] = {}
    for rec, res in zip(records, results):
        key = rec.get("idempotency_key")
        if key:
            idem_groups.setdefault(key, []).append((rec, res))
    idem_ok = True
    idem_detail = []
    for key, items in idem_groups.items():
        if len(items) < 2:
            continue
        success = [res for _r, res in items if res["ok"]]
        receipt_ids = {res.get("return_id") for res in success}
        # 首笔必须是新回执，其余重复记录必须 reused 且同号
        first = items[0][1]
        repeats = items[1:]
        group_ok = (
            first["ok"] and not first.get("reused")
            and all(r["ok"] and r.get("reused") for _r, r in repeats)
            and len(receipt_ids) == 1
        )
        idem_ok = idem_ok and group_ok
        idem_detail.append({"idempotency_key": key, "records": [r["record_id"] for r, _ in items],
                           "receipt_id": first.get("return_id"), "ok": group_ok})
    checks["idempotency_ok"] = idem_ok
    checks["idempotency_groups"] = idem_detail

    # 并发组：恰好一笔新回执成功，其余被拒；该行只扣一次件数
    race_detail = []
    race_ok = True
    for group in sorted({r.get("parallel_group") for r in records if r.get("parallel_group")}):
        member_recs = [r for r in records if r.get("parallel_group") == group]
        member_res = [by_id[r["record_id"]] for r in member_recs]
        winners = [r for r in member_res if r["ok"] and not r.get("reused")]
        losers = [r for r in member_res if not r["ok"]]
        target = member_recs[0]
        state = svc.store.read()
        fkey = f"{state['snapshots'][snapshot_ids[target['ticket_id']]]['snapshot_id']}::{target['line_key']}"
        ls = state["line_state"].get(fkey, {})
        group_ok = (
            len(winners) == 1
            and len(losers) == len(member_recs) - 1
            and all(r["code"] in ("INSUFFICIENT_QUANTITY", "LINE_FROZEN") for r in losers)
            and int(ls.get("returned_qty", 0)) == 1
            and int(ls.get("refunded_cents", 0)) == winners[0]["refund_cents"]
        )
        race_ok = race_ok and group_ok
        race_detail.append({
            "group": group,
            "target": f"{target['ticket_id']} {target['line_key']}",
            "results": member_res,
            "line_returned_qty": ls.get("returned_qty"),
            "ok": group_ok,
        })
    checks["concurrency_exactly_one_ok"] = race_ok
    checks["concurrency_groups"] = race_detail

    checks["money_tie_out_ok"] = bool(recon["ok"])
    checks["p95_latency_ms"] = round(p95, 3)
    checks["p50_latency_ms"] = round(p50, 3)
    checks["max_latency_ms"] = round(max_lat, 3)
    checks["p95_under_150ms"] = p95 < 150.0

    # 拒绝记录统计（超件/错行等）
    rejected = [r for r in results if not r["ok"]]
    checks["rejected_count"] = len(rejected)
    checks["rejected"] = [{"record_id": r["record_id"], "code": r["code"],
                           "ticket_id": r["ticket_id"], "line_key": r["line_key"]}
                          for r in rejected]
    confirmed = [r for r in results if r["ok"]]
    reused = [r for r in confirmed if r.get("reused")]
    checks["confirmed_calls"] = len(confirmed)
    checks["duplicate_receipt_replays"] = len(reused)
    checks["new_receipts"] = len(confirmed) - len(reused)

    mixed = None
    if mixed_check:
        mixed = verify_mixed_batch_offsets(sorted({r["ticket_id"] for r in records}))

    gates = {
        "records_60": len(records) == REPLAY_RECORD_COUNT,
        "idempotency": idem_ok,
        "concurrency_single_winner": race_ok,
        "money_cent_exact": bool(recon["ok"]),
        "p95_under_150ms": p95 < 150.0,
        "mixed_score_offset_under_00002": (mixed or {}).get("ok", True),
    }
    return {
        "ok": all(gates.values()) if mixed_check else all(
            v for k, v in gates.items() if k != "mixed_score_offset_under_00002"),
        "gates": gates,
        "latency": {"p50_ms": round(p50, 3), "p95_ms": round(p95, 3), "max_ms": round(max_lat, 3),
                    "threshold_ms": 150},
        "reconciliation": recon,
        "checks": checks,
        "results": results,
        "mixed_batch": mixed,
        "store_path": str(store_path),
    }


def verify_mixed_batch_offsets(ticket_ids: list[str], *, seed: int = 4242) -> dict[str, Any]:
    """两个工作进程错序混批推识别，与主进程单读逐位核对置信度偏移。"""
    _gt, catalog = load_fixtures()
    jobs = [(tid, catalog[tid]["image"]) for tid in ticket_ids if tid in catalog]
    rng = __import__("random").Random(seed)
    rng.shuffle(jobs)
    single = {tid: run_single(tid, rel) for tid, rel in jobs}
    batch = run_mixed_batch(jobs)
    recon = reconcile(single, batch)
    return {
        "ok": recon["max_score_diff"] <= config.MAX_SCORE_DIFF and recon["cent_exact"],
        "tickets": recon["tickets"],
        "compared_digits": recon["compared_digits"],
        "max_score_diff": recon["max_score_diff"],
        "threshold": config.MAX_SCORE_DIFF,
        "weights_checksum": recon["weights_checksum"],
        "order": [tid for tid, _ in jobs],
    }


# ---------------------------------------------------------------------------
# 补图纠正 + 冻结 + 异票同商品 场景
# ---------------------------------------------------------------------------

def run_correction_scenario(service: ReturnService | None = None,
                            store_path: Path | str | None = None) -> dict[str, Any]:
    """T021 补图纠正金额：原行被 C07 冻结；C08 退 T022 同商品（折行合并）成功。

    可传入已有 ``service``（如 Web 服务的活动账本），使界面后续操作与场景状态
    一致；默认在独立临时账本上运行（CLI/回放用）。
    """
    supplement = SUPPLEMENT_DIR / f"{CORRECTION_TICKET}_v2_amount_fix.png"
    if not supplement.exists():
        supplement = render_correction_supplement()
    overlay = build_sales_overlay()
    if service is None:
        if store_path is None:
            store_path = Path(tempfile.mkdtemp(prefix="rb-correction-")) / "ledger.json"
        service = ReturnService(store_path)
    svc = service
    steps: list[dict] = []
    errors: list[dict] = []

    t0 = BASE_TS + 1000
    scan21 = svc.scan_ticket(CORRECTION_TICKET, sales=overlay.get(CORRECTION_TICKET),
                             counter_id="C01", now=t0)
    sid21 = scan21["snapshot"]["snapshot_id"]
    verify = svc.verify_snapshot_read(sid21)
    steps.append({"step": "fixed_model_reread_identity", "verified": verify["verified"],
                  "max_score_diff": verify["max_score_diff"], "mismatches": verify["mismatches"]})

    old = svc.confirm_return(ReturnRequest(
        ticket_id=CORRECTION_TICKET, line_key=CORRECTION_LINE, qty=1, counter_id="C01",
        idempotency_key="SCEN-T021-OLD-1", scan_id="SCEN-T021-OLD",
        snapshot_id=sid21, now=t0 + 10))
    steps.append({"step": "prior_refund_confirmed", "return_id": old["return_id"],
                  "refund_cents": old["refund_cents"], "snapshot_id": sid21})

    freeze = svc.freeze_line(sid21, CORRECTION_LINE, counter_id="C07",
                             reason="退货复核中，原行被另一柜台冻结", now=t0 + 20)
    steps.append({"step": "line_frozen_by_other_counter", "freeze_id": freeze["freeze"]["freeze_id"],
                  "frozen_by": "C07"})

    supp = svc.scan_supplement(
        CORRECTION_TICKET, image_path=supplement,
        version="v2-amount-fix", against_snapshot_id=sid21,
        counter_id="C07", label="扫描补图金额纠正", now=t0 + 30)
    corr = next(c for c in supp["corrections"] if c["line_key"] == CORRECTION_LINE)
    steps.append({"step": "supplement_correction_recorded",
                  "correction_id": corr["correction_id"],
                  "old_cents": corr["old_cents"], "new_cents": corr["new_cents"],
                  "delta_cents": corr["delta_cents"],
                  "snapshot_id": corr["snapshot_id"],
                  "model_checksum_verified": supp["model_checksum_verified"]})

    frozen_attempt = None
    try:
        svc.confirm_return(ReturnRequest(
            ticket_id=CORRECTION_TICKET, line_key=CORRECTION_LINE, qty=1, counter_id="C08",
            idempotency_key="SCEN-T021-AFTER-FREEZE", scan_id="SCEN-T021-FROZEN",
            snapshot_id=sid21, now=t0 + 40))
    except ReturnError as exc:
        frozen_attempt = exc.to_dict()
        errors.append({"stage": "return_frozen_line", **frozen_attempt})
    steps.append({"step": "return_frozen_line_rejected", "error": frozen_attempt})

    scan22 = svc.scan_ticket(OTHER_TICKET, sales=overlay.get(OTHER_TICKET),
                             counter_id="C08", now=t0 + 50)
    sid22 = scan22["snapshot"]["snapshot_id"]
    view22 = next(l for l in scan22["lines"] if l["line_key"] == OTHER_LINE)
    other = svc.confirm_return(ReturnRequest(
        ticket_id=OTHER_TICKET, line_key=OTHER_LINE, qty=1, counter_id="C08",
        idempotency_key="SCEN-T022-SAME-PRODUCT", scan_id="SCEN-T022-OK",
        snapshot_id=sid22, now=t0 + 60))
    steps.append({"step": "other_ticket_same_product_returned",
                  "return_id": other["return_id"], "refund_cents": other["refund_cents"],
                  "snapshot_id": sid22, "line_nos": other["line_nos"],
                  "folded_line_nos": other["folded_line_nos"]})

    state = svc.store.read()
    snap21 = state["snapshots"][sid21]
    snap21_line = next(it for it in snap21["result"]["items"]
                       if f"L{it['line_nos'][0]}" == CORRECTION_LINE)
    old_receipt = state["receipts"][old["return_id"]]
    ls21 = state["line_state"][f"{sid21}::{CORRECTION_LINE}"]
    post22 = state["postings"][other["inventory_posting"]["posting_id"]]
    recon = svc.ledger_reconciliation(state)

    checks = {
        "fixed_model_identity_verified": verify["verified"],
        "snapshot_amount_unchanged": snap21_line["amount_cents"] == CORRECTION_OLD_CENTS,
        "prior_refund_not_overwritten": (
            old_receipt["refund_cents"] == 1430
            and old_receipt["snapshot_id"] == sid21
            and ls21["refunded_cents"] == 1430
            and ls21["returned_qty"] == 1
        ),
        "correction_values": (
            corr["old_cents"] == CORRECTION_OLD_CENTS
            and corr["new_cents"] == CORRECTION_NEW_CENTS
            and corr["snapshot_id"] == sid21
        ),
        "frozen_line_rejected": bool(frozen_attempt and frozen_attempt["code"] == "LINE_FROZEN"),
        "other_ticket_folded_merged": (
            other["refund_cents"] == 950
            and other["line_nos"] == [7, 8]
            and other["folded_line_nos"] == [8]
            and view22["returnable"]
        ),
        "voucher_and_posting_link_same_confirmed_ticket": (
            other["snapshot_id"] == sid22
            and post22["snapshot_id"] == sid22
            and post22["return_id"] == other["return_id"]
            and old_receipt["inventory_posting"]["snapshot_id"] == sid21
        ),
        "ledger_reconciles": recon["ok"],
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "steps": steps,
        "errors": errors,
        "reconciliation": {k: v for k, v in recon.items() if k != "line_rows"},
        "store_path": str(svc.store.path),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="60 笔退货记录回放与验收核对")
    p.add_argument("--records", help="外部记录 JSON（{records,sales_overlay} 或裸列表）")
    p.add_argument("--report", default=str(config.DATA_DIR / "runs" / "returns_replay_report.json"))
    p.add_argument("--ledger", help="回放账本路径（默认临时目录）")
    p.add_argument("--no-mixed", action="store_true", help="跳过双进程混批置信度核对")
    p.add_argument("--no-scenario", action="store_true", help="跳过补图纠正场景")
    p.add_argument("--rebuild-fixtures", action="store_true", help="重建内置夹具（60 记录/覆盖/补图）")
    args = p.parse_args(argv)

    if args.rebuild_fixtures or not RECORDS_PATH.exists():
        path = write_builtin_dataset()
        print(f"已重建内置夹具：{path}")

    if args.records:
        dataset = load_dataset(args.records)
        dataset.setdefault("strict_count", False)
        dataset["strict_count"] = False
        builtin = False
    else:
        dataset = load_dataset()
        builtin = True

    report: dict[str, Any] = {"dataset": {k: dataset.get(k) for k in
                                          ("schema", "seed", "record_count", "description")}}
    replay = run_replay(dataset, store_path=args.ledger, mixed_check=not args.no_mixed)
    report["replay"] = replay

    if not args.no_scenario:
        report["correction_scenario"] = run_correction_scenario()

    gates = dict(replay["gates"])
    if not args.no_scenario:
        gates["correction_scenario"] = report["correction_scenario"]["ok"]
    if builtin:
        gates["builtin_records_exactly_60"] = dataset["record_count"] == 60
    report["gates"] = gates
    report["ok"] = all(gates.values())

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                           encoding="utf-8")

    lat = replay["latency"]
    print(f"记录数：{replay['checks']['record_count']} "
          f"（新回执 {replay['checks']['new_receipts']}，"
          f"重复扫码回原回执 {replay['checks']['duplicate_receipt_replays']}，"
          f"拒绝 {replay['checks']['rejected_count']}）")
    print(f"累计退款：{replay['reconciliation']['total_refunded_yuan']} 元 "
          f"（{replay['reconciliation']['total_refunded_cents']} 分，"
          f"逐分扣合：{replay['reconciliation']['ok']}）")
    print(f"确认耗时 P50={lat['p50_ms']}ms P95={lat['p95_ms']}ms max={lat['max_ms']}ms "
          f"（门槛 150ms：{'通过' if lat['p95_ms'] < 150 else '超限'}）")
    print(f"幂等核对：{'通过' if replay['checks']['idempotency_ok'] else '失败'}；"
          f"并发抢件：{'仅一次成功' if replay['checks']['concurrency_exactly_one_ok'] else '异常'}")
    if replay.get("mixed_batch"):
        mb = replay["mixed_batch"]
        print(f"混批置信度最大偏移：{mb['max_score_diff']:.6f} <= {mb['threshold']} "
              f"（{mb['tickets']} 票 / {mb['compared_digits']} 位，{'通过' if mb['ok'] else '失败'}）")
    if "correction_scenario" in report:
        cs = report["correction_scenario"]
        print(f"补图纠正/冻结/异票同商品场景：{'通过' if cs['ok'] else '失败'}")
        for name, ok in cs["checks"].items():
            print(f"  - {name}: {ok}")
    print(f"报告已写入：{report_path}")
    print("总体验收：", "PASS" if report["ok"] else "FAIL")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(_main())
