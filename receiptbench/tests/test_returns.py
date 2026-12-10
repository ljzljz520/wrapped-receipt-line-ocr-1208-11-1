"""售后部分退货功能验收测试（纯标准库 unittest）。

覆盖需求中的每条硬口径：
- 可退行直接吃固定模型输出的行号/金额/置信度；窄纸折行合并为同一条实付行；
- 三件同款逐件退一件，原价/实付/已退件数核对，整行累计逐分扣合；
- 重复扫码幂等回原回执；双柜台线程/跨进程抢最后一件只成功一次；
- 60 笔内置回放：P95 < 150ms、幂等、并发、逐分扣合、混批偏移 <= 0.0002；
- 补图金额纠正只登记不覆盖旧退款；原行冻结被拒；另一票同商品折行可退；
  凭条差额与库存入账关联同次已确认票面；
- HTTP/Web 界面接口端到端。
"""
from __future__ import annotations

import json
import multiprocessing as mp
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from receiptbench import config
from receiptbench.return_replay import (
    build_dataset,
    run_correction_scenario,
    run_replay,
    verify_mixed_batch_offsets,
)
from receiptbench.returns import (
    InsufficientQuantity,
    ReturnError,
    ReturnRequest,
    ReturnService,
    cn_amount_upper,
    render_voucher_text,
)
from receiptbench.returns_fixtures import (
    CORRECTION_LINE,
    CORRECTION_TICKET,
    HAPPY_LINE,
    HAPPY_TICKET,
    OTHER_LINE,
    OTHER_TICKET,
    build_sales_overlay,
)
from receiptbench.returns_web import build_server
from receiptbench.validate import load_fixtures


def make_service() -> tuple[ReturnService, tempfile.TemporaryDirectory]:
    tmp = tempfile.TemporaryDirectory(prefix="rb-returns-test-")
    svc = ReturnService(Path(tmp.name) / "ledger.json")
    return svc, tmp


def scan(svc: ReturnService, tid: str, overlay: dict | None = None, **kw):
    overlay = overlay if overlay is not None else build_sales_overlay()
    return svc.scan_ticket(tid, sales=overlay.get(tid), **kw)


class ReturnableLineFromModelTests(unittest.TestCase):
    def test_lines_carry_model_line_no_amount_and_scores(self):
        svc, tmp = make_service()
        self.addCleanup(tmp.cleanup)
        data = scan(svc, HAPPY_TICKET)
        self.assertEqual(data["ticket_id"], "T001")
        keys = [l["line_key"] for l in data["lines"]]
        self.assertEqual(keys, ["L4", "L5", "L6"])
        gt, _ = load_fixtures()
        gt_items = {f"L{it['line_nos'][0]}": it for it in gt["T001"]["items"]}
        snapshot = svc.get_snapshot(data["snapshot"]["snapshot_id"])
        raw_scores = snapshot["result"]["digit_scores"]
        for view in data["lines"]:
            g = gt_items[view["line_key"]]
            self.assertEqual(view["paid_cents"], g["amount_cents"])
            self.assertEqual(view["line_nos"], list(g["line_nos"]))
            self.assertEqual(view["name"], g["name"])
            # 置信度向量原样来自模型输出（视图仅做 6 位小数展示）
            self.assertEqual(view["digit_scores"],
                             [round(float(s), 6) for s in raw_scores[view["line_key"]]])
            self.assertIsNotNone(view["confidence_min"])
            self.assertTrue(view["returnable"])
            self.assertEqual(view["eligibility_reason"], "OK")

    def test_folded_two_lines_merge_into_one_paid_line(self):
        svc, tmp = make_service()
        self.addCleanup(tmp.cleanup)
        # T021 蓝月亮：模型商品行 line_nos=[9,10]，折行 L10
        data = scan(svc, CORRECTION_TICKET)
        merged = [l for l in data["lines"] if l["line_key"] == CORRECTION_LINE]
        self.assertEqual(len(merged), 1, "折行必须合并为一条可退实付行，不能拆成两条")
        view = merged[0]
        self.assertEqual(view["line_nos"], [9, 10])
        self.assertEqual(view["folded_line_nos"], [10])
        self.assertEqual(view["paid_cents"], 4290)
        # S01 的折行蓝月亮 [7,8] 同样合并
        s01 = scan(svc, "S01")
        s01_blue = [l for l in s01["lines"] if l["line_key"] == "L7"]
        self.assertEqual(len(s01_blue), 1)
        self.assertEqual(s01_blue[0]["line_nos"], [7, 8])
        self.assertEqual(s01_blue[0]["folded_line_nos"], [8])

    def test_blank_ticket_has_no_returnable_lines(self):
        svc, tmp = make_service()
        self.addCleanup(tmp.cleanup)
        data = svc.scan_ticket("B01")
        self.assertEqual(data["lines"], [])
        self.assertTrue(data["snapshot"]["totals"] == {})


class PartialReturnFlowTests(unittest.TestCase):
    def test_three_identical_items_return_one_at_a_time(self):
        svc, tmp = make_service()
        self.addCleanup(tmp.cleanup)
        data = scan(svc, HAPPY_TICKET)
        sid = data["snapshot"]["snapshot_id"]
        view = next(l for l in data["lines"] if l["line_key"] == HAPPY_LINE)
        self.assertEqual((view["qty"], view["unit_cents"], view["paid_cents"]), (3, 703, 2109))

        r1 = svc.confirm_return(ReturnRequest(
            ticket_id="T001", line_key=HAPPY_LINE, qty=1, counter_id="C01",
            idempotency_key="FLOW-U1", snapshot_id=sid, now=1000.0))
        self.assertEqual(r1["refund_cents"], 703)
        self.assertEqual(r1["returned_qty_after"], 1)
        self.assertEqual(r1["balance_cents_after"], 1406)
        voucher = render_voucher_text(r1)
        self.assertIn("单件原价：7.03 元（共 3 件）", voucher)
        self.assertIn("票面实付：21.09 元", voucher)
        self.assertIn("已退件数：0 -> 1 件", voucher)
        self.assertIn("柒元零叁分", r1["refund_upper"])
        self.assertEqual(r1["inventory_posting"]["snapshot_id"], sid)
        self.assertEqual(r1["inventory_posting"]["return_id"], r1["return_id"])

        r2 = svc.confirm_return(ReturnRequest(
            ticket_id="T001", line_key=HAPPY_LINE, qty=1, counter_id="C01",
            idempotency_key="FLOW-U2", snapshot_id=sid, now=1010.0))
        r3 = svc.confirm_return(ReturnRequest(
            ticket_id="T001", line_key=HAPPY_LINE, qty=1, counter_id="C02",
            idempotency_key="FLOW-U3", snapshot_id=sid, now=1020.0))
        self.assertEqual((r2["refund_cents"], r3["refund_cents"]), (703, 703))
        self.assertEqual(r3["returned_qty_after"], 3)
        self.assertEqual(r3["balance_cents_after"], 0)

        # 三件退完再退必须拒绝，严防重退
        with self.assertRaises(InsufficientQuantity) as cm:
            svc.confirm_return(ReturnRequest(
                ticket_id="T001", line_key=HAPPY_LINE, qty=1,
                idempotency_key="FLOW-U4", snapshot_id=sid))
        self.assertEqual(cm.exception.code, "INSUFFICIENT_QUANTITY")

        recon = svc.ledger_reconciliation()
        self.assertTrue(recon["ok"])
        row = next(r for r in recon["line_rows"] if r["line_key"] == HAPPY_LINE)
        self.assertTrue(row["tied_exact"])
        self.assertEqual(row["refunded_cents"], 2109)
        self.assertEqual(recon["total_refunded_cents"], 2109)

    def test_duplicate_scan_returns_same_receipt(self):
        svc, tmp = make_service()
        self.addCleanup(tmp.cleanup)
        data = scan(svc, OTHER_TICKET)
        sid = data["snapshot"]["snapshot_id"]
        req = dict(ticket_id=OTHER_TICKET, line_key=OTHER_LINE, qty=1,
                   counter_id="C08", idempotency_key="DUP-1", scan_id="SCAN-DUP-1",
                   snapshot_id=sid, now=2000.0)
        r1 = svc.confirm_return(ReturnRequest.from_dict(req))
        r2 = svc.confirm_return(ReturnRequest.from_dict(req))
        self.assertFalse(r1.get("reused"))
        self.assertTrue(r2.get("reused"))
        self.assertEqual(r1["return_id"], r2["return_id"])
        self.assertEqual(svc.ledger_reconciliation()["receipt_count"], 1)
        # 相同幂等键但请求指纹不同必须报错，不能静默覆盖
        bad = dict(req, qty=2)
        with self.assertRaises(ReturnError) as cm:
            svc.confirm_return(ReturnRequest.from_dict(bad))
        self.assertEqual(cm.exception.code, "IDEMPOTENCY_CONFLICT")

    def test_cn_amount_upper(self):
        self.assertEqual(cn_amount_upper(703), "柒元零叁分")
        self.assertEqual(cn_amount_upper(2109), "贰拾壹元零玖分")
        self.assertEqual(cn_amount_upper(950), "玖元伍角整")
        self.assertEqual(cn_amount_upper(10000000), "壹拾万元整")
        self.assertEqual(cn_amount_upper(1000103), "壹万零壹元零叁分")
        self.assertEqual(cn_amount_upper(0), "零元整")


class ConcurrencyTests(unittest.TestCase):
    def test_two_counters_threads_last_unit_exactly_one_wins(self):
        svc, tmp = make_service()
        self.addCleanup(tmp.cleanup)
        data = scan(svc, OTHER_TICKET)
        sid = data["snapshot"]["snapshot_id"]
        barrier = threading.Barrier(2)
        outcomes: list[dict] = []
        lock = threading.Lock()

        def worker(counter: str, key: str):
            barrier.wait(timeout=10)
            try:
                r = svc.confirm_return(ReturnRequest(
                    ticket_id=OTHER_TICKET, line_key=OTHER_LINE, qty=1,
                    counter_id=counter, idempotency_key=key, scan_id=key,
                    snapshot_id=sid))
                with lock:
                    outcomes.append({"ok": True, "rid": r["return_id"]})
            except ReturnError as e:
                with lock:
                    outcomes.append({"ok": False, "code": e.code})

        threads = [threading.Thread(target=worker, args=("C31", "RACE-A")),
                   threading.Thread(target=worker, args=("C32", "RACE-B"))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertTrue(all(not t.is_alive() for t in threads))
        winners = [o for o in outcomes if o["ok"]]
        losers = [o for o in outcomes if not o["ok"]]
        self.assertEqual(len(winners), 1, outcomes)
        self.assertEqual(len(losers), 1)
        self.assertIn(losers[0]["code"], {"INSUFFICIENT_QUANTITY", "LINE_FROZEN"})
        state = svc.store.read()
        ls = state["line_state"][f"{sid}::{OTHER_LINE}"]
        self.assertEqual(ls["returned_qty"], 1)
        self.assertEqual(ls["refunded_cents"], 950)
        self.assertEqual(len(state["receipts"]), 1)

    def test_two_counters_separate_processes_only_one_refund(self):
        tmp = tempfile.TemporaryDirectory(prefix="rb-mp-race-")
        self.addCleanup(tmp.cleanup)
        store = str(Path(tmp.name) / "ledger.json")
        ctx = mp.get_context("fork")
        barrier = ctx.Barrier(2)
        queue = ctx.Queue()
        procs = [
            ctx.Process(target=_mp_race_worker,
                        args=(store, OTHER_TICKET, OTHER_LINE, "MP-C1", "MP-RACE-A",
                              barrier, queue)),
            ctx.Process(target=_mp_race_worker,
                        args=(store, OTHER_TICKET, OTHER_LINE, "MP-C2", "MP-RACE-B",
                              barrier, queue)),
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=60)
        for p in procs:
            if p.is_alive():
                p.terminate()
                self.fail("并发子进程超时")
        outcomes = [queue.get(timeout=10) for _ in range(2)]
        winners = [o for o in outcomes if o.get("ok")]
        self.assertEqual(len(winners), 1, outcomes)
        svc = ReturnService(store)
        state = svc.store.read()
        sids = state["tickets"][OTHER_TICKET]
        sid = sids[-1]
        ls = state["line_state"][f"{sid}::{OTHER_LINE}"]
        self.assertEqual(ls["returned_qty"], 1)
        self.assertEqual(len(state["receipts"]), 1)


def _mp_race_worker(store_path, ticket_id, line_key, counter, idem, barrier, queue):
    try:
        svc = ReturnService(store_path)
        overlay = build_sales_overlay()
        scan = svc.scan_ticket(ticket_id, sales=overlay.get(ticket_id), counter_id="MP")
        sid = scan["snapshot"]["snapshot_id"]
        barrier.wait(timeout=30)
        try:
            r = svc.confirm_return(ReturnRequest(
                ticket_id=ticket_id, line_key=line_key, qty=1, counter_id=counter,
                idempotency_key=idem, scan_id=idem, snapshot_id=sid))
            queue.put({"ok": True, "rid": r["return_id"], "counter": counter})
        except ReturnError as e:
            queue.put({"ok": False, "code": e.code, "counter": counter})
    except Exception as exc:  # noqa: BLE001
        queue.put({"ok": False, "code": "WORKER_ERROR", "err": repr(exc)})


class CorrectionScenarioTests(unittest.TestCase):
    def test_supplement_correction_freeze_other_ticket(self):
        report = run_correction_scenario()
        self.assertTrue(report["ok"], msg=json.dumps(report["checks"], ensure_ascii=False, indent=2))
        checks = report["checks"]
        self.assertTrue(checks["fixed_model_identity_verified"])
        self.assertTrue(checks["snapshot_amount_unchanged"])
        self.assertTrue(checks["prior_refund_not_overwritten"])
        self.assertTrue(checks["correction_values"])
        self.assertTrue(checks["frozen_line_rejected"])
        self.assertTrue(checks["other_ticket_folded_merged"])
        self.assertTrue(checks["voucher_and_posting_link_same_confirmed_ticket"])
        self.assertTrue(checks["ledger_reconciles"])

    def test_adopt_correction_creates_new_snapshot_without_touching_old(self):
        svc, tmp = make_service()
        self.addCleanup(tmp.cleanup)
        overlay = build_sales_overlay()
        t0 = 5000.0
        s21 = scan(svc, CORRECTION_TICKET, overlay=overlay, now=t0)
        sid = s21["snapshot"]["snapshot_id"]
        svc.confirm_return(ReturnRequest(
            ticket_id=CORRECTION_TICKET, line_key=CORRECTION_LINE, qty=1,
            idempotency_key="ADOPT-OLD", snapshot_id=sid, now=t0 + 1))
        supplement = config.DATA_DIR / "returns" / "supplements" / f"{CORRECTION_TICKET}_v2_amount_fix.png"
        self.assertTrue(supplement.exists(), "补图夹具应由 return_replay 夹具生成器产出")
        supp = svc.scan_supplement(CORRECTION_TICKET, image_path=supplement,
                                   against_snapshot_id=sid, now=t0 + 2)
        corr_id = supp["corrections"][0]["correction_id"]
        adopted = svc.adopt_correction(corr_id, now=t0 + 3)
        new_sid = adopted["snapshot_id"]
        self.assertNotEqual(new_sid, sid)
        old_snap = svc.get_snapshot(sid)
        old_line = next(it for it in old_snap["result"]["items"]
                        if f"L{it['line_nos'][0]}" == CORRECTION_LINE)
        self.assertEqual(old_line["amount_cents"], 4290, "旧快照金额不得被新图覆盖")
        new_snap = svc.get_snapshot(new_sid)
        new_line = next(it for it in new_snap["result"]["items"]
                        if f"L{it['line_nos'][0]}" == CORRECTION_LINE)
        self.assertEqual(new_line["amount_cents"], 4390)
        receipts = svc.list_receipts()
        self.assertEqual(len(receipts), 1)
        self.assertEqual(receipts[0]["snapshot_id"], sid)


class Replay60Tests(unittest.TestCase):
    def test_builtin_dataset_has_exactly_60_records(self):
        ds = build_dataset()
        self.assertEqual(ds["record_count"], 60)
        self.assertEqual(len(ds["records"]), 60)
        self.assertTrue(any(r.get("parallel_group") for r in ds["records"]))
        self.assertTrue(any(r.get("duplicate_of") for r in ds["records"]))

    def test_replay_60_invariants_and_p95(self):
        ds = build_dataset()
        with tempfile.TemporaryDirectory(prefix="rb-replay-test-") as td:
            report = run_replay(ds, store_path=Path(td) / "ledger.json", mixed_check=False)
        self.assertTrue(report["ok"], msg=json.dumps(report["gates"], ensure_ascii=False))
        self.assertEqual(report["checks"]["record_count"], 60)
        self.assertTrue(report["checks"]["idempotency_ok"])
        self.assertTrue(report["checks"]["concurrency_exactly_one_ok"])
        self.assertTrue(report["checks"]["money_tie_out_ok"])
        self.assertLess(report["latency"]["p95_ms"], 150.0,
                        msg=f"P95={report['latency']['p95_ms']}ms 超过 150ms")
        # 累计退款逐分扣合：所有行余额非负，退完的行与票面相等
        for row in report["reconciliation"]["line_rows"]:
            self.assertTrue(row["ok"], row)
        self.assertGreater(report["reconciliation"]["total_refunded_cents"], 0)

    def test_engine_accepts_external_records_with_duplicates(self):
        overlay = {"T001": {"L6": {"qty": 1, "unit_cents": 2008}}}
        records = [
            {"record_id": "X1", "ticket_id": "T001", "line_key": "L6", "qty": 1,
             "counter_id": "C9", "idempotency_key": "EXT-1", "scan_id": "EXT-S1", "ts": 1.0},
            {"record_id": "X2", "ticket_id": "T001", "line_key": "L6", "qty": 1,
             "counter_id": "C9", "idempotency_key": "EXT-1", "scan_id": "EXT-S1",
             "duplicate_of": "X1", "ts": 2.0},
            {"record_id": "X3", "ticket_id": "T001", "line_key": "L6", "qty": 1,
             "counter_id": "C9", "idempotency_key": "EXT-2", "scan_id": "EXT-S2", "ts": 3.0},
        ]
        with tempfile.TemporaryDirectory(prefix="rb-ext-") as td:
            report = run_replay({"records": records, "sales_overlay": overlay},
                                store_path=Path(td) / "ledger.json")
        res = {r["record_id"]: r for r in report["results"]}
        self.assertTrue(res["X1"]["ok"] and not res["X1"]["reused"])
        self.assertTrue(res["X2"]["ok"] and res["X2"]["reused"])
        self.assertEqual(res["X1"]["return_id"], res["X2"]["return_id"])
        # 最后一件已被 X1 退掉，X3 必须被拒
        self.assertFalse(res["X3"]["ok"])
        self.assertEqual(res["X3"]["code"], "INSUFFICIENT_QUANTITY")

    def test_mixed_batch_score_offset_within_threshold(self):
        report = verify_mixed_batch_offsets(
            ["T001", "T002", "T021", "T022", "S01", "S02", "T017"], seed=7)
        self.assertTrue(report["ok"], report)
        self.assertLessEqual(report["max_score_diff"], config.MAX_SCORE_DIFF)
        self.assertEqual(report["max_score_diff"], 0.0)

    def test_cli_replay_main_passes_without_heavy_checks(self):
        from receiptbench.return_replay import _main
        with tempfile.TemporaryDirectory(prefix="rb-cli-") as td:
            report_path = Path(td) / "report.json"
            rc = _main(["--no-mixed", "--no-scenario", "--report", str(report_path),
                        "--ledger", str(Path(td) / "ledger.json")])
            self.assertEqual(rc, 0)
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(payload["ok"])
            self.assertLess(payload["replay"]["latency"]["p95_ms"], 150.0)


class WebApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="rb-web-test-")
        cls.svc = ReturnService(Path(cls.tmp.name) / "ledger.json")
        cls.httpd = build_server(service=cls.svc, host="127.0.0.1", port=0)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=10)
        cls.tmp.cleanup()

    def _get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=30) as r:
            return r.status, r.read().decode("utf-8"), dict(r.headers)

    def _post(self, path, body):
        req = urllib.request.Request(
            self.base + path, data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def test_index_page_and_health(self):
        st, html, _ = self._get("/")
        self.assertEqual(st, 200)
        self.assertIn("售后部分退货台", html)
        st, body, _ = self._get("/api/health")
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body)["ok"], True)

    def test_returnable_and_confirm_and_voucher(self):
        st, body, _ = self._get("/api/returnable?ticket=T001")
        self.assertEqual(st, 200)
        data = json.loads(body)
        sid = data["snapshot"]["snapshot_id"]
        self.assertTrue(any(l["line_key"] == HAPPY_LINE and l["qty"] == 3
                            for l in data["lines"]))
        st, out = self._post("/api/confirm", {
            "ticket_id": "T001", "snapshot_id": sid, "line_key": HAPPY_LINE,
            "qty": 1, "counter_id": "C01", "idempotency_key": "WEB-1",
            "scan_id": "WEB-SCAN-1"})
        self.assertEqual(st, 200, out)
        rid = out["receipt"]["return_id"]
        self.assertEqual(out["receipt"]["refund_cents"], 703)
        self.assertIn("退款凭条", out["voucher_html"])
        st, page, _ = self._get(f"/voucher/{rid}")
        self.assertEqual(st, 200)
        self.assertIn("退款凭条", page)
        self.assertIn(rid, page)
        # 重复提交回原回执
        st, dup = self._post("/api/confirm", {
            "ticket_id": "T001", "snapshot_id": sid, "line_key": HAPPY_LINE,
            "qty": 1, "counter_id": "C02", "idempotency_key": "WEB-1"})
        self.assertEqual(dup["receipt"]["return_id"], rid)
        self.assertTrue(dup["receipt"]["reused"])

    def test_freeze_then_confirm_rejected(self):
        st, body, _ = self._get(f"/api/returnable?ticket={CORRECTION_TICKET}")
        data = json.loads(body)
        sid = data["snapshot"]["snapshot_id"]
        st, fr = self._post("/api/freeze", {
            "snapshot_id": sid, "line_key": CORRECTION_LINE,
            "counter_id": "C07", "reason": "测试冻结"})
        self.assertEqual(st, 200, fr)
        st, out = self._post("/api/confirm", {
            "ticket_id": CORRECTION_TICKET, "snapshot_id": sid,
            "line_key": CORRECTION_LINE, "qty": 1, "counter_id": "C08",
            "idempotency_key": "WEB-FROZEN"})
        self.assertEqual(st, 409)
        self.assertEqual(out["error"]["code"], "LINE_FROZEN")

    def test_race_demo_endpoint(self):
        st, out = self._post("/api/demo/race", {})
        self.assertEqual(st, 200, out)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["line_returned_qty"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
