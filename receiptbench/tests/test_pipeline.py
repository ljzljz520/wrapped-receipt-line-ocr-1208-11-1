"""实验台测试套件（纯标准库 unittest，无需 pytest）。

覆盖：
- 80 张样票 + S01/S02 逐张识读对人工真值零误差（商品名/金额/折行/摘要）；
- 窄纸折两行的长名必须合并成一项，不拆成两条；
- 空白票判定；
- 双进程混批与逐张单跑逐位置信度偏差 <= 0.0002、金额一分不差、权重校验和一致；
- S01/S02 补图隔离，不串票、不把 S02 税额补到裁剪票 S01；
- 每种切批方式的金额行都能反查到逐张单跑来源图；
- 四核吞吐门槛（仅在能绑核时校验 fps 数值，CI 无 taskset 时只校验结构）。
"""
from __future__ import annotations

import unittest

from receiptbench import config
from receiptbench.model import recognize
from receiptbench.validate import validate_all, load_fixtures
from receiptbench.pipeline import (
    build_schemes,
    run_single,
    run_mixed_batch,
    reconcile,
    verify_patch_isolation,
)
from PIL import Image


class OCRGroundTruthTests(unittest.TestCase):
    def test_zero_mismatches_against_transcription(self):
        report = validate_all()
        self.assertTrue(
            report.ok,
            msg=f"识读与人工真值不一致：{report.problems[:10]}",
        )
        self.assertEqual(report.amount_ok, report.n_amounts)
        self.assertEqual(report.fold_ok, report.n_folds)
        self.assertEqual(report.total_ok, report.n_totals)

    def test_long_names_fold_into_single_item(self):
        gt, catalog = load_fixtures()
        folded_tickets = [
            tid for tid, e in catalog.items()
            if not e.get("is_blank") and e.get("has_folded")
        ]
        self.assertTrue(folded_tickets, "应至少存在一张含折行长名的票")
        for tid in folded_tickets:
            entry = catalog[tid]
            result = recognize(Image.open(config.DATA_DIR / entry["image"]), tid)
            for g_item, r_item in zip(gt[tid]["items"], result.items):
                if g_item["folded_line_nos"]:
                    self.assertEqual(g_item["name"], r_item.name)
                    self.assertEqual(
                        list(g_item["line_nos"]), list(r_item.line_nos),
                        msg=f"{tid} 折行必须并入同一项而非拆成两条",
                    )
                    self.assertTrue(r_item.folded_line_nos)

    def test_blank_tickets_detected(self):
        _, catalog = load_fixtures()
        blanks = [tid for tid, e in catalog.items() if e.get("is_blank")]
        self.assertEqual(len(blanks), config.N_BLANK_IMAGES)
        for tid in blanks:
            result = recognize(
                Image.open(config.DATA_DIR / catalog[tid]["image"]), tid
            )
            self.assertTrue(result.is_blank)
            self.assertEqual(result.items, [])
            self.assertEqual(result.totals, {})


class ReconciliationTests(unittest.TestCase):
    def test_all_schemes_reconcile_exactly(self):
        for scheme in build_schemes():
            with self.subTest(scheme=scheme.scheme_id):
                _, catalog = load_fixtures()
                jobs = [(tid, catalog[tid]["image"]) for tid in scheme.order]
                single = {tid: run_single(tid, rel) for tid, rel in jobs}
                batch = run_mixed_batch(jobs)
                recon = reconcile(single, batch)
                self.assertLessEqual(
                    recon["max_score_diff"], config.MAX_SCORE_DIFF
                )
                self.assertTrue(recon["cent_exact"])
                # 同一份权重：两条流水线校验和必须相同且非空
                self.assertTrue(recon["weights_checksum"])
                self.assertEqual(
                    recon["weights_checksum"],
                    next(iter(batch.values())).data["weights_checksum"],
                )

    def test_every_scheme_contains_all_blanks_and_specials(self):
        for scheme in build_schemes():
            ids = set(scheme.order)
            for blank in range(1, config.N_BLANK_IMAGES + 1):
                self.assertIn(f"B{blank:02d}", ids)
            self.assertIn("S01", ids)
            self.assertIn("S02", ids)
            # S01/S02 必须同批且相邻，便于检验行框近重合时的补图隔离
            self.assertEqual(
                abs(scheme.order.index("S01") - scheme.order.index("S02")), 1
            )

    def test_amount_lines_traceable_to_single_source(self):
        _, catalog = load_fixtures()
        for scheme in build_schemes():
            jobs = [(tid, catalog[tid]["image"]) for tid in scheme.order]
            single = {tid: run_single(tid, rel) for tid, rel in jobs}
            for tid, run in single.items():
                if run.is_blank:
                    continue
                for line_key, trace in run.amount_trace.items():
                    self.assertEqual(
                        trace["source_image"], catalog[tid]["image"],
                        msg=f"{scheme.scheme_id}/{tid} 金额行无法反查来源图",
                    )
                    self.assertIsNotNone(trace["amount_cents"])


class PatchIsolationTests(unittest.TestCase):
    def test_cropped_s01_never_gets_s02_tax(self):
        _, catalog = load_fixtures()
        scheme = next(s for s in build_schemes() if s.scheme_id == "A")
        jobs = [(tid, catalog[tid]["image"]) for tid in scheme.order]
        single = {tid: run_single(tid, rel) for tid, rel in jobs}
        verdict = verify_patch_isolation(single)
        self.assertTrue(verdict["present"])
        self.assertTrue(verdict["ok"], msg=verdict)
        self.assertEqual(verdict["leaked_tax_lines"], [])
        self.assertEqual(verdict["cross_ticket_equal_amount_lines"], [])
        # S01 裁剪后只剩合计，S02 四行摘要齐全
        self.assertEqual(set(single["S01"].data["totals"]), {"total"})
        self.assertEqual(
            set(single["S02"].data["totals"]),
            {"total", "tax", "cash", "change"},
        )


class ThroughputTests(unittest.TestCase):
    def test_benchmark_report_structure(self):
        from receiptbench.benchmark import _all_jobs
        jobs = _all_jobs()
        self.assertTrue(jobs)
        self.assertTrue(all(not tid.startswith("B") for tid, _ in jobs))

    def test_four_core_throughput_meets_gate(self):
        import shutil
        from receiptbench.benchmark import run_pinned
        if shutil.which("taskset") is None:
            self.skipTest("环境无 taskset，无法绑定四核考核吞吐")
        report = run_pinned()
        self.assertLessEqual(report.cores, config.THROUGHPUT_CORES)
        self.assertGreaterEqual(report.fps, config.THROUGHPUT_REQUIRED_FPS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
