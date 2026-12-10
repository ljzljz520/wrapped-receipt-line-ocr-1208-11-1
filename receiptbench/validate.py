"""逐张识读结果对“人工逐行转录”真值的核对。

口径：
- 商品名、金额（整数分）、折行行号逐项核对；窄纸折成两行的商品必须合并成一项。
- 摘要金额按票面实际打印的键核对（小计 subtotal 从不打印，自动跳过）。
- 裁剪票 S01 真值里只保留其实际存在的行，按票号核回，不拿 S02 的税额补齐。
"""
from __future__ import annotations

import collections
import json
from dataclasses import dataclass, field

from PIL import Image

from . import config
from .model import recognize


@dataclass
class ValidationReport:
    n_tickets: int = 0
    item_count_ok: int = 0
    amount_ok: int = 0
    fold_ok: int = 0
    total_ok: int = 0
    n_amounts: int = 0
    n_folds: int = 0
    n_totals: int = 0
    problems: list[tuple] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def summary(self) -> dict:
        return {
            "tickets": self.n_tickets,
            "item_count_ok": f"{self.item_count_ok}/{self.n_tickets}",
            "amount_ok": f"{self.amount_ok}/{self.n_amounts}",
            "fold_ok": f"{self.fold_ok}/{self.n_folds}",
            "total_ok": f"{self.total_ok}/{self.n_totals}",
            "problems": len(self.problems),
        }


def load_fixtures() -> tuple[dict, dict]:
    data = config.DATA_DIR
    gt = json.loads((data / "ground_truth.json").read_text(encoding="utf-8"))
    catalog = {
        e["ticket_id"]: e
        for e in json.loads((data / "catalog.json").read_text(encoding="utf-8"))
    }
    return gt, catalog


def validate_all() -> ValidationReport:
    gt_all, catalog = load_fixtures()
    report = ValidationReport()
    for tid, entry in catalog.items():
        gt = gt_all[tid]
        if entry.get("is_blank"):
            continue
        report.n_tickets += 1
        result = recognize(Image.open(config.DATA_DIR / entry["image"]), tid)
        if len(result.items) == len(gt["items"]):
            report.item_count_ok += 1
        else:
            report.problems.append(
                (tid, "item-count", len(gt["items"]), len(result.items))
            )
        for g_item, r_item in zip(gt["items"], result.items):
            report.n_amounts += 1
            report.n_folds += 1
            if g_item["name"] != r_item.name:
                report.problems.append(
                    (tid, "name", g_item["name"], r_item.name)
                )
            if g_item["amount_cents"] == r_item.amount_cents:
                report.amount_ok += 1
            else:
                report.problems.append(
                    (tid, "amount", g_item["amount_cents"], r_item.amount_cents)
                )
            if list(g_item["folded_line_nos"]) == list(r_item.folded_line_nos):
                report.fold_ok += 1
            else:
                report.problems.append(
                    (tid, "fold", g_item["folded_line_nos"], r_item.folded_line_nos)
                )
        for key, g_cents in gt["totals"].items():
            if key == "subtotal":  # 小计不打印，无票面可核
                continue
            report.n_totals += 1
            r_cents = result.totals.get(key)
            if r_cents == g_cents:
                report.total_ok += 1
            else:
                report.problems.append((tid, "total", key, g_cents, r_cents))
    return report


if __name__ == "__main__":
    report = validate_all()
    print(json.dumps(report.summary(), ensure_ascii=False, indent=2))
    kinds = collections.Counter(p[1] for p in report.problems)
    print("kinds:", dict(kinds))
    for problem in report.problems:
        print(problem)
    raise SystemExit(0 if report.ok else 1)
