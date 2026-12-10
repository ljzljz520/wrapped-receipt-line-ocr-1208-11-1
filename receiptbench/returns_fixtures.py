"""退货回放夹具的确定性生成器。

- ``sales_overlay.json``：把 POS 销售数量/单件原价挂到识读模型输出的 canonical
  行号（``L<首行号>``）上。票面金额是整行实付，故强制叙事用例满足
  ``qty * unit_cents == amount_cents``（三件同款 21.09 = 3 × 7.03）。
- ``replay_records.json``：恰好 60 笔带重复扫码/并发抢件/异常请求的退货记录。
- ``supplements/T021_v2_amount_fix.png``：用与样票同一套确定性渲染器生成的
  扫描补图，把 T021 折行商品 L9 的金额 42.90 纠正为 43.90（行号/版式不变）。

所有内容按固定种子生成，可随时重建；识读模型对这些渲染图保持零金额错误。
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from . import config
from .generate_data import _add_paper_noise, _make_spec, _render_lines
from .validate import load_fixtures

FIXTURE_DIR = config.DATA_DIR / "returns"
SUPPLEMENT_DIR = FIXTURE_DIR / "supplements"
OVERLAY_PATH = FIXTURE_DIR / "sales_overlay.json"
RECORDS_PATH = FIXTURE_DIR / "replay_records.json"

# 叙事固定用例（与需求场景一一对应）
HAPPY_TICKET, HAPPY_LINE = "T001", "L4"          # 好丽友巧克力味派 2109，三件同款
CORRECTION_TICKET, CORRECTION_LINE = "T021", "L9"  # 蓝月亮折行 [9,10] 4290，三件
CORRECTION_OLD_CENTS = 4290
CORRECTION_NEW_CENTS = 4390
OTHER_TICKET, OTHER_LINE = "T022", "L7"          # 另一票同商品（折行 [7,8]）950

REPLAY_SEED = 72097003
REPLAY_RECORD_COUNT = 60
# 回放时间基准（固定，保证报告可复现）
BASE_TS = 1765300000.0


def build_sales_overlay(gt: dict | None = None, seed: int = 20261210) -> dict:
    """按票号固定随机种子给每条模型商品行分配 POS 数量与单件原价。"""
    if gt is None:
        gt, _catalog = load_fixtures()
    rng = random.Random(seed)
    overlay: dict[str, dict] = {}
    for tid, g in gt.items():
        if g.get("is_blank"):
            continue
        per_ticket: dict[str, dict] = {}
        for it in g["items"]:
            cents = int(it["amount_cents"])
            key = f"L{int(it['line_nos'][0])}"
            roll = rng.random()
            qty = 1
            if roll < 0.16 and cents % 3 == 0:
                qty = 3
            elif roll < 0.42 and cents % 2 == 0:
                qty = 2
            per_ticket[key] = {"qty": qty, "unit_cents": cents // qty}
        overlay[tid] = per_ticket
    # 显式钉住验收叙事用例
    overlay[HAPPY_TICKET][HAPPY_LINE] = {"qty": 3, "unit_cents": 2109 // 3}
    overlay[CORRECTION_TICKET][CORRECTION_LINE] = {"qty": 3, "unit_cents": 4290 // 3}
    overlay[OTHER_TICKET][OTHER_LINE] = {"qty": 1, "unit_cents": 950}
    return overlay


def render_correction_supplement(path: Path | None = None) -> Path:
    """渲染 T021 的金额纠正补图（L9 4290 -> 4390，其余版式/行号不变）。"""
    spec = _make_spec(21)
    rate = next(
        r for r in (0.03, 0.06, 0.09, 0.13)
        if int(round(spec["subtotal"] * r)) == spec["tax"]
    )
    bumped = 0
    for it in spec["items"]:
        if "蓝月亮深层洁净洗衣液" in it["name"] and it["cents"] == CORRECTION_OLD_CENTS:
            it["cents"] = CORRECTION_NEW_CENTS
            bumped += 1
    assert bumped == 1, f"应恰好纠正一条 T021 蓝月亮行，实际 {bumped}"
    spec["subtotal"] = sum(it["cents"] for it in spec["items"])
    spec["tax"] = int(round(spec["subtotal"] * rate))
    spec["total"] = spec["subtotal"] + spec["tax"]
    spec["cash"] = ((spec["total"] + 99) // 100) * 100
    spec["change"] = spec["cash"] - spec["total"]

    img, _gt = _render_lines(spec)
    img = _add_paper_noise(img, 72021021)
    out = path or (SUPPLEMENT_DIR / f"{CORRECTION_TICKET}_v2_amount_fix.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def write_overlay(overlay: dict | None = None) -> Path:
    overlay = overlay or build_sales_overlay()
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    OVERLAY_PATH.write_text(
        json.dumps(overlay, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return OVERLAY_PATH
