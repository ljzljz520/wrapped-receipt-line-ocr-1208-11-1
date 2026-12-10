"""合成纸质热敏小票并输出“人工逐行转录”真值。

生成内容是确定性的（按票号固定随机种子），渲染出的 256px 宽灰度图存 PNG，
每行文字的行框、角色与金额（整数分）同步写入 ground_truth.json，
作为后续核对与 Web 比对的基准。
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config
from .vocab import (
    LONG_NAMES,
    SHORT_NAMES,
    STORE_NAMES,
    MOTTO_LINES,
    SUMMARY_LABELS,
)

# 商品名区可用宽度（右对齐金额另算）
NAME_AREA_WIDTH = config.IMAGE_WIDTH - 2 * config.MARGIN_X - 64
# 长票/短票分界
LONG_TICKET_ITEMS = 6


@dataclass
class GTLine:
    line_no: int
    role: str
    text: str
    amount_cents: int | None
    box: list[int]  # x0,y0,x1,y1


@dataclass
class GTItem:
    item_no: int
    name: str
    amount_cents: int
    line_nos: list[int]
    folded_line_nos: list[int] = field(default_factory=list)


@dataclass
class GroundTruth:
    ticket_id: str
    image: str
    store: str
    is_blank: bool
    items: list[GTItem]
    lines: list[GTLine]
    totals: dict[str, int]
    digit_scores_hint: list[str]

    def to_dict(self) -> dict:
        return {
            "ticket_id": self.ticket_id,
            "image": self.image,
            "store": self.store,
            "is_blank": self.is_blank,
            "items": [it.__dict__ for it in self.items],
            "lines": [ln.__dict__ for ln in self.lines],
            "totals": self.totals,
            "digit_scores_hint": self.digit_scores_hint,
        }


def _font() -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(config.FONT_PATH), config.FONT_SIZE)


def _text_width(draw: ImageDraw.ImageDraw, text: str, font) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0]


def _wrap_name(draw, name: str, font) -> list[str]:
    if _text_width(draw, name, font) <= NAME_AREA_WIDTH:
        return [name]
    pieces: list[str] = []
    cur = ""
    for ch in name:
        if _text_width(draw, cur + ch, font) > NAME_AREA_WIDTH and cur:
            pieces.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        pieces.append(cur)
    return pieces


def _amount_text(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    cents = abs(cents)
    return f"{sign}{cents // 100}.{cents % 100:02d}"


def _make_spec(ticket_no: int) -> dict:
    rng = random.Random(20260101 + ticket_no)
    n_items = rng.randint(2, 9)
    long_ticket = n_items >= LONG_TICKET_ITEMS
    items: list[dict] = []
    for _ in range(n_items):
        pool = LONG_NAMES if rng.random() < 0.55 else SHORT_NAMES
        name = rng.choice(pool)
        cents = rng.randint(1, 48) * 100 + rng.choice([0, 5, 8, 9, 50, 80, 90, 99])
        items.append({"name": name, "cents": cents})
    subtotal = sum(it["cents"] for it in items)
    tax = int(round(subtotal * rng.choice([0.03, 0.06, 0.09, 0.13])))
    total = subtotal + tax
    cash = ((total + 99) // 100) * 100
    return {
        "ticket_id": f"T{ticket_no:03d}",
        "store": rng.choice(STORE_NAMES),
        "items": items,
        "subtotal": subtotal,
        "tax": tax,
        "total": total,
        "cash": cash,
        "change": cash - total,
        "long_ticket": long_ticket,
    }


def _render_lines(spec: dict, extra_bottom: int = 0,
                  blank_lines_before_tax: int = 0) -> tuple[Image.Image, GroundTruth]:
    font = _font()
    probe = Image.new("L", (config.IMAGE_WIDTH, 8), 255)
    draw = ImageDraw.Draw(probe)

    # 先排版，得到每行内容
    rows: list[dict] = []
    rows.append({"kind": "header", "text": spec["store"]})
    rows.append({"kind": "header", "text": MOTTO_LINES[0]})
    rows.append({"kind": "separator"})
    gt_items: list[GTItem] = []
    for i, it in enumerate(spec["items"], start=1):
        pieces = _wrap_name(draw, it["name"], font)
        first = True
        line_nos: list[int] = []
        folded: list[int] = []
        for piece in pieces:
            if first:
                rows.append({
                    "kind": "item", "name_piece": piece,
                    "cents": it["cents"], "first": True,
                })
                first = False
            else:
                rows.append({"kind": "continuation", "name_piece": piece})
        # 行号在渲染阶段回填，先记录 item 索引
        gt_items.append(GTItem(i, it["name"], it["cents"], line_nos, folded))
    rows.append({"kind": "separator"})
    for _ in range(blank_lines_before_tax):
        rows.append({"kind": "blank_row"})
    rows.append({"kind": "summary", "key": "total", "label": SUMMARY_LABELS["total"],
                 "cents": spec["total"]})
    rows.append({"kind": "summary", "key": "tax", "label": SUMMARY_LABELS["tax"],
                 "cents": spec["tax"]})
    rows.append({"kind": "summary", "key": "cash", "label": SUMMARY_LABELS["cash"],
                 "cents": spec["cash"]})
    rows.append({"kind": "summary", "key": "change", "label": SUMMARY_LABELS["change"],
                 "cents": spec["change"]})
    rows.append({"kind": "separator"})
    rows.append({"kind": "tail", "text": MOTTO_LINES[1]})

    height = (config.HEADER_GAP * 2 + config.LINE_HEIGHT * len(rows)
              + extra_bottom)
    img = Image.new("L", (config.IMAGE_WIDTH, height), 255)
    draw = ImageDraw.Draw(img)
    gt_lines: list[GTLine] = []
    digit_hints: list[str] = []
    item_row_index = 0
    current_gt_item: GTItem | None = None

    for row_idx, row in enumerate(rows, start=1):
        y = config.HEADER_GAP + (row_idx - 1) * config.LINE_HEIGHT + 2
        if row["kind"] == "separator":
            yy = y + config.FONT_SIZE // 2
            for x in range(config.MARGIN_X, config.IMAGE_WIDTH - config.MARGIN_X, 6):
                draw.point((x, yy), fill=0)
                draw.point((x + 1, yy), fill=0)
            box = [config.MARGIN_X, yy - 1, config.IMAGE_WIDTH - config.MARGIN_X, yy + 2]
            gt_lines.append(GTLine(row_idx, "separator", "-", None, box))
            continue

        if row["kind"] == "blank_row":
            gt_lines.append(GTLine(row_idx, "blank_row", "", None,
                                   [0, y, 0, y + config.LINE_HEIGHT]))
            continue

        if row["kind"] in ("header", "tail"):
            text = row["text"]
            tw = _text_width(draw, text, font)
            x = (config.IMAGE_WIDTH - tw) // 2
            draw.text((x, y), text, fill=0, font=font)
            gt_lines.append(GTLine(row_idx, row["kind"], text, None,
                                   [x, y, x + tw, y + config.FONT_SIZE]))
            continue

        if row["kind"] == "item":
            item_row_index += 1
            current_gt_item = gt_items[item_row_index - 1]
            current_gt_item.line_nos.append(row_idx)
            name = row["name_piece"]
            draw.text((config.MARGIN_X, y), name, fill=0, font=font)
            atext = _amount_text(row["cents"])
            aw = _text_width(draw, atext, font)
            ax = config.IMAGE_WIDTH - config.MARGIN_X - aw
            draw.text((ax, y), atext, fill=0, font=font)
            nw = _text_width(draw, name, font)
            gt_lines.append(GTLine(
                row_idx, "item", f"{name} {atext}", row["cents"],
                [config.MARGIN_X, y, ax + aw, y + config.FONT_SIZE],
            ))
            digit_hints.append(f"L{row_idx}")
            continue

        if row["kind"] == "continuation":
            name = row["name_piece"]
            draw.text((config.MARGIN_X, y), name, fill=0, font=font)
            nw = _text_width(draw, name, font)
            gt_lines.append(GTLine(
                row_idx, "continuation", name, None,
                [config.MARGIN_X, y, config.MARGIN_X + nw, y + config.FONT_SIZE],
            ))
            if current_gt_item is not None:
                current_gt_item.folded_line_nos.append(row_idx)
                current_gt_item.line_nos.append(row_idx)
            continue

        if row["kind"] == "summary":
            label = row["label"]
            draw.text((config.MARGIN_X, y), label, fill=0, font=font)
            atext = _amount_text(row["cents"])
            aw = _text_width(draw, atext, font)
            ax = config.IMAGE_WIDTH - config.MARGIN_X - aw
            draw.text((ax, y), atext, fill=0, font=font)
            lw = _text_width(draw, label, font)
            gt_lines.append(GTLine(
                row_idx, "summary", f"{label} {atext}", row["cents"],
                [config.MARGIN_X, y, ax + aw, y + config.FONT_SIZE],
            ))
            digit_hints.append(f"L{row_idx}")

    totals = {
        "subtotal": spec["subtotal"],
        "tax": spec["tax"],
        "total": spec["total"],
        "cash": spec["cash"],
        "change": spec["change"],
    }
    gt = GroundTruth(
        ticket_id=spec["ticket_id"], image=f"{spec['ticket_id']}.png",
        store=spec["store"], is_blank=False, items=gt_items,
        lines=gt_lines, totals=totals, digit_scores_hint=digit_hints,
    )
    return img, gt


def _add_paper_noise(img: Image.Image, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.asarray(img, dtype=np.uint8).copy()
    # 稀疏椒盐噪点，模拟热敏纸颗粒（密度足够低，不粘连数字笔画）
    noise = rng.random(arr.shape)
    arr[noise < 0.00025] = 0
    arr[noise > 0.9997] = 255
    return Image.fromarray(arr)


def generate_all() -> dict:
    config.ensure_dirs()
    catalog: list[dict] = []
    ground_truth: dict[str, dict] = {}

    for no in range(1, config.N_NORMAL_TICKETS + 1):
        spec = _make_spec(no)
        img, gt = _render_lines(spec)
        img = _add_paper_noise(img, 9000 + no)
        out = config.DATA_DIR / "tickets" / gt.image
        img.save(out)
        ground_truth[gt.ticket_id] = gt.to_dict()
        catalog.append({
            "ticket_id": gt.ticket_id,
            "image": f"tickets/{gt.image}",
            "long_ticket": spec["long_ticket"],
            "n_items": len(spec["items"]),
            "has_folded": bool(next((i for i in gt.items if i.folded_line_nos), None)),
        })

    _generate_blanks(ground_truth, catalog)
    _generate_special_pair(ground_truth, catalog)

    (config.DATA_DIR / "ground_truth.json").write_text(
        json.dumps(ground_truth, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (config.DATA_DIR / "catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"tickets": len(catalog), "ground_truth": len(ground_truth)}


def _generate_blanks(ground_truth: dict, catalog: list[dict]) -> None:
    for i in range(1, config.N_BLANK_IMAGES + 1):
        tid = f"B{i:02d}"
        rng = np.random.default_rng(300 + i)
        h = int(rng.integers(220, 420))
        arr = np.full((h, config.IMAGE_WIDTH), 255, dtype=np.uint8)
        noise = rng.random(arr.shape)
        arr[noise > 0.9995] = 200
        img = Image.fromarray(arr)
        rel = f"blanks/{tid}.png"
        img.save(config.DATA_DIR / rel)
        gt = GroundTruth(tid, f"{tid}.png", "", True, [], [], {}, [])
        ground_truth[tid] = gt.to_dict()
        catalog.append({"ticket_id": tid, "image": rel, "long_ticket": False,
                        "n_items": 0, "has_folded": False, "is_blank": True})


def _generate_special_pair(ground_truth: dict, catalog: list[dict]) -> None:
    """S01/S02：商品区行框几乎重合的两张热敏票。

    S01 在允许区域内剪掉底部（税额行随裁边一起缺失），S02 完整带税额。
    两张票商品块逐行同坐标，只有摘要金额不同，用来检验补图时不能串票。
    """
    rng = random.Random(77001)
    base_items = [
        {"name": "桶装泡面", "cents": 650},
        {"name": "三只松鼠每日坚果", "cents": 1290},
        {"name": "冰镇可乐", "cents": 350},
        {"name": "蓝月亮深层洁净洗衣液", "cents": 2990},
    ]
    pair_specs = []
    for pid, tax_rate in zip(config.SPECIAL_PAIR_IDS, (0.06, 0.09)):
        items = [dict(it) for it in base_items]
        # 金额略微不同，保证即使行框重合也无法靠坐标把 S02 的税额补到 S01
        for j, it in enumerate(items):
            it["cents"] += (0 if pid == "S01" else 10 * (j + 1))
        subtotal = sum(it["cents"] for it in items)
        tax = int(round(subtotal * tax_rate))
        total = subtotal + tax
        cash = ((total + 99) // 100) * 100
        pair_specs.append({
            "ticket_id": pid, "store": "幸福便利店", "items": items,
            "subtotal": subtotal, "tax": tax, "total": total,
            "cash": cash, "change": cash - total, "long_ticket": False,
        })

    for spec in pair_specs:
        # 加长热敏纸尾部留白并在税额前加空行，使 S01 的裁剪点能落在
        # 票面内容区底部 30% 允许区域内
        img, gt = _render_lines(
            spec, extra_bottom=config.LINE_HEIGHT * 4,
            blank_lines_before_tax=2,
        )
        img = _add_paper_noise(img, 77000 + int(spec["ticket_id"][1:]))
        if spec["ticket_id"] == "S01":
            # 找税额行，在其上方裁断。允许区域 = 有效内容区底部 30%
            # （其下方的留白是热敏纸自然走纸边，不属于票面内容）
            tax_line = next(ln for ln in gt.lines if ln.role == "summary"
                            and "税额" in ln.text)
            cut_y = tax_line.box[1] - 4
            content_bottom = max(ln.box[3] for ln in gt.lines)
            allowed_top = int(round(
                gt.lines[0].box[1] + (content_bottom - gt.lines[0].box[1]) * 0.70
            ))
            assert cut_y >= allowed_top, (
                f"裁剪位置必须落在内容区底部 30% 允许区域: cut={cut_y} top={allowed_top}"
            )
            spec["cut_region"] = [allowed_top, content_bottom]
            spec["cut_y"] = cut_y
            img = img.crop((0, 0, config.IMAGE_WIDTH, cut_y))
            kept_lines = [ln for ln in gt.lines if ln.box[3] <= cut_y]
            gt.lines = kept_lines
            gt.items = [it for it in gt.items
                        if all(no <= kept_lines[-1].line_no for no in it.line_nos)]
            gt.totals = {k: v for k, v in gt.totals.items() if k in ("subtotal",)}
            gt.digit_scores_hint = [h for h in gt.digit_scores_hint
                                    if int(h[1:]) <= kept_lines[-1].line_no]
        rel = f"special/{gt.ticket_id}.png"
        img.save(config.DATA_DIR / rel)
        ground_truth[gt.ticket_id] = gt.to_dict()
        catalog.append({
            "ticket_id": gt.ticket_id, "image": rel, "long_ticket": False,
            "n_items": len(spec["items"]),
            "has_folded": bool(next((i for i in gt.items if i.folded_line_nos), None)),
            "is_special": True,
            "cropped": spec["ticket_id"] == "S01",
            "cut_region": spec.get("cut_region"),
            "cut_y": spec.get("cut_y"),
        })
