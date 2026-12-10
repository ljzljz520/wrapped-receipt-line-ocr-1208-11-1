"""把识读结果的行框画到小票图上，供 Web 左右并排肉眼比对。

逐张单跑与混批共用同一套绘制逻辑：每个行框按角色着色，框旁标注角色与金额，
折行续行用虚线框，裁剪票 S01 缺失的摘要行自然不画（不会拿 S02 补齐）。
"""
from __future__ import annotations

import io

from PIL import Image, ImageDraw

from .model import (
    ROLE_CONTINUATION,
    ROLE_ITEM,
    ROLE_SEPARATOR,
    ROLE_SUMMARY,
)

ROLE_COLORS = {
    ROLE_ITEM: (200, 40, 40),
    ROLE_CONTINUATION: (40, 110, 200),
    ROLE_SUMMARY: (30, 140, 60),
    ROLE_SEPARATOR: (150, 150, 150),
}
DEFAULT_COLOR = (110, 110, 110)


def render_annotated(image: Image.Image, payload: dict) -> bytes:
    """在小票图上绘制行框，返回 PNG 字节。"""
    img = image.convert("RGB")
    draw = ImageDraw.Draw(img)
    for line in payload["lines"]:
        x0, y0, x1, y1 = line["x0"], line["y0"], line["x1"], line["y1"]
        color = ROLE_COLORS.get(line["role"], DEFAULT_COLOR)
        if line["role"] == ROLE_CONTINUATION:
            for x in range(x0, x1, 4):
                draw.line([(x, y0), (min(x + 2, x1), y0)], fill=color, width=1)
                draw.line([(x, y1), (min(x + 2, x1), y1)], fill=color, width=1)
            draw.line([(x0, y0), (x0, y1)], fill=color, width=1)
            draw.line([(x1, y0), (x1, y1)], fill=color, width=1)
        else:
            draw.rectangle([x0, y0, x1, y1], outline=color, width=1)
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()
