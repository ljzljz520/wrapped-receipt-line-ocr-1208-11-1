"""同一套确定性识读模型：行框检测 + 字符识读 + 商品/金额解析。

逐张单跑与双进程混批都调用本模块，保证“同一套权重、同一套模型”。
模型完全确定性：同一张图在任何进程里反复推理，逐字符置信度逐位一致。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
from PIL import Image

from . import config, glyphs
from .vocab import SUMMARY_LABELS, all_item_names, STORE_NAMES, MOTTO_LINES

# 行角色
ROLE_HEADER = "header"
ROLE_SEPARATOR = "separator"
ROLE_ITEM = "item"
ROLE_CONTINUATION = "continuation"
ROLE_SUMMARY = "summary"
ROLE_TAIL = "tail"
ROLE_BLANK = "blank"

_SUMMARY_ROLES = {
    SUMMARY_LABELS["total"]: "total",
    SUMMARY_LABELS["tax"]: "tax",
    SUMMARY_LABELS["cash"]: "cash",
    SUMMARY_LABELS["change"]: "change",
}

# 词表校正：单字模板在噪声下偶发误识，整词编辑距离能把偶发错字拉回
_LEXICON: list[str] | None = None


def _lexicon() -> list[str]:
    global _LEXICON
    if _LEXICON is None:
        _LEXICON = (
            list(_SUMMARY_ROLES)
            + all_item_names()
            + STORE_NAMES
            + MOTTO_LINES
        )
    return _LEXICON


def _edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(
                prev[j] + 1,
                cur[j - 1] + 1,
                prev[j - 1] + (ca != cb),
            ))
        prev = cur
    return prev[-1]


def _match_lexicon(text: str, scores: list[float] | None = None) -> str:
    """把整段识读文本校正到词表中最接近的词，差异过大则返回原文。

    优先同长度词（吸收等长误识字），再尝试词表词作为原文子串/超串的情况
    （吸收标签尾部粘连的噪声字符）；2 字摘要标签容许 1 个误识字。
    """
    if not text:
        return text
    best_word, best_dist = text, len(text) + 1
    # 同长度整词匹配
    for word in _lexicon():
        if len(word) != len(text):
            continue
        dist = _edit_distance(text, word)
        if dist < best_dist:
            best_word, best_dist = word, dist
    # 标签尾部粘连噪声：仅 2 字摘要标签允许作为子串窗口命中。商品名之间存在
    # 包含关系（“五号电池”⊂“南孚五号电池四粒装”、“纯牛奶”⊂“伊利纯牛奶礼盒装”），
    # 若对长名做子串收缩会丢掉前缀，故商品名一律不走子串替换。
    if best_dist > 1:
        for word in _SUMMARY_ROLES:
            if len(word) >= len(text) or len(word) < 2:
                continue
            for i in range(len(text) - len(word) + 1):
                dist = _edit_distance(text[i:i + len(word)], word)
                if dist < best_dist:
                    best_word, best_dist = word, dist
    if best_dist > len(text):
        return text
    if len(best_word) <= 2 and best_dist <= 1:
        return best_word
    tolerance = max(1, len(best_word) // 3)
    return best_word if best_dist <= tolerance else text


@dataclass
class LineBox:
    line_no: int
    x0: int
    y0: int
    x1: int
    y1: int
    role: str
    text: str
    amount: float | None = None
    amount_cents: int | None = None
    digit_scores: list[float] = field(default_factory=list)
    summary_key: str | None = None


@dataclass
class Item:
    item_no: int
    name: str
    amount: float
    amount_cents: int
    # 合并进来的折行行号（首行之外的部分）
    folded_line_nos: list[int]
    line_nos: list[int]
    line_boxes: list[LineBox]


@dataclass
class ReceiptResult:
    ticket_id: str
    width: int
    height: int
    is_blank: bool
    lines: list[LineBox]
    items: list[Item]
    totals: dict[str, int]
    # 票面上每个金额数字（含小数点判断）的逐位置信度，按票号即可核回
    digit_scores: dict[str, list[float]]
    weights_checksum: str

    def to_dict(self) -> dict:
        return {
            "ticket_id": self.ticket_id,
            "width": self.width,
            "height": self.height,
            "is_blank": self.is_blank,
            "lines": [asdict(line) for line in self.lines],
            "items": [
                {
                    "item_no": it.item_no,
                    "name": it.name,
                    "amount": it.amount,
                    "amount_cents": it.amount_cents,
                    "folded_line_nos": it.folded_line_nos,
                    "line_nos": it.line_nos,
                }
                for it in self.items
            ],
            "totals": self.totals,
            "digit_scores": self.digit_scores,
            "weights_checksum": self.weights_checksum,
        }


# 进程内只加载一次权重
_CACHE: tuple[str, np.ndarray, str] | None = None


def _weights() -> tuple[str, np.ndarray, str]:
    global _CACHE
    if _CACHE is None:
        _CACHE = glyphs.load_weights()
    return _CACHE


def _binarize(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    return gray < config.BIN_THRESHOLD


def _detect_line_bands(ink: np.ndarray) -> list[tuple[int, int, bool]]:
    """检测行带，返回 [(y0, y1, 是否分隔线), ...]，按 y 排序且行号连续。

    文字行走行墨迹占比阈值；分隔虚线是横跨 >=55% 宽度但行数很少的稀疏墨迹，
    单独扫描后与文字行带合并，保证输出行号与票面渲染行号一一对应。
    """
    row_ink = ink.sum(axis=1)
    active = row_ink > ink.shape[1] * config.LINE_INK_RATIO
    bands: list[tuple[int, int, bool]] = []
    y = 0
    h = len(active)
    while y < h:
        if not active[y]:
            y += 1
            continue
        y0 = y
        gap = 0
        while y < h and gap <= config.LINE_MERGE_GAP:
            y += 1
            gap = 0 if y < h and active[y] else gap + 1
        y1 = y - gap
        if y1 > y0:
            band = ink[y0:y1, :]
            is_sep = _is_separator(band)
            bands.append((y0, y1, is_sep))

    # 分隔虚线：横跨 >=55% 宽度但只有 1~2 行墨迹的稀疏行（不与文字行带重叠）
    text_rows = np.zeros(h, dtype=bool)
    for y0, y1, _ in bands:
        text_rows[y0:y1] = True
    sep_bands: list[tuple[int, int, bool]] = []
    y = 0
    while y < h:
        if text_rows[y] or row_ink[y] == 0:
            y += 1
            continue
        y0 = y
        while y < h and row_ink[y] > 0 and not text_rows[y]:
            y += 1
        y1 = y
        if y1 - y0 <= 6:
            band = ink[y0:y1, :]
            cols = np.where(band.sum(axis=0) > 0)[0]
            # 真分隔虚线：横跨 >=55% 宽且墨点数 >=40（文字行底部毛刺只有 ~20）
            if (len(cols)
                    and (cols.max() - cols.min() + 1) >= ink.shape[1] * 0.55
                    and int(band.sum()) >= 40):
                sep_bands.append((y0, y1, True))
    bands.extend(sep_bands)
    bands.sort(key=lambda b: b[0])
    return bands


def _ink_runs(ink_band: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    """按墨迹列间隙切出连续墨迹段（数字/标点用）。"""
    col_ink = ink_band.sum(axis=0)
    active = col_ink > 0
    runs: list[tuple[int, int, np.ndarray]] = []
    x = 0
    w = len(active)
    while x < w:
        if not active[x]:
            x += 1
            continue
        x0 = x
        while x < w and active[x]:
            x += 1
        sub = ink_band[:, x0:x]
        ys, _ = np.where(sub)
        if len(ys):
            runs.append((x0, x, sub[ys.min():ys.max() + 1, :]))
    return runs


def _despeckle(win: np.ndarray, min_area: int = 4) -> np.ndarray:
    """8-邻域连通域去散点：丢弃像素数 < min_area 的独立墨块。

    热敏纸椒盐噪点偶尔落在“一”这类横笔画附近，把 2px 高的笔画窗口撑高
    成 8px 导致误识。窗口仅约 20px 宽，用两遍式 union-find 连通域标注
    （纯 numpy/列表，无 scipy 依赖），比逐像素 Python 泛洪快一个数量级，
    结果与泛洪完全一致：8-邻接关系和最小面积判定都不变。
    """
    h, w = win.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent: list[int] = [0]

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != x:
            parent[x], x = root, parent[x]
        return root

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    nxt = 1
    for r in range(h):
        for c in range(w):
            if not win[r, c]:
                continue
            nbrs = []
            for dr in (-1, 0):
                for dc in (-1, 0, 1):
                    nr, nc = r + dr, c + dc
                    if dr == 0 and dc == 0:
                        continue
                    if 0 <= nr < h and 0 <= nc < w and labels[nr, nc]:
                        nbrs.append(labels[nr, nc])
            if not nbrs:
                labels[r, c] = nxt
                parent.append(nxt)
                nxt += 1
            else:
                root = min(find(n) for n in nbrs)
                labels[r, c] = root
                for n in nbrs:
                    union(root, n)

    if nxt == 1:
        return np.zeros_like(win)
    flat = labels.ravel()
    counts = np.bincount(flat[flat > 0])
    keep_roots = {root for root in range(1, nxt)
                  if counts[find(root)] >= min_area}
    if not keep_roots:
        return np.zeros_like(win)
    keep = np.zeros(nxt, dtype=bool)
    for root in range(1, nxt):
        if find(root) in keep_roots:
            keep[root] = True
    return win & keep[labels]


def _cjk_cells(ink_band: np.ndarray, x_end: int) -> list[tuple[int, int, np.ndarray]]:
    """左区商品名/标签切字，返回 [(x0, x1, 位图), ...]。

    文泉驿正黑是严格等宽字，正常行里 CJK 各占一个 20px advance 网格，按网格
    取窗、墨迹紧裁切即可（汉字内部空白列不能再切，否则拆碎整字）。

    唯一例外是票面里的半角字母对“AD”：两个字母共占一个 20px 网格，且字母
    墨迹只有 14~15px 高、明显矮于 CJK 的 16~17px。当某网格内所有墨迹段都
    <=15px 高且至少两段时判定为字母行，整行改用“矮段直出字母、高片段按
    13px 归并成 CJK”的方式切分（该判据在全量样票上对 CJK 零误伤）。

    散点去噪保证“一”等横笔画不被孤立噪点撑高；网格只取到最后一个真实墨段，
    远离正文的孤立噪点块不会被当成字。
    """
    band = _despeckle(ink_band)
    runs = [
        (a, b, g) for a, b, g in _ink_runs(band)
        if b <= x_end and g.shape[0] >= 3 and g.shape[1] >= 3
    ]
    if _has_letter_cell(runs):
        return _letter_row_cells(band, runs, x_end)
    return _grid_cells(band, runs)


def _has_letter_cell(runs: list[tuple[int, int, np.ndarray]]) -> bool:
    x = config.MARGIN_X
    name_end = config.MARGIN_X + 8 * config.CJK_ADVANCE
    while x < name_end:
        ov = [g for a, b, g in runs if b > x and a < x + config.CJK_ADVANCE]
        if len(ov) >= 2 and all(g.shape[0] <= 15 for g in ov):
            return True
        x += config.CJK_ADVANCE
    return False


def _grid_cells(
    band: np.ndarray,
    runs: list[tuple[int, int, np.ndarray]],
) -> list[tuple[int, int, np.ndarray]]:
    if not runs:
        return []
    last_ink = runs[-1][1]
    cells: list[tuple[int, int, np.ndarray]] = []
    x = config.MARGIN_X
    while x < last_ink:
        window = band[:, x:x + config.CJK_ADVANCE]
        if window.any():
            ys, xs2 = np.where(window)
            if xs2.max() - xs2.min() + 1 >= 10 and ys.max() - ys.min() + 1 >= 2:
                glyph = window[ys.min():ys.max() + 1, xs2.min():xs2.max() + 1]
                cells.append((x, x + config.CJK_ADVANCE, glyph))
        x += config.CJK_ADVANCE
    return cells


def _letter_row_cells(
    band: np.ndarray,
    runs: list[tuple[int, int, np.ndarray]],
    x_end: int,
) -> list[tuple[int, int, np.ndarray]]:
    """含半角字母（AD）的行：矮墨迹段直出为字母，高片段按 13px 归并成 CJK。"""
    cells: list[tuple[int, int, np.ndarray]] = []
    i = 0
    while i < len(runs):
        a, b, g = runs[i]
        if g.shape[0] <= 15:
            cells.append((a, b, g))
            i += 1
            continue
        j = i
        bx0, bx1 = a, b
        while j + 1 < len(runs):
            na, nb, ng = runs[j + 1]
            if ng.shape[0] <= 15 or nb - bx0 >= 13:
                break
            bx1 = nb
            j += 1
        sub = band[:, bx0:bx1]
        ys, xs2 = np.where(sub)
        cells.append((bx0, bx1, sub[ys.min():ys.max() + 1,
                                   xs2.min():xs2.max() + 1]))
        i = j + 1
    # 兜底：补回高度 <3、未进 runs 的横笔画“一”
    x = config.MARGIN_X
    while x < x_end:
        window = band[:, x:x + config.CJK_ADVANCE]
        if window.any():
            ys, xs2 = np.where(window)
            w, h = xs2.max() - xs2.min() + 1, ys.max() - ys.min() + 1
            covered = any(b > x and a < x + config.CJK_ADVANCE for a, b, _ in runs)
            if not covered and w >= 10 and h >= 2:
                cells.append((x, x + config.CJK_ADVANCE,
                              window[ys.min():ys.max() + 1,
                                     xs2.min():xs2.max() + 1]))
        x += config.CJK_ADVANCE
    cells.sort(key=lambda c: c[0])
    return cells


def _components_in_band(ink_band: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    """行内全部组件：左区 CJK 网格字 + 右区数字墨迹段，按 x 排序。"""
    runs = _ink_runs(ink_band)
    if not runs:
        return []
    # 过滤 1~2px 的椒盐噪点（真数字高 >=12px，小数点 3x3）
    runs = [r for r in runs if r[2].shape[0] >= 3 and r[2].shape[1] >= 3]
    if not runs:
        return []
    # 右区右对齐到票边：从最右端墨迹向左收集，数字偶尔粘连成宽组件
    # （如 44），只要紧邻右区且不含 CJK 高度特征就继续纳入。
    # 起点锚定在商品名物理右边界（8 个 20px 网格 = 174）之后：长名把首
    # 个数字顶到 x~193 时仍能纳入，而名字区最后一个字（止于 173）不会误收。
    right_anchor = config.MARGIN_X + 8 * config.CJK_ADVANCE  # 174
    right: list[tuple[int, int, np.ndarray]] = []
    for idx in range(len(runs) - 1, -1, -1):
        run = runs[idx]
        if not right:
            # 首个组件必须落在金额区（名字区右侧），容差覆盖粘连变宽数字
            if run[0] < right_anchor:
                break
            right.insert(0, run)
            continue
        gap = right[0][0] - run[1]
        if gap >= 8:  # 名字区与金额区之间的留白
            break
        right.insert(0, run)
    left_end = right[0][0] if right else ink_band.shape[1]
    # CJK 网格只覆盖右区起点之前的完整网格，避免把右区首数字包进网格窗
    grid_end = left_end - (left_end - config.MARGIN_X) % config.CJK_ADVANCE
    left_comps = _cjk_cells(ink_band, grid_end)
    comps = left_comps + right
    comps.sort(key=lambda c: c[0])
    return comps, left_comps, right


def _is_separator(ink_band: np.ndarray) -> bool:
    col_ink = ink_band.sum(axis=0)
    span = int((col_ink > 0).sum())
    # 占可用宽度 55% 以上且高度很小的墨迹视为分隔虚线
    return span >= ink_band.shape[1] * 0.55 and ink_band.shape[0] <= 6


def _split_regions(
    comps: list[tuple[int, int, np.ndarray]],
    left_comps: list[tuple[int, int, np.ndarray]] | None = None,
    right_comps: list[tuple[int, int, np.ndarray]] | None = None,
) -> tuple[list[tuple[int, int, np.ndarray]], list[tuple[int, int, np.ndarray]]]:
    """返回左区（标签/商品名）和右区（金额）。优先用切分时已确定的分区。"""
    if left_comps is not None and right_comps is not None:
        return left_comps, right_comps
    left = [c for c in comps if c[2].shape[1] > config.WIDE_THRESHOLD]
    right = [c for c in comps if c[2].shape[1] <= config.WIDE_THRESHOLD]
    if right and left and right[0][0] < left[-1][0]:
        return comps, []
    return left, right


def _split_digits(bitmap: np.ndarray) -> list[np.ndarray]:
    """把右区粘连的数字组件按数字 advance 细分（如相连的 44）。"""
    if bitmap.shape[1] <= config.WIDE_THRESHOLD:
        return [bitmap]
    pieces: list[np.ndarray] = []
    h, w = bitmap.shape
    # 数字墨迹宽约 9px、advance 11px；按 11px 网格从左切
    for x in range(0, w, config.DIGIT_ADVANCE):
        sub = bitmap[:, x:x + config.DIGIT_ADVANCE]
        if not sub.any():
            continue
        ys, xs2 = np.where(sub)
        glyph = sub[ys.min():ys.max() + 1, xs2.min():xs2.max() + 1]
        pieces.append(glyph)
    return pieces


def _read_amount(
    comps: list[tuple[int, int, np.ndarray]],
    charset: str, templates: np.ndarray,
) -> tuple[float, int, list[float], str, int]:
    """对右区组件读金额，返回 (元金额, 分, 逐位置信度, 文本, 金额区左边界)。"""
    if not comps:
        return 0.0, 0, [], "", 0
    chars: list[str] = []
    scores: list[float] = []
    dot_seen = False
    for cx0, cx1, bitmap in comps:
        # 右区细组件（宽度 <=6）只有小数点和数字“1”，且二者高度接近（噪点会把
        # 小数点纵向粘连到与“1”同高），几何阈值分不开，直接交给窄模板分类：
        # 点与“1”的相关分有明显间隔（点 >=0.96，“1” <=0.71）。
        if bitmap.shape[1] <= config.DOT_WIDTH:
            ch, score = glyphs.classify(bitmap, charset, templates, wide=False)
            h, w = bitmap.shape
            # 右区细组件只有小数点、负号和数字“1”。正常点/负号 h<=9；噪点偶尔
            # 把小数点纵向粘连到 h=10~15，此时它与数字“1”同高，但墨迹稀疏
            # （密度<=0.22）、对“1”模板的相关分很低（<=0.71）；真“1”是实心
            # 竖条，相关分 >=0.99。用置信度把这种“高瘦噪点”识别回小数点。
            if h >= 10:
                if ch.isdigit() and score >= 0.9:
                    chars.append(ch)
                    scores.append(score)
                elif not dot_seen:
                    dot_seen = True
                    chars.append(".")
                    scores.append(score)
                continue
            if w >= h + 2:  # 扁短横 = 负号；负号只能在金额开头
                if not chars:
                    chars.append("-")
                    scores.append(score)
                continue
            if not dot_seen:
                dot_seen = True
                chars.append(".")
                scores.append(score)
            continue
        for digit_glyph in _split_digits(bitmap):
            ch, score = glyphs.classify(digit_glyph, charset, templates, wide=False)
            if not ch.isdigit():
                return 0.0, 0, [], "", 0
            chars.append(ch)
            scores.append(score)
    if not any(c.isdigit() for c in chars):
        return 0.0, 0, [], "", 0
    # 小数点必须两侧都有数字，否则视为噪声剔除
    text = "".join(chars)
    while text.startswith("."):
        text = text[1:]
        scores.pop(0)
    amount = _parse_amount(text)
    return amount, amount[1], scores, text, comps[0][0]


def _parse_amount(text: str) -> tuple[float, int]:
    negative = text.startswith("-")
    body = text.lstrip("-").lstrip(".")
    if "." in body:
        whole, frac = body.split(".", 1)
        cents = int(whole or "0") * 100 + int((frac + "00")[:2])
    else:
        cents = int(body or "0") * 100
    cents = -cents if negative else cents
    return cents / 100.0, cents


def _read_label(comps: list[tuple[int, int, np.ndarray]],
                charset: str, templates: np.ndarray) -> tuple[str, list[float]]:
    """标签/商品名区只在 CJK+字母 模板集里分类（不含数字/标点）。

    标签区按 20px 等宽网格切分，每个网格就是一个完整字符位置；即便某字
    墨迹偏窄（窄偏旁、横笔画“一”），它仍是该网格位上的 CJK/字母，落到
    数字集反而会被误识成数字。单字误识再交给整词编辑距离校正兜底。
    """
    out: list[str] = []
    scores: list[float] = []
    for cx0, cx1, bitmap in comps:
        if bitmap.shape[1] <= 2:  # 噪声细刺
            continue
        ch, score = glyphs.classify(bitmap, charset, templates, wide=True)
        out.append(ch)
        scores.append(score)
    return "".join(out), scores


def recognize(image: Image.Image, ticket_id: str = "") -> ReceiptResult:
    charset, templates, checksum = _weights()
    arr = np.asarray(image.convert("L"), dtype=np.uint8)
    ink = arr < config.BIN_THRESHOLD
    height, width = ink.shape
    bands = _detect_line_bands(ink)

    lines: list[LineBox] = []
    for idx, (y0, y1, is_sep) in enumerate(bands, start=1):
        band = ink[y0:y1, :]
        cols = np.where(band.sum(axis=0) > 0)[0]
        x0, x1 = int(cols.min()), int(cols.max()) + 1
        box = LineBox(idx, x0, y0, x1, y1, ROLE_BLANK, "")
        if is_sep or _is_separator(band):
            box.role = ROLE_SEPARATOR
            box.text = "-" * 8
            lines.append(box)
            continue
        comps, left_comps, right_comps = _components_in_band(band)
        amount, cents, dscores, atext, amount_left = _read_amount(
            right_comps, charset, templates
        )
        if atext:
            label, label_scores = _read_label(left_comps, charset, templates)
            matched = _match_lexicon(label, label_scores)
            box.amount, box.amount_cents, box.digit_scores = amount, cents, dscores
            box.text = f"{label} {atext}".strip()
            if matched in _SUMMARY_ROLES:
                box.role = ROLE_SUMMARY
                box.summary_key = _SUMMARY_ROLES[matched]
                box.text = f"{matched} {atext}"
            else:
                box.role = ROLE_ITEM
                box.text = f"{matched} {atext}"
        else:
            label, _ = _read_label(comps, charset, templates)
            box.text = label
            box.role = ROLE_HEADER
        lines.append(box)

    # 二次定角色：商品行之后的无金额文字行是折行续行；摘要后剩余文字是尾部
    _assign_roles(lines)
    items = _merge_items(lines)
    totals = {
        line.summary_key: line.amount_cents
        for line in lines
        if line.role == ROLE_SUMMARY and line.summary_key and line.amount_cents is not None
    }
    digit_scores = {
        f"L{line.line_no}": list(line.digit_scores)
        for line in lines
        if line.digit_scores
    }
    return ReceiptResult(
        ticket_id=ticket_id,
        width=width,
        height=height,
        is_blank=not bands,
        lines=lines,
        items=items,
        totals=totals,
        digit_scores=digit_scores,
        weights_checksum=checksum,
    )


def _assign_roles(lines: list[LineBox]) -> None:
    seen_item = False
    after_summary = False
    for line in lines:
        if line.role == ROLE_SEPARATOR:
            continue
        if line.role == ROLE_SUMMARY:
            after_summary = True
            continue
        if line.role == ROLE_ITEM:
            seen_item = True
            after_summary = False
            continue
        if line.role == ROLE_HEADER:
            if after_summary:
                line.role = ROLE_TAIL
            elif seen_item:
                line.role = ROLE_CONTINUATION


def _merge_items(lines: list[LineBox]) -> list[Item]:
    items: list[Item] = []
    current: Item | None = None
    for line in lines:
        if line.role == ROLE_ITEM:
            name = line.text.rsplit(" ", 1)[0] if " " in line.text else line.text
            current = Item(
                item_no=len(items) + 1,
                name=name,
                amount=line.amount or 0.0,
                amount_cents=line.amount_cents or 0,
                folded_line_nos=[],
                line_nos=[line.line_no],
                line_boxes=[line],
            )
            items.append(current)
        elif line.role == ROLE_CONTINUATION and current is not None:
            current.name += line.text
            current.folded_line_nos.append(line.line_no)
            current.line_nos.append(line.line_no)
            current.line_boxes.append(line)
    # 商品名统一做整词校正：折行合并后的长名在折点处可能误识字，即便没有
    # 折行，单字模板的偶发误识也靠词表编辑距离拉回（如全部单字正确但未命中时）
    for item in items:
        item.name = _match_lexicon(item.name)
    return items
