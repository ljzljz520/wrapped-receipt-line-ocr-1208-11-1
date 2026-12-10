"""字形模板（识读模型的“权重”）。

同一组模板渲染一次后落盘，逐张推理与混批推理都必须加载同一份文件，
权重文件带 sha256 校验，两条流水线会各自核对。
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config
from .vocab import collect_charset


def _font() -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(config.FONT_PATH), config.FONT_SIZE)


def render_glyph(ch: str, font: ImageFont.FreeTypeFont | None = None) -> np.ndarray:
    """把单个字符渲染成二值位图（黑字白底，1=墨迹），按墨迹紧裁切后归一化。

    票面组件（``model._ink_runs`` / ``_cjk_cells``）同样按墨迹裁切，两者都经
    ``_normalize`` 居中，几何处理完全一致；残留 1~2px 位移由平移相关吸收。
    """
    font = font or _font()
    pad = config.CJK_ADVANCE // 2
    canvas = Image.new("L", (config.CJK_ADVANCE * 2, config.CJK_ADVANCE * 2), 255)
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, pad), ch, fill=0, font=font)
    arr = np.asarray(canvas, dtype=np.uint8)
    ink = arr < config.BIN_THRESHOLD
    ys, xs = np.where(ink)
    if len(xs) == 0:
        return np.zeros((config.GLYPH_SIZE, config.GLYPH_SIZE), dtype=np.uint8)
    glyph = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)
    return _normalize(glyph)


def _normalize(glyph: np.ndarray) -> np.ndarray:
    """放进 GLYPH_SIZE×GLYPH_SIZE 画布并居中。

    标称 CJK 字面约 17~18px、数字约 8~14px，均小于 20px 画布，
    直接居中即可；仅当组件超出画布时才等比缩小，避免非整数缩放
    引入量化偏差（模板与待识组件必须走完全相同的几何处理）。
    """
    h, w = glyph.shape
    if max(h, w) > config.GLYPH_SIZE:
        scale = config.GLYPH_SIZE / max(h, w)
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        img = Image.fromarray((glyph * 255).astype(np.uint8))
        img = img.resize((nw, nh), Image.Resampling.NEAREST)
        glyph = (np.asarray(img) > 0).astype(np.uint8)
        h, w = nh, nw
    out = np.zeros((config.GLYPH_SIZE, config.GLYPH_SIZE), dtype=np.uint8)
    top = (config.GLYPH_SIZE - h) // 2
    left = (config.GLYPH_SIZE - w) // 2
    out[top:top + h, left:left + w] = glyph
    return out


def _shifted_corr_batch(norm: np.ndarray, fb: np.ndarray,
                        norm_b: np.ndarray, max_shift: int = 2) -> np.ndarray:
    """组件与预计算好的模板 FFT 银行做 ±max_shift 平移的最大去均值相关。

    模板侧的去均值、FFT 与范数在 :func:`_bank` 里只算一次并缓存；这里每次
    只对单个组件做一次 rfft2 + 一次全银行 irfft2，数学与逐调用重算完全一致
    （同样的 float32、同样的运算顺序），所以逐位置信度不变。
    """
    size = config.GLYPH_SIZE
    ac = norm.astype(np.float32)
    ac = ac - ac.mean()
    n = fb.shape[0]
    norm_a = np.linalg.norm(ac)
    fa = np.conj(np.fft.rfft2(ac))
    cross = np.fft.irfft2(fb * fa, s=(size, size))
    # 循环互相关的零位移点在角落，平移到中心后取邻域
    cross = np.roll(cross, shift=(size // 2, size // 2), axis=(1, 2))
    lo = size // 2 - max_shift
    hi = size // 2 + max_shift + 1
    best = cross[:, lo:hi, lo:hi].reshape(n, -1).max(axis=1)
    denom = norm_a * np.maximum(norm_b, 1e-9)
    return np.clip(best / denom, -1.0, 1.0)


def build_templates() -> tuple[str, np.ndarray, np.ndarray]:
    charset = collect_charset()
    font = _font()
    templates = np.stack([render_glyph(ch, font) for ch in charset])
    return charset, templates, _bit_pack(templates)


def _bit_pack(templates: np.ndarray) -> np.ndarray:
    flat = templates.reshape(templates.shape[0], -1).astype(np.uint8)
    packed = np.packbits(flat, axis=1)
    return packed


def save_weights() -> dict:
    config.ensure_dirs()
    charset, templates, packed = build_templates()
    npy_path = config.WEIGHTS_PATH.with_suffix(".npy")
    np.save(npy_path, templates)
    checksum = hashlib.sha256(npy_path.read_bytes()).hexdigest()
    meta = {
        "charset": charset,
        "glyph_size": config.GLYPH_SIZE,
        "font": str(config.FONT_PATH.name),
        "templates_npy": npy_path.name,
        "sha256": checksum,
    }
    config.WEIGHTS_PATH.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def load_weights() -> tuple[str, np.ndarray, str]:
    """返回 (字符表, 模板数组, 校验和)，并校验文件未被改动。"""
    if not config.WEIGHTS_PATH.exists():
        save_weights()
    meta = json.loads(config.WEIGHTS_PATH.read_text(encoding="utf-8"))
    npy_path = config.WEIGHTS_PATH.with_suffix(".npy")
    checksum = hashlib.sha256(npy_path.read_bytes()).hexdigest()
    if checksum != meta["sha256"]:
        raise RuntimeError(
            f"权重校验失败：{npy_path.name} 与 {config.WEIGHTS_PATH.name} 不一致"
        )
    templates = np.load(npy_path)
    return meta["charset"], templates, checksum


def classify(component: np.ndarray, charset: str, templates: np.ndarray,
             wide: bool = False) -> tuple[str, float]:
    """对单个连通组件做模板匹配，返回 (字符, 置信度 0~1)。

    用允许 ±2px 平移的最大相关系数作为相似度：二值化阈值波动会让笔画
    偏粗/偏细并带来 1px 级位移，去均值 + 平移对齐同时消除这两类偏差。
    ``wide`` 时只在 CJK 宽字符模板里选。
    """
    norm = _normalize(component)
    fb, norm_b, idx_map = _bank(wide, charset, templates)
    corrs = _shifted_corr_batch(norm, fb, norm_b)
    best = int(np.argmax(corrs))
    return charset[idx_map[best]], float((corrs[best] + 1.0) / 2.0)


def _is_wide(ch: str) -> bool:
    # 宽模板集 = CJK + 字母 A/D（字母与数字分开，避免互串）
    return not (ch.isdigit() or ch in ".-")


# 宽组件（CJK）与窄组件（数字/标点）的模板子集缓存
_SUBSET_CACHE: dict[bool, tuple[np.ndarray, list[int]]] = {}

# 模板银行的 FFT 缓存：进程内每个子集只做一次 rfft2/去均值/范数，避免在
# 每个组件上重复对同一组模板做 FFT（吞吐热点）。
_BANK_CACHE: dict[bool, tuple[np.ndarray, np.ndarray, list[int]]] = {}


def _bank(wide: bool, charset: str,
          templates: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int]]:
    if wide not in _BANK_CACHE:
        mat, idx_map = _subset(wide, charset, templates)
        bc = mat.astype(np.float32)
        bc = bc - bc.mean(axis=(1, 2), keepdims=True)
        fb = np.fft.rfft2(bc, s=(config.GLYPH_SIZE, config.GLYPH_SIZE))
        norm_b = np.linalg.norm(bc, axis=(1, 2))
        _BANK_CACHE[wide] = (fb, norm_b, idx_map)
    return _BANK_CACHE[wide]


def _subset(wide: bool, charset: str,
            templates: np.ndarray) -> tuple[np.ndarray, list[int]]:
    if wide not in _SUBSET_CACHE:
        idx_map = [i for i, ch in enumerate(charset) if _is_wide(ch)]
        _SUBSET_CACHE[True] = (
            templates[idx_map].reshape(len(idx_map), config.GLYPH_SIZE,
                                       config.GLYPH_SIZE),
            idx_map,
        )
        narrow_idx = [i for i in range(len(charset)) if i not in set(idx_map)]
        _SUBSET_CACHE[False] = (
            templates[narrow_idx].reshape(len(narrow_idx), config.GLYPH_SIZE,
                                          config.GLYPH_SIZE),
            narrow_idx,
        )
    return _SUBSET_CACHE[wide]
