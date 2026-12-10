"""全局配置：路径、票面尺寸、推理阈值等。"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("RECEIPTBENCH_DATA", ROOT / "data"))
FONT_PATH = DATA_DIR / "fonts" / "wqy-microhei.ttc"

# 测试样票：80 张人工逐行转录样票 + 2 张行框近重合的热敏票（裁剪/完整一对）
N_NORMAL_TICKETS = 80
N_BLANK_IMAGES = 6
SPECIAL_PAIR_IDS = ("S01", "S02")

# 窄纸小票统一宽 256 像素（吞吐考核口径）
IMAGE_WIDTH = 256
MARGIN_X = 14
FONT_SIZE = 20
LINE_HEIGHT = 28
HEADER_GAP = 6

# 二值化与行检测
BIN_THRESHOLD = 128
LINE_INK_RATIO = 0.012
LINE_MERGE_GAP = 3
# 墨迹列之间的空白列数：CJK 字间距约 2px，数字间距约 1~2px，超过即切开
COMPONENT_GAP = 0

# 等宽字库的标称 advance（文泉驿正黑，20px 字号）
CJK_ADVANCE = 20
DIGIT_ADVANCE = 11
DOT_WIDTH = 6
# 实测墨迹宽度：数字/字母 <=12，CJK >=13
WIDE_THRESHOLD = 12

# 字形归一化尺寸
GLYPH_SIZE = 20

# 吞吐考核：四核下每秒至少 24 张宽 256 像素小票
THROUGHPUT_REQUIRED_FPS = 24.0
THROUGHPUT_CORES = 4

# 核对口径
MAX_SCORE_DIFF = 0.0002

# 同一组权重（确定性模板模型没有真正的训练权重，这里固化为一份权重清单文件）
WEIGHTS_PATH = DATA_DIR / "model" / "weights.json"


def ensure_dirs() -> None:
    for sub in ("tickets", "blanks", "special", "model", "runs"):
        (DATA_DIR / sub).mkdir(parents=True, exist_ok=True)
