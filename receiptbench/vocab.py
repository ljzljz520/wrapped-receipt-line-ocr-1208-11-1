"""样票生成与识读模型共用的字表。

识读模型的模板字符集由所有票面可能出现的字符自动汇总，保证生成器
用到的每个汉字、数字、字母都有对应模板。
"""
from __future__ import annotations

# 短商品名（一行放得下）
SHORT_NAMES = [
    "矿泉水", "口香糖", "全麦面包", "纯牛奶", "茶叶蛋", "海苔饭团",
    "番茄薯片", "冰镇可乐", "原味酸奶", "苏打饼干", "桶装泡面",
    "便携纸巾", "五号电池", "薄荷牙膏", "生抽酱油", "酿造米醋",
]

# 长商品名（窄纸 256px 下必然折成上下两行）
LONG_NAMES = [
    "康师傅红烧牛肉面", "伊利纯牛奶礼盒装", "农夫山泉饮用天然水",
    "乐事黄瓜味薯片大包", "三只松鼠每日坚果", "旺旺雪饼家庭分享装",
    "统一阿萨姆煎茶奶绿", "王老吉凉茶罐装", "徐福记蛋黄沙琪玛",
    "洁柔三层抽纸套装", "南孚五号电池四粒装", "蓝月亮深层洁净洗衣液",
    "青岛啤酒经典罐装", "双汇王中王火腿肠", "百草味厚切芒果干",
    "正大鸡米花冷冻袋装", "安慕希希腊风味酸奶", "元気森林白桃气泡水",
    "好丽友巧克力味派", "娃哈哈AD钙奶整箱",
]

STORE_NAMES = ["幸福便利店", "邻里生活超市", "天天鲜食小店"]
MOTTO_LINES = ["欢迎光临", "谢谢惠顾"]
SUMMARY_LABELS = {
    "total": "合计",
    "tax": "税额",
    "cash": "实收",
    "change": "找零",
}

DIGITS = "0123456789"
PUNCT = ".-"
LETTERS = "AD"


def all_item_names() -> list[str]:
    return SHORT_NAMES + LONG_NAMES


def collect_charset() -> str:
    chars: set[str] = set()
    for name in all_item_names():
        chars.update(name)
    for name in STORE_NAMES:
        chars.update(name)
    for line in MOTTO_LINES:
        chars.update(line)
    for label in SUMMARY_LABELS.values():
        chars.update(label)
    chars.update(DIGITS)
    chars.update(PUNCT)
    chars.update(LETTERS)
    return "".join(sorted(chars))
