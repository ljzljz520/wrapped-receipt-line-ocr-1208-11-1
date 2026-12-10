"""逐张单跑 vs 双进程混批：同一套权重、同一套确定性模型的两条流水线。

- ``run_single``：主进程逐张调用 :func:`receiptbench.model.recognize`。
- ``run_mixed_batch``：用**恰好两个**工作进程的进程池，对重新打乱长/短票并掺入
  空白票后的批次做混批推理；每张票在任一进程内仍是一次完整 recognize。
- ``reconcile``：按原始票号把混批结果映射回单跑结果，逐位核对数字置信度
  （最大偏差 <= ``MAX_SCORE_DIFF`` = 0.0002）、金额精确到分、权重校验和一致。

模型完全确定性，两条流水线对同一张图必须给出逐位一致的结果，否则判定失败。
"""
from __future__ import annotations

import json
import multiprocessing as mp
from dataclasses import dataclass, field, asdict

from PIL import Image

from . import config, glyphs
from .model import recognize
from .validate import load_fixtures

# 混批使用的工作进程数（题目固定为两个进程）
N_BATCH_WORKERS = 2


class ReconciliationError(AssertionError):
    """单跑与混批结果不一致（权重、置信度或金额对不上）。"""


@dataclass
class TicketRun:
    ticket_id: str
    image: str
    is_blank: bool
    data: dict
    # 金额行 -> 逐张单跑来源图，便于按切批方式反查导出
    amount_trace: dict[str, dict] = field(default_factory=dict)


def _load_image(image_rel: str) -> Image.Image:
    return Image.open(config.DATA_DIR / image_rel)


def run_single(ticket_id: str, image_rel: str) -> TicketRun:
    result = recognize(_load_image(image_rel), ticket_id)
    return _to_ticket_run(ticket_id, image_rel, result)


def _worker_init() -> None:
    # 每个工作进程独立加载同一权重文件，校验 sha256，失败直接拒绝服务
    glyphs.load_weights()


def _worker_recognize(args: tuple[str, str]) -> tuple[str, str, dict]:
    ticket_id, image_rel = args
    result = recognize(_load_image(image_rel), ticket_id)
    return ticket_id, image_rel, result.to_dict()


def run_mixed_batch(
    jobs: list[tuple[str, str]],
    n_workers: int = N_BATCH_WORKERS,
) -> dict[str, TicketRun]:
    """两个进程混批推理。jobs 是已按某切批方式排好序的 (票号, 图片相对路径)。"""
    # Linux 四核基准环境用 fork：工作进程继承已导入的模块与权重缓存，无需重新
    # 导入 __main__（spawn 在 stdin/笔记本里会找不到主模块）。
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers, initializer=_worker_init) as pool:
        raw = pool.map(_worker_recognize, jobs)
    out: dict[str, TicketRun] = {}
    for ticket_id, image_rel, payload in raw:
        out[ticket_id] = _to_ticket_run(ticket_id, image_rel, payload)
    return out


def _to_ticket_run(ticket_id: str, image_rel: str, result) -> TicketRun:
    payload = result.to_dict() if hasattr(result, "to_dict") else result
    trace: dict[str, dict] = {}
    for line in payload["lines"]:
        if line.get("digit_scores"):
            trace[f"L{line['line_no']}"] = {
                "source_image": image_rel,
                "line_no": line["line_no"],
                "role": line["role"],
                "amount_cents": line.get("amount_cents"),
                "text": line.get("text"),
            }
    return TicketRun(
        ticket_id=ticket_id,
        image=image_rel,
        is_blank=bool(payload["is_blank"]),
        data=payload,
        amount_trace=trace,
    )


def _digit_vectors(run: TicketRun) -> dict[str, list[float]]:
    return {key: list(vals) for key, vals in run.data["digit_scores"].items()}


def reconcile(
    single: dict[str, TicketRun],
    batch: dict[str, TicketRun],
) -> dict:
    """按票号把混批映射回单跑并严格核对，返回核对明细；任一不符即抛错。"""
    if set(single) != set(batch):
        raise ReconciliationError(
            f"票号集合不一致：单跑 {len(single)} 张，混批 {len(batch)} 张"
        )
    checksum = None
    max_diff = 0.0
    compared_digits = 0
    for tid in single:
        a, b = single[tid], batch[tid]
        if a.is_blank != b.is_blank:
            raise ReconciliationError(f"{tid} 空白判定不一致")
        if a.data["weights_checksum"] != b.data["weights_checksum"]:
            raise ReconciliationError(f"{tid} 两条流水线权重校验和不一致")
        checksum = a.data["weights_checksum"]
        if a.data["totals"] != b.data["totals"]:
            raise ReconciliationError(f"{tid} 摘要金额不一致：{a.data['totals']} vs {b.data['totals']}")
        # 金额精确到分：逐项金额、逐金额行都要一分不差
        a_items = [(it["name"], it["amount_cents"]) for it in a.data["items"]]
        b_items = [(it["name"], it["amount_cents"]) for it in b.data["items"]]
        if a_items != b_items:
            raise ReconciliationError(f"{tid} 商品/金额不一致：{a_items} vs {b_items}")
        va, vb = _digit_vectors(a), _digit_vectors(b)
        if set(va) != set(vb):
            raise ReconciliationError(f"{tid} 金额行号集合不一致：{set(va)} vs {set(vb)}")
        for key in va:
            x, y = va[key], vb[key]
            if len(x) != len(y):
                raise ReconciliationError(f"{tid} {key} 数字位数不一致")
            for sx, sy in zip(x, y):
                d = abs(sx - sy)
                max_diff = max(max_diff, d)
                compared_digits += 1
                if d > config.MAX_SCORE_DIFF:
                    raise ReconciliationError(
                        f"{tid} {key} 逐位置信度偏差 {d:.6f} 超过 "
                        f"{config.MAX_SCORE_DIFF}（{sx} vs {sy}）"
                    )
    return {
        "tickets": len(single),
        "compared_digits": compared_digits,
        "max_score_diff": max_diff,
        "weights_checksum": checksum,
        "cent_exact": True,
    }


@dataclass
class Scheme:
    scheme_id: str
    description: str
    order: list[str]  # 混批进池顺序（已打乱并掺入空白票）


def build_schemes() -> list[Scheme]:
    """构造多种切批方式：长/短票重新打乱 + 掺空白，S01/S02 始终同批。"""
    _, catalog = load_fixtures()
    normal = [tid for tid, e in catalog.items()
              if not e.get("is_blank") and not e.get("is_special")]
    blanks = [tid for tid, e in catalog.items() if e.get("is_blank")]
    special = list(config.SPECIAL_PAIR_IDS)

    def rng(seed: int):
        state = seed
        while True:
            state = (state * 1103515245 + 12345) & 0x7FFFFFFF
            yield state

    def shuffled(ids: list[str], seed: int) -> list[str]:
        ids = list(ids)
        gen = rng(seed)
        for i in range(len(ids) - 1, 0, -1):
            j = next(gen) % (i + 1)
            ids[i], ids[j] = ids[j], ids[i]
        return ids

    def interleave(ids: list[str], seed: int) -> list[str]:
        longs = shuffled([t for t in ids if catalog[t]["long_ticket"]], seed)
        shorts = shuffled([t for t in ids if not catalog[t]["long_ticket"]], seed + 1)
        out: list[str] = []
        while longs or shorts:
            if shorts:
                out.append(shorts.pop(0))
            if longs:
                out.append(longs.pop(0))
        return out

    schemes = [
        Scheme("A", "长短票整体随机打乱，空白票均匀插入",
               _insert_blanks(shuffled(normal, 101), blanks, "even")),
        Scheme("B", "长票/短票交替混排，空白票前置与后置",
               _insert_blanks(interleave(normal, 202), blanks, "ends")),
        Scheme("C", "逆序打乱后再随机，空白票随机散落",
               _insert_blanks(shuffled(normal[::-1], 303), blanks, "random")),
    ]
    # 每张方案都把行框近重合的 S01/S02 放进同一批（相邻），检验补图隔离
    for scheme in schemes:
        scheme.order = special + scheme.order
    return schemes


def _insert_blanks(order: list[str], blanks: list[str], mode: str) -> list[str]:
    blanks = list(blanks)
    if mode == "ends":
        half = len(blanks) // 2
        return blanks[:half] + list(order) + blanks[half:]
    if mode == "random":
        out = list(order)
        for k, blank in enumerate(blanks):
            pos = (k * 37 + 11) % (len(out) + 1)
            out.insert(pos, blank)
        return out
    # even：把空白票均匀撒进顺序，剩余的补到末尾，保证一张不丢
    out: list[str] = []
    gap = max(1, len(order) // (len(blanks) + 1))
    for idx, tid in enumerate(order):
        if idx and idx % gap == 0 and blanks:
            out.append(blanks.pop(0))
        out.append(tid)
    out.extend(blanks)
    return out


@dataclass
class SchemeResult:
    scheme: Scheme
    reconciliation: dict
    # 票号 -> 金额行可追溯导出（来源单跑图、行号、角色、金额）
    amount_export: dict[str, dict] = field(default_factory=dict)
    # S01/S02 补图隔离核对
    patch_isolation: dict = field(default_factory=dict)


def run_scheme(scheme: Scheme) -> SchemeResult:
    _, catalog = load_fixtures()
    jobs = [(tid, catalog[tid]["image"]) for tid in scheme.order]
    single = {tid: run_single(tid, rel) for tid, rel in jobs}
    batch = run_mixed_batch(jobs)
    recon = reconcile(single, batch)
    amount_export = {
        tid: dict(run.amount_trace) for tid, run in single.items()
    }
    return SchemeResult(
        scheme=scheme,
        reconciliation=recon,
        amount_export=amount_export,
        patch_isolation=verify_patch_isolation(single),
    )


def verify_patch_isolation(runs: dict[str, TicketRun]) -> dict:
    """S01 底部被裁（税额缺失），S02 完整带税额；二者行框近重合也不能串票。

    按行号重新校对：S01 不得出现 tax/cash/change 摘要行；S02 必须四行齐全；
    且两票同号商品行的金额必须各自独立、互不相等即说明没有被对方裁边补过来。
    """
    s01 = runs.get("S01")
    s02 = runs.get("S02")
    if s01 is None or s02 is None:
        return {"present": False}
    s01_keys = set(s01.data["totals"])
    s02_keys = set(s02.data["totals"])
    leaked = s01_keys & {"tax", "cash", "change"}
    s01_lines = {ln["line_no"]: ln for ln in s01.data["lines"]}
    s02_lines = {ln["line_no"]: ln for ln in s02.data["lines"]}
    shared = sorted(set(s01_lines) & set(s02_lines))
    cross_equal = [
        no for no in shared
        if s01_lines[no].get("amount_cents") is not None
        and s01_lines[no].get("amount_cents") == s02_lines[no].get("amount_cents")
    ]
    ok = (
        not leaked
        and {"total", "tax", "cash", "change"} <= s02_keys
        and not cross_equal
    )
    return {
        "present": True,
        "s01_summary_keys": sorted(s01_keys),
        "s02_summary_keys": sorted(s02_keys),
        "leaked_tax_lines": sorted(leaked),
        "cross_ticket_equal_amount_lines": cross_equal,
        "ok": ok,
    }


def run_all_schemes() -> list[SchemeResult]:
    return [run_scheme(scheme) for scheme in build_schemes()]


def export_report(results: list[SchemeResult], path) -> None:
    payload = []
    for r in results:
        payload.append({
            "scheme_id": r.scheme.scheme_id,
            "description": r.scheme.description,
            "order": r.scheme.order,
            "reconciliation": r.reconciliation,
            "patch_isolation": r.patch_isolation,
            "amount_export": r.amount_export,
        })
    target = path if hasattr(path, "write_text") else config.DATA_DIR / "runs" / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
