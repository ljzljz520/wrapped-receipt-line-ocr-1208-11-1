"""售后部分退货领域服务。

设计口径（对应售后验收要求）：

1. 可退行的身份与金额**只**来自固定识读模型的输出：行号（``L<line_no>``）、
   ``amount_cents`` 与逐位置信度。窄纸折行在 :mod:`receiptbench.model` 里已经
   合并成同一个 :class:`~receiptbench.model.Item`（``line_nos`` 含折行），退货
   以合并后的首行号为 canonical ``line_key``，绝不按折行拆开。
2. 一次扫码识读冻结一张**不可变票面快照** ``TicketSnapshot``（含模型载荷、权重
   校验和、来源图哈希、POS 数量/单价覆盖）。后续确认退货、库存入账、退款凭条
   全部关联到同一个 ``snapshot_id`` + 同一次 ``return_id``。
3. 补图/新图版本只产生 ``ScanVersion`` + ``Correction`` 记录，**永不改写**已确认
   快照与既有退款；纠正只有显式 ``adopt_correction`` 才会生成一张新快照。
4. 幂等扫码（相同 ``idempotency_key``/``scan_id``）返回同一张回执；同一明细行
   的剩余件数在跨线程/跨进程文件锁内做原子扣减，两台柜机抢最后一件只可能
   成功一次。
5. 所有金额一律整数分；行级退款按“单价 × 本次件数，末件吸收分摊尾差”分配，
   保证整行退完时累计退款与票面实付逐分相等。

存储为带 ``fcntl`` 排他锁的 JSON 账本（原子替换），单进程内再加线程锁，
因此线程并发与多柜机进程并发都成立。
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator

from PIL import Image

from . import config
from .model import recognize
from .validate import load_fixtures

RETURNS_SCHEMA = "receiptbench-returns/1"

# 逐数字位最低置信度低于该值时，界面给“建议人工核对”标记；
# 识读模型对全量样票零金额错误，置信度低不自动禁止退货（收银员需对照纸质票）。
REVIEW_CONFIDENCE = 0.90
# 硬下限：低于此值视为模型输出不可用，不允许直接发起退货。
HARD_MIN_CONFIDENCE = 0.50


class ReturnError(Exception):
    """退货业务错误基类；``code`` 是稳定机器码，``http_status`` 供 Web 层映射。"""

    code = "RETURN_ERROR"
    http_status = 400

    def __init__(self, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.message = message
        self.extra = extra

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, **self.extra}


class SnapshotNotFound(ReturnError):
    code = "SNAPSHOT_NOT_FOUND"
    http_status = 404


class LineNotFound(ReturnError):
    code = "LINE_NOT_FOUND"
    http_status = 404


class LineNotReturnable(ReturnError):
    code = "LINE_NOT_RETURNABLE"
    http_status = 409


class LineFrozen(ReturnError):
    code = "LINE_FROZEN"
    http_status = 409


class InsufficientQuantity(ReturnError):
    code = "INSUFFICIENT_QUANTITY"
    http_status = 409


class IdempotencyConflict(ReturnError):
    code = "IDEMPOTENCY_CONFLICT"
    http_status = 409


# ---------------------------------------------------------------------------
# 金额/文本工具
# ---------------------------------------------------------------------------

def cents_yuan(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    cents = abs(int(cents))
    return f"{sign}{cents // 100}.{cents % 100:02d}"


_CN_DIGITS = "零壹贰叁肆伍陆柒捌玖"
_CN_UNITS = ["", "拾", "佰", "仟"]
_CN_BIG = ["", "万", "亿", "兆"]


def _cn_group_four(n: int) -> str:
    """0..9999 的四位数字转中文（保留零位，交由外层合并）。"""
    out = ""
    for i in range(4):
        d = (n // 10 ** (3 - i)) % 10
        if d:
            out += _CN_DIGITS[d] + _CN_UNITS[3 - i]
        else:
            out += "零"
    return out


def cn_amount_upper(cents: int) -> str:
    """人民币金额大写（退款凭条用），精确到分。入参为整数分。"""
    if cents == 0:
        return "零元整"
    negative = cents < 0
    cents = abs(int(cents))
    yuan, jiao_fen = divmod(cents, 100)
    jiao, fen = divmod(jiao_fen, 10)

    if yuan == 0:
        yuan_text = ""
    else:
        chunks: list[tuple[int, int]] = []
        y = yuan
        level = 0
        while y > 0:
            y, rem = divmod(y, 10000)
            chunks.append((rem, level))
            level += 1
        segments = []
        for rem, lvl in reversed(chunks):
            if rem == 0:
                segments.append("零")
            else:
                segments.append(_cn_group_four(rem).rstrip("零") + _CN_BIG[lvl])
        yuan_text = "".join(segments)
        while "零零" in yuan_text:
            yuan_text = yuan_text.replace("零零", "零")
        yuan_text = yuan_text.strip("零") + "元"

    if jiao == 0 and fen == 0:
        frac = "整"
    else:
        frac = ""
        if jiao:
            frac += _CN_DIGITS[jiao] + "角"
        elif yuan:
            frac += "零"
        if fen:
            frac += _CN_DIGITS[fen] + "分"
        else:
            frac += "整"
    return ("负" if negative else "") + yuan_text + frac


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def now_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# 行视图：直接吃模型输出
# ---------------------------------------------------------------------------

def line_key_of_item(item: dict) -> str:
    """合并商品项的 canonical 行号：取首行（金额所在行）的模型行号。"""
    return f"L{int(item['line_nos'][0])}"


def _line_by_no(payload: dict) -> dict[int, dict]:
    return {int(line["line_no"]): line for line in payload["lines"]}


def build_line_views(
    snapshot: dict,
    state: dict | None = None,
) -> list[dict[str, Any]]:
    """从冻结快照的模型载荷构造售后界面可退行列表。

    每个元素就是界面上的一行：行号/折行行号/金额/置信度全部原样来自识读模型，
    数量与已退件数来自 POS 覆盖与账本。返回顺序与模型商品项顺序一致。
    """
    payload = snapshot["result"]
    lines_by_no = _line_by_no(payload)
    sales = snapshot.get("sales") or {}
    line_state = (state or {}).get("line_state", {})
    freezes = (state or {}).get("freezes", {})

    views: list[dict[str, Any]] = []
    for item in payload["items"]:
        key = line_key_of_item(item)
        primary_no = int(item["line_nos"][0])
        primary = lines_by_no.get(primary_no, {})
        scores = list(payload.get("digit_scores", {}).get(key, primary.get("digit_scores") or []))
        conf_min = min(scores) if scores else None
        conf_mean = sum(scores) / len(scores) if scores else None

        sale = sales.get(key) or {}
        qty = int(sale.get("qty", 1))
        unit_cents = int(sale.get("unit_cents") or item["amount_cents"])
        if qty <= 0:
            qty = 1

        ls = line_state.get(f"{snapshot['snapshot_id']}::{key}") or {}
        returned_qty = int(ls.get("returned_qty", 0))
        refunded_cents = int(ls.get("refunded_cents", 0))

        freeze = freezes.get(f"{snapshot['snapshot_id']}::{key}")
        frozen = bool(freeze and freeze.get("active"))

        amount_cents = int(item["amount_cents"])
        confidence_ok = conf_min is None or conf_min >= HARD_MIN_CONFIDENCE
        review_required = conf_min is not None and conf_min < REVIEW_CONFIDENCE
        remaining_qty = max(0, qty - returned_qty)
        returnable = (
            primary.get("role") == "item"
            and amount_cents > 0
            and confidence_ok
            and remaining_qty > 0
            and not frozen
        )
        if frozen:
            reason = "LINE_FROZEN"
        elif remaining_qty <= 0:
            reason = "LINE_EXHAUSTED"
        elif not confidence_ok:
            reason = "CONFIDENCE_TOO_LOW"
        elif not (primary.get("role") == "item" and amount_cents > 0):
            reason = "NOT_ITEM_LINE"
        else:
            reason = "OK"

        views.append({
            "line_key": key,
            "line_no": primary_no,
            "line_nos": [int(n) for n in item["line_nos"]],
            "folded_line_nos": [int(n) for n in item.get("folded_line_nos", [])],
            "item_no": int(item["item_no"]),
            "name": item["name"],
            "role": primary.get("role", "item"),
            # 票面实付行金额（模型输出，整数分）
            "paid_cents": amount_cents,
            "paid_yuan": cents_yuan(amount_cents),
            # 逐位置信度（模型输出，混批对账同一套向量）
            "digit_scores": [round(float(s), 6) for s in scores],
            "confidence_min": round(conf_min, 6) if conf_min is not None else None,
            "confidence_mean": round(conf_mean, 6) if conf_mean is not None else None,
            "review_required": review_required,
            # POS 销售数量/原价（三件同款时 qty=3，unit 为单件原价）
            "qty": qty,
            "unit_cents": unit_cents,
            "unit_yuan": cents_yuan(unit_cents),
            "returned_qty": returned_qty,
            "refunded_cents": refunded_cents,
            "remaining_qty": remaining_qty,
            "frozen": frozen,
            "freeze": freeze if frozen else None,
            "returnable": returnable,
            "eligibility_reason": reason,
            "weights_checksum": payload.get("weights_checksum"),
        })
    return views


# ---------------------------------------------------------------------------
# 持久化账本：JSON + flock，跨线程/跨进程串行事务
# ---------------------------------------------------------------------------

class LedgerStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self._thread_lock = threading.RLock()
        if not self.path.exists():
            self._write_raw(self._empty_state())

    @staticmethod
    def _empty_state() -> dict:
        return {
            "schema": RETURNS_SCHEMA,
            "seq": {"receipt": 0, "posting": 0, "freeze": 0, "correction": 0,
                    "scan_version": 0, "event": 0},
            "snapshots": {},
            "tickets": {},
            "scan_versions": [],
            "corrections": [],
            "freezes": {},
            "line_state": {},
            "receipts": {},
            "idempotency": {},
            "postings": {},
            "events": [],
        }

    def _read_raw(self) -> dict:
        with open(self.path, "r", encoding="utf-8") as fh:
            state = json.load(fh)
        for key, val in self._empty_state().items():
            state.setdefault(key, val)
        state.setdefault("seq", self._empty_state()["seq"])
        state.setdefault("line_state", {})
        return state

    def _write_raw(self, state: dict) -> None:
        tmp = self.path.with_name(f".{self.path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(state, fh, ensure_ascii=False, indent=1, sort_keys=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)

    @contextmanager
    def transaction(self) -> Iterator[dict]:
        """读-改-写事务；异常时不落盘。线程锁 + flock 保证多柜机并发安全。"""
        with self._thread_lock:
            fd = os.open(str(self.lock_path), os.O_RDWR | os.O_CREAT, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                state = self._read_raw()
                yield state
                self._write_raw(state)
            except BaseException:
                # 出错不写；锁随 fd 关闭释放
                raise
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)

    def read(self) -> dict:
        with self._thread_lock:
            fd = os.open(str(self.lock_path), os.O_RDWR | os.O_CREAT, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_SH)
                return self._read_raw()
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)


# ---------------------------------------------------------------------------
# 请求/回执
# ---------------------------------------------------------------------------

@dataclass
class ReturnRequest:
    ticket_id: str
    line_key: str
    qty: int = 1
    counter_id: str = "COUNTER-01"
    idempotency_key: str | None = None
    scan_id: str | None = None
    request_id: str | None = None
    snapshot_id: str | None = None
    note: str = ""
    now: float | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "ReturnRequest":
        return cls(
            ticket_id=str(data["ticket_id"]),
            line_key=str(data["line_key"]),
            qty=int(data.get("qty", 1)),
            counter_id=str(data.get("counter_id", "COUNTER-01")),
            idempotency_key=data.get("idempotency_key"),
            scan_id=data.get("scan_id"),
            request_id=data.get("request_id"),
            snapshot_id=data.get("snapshot_id"),
            note=str(data.get("note", "")),
            now=data.get("now"),
        )


# ---------------------------------------------------------------------------
# 服务
# ---------------------------------------------------------------------------

class ReturnService:
    """售后退货应用服务：扫码冻结快照、行视图、确认退货、补图纠正、冻结。"""

    def __init__(
        self,
        store_path: Path | str | None = None,
        *,
        data_dir: Path | str | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir else config.DATA_DIR
        ledger = store_path or (self.data_dir / "returns" / "ledger.json")
        self.store = LedgerStore(ledger)
        self.clock = clock
        self._catalog: dict[str, dict] | None = None
        self._ground_truth: dict[str, dict] | None = None
        self._overlay_cache: dict | None = None

    # -- 基础资源 ---------------------------------------------------------

    def catalog(self) -> dict[str, dict]:
        if self._catalog is None:
            _gt, catalog = load_fixtures()
            self._catalog = catalog
            self._ground_truth = _gt
        return self._catalog

    def store_name(self, ticket_id: str, recognized_header: str = "") -> str:
        """门店名优先用票务主数据（ground_truth.store），退回模型头部识读。

        头部店名不参与商品/金额零误差核对，单字模板在噪声下偶发误识；
        退款凭条是正式凭证，门店名以票档主数据为准。
        """
        self.catalog()
        gt_store = (self._ground_truth or {}).get(ticket_id, {}).get("store")
        return gt_store or recognized_header or ticket_id

    def default_sales_overlay(self) -> dict[str, dict]:
        """``data/returns/sales_overlay.json``：POS 销售数量/单件原价覆盖。"""
        if self._overlay_cache is None:
            path = self.data_dir / "returns" / "sales_overlay.json"
            if path.exists():
                self._overlay_cache = json.loads(path.read_text(encoding="utf-8"))
            else:
                self._overlay_cache = {}
        return self._overlay_cache

    def _open_image(
        self,
        ticket_id: str,
        *,
        image_rel: str | None,
        image_path: str | Path | None,
        image_bytes: bytes | None,
    ) -> tuple[Image.Image, dict]:
        if image_bytes is not None:
            return Image.open(io.BytesIO(image_bytes)), {"kind": "upload", "sha256": sha256_bytes(image_bytes)}
        if image_path is not None:
            p = Path(image_path)
            if not p.is_absolute():
                p = self.data_dir / p
            return Image.open(p), {"kind": "path", "ref": str(p), "sha256": sha256_file(p)}
        rel = image_rel or self.catalog()[ticket_id]["image"]
        p = self.data_dir / rel
        return Image.open(p), {"kind": "catalog", "rel": rel, "sha256": sha256_file(p)}

    def _snapshot_id(self, ticket_id: str, payload: dict) -> str:
        identity = {
            "ticket_id": ticket_id,
            "weights_checksum": payload["weights_checksum"],
            "items": payload["items"],
            "totals": payload["totals"],
            "digit_scores": payload["digit_scores"],
            "lines": [
                {
                    "line_no": l["line_no"],
                    "role": l["role"],
                    "text": l.get("text"),
                    "amount_cents": l.get("amount_cents"),
                    "digit_scores": l.get("digit_scores"),
                }
                for l in payload["lines"]
            ],
        }
        digest = hashlib.sha256(canonical_json(identity).encode("utf-8")).hexdigest()[:12]
        return f"SNAP-{ticket_id}-{payload['weights_checksum'][:10]}-{digest}"

    # -- 扫码识读 + 快照冻结 ----------------------------------------------

    def scan_ticket(
        self,
        ticket_id: str,
        *,
        image_rel: str | None = None,
        image_path: str | Path | None = None,
        image_bytes: bytes | None = None,
        sales: dict | None = None,
        counter_id: str = "COUNTER-01",
        now: float | None = None,
    ) -> dict[str, Any]:
        """用固定模型独读票面并冻结不可变快照；重复同图扫码返回同一快照。"""
        image, image_ref = self._open_image(
            ticket_id, image_rel=image_rel, image_path=image_path, image_bytes=image_bytes
        )
        result = recognize(image, ticket_id)
        payload = result.to_dict()
        sid = self._snapshot_id(ticket_id, payload)

        if sales is None:
            sales = self.default_sales_overlay().get(ticket_id, {})
        ts = now if now is not None else self.clock()

        with self.store.transaction() as state:
            existing = state["snapshots"].get(sid)
            reused = existing is not None
            if not reused:
                header_text = next(
                    (l["text"] for l in payload["lines"] if l["role"] == "header"),
                    "",
                )
                store_name = self.store_name(ticket_id, header_text)
                snapshot = {
                    "snapshot_id": sid,
                    "ticket_id": ticket_id,
                    "kind": "primary",
                    "store_name": store_name,
                    "created_at": now_iso(ts),
                    "created_ts": ts,
                    "counter_id": counter_id,
                    "image_ref": image_ref,
                    "weights_checksum": payload["weights_checksum"],
                    "result": payload,
                    "sales": sales,
                    "source": "fixed_model_recognize",
                }
                state["snapshots"][sid] = snapshot
                state["tickets"].setdefault(ticket_id, []).append(sid)
                state["seq"]["event"] += 1
                state["events"].append({
                    "seq": state["seq"]["event"], "ts": ts, "type": "snapshot_frozen",
                    "ticket_id": ticket_id, "snapshot_id": sid, "counter_id": counter_id,
                })
                snapshot_out = snapshot
            else:
                snapshot_out = existing
            views = build_line_views(snapshot_out, state)
            return {
                "ok": True,
                "ticket_id": ticket_id,
                "snapshot": self._snapshot_public(snapshot_out),
                "lines": views,
                "reused_snapshot": reused,
                "weights_checksum": payload["weights_checksum"],
            }

    @staticmethod
    def _snapshot_public(snapshot: dict) -> dict:
        return {
            "snapshot_id": snapshot["snapshot_id"],
            "ticket_id": snapshot["ticket_id"],
            "kind": snapshot.get("kind", "primary"),
            "store_name": snapshot.get("store_name"),
            "created_at": snapshot.get("created_at"),
            "image_ref": snapshot.get("image_ref"),
            "weights_checksum": snapshot.get("weights_checksum"),
            "totals": snapshot["result"].get("totals", {}),
            "is_blank": snapshot["result"].get("is_blank", False),
        }

    def get_snapshot(self, snapshot_id: str) -> dict:
        state = self.store.read()
        snap = state["snapshots"].get(snapshot_id)
        if snap is None:
            raise SnapshotNotFound(f"票面快照不存在：{snapshot_id}")
        return snap

    def latest_snapshot_id(self, ticket_id: str) -> str | None:
        state = self.store.read()
        ids = state["tickets"].get(ticket_id)
        return ids[-1] if ids else None

    def line_views(self, ticket_id: str, snapshot_id: str | None = None) -> dict:
        state = self.store.read()
        sid = snapshot_id or (state["tickets"].get(ticket_id, [None]) or [None])[-1]
        snap = state["snapshots"].get(sid) if sid else None
        if snap is None:
            raise SnapshotNotFound(f"票 {ticket_id} 尚未扫码冻结票面快照")
        return {
            "snapshot": self._snapshot_public(snap),
            "lines": build_line_views(snap, state),
        }

    def verify_snapshot_read(self, snapshot_id: str) -> dict:
        """按固定模型对快照来源图独读一遍，核对允许退件的真实行号/金额。

        返回逐行核对结果；行号集合与金额必须与冻结快照逐分一致。
        """
        snap = self.get_snapshot(snapshot_id)
        ref = snap["image_ref"]
        image, _ = self._open_image(
            snap["ticket_id"],
            image_rel=ref.get("rel") if ref.get("kind") == "catalog" else None,
            image_path=ref.get("ref") if ref.get("kind") == "path" else None,
            image_bytes=None,
        )
        payload = recognize(image, snap["ticket_id"]).to_dict()
        if payload["weights_checksum"] != snap["weights_checksum"]:
            raise ReturnError(
                "固定模型权重校验和不一致，拒绝核验",
                code="MODEL_CHECKSUM_MISMATCH", http_status=500,
            )
        old = {line_key_of_item(it): it for it in snap["result"]["items"]}
        new = {line_key_of_item(it): it for it in payload["items"]}
        mismatches = []
        for key in sorted(set(old) | set(new), key=lambda k: int(k[1:])):
            a, b = old.get(key), new.get(key)
            if a is None or b is None:
                mismatches.append({"line_key": key, "problem": "line_set"})
            elif a["amount_cents"] != b["amount_cents"] or list(a["line_nos"]) != list(b["line_nos"]):
                mismatches.append({
                    "line_key": key,
                    "frozen_cents": a["amount_cents"],
                    "reread_cents": b["amount_cents"],
                    "frozen_line_nos": a["line_nos"],
                    "reread_line_nos": b["line_nos"],
                })
        max_score_diff = 0.0
        for key, vec in payload["digit_scores"].items():
            old_vec = snap["result"]["digit_scores"].get(key, [])
            for x, y in zip(old_vec, vec):
                max_score_diff = max(max_score_diff, abs(x - y))
        return {
            "snapshot_id": snapshot_id,
            "weights_checksum": payload["weights_checksum"],
            "line_count": len(new),
            "mismatches": mismatches,
            "max_score_diff": max_score_diff,
            "verified": not mismatches and max_score_diff <= config.MAX_SCORE_DIFF,
        }

    # -- 补图 / 金额纠正（只记录，不覆盖）----------------------------------

    def scan_supplement(
        self,
        ticket_id: str,
        *,
        image_path: str | Path | None = None,
        image_bytes: bytes | None = None,
        version: str | None = None,
        against_snapshot_id: str | None = None,
        counter_id: str = "COUNTER-01",
        label: str = "扫描补图",
        now: float | None = None,
    ) -> dict[str, Any]:
        """对补图跑同一套固定模型，把金额/行号差异登记为纠正事件。

        纠正事件关联到当前已确认快照，但**不修改**快照与任何既有回执；
        新图版本不能覆盖先前退款。
        """
        image, image_ref = self._open_image(
            ticket_id, image_rel=None, image_path=image_path, image_bytes=image_bytes
        )
        payload = recognize(image, ticket_id).to_dict()
        ts = now if now is not None else self.clock()

        with self.store.transaction() as state:
            sid = against_snapshot_id or (state["tickets"].get(ticket_id, [None]) or [None])[-1]
            snap = state["snapshots"].get(sid) if sid else None
            if snap is None:
                raise SnapshotNotFound(f"票 {ticket_id} 没有可关联的已确认票面快照")
            if payload["weights_checksum"] != snap["weights_checksum"]:
                raise ReturnError(
                    "补图识读权重与冻结票面不一致，拒绝登记纠正",
                    code="MODEL_CHECKSUM_MISMATCH", http_status=500,
                )

            old_items = {line_key_of_item(it): it for it in snap["result"]["items"]}
            changes: list[dict] = []
            for it in payload["items"]:
                key = line_key_of_item(it)
                old = old_items.get(key)
                if old is None:
                    changes.append({"line_key": key, "kind": "new_line",
                                    "new_cents": it["amount_cents"]})
                    continue
                if old["amount_cents"] != it["amount_cents"]:
                    old_scores = snap["result"]["digit_scores"].get(key, [])
                    new_scores = payload["digit_scores"].get(key, [])
                    changes.append({
                        "line_key": key,
                        "kind": "amount_correction",
                        "name": it["name"],
                        "old_cents": old["amount_cents"],
                        "new_cents": it["amount_cents"],
                        "delta_cents": it["amount_cents"] - old["amount_cents"],
                        "line_nos": list(it["line_nos"]),
                        "old_confidence_min": min(old_scores) if old_scores else None,
                        "new_confidence_min": min(new_scores) if new_scores else None,
                    })
                elif list(old["line_nos"]) != list(it["line_nos"]):
                    changes.append({"line_key": key, "kind": "line_identity_change",
                                    "old_line_nos": old["line_nos"],
                                    "new_line_nos": list(it["line_nos"])})
            for key in old_items:
                if key not in {line_key_of_item(it) for it in payload["items"]}:
                    changes.append({"line_key": key, "kind": "line_missing_in_supplement"})

            state["seq"]["scan_version"] += 1
            sv_id = f"SV{state['seq']['scan_version']:06d}"
            version = version or f"v{state['seq']['scan_version']}"
            scan_version = {
                "scan_version_id": sv_id,
                "ticket_id": ticket_id,
                "version": version,
                "label": label,
                "image_ref": image_ref,
                "weights_checksum": payload["weights_checksum"],
                "created_at": now_iso(ts),
                "created_ts": ts,
                "counter_id": counter_id,
                "item_summary": [
                    {"line_key": line_key_of_item(it), "name": it["name"],
                     "amount_cents": it["amount_cents"], "line_nos": it["line_nos"]}
                    for it in payload["items"]
                ],
            }
            state["scan_versions"].append(scan_version)

            corrections = []
            for ch in changes:
                state["seq"]["correction"] += 1
                cid = f"COR{state['seq']['correction']:06d}"
                corr = {
                    "correction_id": cid,
                    "scan_version_id": sv_id,
                    "ticket_id": ticket_id,
                    "snapshot_id": snap["snapshot_id"],
                    "version": version,
                    "created_at": now_iso(ts),
                    "created_ts": ts,
                    "counter_id": counter_id,
                    "adopted_snapshot_id": None,
                    **ch,
                }
                state["corrections"].append(corr)
                corrections.append(corr)
            state["seq"]["event"] += 1
            state["events"].append({
                "seq": state["seq"]["event"], "ts": ts, "type": "supplement_scan",
                "ticket_id": ticket_id, "snapshot_id": snap["snapshot_id"],
                "scan_version_id": sv_id, "changes": len(changes),
            })
            return {
                "ok": True,
                "scan_version": scan_version,
                "snapshot_id": snap["snapshot_id"],
                "corrections": corrections,
                "model_checksum_verified": True,
                "snapshot_unchanged": True,
            }

    def adopt_correction(self, correction_id: str, *, counter_id: str = "COUNTER-01",
                        now: float | None = None) -> dict[str, Any]:
        """显式采纳纠正：用补图识读结果生成**新快照**；旧快照/旧退款保持不变。"""
        ts = now if now is not None else self.clock()
        with self.store.transaction() as state:
            corr = next((c for c in state["corrections"]
                         if c["correction_id"] == correction_id), None)
            if corr is None:
                raise ReturnError(f"纠正记录不存在：{correction_id}", code="CORRECTION_NOT_FOUND", http_status=404)
            sv = next((v for v in state["scan_versions"]
                       if v["scan_version_id"] == corr["scan_version_id"]), None)
            if sv is None:
                raise ReturnError("纠正关联的补图版本缺失", code="SCAN_VERSION_NOT_FOUND", http_status=404)
            if corr.get("adopted_snapshot_id"):
                sid = corr["adopted_snapshot_id"]
                return {"ok": True, "snapshot_id": sid, "reused": True}

            ref = sv["image_ref"]
            image, _ = self._open_image(
                corr["ticket_id"],
                image_rel=ref.get("rel") if ref.get("kind") == "catalog" else None,
                image_path=ref.get("ref") if ref.get("kind") == "path" else None,
                image_bytes=None,
            )
            payload = recognize(image, corr["ticket_id"]).to_dict()
            sid = self._snapshot_id(corr["ticket_id"], payload)
            if sid not in state["snapshots"]:
                base_snap = state["snapshots"][corr["snapshot_id"]]
                snapshot = {
                    "snapshot_id": sid,
                    "ticket_id": corr["ticket_id"],
                    "kind": "corrected",
                    "store_name": base_snap.get("store_name"),
                    "created_at": now_iso(ts),
                    "created_ts": ts,
                    "counter_id": counter_id,
                    "image_ref": ref,
                    "weights_checksum": payload["weights_checksum"],
                    "result": payload,
                    # 数量覆盖沿用原票面；单价按新实付与数量重算由行视图分摊处理
                    "sales": base_snap.get("sales", {}),
                    "source": "correction_adopted",
                    "based_on_snapshot_id": corr["snapshot_id"],
                    "correction_id": correction_id,
                }
                state["snapshots"][sid] = snapshot
                state["tickets"].setdefault(corr["ticket_id"], []).append(sid)
            corr["adopted_snapshot_id"] = sid
            return {"ok": True, "snapshot_id": sid, "reused": False,
                    "based_on_snapshot_id": corr["snapshot_id"]}

    # -- 行冻结 ------------------------------------------------------------

    def freeze_line(self, snapshot_id: str, line_key: str, *,
                    counter_id: str, reason: str = "另一柜台复核冻结",
                    now: float | None = None) -> dict:
        ts = now if now is not None else self.clock()
        fkey = f"{snapshot_id}::{line_key}"
        with self.store.transaction() as state:
            snap = state["snapshots"].get(snapshot_id)
            if snap is None:
                raise SnapshotNotFound(f"票面快照不存在：{snapshot_id}")
            if not any(line_key_of_item(it) == line_key for it in snap["result"]["items"]):
                raise LineNotFound(f"快照 {snapshot_id} 无模型行号 {line_key}")
            freeze = state["freezes"].get(fkey)
            if freeze and freeze.get("active"):
                return {"ok": True, "freeze": freeze, "reused": True}
            state["seq"]["freeze"] += 1
            freeze = {
                "freeze_id": f"FRZ{state['seq']['freeze']:06d}",
                "snapshot_id": snapshot_id,
                "line_key": line_key,
                "counter_id": counter_id,
                "reason": reason,
                "active": True,
                "created_at": now_iso(ts),
                "created_ts": ts,
            }
            state["freezes"][fkey] = freeze
            state["seq"]["event"] += 1
            state["events"].append({"seq": state["seq"]["event"], "ts": ts,
                                    "type": "line_frozen", **freeze})
            return {"ok": True, "freeze": freeze, "reused": False}

    def release_freeze(self, snapshot_id: str, line_key: str, *,
                       counter_id: str = "COUNTER-01", now: float | None = None) -> dict:
        ts = now if now is not None else self.clock()
        fkey = f"{snapshot_id}::{line_key}"
        with self.store.transaction() as state:
            freeze = state["freezes"].get(fkey)
            if not freeze:
                raise LineNotFound(f"没有冻结记录：{fkey}")
            freeze["active"] = False
            freeze["released_at"] = now_iso(ts)
            freeze["released_by"] = counter_id
            return {"ok": True, "freeze": freeze}

    # -- 确认退货（核心事务） ----------------------------------------------

    def confirm_return(self, req: ReturnRequest | dict) -> dict[str, Any]:
        if isinstance(req, dict):
            req = ReturnRequest.from_dict(req)
        if req.qty <= 0:
            raise ReturnError("退货件数必须为正整数", code="BAD_QTY", http_status=400)
        idem = req.idempotency_key or req.scan_id or req.request_id
        ts = req.now if req.now is not None else self.clock()

        with self.store.transaction() as state:
            sid = req.snapshot_id
            if sid is None:
                ids = state["tickets"].get(req.ticket_id, [])
                sid = ids[-1] if ids else None
            snap = state["snapshots"].get(sid) if sid else None
            if snap is None:
                raise SnapshotNotFound(
                    f"票 {req.ticket_id} 尚未扫码冻结票面快照"
                    if sid is None else f"票面快照不存在：{sid}"
                )
            if snap["ticket_id"] != req.ticket_id:
                raise ReturnError(
                    f"请求票号 {req.ticket_id} 与快照票号 {snap['ticket_id']} 不一致",
                    code="TICKET_SNAPSHOT_MISMATCH", http_status=409,
                )

            item = next((it for it in snap["result"]["items"]
                         if line_key_of_item(it) == req.line_key), None)
            if item is None:
                raise LineNotFound(
                    f"模型输出中没有行号 {req.line_key}（票 {req.ticket_id}）；"
                    f"可退行：{[line_key_of_item(it) for it in snap['result']['items']]}"
                )
            paid_cents = int(item["amount_cents"])

            # 幂等：重复扫码/重复提交直接回原回执，不产生第二次退款
            if idem and idem in state["idempotency"]:
                rid = state["idempotency"][idem]
                old = state["receipts"][rid]
                fp_old = (old["ticket_id"], old["snapshot_id"], old["line_key"], old["qty_returned"])
                fp_new = (req.ticket_id, snap["snapshot_id"], req.line_key, req.qty)
                if fp_old != fp_new:
                    raise IdempotencyConflict(
                        f"幂等键 {idem} 已用于不同退货请求：{fp_old} vs {fp_new}"
                    )
                return {**old, "reused": True}

            fkey = f"{snap['snapshot_id']}::{req.line_key}"
            freeze = state["freezes"].get(fkey)
            if freeze and freeze.get("active"):
                raise LineFrozen(
                    f"行 {req.line_key} 已被柜台 {freeze.get('counter_id')} 冻结："
                    f"{freeze.get('reason', '')}",
                    freeze_id=freeze.get("freeze_id"),
                    frozen_by=freeze.get("counter_id"),
                )

            sales = snap.get("sales", {}).get(req.line_key) or {}
            qty_total = int(sales.get("qty", 1))
            unit_cents = int(sales.get("unit_cents") or (paid_cents // qty_total))
            ls = state["line_state"].get(fkey) or {"returned_qty": 0, "refunded_cents": 0}
            returned_qty = int(ls.get("returned_qty", 0))
            refunded_cents = int(ls.get("refunded_cents", 0))

            available = qty_total - returned_qty
            if req.qty > available:
                raise InsufficientQuantity(
                    f"行 {req.line_key} 可退件数不足：请求 {req.qty} 件，"
                    f"剩余 {available} 件（共 {qty_total} 件，已退 {returned_qty} 件）",
                    line_key=req.line_key, qty_total=qty_total,
                    returned_qty=returned_qty, available_qty=available,
                )

            # 金额分摊：单价×件数；整行退完时末单吸收分位尾差，保证逐分扣合
            completing = returned_qty + req.qty >= qty_total
            if completing and paid_cents != unit_cents * qty_total:
                refund_cents = paid_cents - refunded_cents
            else:
                refund_cents = unit_cents * req.qty
            if refund_cents <= 0:
                raise ReturnError("退款金额必须为正", code="BAD_REFUND_AMOUNT", http_status=409)
            if refunded_cents + refund_cents > paid_cents:
                raise InsufficientQuantity(
                    f"行 {req.line_key} 累计退款将超过票面实付 "
                    f"{cents_yuan(paid_cents)}",
                    paid_cents=paid_cents, already_refunded=refunded_cents,
                    attempted=refund_cents,
                )

            state["seq"]["receipt"] += 1
            seq = state["seq"]["receipt"]
            rid = f"RT{seq:08d}"
            pid = f"INV{seq:08d}"
            created = now_iso(ts)

            new_returned_qty = returned_qty + req.qty
            new_refunded_cents = refunded_cents + refund_cents
            state["line_state"][fkey] = {
                "snapshot_id": snap["snapshot_id"],
                "ticket_id": req.ticket_id,
                "line_key": req.line_key,
                "qty_total": qty_total,
                "returned_qty": new_returned_qty,
                "refunded_cents": new_refunded_cents,
                "updated_at": created,
            }

            posting = {
                "posting_id": pid,
                "kind": "RETURN_STOCK_IN",
                "return_id": rid,
                "snapshot_id": snap["snapshot_id"],
                "ticket_id": req.ticket_id,
                "line_key": req.line_key,
                "item_no": int(item["item_no"]),
                "name": item["name"],
                "qty": req.qty,
                "unit_cents": unit_cents,
                "cents": refund_cents,
                "counter_id": req.counter_id,
                "created_at": created,
                # 库存入账与凭条差额都关联同一次已确认票面
                "basis": "confirmed_ticket_snapshot",
            }
            state["postings"][pid] = posting

            scores = snap["result"].get("digit_scores", {}).get(req.line_key, [])
            receipt = {
                "return_id": rid,
                "receipt_no": f"TH{datetime.fromtimestamp(ts).strftime('%Y%m%d')}-{seq:06d}",
                "status": "confirmed",
                "created_at": created,
                "created_ts": ts,
                "counter_id": req.counter_id,
                "ticket_id": req.ticket_id,
                "store_name": snap.get("store_name"),
                "snapshot_id": snap["snapshot_id"],
                "weights_checksum": snap.get("weights_checksum"),
                "line_key": req.line_key,
                "line_no": int(item["line_nos"][0]),
                "line_nos": [int(n) for n in item["line_nos"]],
                "folded_line_nos": [int(n) for n in item.get("folded_line_nos", [])],
                "item_no": int(item["item_no"]),
                "name": item["name"],
                "qty_returned": req.qty,
                "qty_total": qty_total,
                "unit_cents": unit_cents,
                "unit_yuan": cents_yuan(unit_cents),
                "paid_cents": paid_cents,
                "paid_yuan": cents_yuan(paid_cents),
                "returned_qty_after": new_returned_qty,
                "refunded_line_cents_after": new_refunded_cents,
                "balance_cents_after": paid_cents - new_refunded_cents,
                "refund_cents": refund_cents,
                "refund_yuan": cents_yuan(refund_cents),
                "refund_upper": cn_amount_upper(refund_cents),
                "confidence_min": min(scores) if scores else None,
                "digit_scores": [round(float(s), 6) for s in scores],
                "idempotency_key": idem,
                "scan_id": req.scan_id,
                "request_id": req.request_id,
                "note": req.note,
                "inventory_posting": posting,
                "voucher_basis": "same_confirmed_snapshot",
                "reused": False,
            }
            state["receipts"][rid] = receipt
            if idem:
                state["idempotency"][idem] = rid
            state["seq"]["event"] += 1
            state["events"].append({
                "seq": state["seq"]["event"], "ts": ts, "type": "return_confirmed",
                "return_id": rid, "ticket_id": req.ticket_id,
                "snapshot_id": snap["snapshot_id"], "line_key": req.line_key,
                "qty": req.qty, "refund_cents": refund_cents,
                "counter_id": req.counter_id, "idempotency_key": idem,
            })
            return receipt

    # -- 查询/对账 ---------------------------------------------------------

    def get_receipt(self, return_id: str) -> dict:
        state = self.store.read()
        receipt = state["receipts"].get(return_id)
        if receipt is None:
            raise ReturnError(f"退货回执不存在：{return_id}", code="RECEIPT_NOT_FOUND", http_status=404)
        return receipt

    def list_receipts(self) -> list[dict]:
        state = self.store.read()
        return sorted(state["receipts"].values(), key=lambda r: r["created_ts"])

    def list_corrections(self) -> list[dict]:
        return self.store.read()["corrections"]

    def ledger_reconciliation(self, state: dict | None = None) -> dict[str, Any]:
        """按 快照×行 汇总退款，逐分扣合票面实付。"""
        if state is None:
            state = self.store.read()
        rows: list[dict] = []
        ok = True
        total_refunded = 0
        total_receipts = 0
        for fkey, ls in sorted(state.get("line_state", {}).items()):
            snap = state["snapshots"].get(ls["snapshot_id"])
            if snap is None:
                continue
            item = next((it for it in snap["result"]["items"]
                         if line_key_of_item(it) == ls["line_key"]), None)
            paid = int(item["amount_cents"]) if item else ls.get("refunded_cents", 0)
            refunded = int(ls["refunded_cents"])
            returned_qty = int(ls["returned_qty"])
            qty_total = int(ls.get("qty_total", returned_qty))
            row_ok = refunded <= paid and (returned_qty < qty_total or refunded == paid)
            ok = ok and row_ok
            total_refunded += refunded
            rows.append({
                "ticket_id": ls["ticket_id"],
                "snapshot_id": ls["snapshot_id"],
                "line_key": ls["line_key"],
                "name": item["name"] if item else None,
                "paid_cents": paid,
                "qty_total": qty_total,
                "returned_qty": returned_qty,
                "refunded_cents": refunded,
                "balance_cents": paid - refunded,
                "fully_returned": returned_qty >= qty_total,
                "tied_exact": returned_qty >= qty_total and refunded == paid,
                "ok": row_ok,
            })
        receipts = list(state["receipts"].values())
        total_receipts = len(receipts)
        receipt_sum = sum(int(r["refund_cents"]) for r in receipts)
        postings_sum = sum(int(p["cents"]) for p in state["postings"].values())
        ok = ok and receipt_sum == total_refunded and postings_sum == total_refunded
        return {
            "ok": ok,
            "line_rows": rows,
            "receipt_count": total_receipts,
            "distinct_idempotency_keys": len(state["idempotency"]),
            "total_refunded_cents": total_refunded,
            "total_refunded_yuan": cents_yuan(total_refunded),
            "receipt_sum_cents": receipt_sum,
            "posting_sum_cents": postings_sum,
            "posting_count": len(state["postings"]),
            "correction_count": len(state["corrections"]),
            "frozen_lines": sum(1 for f in state["freezes"].values() if f.get("active")),
        }


# ---------------------------------------------------------------------------
# 退款凭条渲染（纯文本 + 可打印 HTML）
# ---------------------------------------------------------------------------

def render_voucher_text(r: dict) -> str:
    sep = "=" * 34
    fold = ""
    if r.get("folded_line_nos"):
        fold = f"（含折行 {','.join('L'+str(n) for n in r['folded_line_nos'])} 合并）"
    lines = [
        sep,
        f"        {r.get('store_name') or '售后退款凭条'}",
        "            退 款 凭 条",
        sep,
        f"凭条编号：{r['receipt_no']} ({r['return_id']})",
        f"确认时间：{r['created_at']}",
        f"受理柜台：{r['counter_id']}    操作员：售后",
        f"原票号：  {r['ticket_id']}",
        f"票面快照：{r['snapshot_id']}",
        f"模型校验：{r['weights_checksum'][:16]}…（固定权重独读）",
        "-" * 34,
        f"明细行：  L{r['line_no']} {r['name']}{fold}",
        f"行号集合：{','.join('L'+str(n) for n in r['line_nos'])}",
        f"单件原价：{r['unit_yuan']} 元（共 {r['qty_total']} 件）",
        f"票面实付：{r['paid_yuan']} 元",
        f"已退件数：{r['returned_qty_after'] - r['qty_returned']} -> "
        f"{r['returned_qty_after']} 件（本次退 {r['qty_returned']} 件）",
        f"本次退款：{r['refund_yuan']} 元（{r['refund_upper']}）",
        f"行剩余差额：{cents_yuan(r['balance_cents_after'])} 元",
        "-" * 34,
        f"库存入账：{r['inventory_posting']['posting_id']} "
        f"（退货入库 {r['qty_returned']} 件）",
        f"关联票面：{r['snapshot_id']} / 回执 {r['return_id']}",
        "本凭条与库存入账关联同次已确认票面；",
        "扫描补图的新版本不覆盖本退款。",
        sep,
        "顾客签字：____________    售后签章：________",
    ]
    if r.get("idempotency_key"):
        lines.insert(8, f"扫码幂等：{r['idempotency_key']}")
    return "\n".join(lines) + "\n"


def render_voucher_html(r: dict) -> str:
    def esc(v: Any) -> str:
        return (str(v)
                .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                .replace('"', "&quot;"))

    fold_note = ""
    if r.get("folded_line_nos"):
        fold_note = (
            f"<tr><th>折行合并</th><td class='mono'>"
            f"{esc(','.join('L'+str(n) for n in r['line_nos']))} "
            f"（折行 {esc(','.join('L'+str(n) for n in r['folded_line_nos']))} "
            f"已并入同一条实付行）</td></tr>"
        )
    dup_banner = (
        "<div class='dup'>重复扫码/重复提交：已返回原回执，未重复退款</div>"
        if r.get("reused") else ""
    )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>退款凭条 {esc(r['receipt_no'])}</title>
<style>
  body {{ font-family: "WenQuanYi Micro Hei", "Noto Sans CJK SC", sans-serif; background:#ececec; margin:0; padding:24px; }}
  .voucher {{ width:320px; margin:0 auto; background:#fff; padding:18px 16px; box-shadow:0 2px 12px rgba(0,0,0,.15); }}
  h1 {{ text-align:center; font-size:20px; margin:4px 0 2px; letter-spacing:6px; }}
  .store {{ text-align:center; font-size:15px; font-weight:bold; }}
  .mono {{ font-family:monospace; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; margin:8px 0; }}
  th,td {{ text-align:left; padding:3px 2px; vertical-align:top; }}
  th {{ color:#555; font-weight:normal; white-space:nowrap; width:84px; }}
  .rule {{ border-top:1px dashed #333; margin:8px 0; }}
  .amount {{ text-align:center; font-size:26px; font-weight:bold; color:#b42318; margin:6px 0; }}
  .upper {{ text-align:center; font-size:13px; }}
  .foot {{ font-size:11px; color:#555; line-height:1.6; }}
  .dup {{ background:#fff4e5; border:1px solid #f0a020; color:#8a5200; padding:6px; font-size:12px; margin:8px 0; text-align:center; }}
  .btns {{ text-align:center; margin:16px 0; }}
  button {{ font-size:15px; padding:8px 22px; margin:0 6px; border:0; border-radius:6px; background:#1f2933; color:#fff; cursor:pointer; }}
  @media print {{ body {{ background:#fff; padding:0; }} .btns {{ display:none; }} .voucher {{ box-shadow:none; width:auto; }} }}
</style></head>
<body>
<div class="btns">
  <button onclick="window.print()">打印退款凭条</button>
  <button onclick="window.close()">关闭</button>
</div>
<div class="voucher" id="v">
  <div class="store">{esc(r.get('store_name') or '售后退款凭条')}</div>
  <h1>退款凭条</h1>
  {dup_banner}
  <div class="rule"></div>
  <table>
    <tr><th>凭条编号</th><td class="mono">{esc(r['receipt_no'])}<br>{esc(r['return_id'])}</td></tr>
    <tr><th>确认时间</th><td class="mono">{esc(r['created_at'])}</td></tr>
    <tr><th>受理柜台</th><td>{esc(r['counter_id'])}</td></tr>
    <tr><th>原票号</th><td class="mono">{esc(r['ticket_id'])}</td></tr>
    <tr><th>票面快照</th><td class="mono" style="font-size:11px">{esc(r['snapshot_id'])}</td></tr>
    <tr><th>模型权重</th><td class="mono" style="font-size:11px">{esc(r.get('weights_checksum','')[:24])}…</td></tr>
    {f"<tr><th>扫码幂等</th><td class='mono'>{esc(r['idempotency_key'])}</td></tr>" if r.get('idempotency_key') else ""}
  </table>
  <div class="rule"></div>
  <table>
    <tr><th>商品</th><td>{esc(r['name'])}</td></tr>
    <tr><th>明细行</th><td class="mono">L{r['line_no']}（模型行号）</td></tr>
    {fold_note}
    <tr><th>单件原价</th><td class="mono">{esc(r['unit_yuan'])} 元 × {r['qty_total']} 件</td></tr>
    <tr><th>票面实付</th><td class="mono">{esc(r['paid_yuan'])} 元</td></tr>
    <tr><th>已退件数</th><td>{r['returned_qty_after'] - r['qty_returned']} → <b>{r['returned_qty_after']}</b> 件（本次退 {r['qty_returned']}）</td></tr>
  </table>
  <div class="amount">−{esc(r['refund_yuan'])} 元</div>
  <div class="upper">{esc(r['refund_upper'])}</div>
  <table>
    <tr><th>行剩余差额</th><td class="mono">{esc(cents_yuan(r['balance_cents_after']))} 元</td></tr>
    <tr><th>库存入账</th><td class="mono">{esc(r['inventory_posting']['posting_id'])} 退货入库 {r['qty_returned']} 件</td></tr>
  </table>
  <div class="rule"></div>
  <div class="foot">
    本凭条的退款差额与库存入账均关联同一次已确认票面快照
    <span class="mono">{esc(r['snapshot_id'])}</span>（回执
    <span class="mono">{esc(r['return_id'])}</span>）。<br>
    扫描补图产生的新版本仅作纠正登记，不覆盖本退款。
  </div>
  <div class="rule"></div>
  <table><tr><th>顾客签字</th><td>________________</td><th>售后签章</th><td>________</td></tr></table>
</div>
<script>
  if (new URLSearchParams(location.search).get('autoprint') === '1') {{
    window.addEventListener('load', () => setTimeout(() => window.print(), 300));
  }}
</script>
</body></html>"""
