"""纯标准库 Web 实验台：左右并排展示逐张单跑与双进程混批两套结果。

左面板：同一套模型在主进程逐张单跑得到的行框、商品名、金额。
右面板：两个工作进程混批推理后按原始票号映射回来的对应结果。
顶部可切换切批方案与票号，并展示逐位置信度偏差、金额是否一分不差、
S01/S02 补图隔离等核对结论。仅依赖标准库 http.server（环境无 Flask）。
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from PIL import Image

from . import config
from .annotate import render_annotated
from .pipeline import (
    build_schemes,
    run_single,
    run_mixed_batch,
    reconcile,
    verify_patch_isolation,
    Scheme,
)
from .validate import load_fixtures

_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>收银小票识读对比实验台</title>
<style>
  body { font-family: "WenQuanYi Micro Hei", sans-serif; margin: 0; background:#f4f5f7; color:#222; }
  header { background:#1f2933; color:#fff; padding:12px 20px; }
  header h1 { margin:0; font-size:18px; }
  .bar { display:flex; gap:16px; align-items:center; padding:10px 20px; background:#fff; border-bottom:1px solid #ddd; flex-wrap:wrap; }
  select, button { font-size:14px; padding:5px 10px; }
  .verdict { padding:6px 12px; border-radius:6px; font-weight:bold; }
  .ok { background:#e3f6e8; color:#1a7f37; }
  .bad { background:#fde7e9; color:#b42318; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:16px; padding:16px 20px; }
  .panel { background:#fff; border:1px solid #ddd; border-radius:8px; padding:14px; }
  .panel h2 { margin:0 0 10px; font-size:15px; }
  .panes { display:grid; grid-template-columns:auto 1fr; gap:14px; }
  img { border:1px solid #ccc; image-rendering:pixelated; max-width:100%; }
  table { border-collapse:collapse; width:100%; font-size:13px; }
  th,td { border-bottom:1px solid #eee; padding:4px 6px; text-align:left; }
  .mono { font-family:monospace; }
  .meta { font-size:12px; color:#666; margin-top:8px; word-break:break-all; }
  .tag { display:inline-block; padding:1px 6px; border-radius:4px; font-size:11px; color:#fff; }
  .t-item{background:#c82828;} .t-continuation{background:#286ec8;}
  .t-summary{background:#1e8c3c;} .t-separator{background:#969696;} .t-other{background:#6e6e6e;}
  .recon { font-size:13px; line-height:1.7; }
</style>
</head>
<body>
<header><h1>收银小票识读对比实验台 · 逐张单跑 vs 双进程混批</h1></header>
<div class="bar">
  <label>切批方案
    <select id="scheme" onchange="loadScheme()">__SCHEME_OPTS__</select>
  </label>
  <label>票号
    <select id="ticket" onchange="loadTicket()"></select>
  </label>
  <button onclick="runBatch()">重新混批推理</button>
  <span id="verdict"></span>
</div>
<div class="grid">
  <div class="panel">
    <h2>左 · 逐张单跑（单进程，逐票识读）</h2>
    <div class="panes">
      <img id="imgL" alt="single annotated">
      <div id="tblL"></div>
    </div>
    <div class="meta" id="metaL"></div>
  </div>
  <div class="panel">
    <h2>右 · 双进程混批（按原始票号映射回）</h2>
    <div class="panes">
      <img id="imgR" alt="batch annotated">
      <div id="tblR"></div>
    </div>
    <div class="meta" id="metaR"></div>
  </div>
</div>
<div class="panel" style="margin:0 20px 24px;">
  <h2>核对结论</h2>
  <div class="recon" id="recon"></div>
</div>
<script>
let SCHEMES = __SCHEMES_JSON__, CURRENT = {};
function schemeSel(){ return document.getElementById("scheme").value; }
function ticketSel(){ return document.getElementById("ticket").value; }
async function getJSON(u){ const r = await fetch(u); return r.json(); }
function tableHTML(payload){
  let rows = payload.lines.map(l => `<tr>
     <td class="mono">L${l.line_no}</td>
     <td><span class="tag t-${l.role}">${l.role}</span></td>
     <td>${l.text ?? ""}</td>
     <td class="mono">${l.amount_cents==null ? "" : (l.amount_cents/100).toFixed(2)}</td>
     <td class="mono">${(l.digit_scores||[]).map(x=>x.toFixed(3)).join(" ")}</td></tr>`).join("");
  return `<table><tr><th>行号</th><th>角色</th><th>文本</th><th>金额</th><th>逐位置信度</th></tr>${rows}</table>`;
}
function itemsHTML(payload){
  return payload.items.map(it => `<tr><td>${it.item_no}</td><td>${it.name}</td>
     <td class="mono">${(it.amount_cents/100).toFixed(2)}</td>
     <td class="mono">折行 ${JSON.stringify(it.folded_line_nos)}</td></tr>`).join("");
}
async function loadScheme(){
  const sid = schemeSel();
  const data = await getJSON(`/api/scheme?scheme=${encodeURIComponent(sid)}`);
  CURRENT = data;
  const t = document.getElementById("ticket");
  t.innerHTML = data.order.map(id => `<option ${id===data.ticket?"selected":""}>${id}</option>`).join("");
  renderVerdict(data.reconciliation, data.patch);
  await loadTicket();
}
async function loadTicket(){
  const sid = schemeSel(), tid = ticketSel();
  const data = await getJSON(`/api/compare?scheme=${encodeURIComponent(sid)}&ticket=${encodeURIComponent(tid)}`);
  document.getElementById("imgL").src = "data:image/png;base64," + data.single_png;
  document.getElementById("imgR").src = "data:image/png;base64," + data.batch_png;
  document.getElementById("tblL").innerHTML = tableHTML(data.single) +
     `<h3>合并商品项</h3><table><tr><th>#</th><th>商品名</th><th>金额</th><th>折行</th></tr>`+itemsHTML(data.single)+"</table>";
  document.getElementById("tblR").innerHTML = tableHTML(data.batch) +
     `<h3>合并商品项</h3><table><tr><th>#</th><th>商品名</th><th>金额</th><th>折行</th></tr>`+itemsHTML(data.batch)+"</table>";
  document.getElementById("metaL").innerHTML =
    `权重 sha256：<span class="mono">${data.single.weights_checksum}</span><br>空白票：${data.single.is_blank}`;
  document.getElementById("metaR").innerHTML =
    `权重 sha256：<span class="mono">${data.batch.weights_checksum}</span><br>空白票：${data.batch.is_blank}`;
  document.getElementById("recon").innerHTML = data.compare_html;
}
async function runBatch(){
  await getJSON(`/api/rerun?scheme=${encodeURIComponent(schemeSel())}`);
  await loadScheme();
}
function renderVerdict(rec, patch){
  const ok = rec.cent_exact && rec.max_score_diff <= 0.0002 && (patch.ok !== false);
  const el = document.getElementById("verdict");
  el.className = "verdict " + (ok ? "ok" : "bad");
  el.textContent = ok ? "✓ 核对通过" : "✗ 核对失败";
}
loadScheme();
</script>
</body>
</html>"""


class _State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.gt, self.catalog = load_fixtures()
        self.schemes: list[Scheme] = build_schemes()
        # scheme_id -> (single map, batch map, recon, patch)
        self.cache: dict[str, dict] = {}

    def get_scheme(self, scheme_id: str) -> Scheme:
        for s in self.schemes:
            if s.scheme_id == scheme_id:
                return s
        return self.schemes[0]

    def ensure(self, scheme: Scheme, force: bool = False) -> dict:
        with self.lock:
            if force or scheme.scheme_id not in self.cache:
                jobs = [(tid, self.catalog[tid]["image"]) for tid in scheme.order]
                single = {tid: run_single(tid, rel) for tid, rel in jobs}
                batch = run_mixed_batch(jobs)
                recon = reconcile(single, batch)
                patch = verify_patch_isolation(single)
                self.cache[scheme.scheme_id] = {
                    "single": single, "batch": batch,
                    "recon": recon, "patch": patch,
                }
            return self.cache[scheme.scheme_id]


_STATE: _State | None = None


def _state() -> _State:
    global _STATE
    if _STATE is None:
        _STATE = _State()
    return _STATE


def _compare_html(tid: str, single, batch, recon: dict) -> str:
    a, b = single.data, batch.data
    va = a["digit_scores"]
    vb = b["digit_scores"]
    rows = []
    for key in sorted(va, key=lambda k: int(k[1:])):
        x, y = va[key], vb.get(key, [])
        diffs = [abs(p - q) for p, q in zip(x, y)]
        md = max(diffs, default=0.0)
        rows.append(
            f"<tr><td class='mono'>{tid} {key}</td>"
            f"<td class='mono'>{md:.6f}</td>"
            f"<td>{'通过' if md <= config.MAX_SCORE_DIFF else '超限'}</td></tr>"
        )
    same_items = (
        [(i["name"], i["amount_cents"]) for i in a["items"]]
        == [(i["name"], i["amount_cents"]) for i in b["items"]]
    )
    return (
        f"<p>权重校验和一致：<b>{a['weights_checksum'] == b['weights_checksum']}</b></p>"
        f"<p>金额精确到分（逐项一致）：<b>{same_items}</b>；摘要一致：<b>{a['totals'] == b['totals']}</b></p>"
        f"<p>全方案最大逐位偏差：<span class='mono'>{recon['max_score_diff']:.6f}</span>"
        f"（阈值 {config.MAX_SCORE_DIFF}），共核对 {recon['compared_digits']} 个数字位</p>"
        "<table><tr><th>金额行</th><th>本行最大偏差</th><th>判定</th></tr>"
        + "".join(rows) + "</table>"
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # 静音默认访问日志
        pass

    def _send(self, code: int, ctype: str, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, "application/json; charset=utf-8",
                   json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        q = parse_qs(parsed.query)
        state = _state()
        try:
            if parsed.path in ("/", "/index.html"):
                opts = "".join(
                    f"<option value='{s.scheme_id}'>方案 {s.scheme_id} · {s.description}</option>"
                    for s in state.schemes
                )
                schemes_json = json.dumps(
                    [{"id": s.scheme_id, "desc": s.description} for s in state.schemes],
                    ensure_ascii=False)
                html = (
                    _PAGE
                    .replace("__SCHEME_OPTS__", opts)
                    .replace("__SCHEMES_JSON__", schemes_json)
                )
                self._send(200, "text/html; charset=utf-8", html.encode("utf-8"))
                return
            if parsed.path == "/api/scheme":
                scheme = state.get_scheme(q.get("scheme", ["A"])[0])
                entry = state.ensure(scheme)
                self._json({
                    "order": scheme.order,
                    "ticket": scheme.order[0],
                    "reconciliation": entry["recon"],
                    "patch": entry["patch"],
                })
                return
            if parsed.path == "/api/rerun":
                scheme = state.get_scheme(q.get("scheme", ["A"])[0])
                entry = state.ensure(scheme, force=True)
                self._json({"ok": True, "reconciliation": entry["recon"]})
                return
            if parsed.path == "/api/compare":
                scheme = state.get_scheme(q.get("scheme", ["A"])[0])
                tid = q.get("ticket", [scheme.order[0]])[0]
                entry = state.ensure(scheme)
                single = entry["single"][tid]
                batch = entry["batch"][tid]
                img = Image.open(config.DATA_DIR / state.catalog[tid]["image"])
                import base64
                self._json({
                    "single": single.data,
                    "batch": batch.data,
                    "single_png": base64.b64encode(
                        render_annotated(img, single.data)).decode(),
                    "batch_png": base64.b64encode(
                        render_annotated(img, batch.data)).decode(),
                    "compare_html": _compare_html(
                        tid, single, batch, entry["recon"]),
                })
                return
            self._json({"error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001 - 界面需要看到失败原因
            self._json({"error": repr(exc)}, 500)


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"对比实验台已启动：http://{host}:{port}")
    httpd.serve_forever()


def main() -> int:
    import argparse
    p = argparse.ArgumentParser(description="收银小票识读对比实验台 Web 服务")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    serve(args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
