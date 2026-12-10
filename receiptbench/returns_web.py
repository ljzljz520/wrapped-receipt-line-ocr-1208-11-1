"""售后部分退货 Web 台（纯标准库 http.server）。

启动：``python -m receiptbench.returns_web [--host 127.0.0.1] [--port 8001]``

接口：
- ``GET  /``                       售后界面
- ``GET  /voucher/<return_id>``   可打印退款凭条页
- ``GET  /api/returnable?ticket=`` 固定模型识读 + 冻结快照，返回可退行/置信度
- ``GET  /api/receipt/<rid>``      回执与凭条文本
- ``POST /api/confirm``            确认部分退货（幂等；原子扣件）
- ``POST /api/freeze`` / ``/api/release``
- ``POST /api/supplement``         扫描补图登记金额纠正（不改快照）
- ``POST /api/scenario/correction/setup``  内置纠正/冻结/异票场景演示
- ``POST /api/demo/race``          双柜台并发抢最后一件演示
- ``POST /api/replay``             回放内置 60 笔（或提交自定义记录）
- ``GET  /api/image?ticket=``      标注行框的小票图
"""
from __future__ import annotations

import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from PIL import Image

from . import config
from .annotate import render_annotated
from .return_replay import run_correction_scenario, run_replay
from .returns import (
    ReturnError,
    ReturnRequest,
    ReturnService,
    render_voucher_html,
    render_voucher_text,
)
from .return_replay import load_dataset

_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>售后部分退货台 · 票面明细行直发</title>
<style>
  :root { --ink:#1f2933; --muted:#6b7280; --line:#e5e7eb; --red:#b42318; --green:#1a7f37; --blue:#1d4ed8; --amber:#b45309; }
  * { box-sizing:border-box; }
  body { font-family:"WenQuanYi Micro Hei","Noto Sans CJK SC",sans-serif; margin:0; background:#f3f4f6; color:var(--ink); }
  header { background:#111827; color:#fff; padding:12px 22px; display:flex; align-items:baseline; gap:14px; flex-wrap:wrap; }
  header h1 { margin:0; font-size:18px; }
  header .sub { font-size:12px; color:#9ca3af; }
  .bar { display:flex; gap:10px; align-items:center; padding:10px 22px; background:#fff; border-bottom:1px solid var(--line); flex-wrap:wrap; }
  input,select,button { font-size:14px; font-family:inherit; }
  input[type=text] { padding:6px 10px; border:1px solid #cbd5e1; border-radius:6px; width:150px; }
  select { padding:6px 8px; border:1px solid #cbd5e1; border-radius:6px; background:#fff; }
  button { padding:7px 14px; border:0; border-radius:6px; background:#1f2933; color:#fff; cursor:pointer; }
  button.primary { background:var(--red); font-weight:bold; }
  button.ghost { background:#e5e7eb; color:#1f2933; }
  button:disabled { opacity:.45; cursor:not-allowed; }
  .wrap { display:grid; grid-template-columns:300px 1fr; gap:16px; padding:16px 22px; align-items:start; }
  .card { background:#fff; border:1px solid var(--line); border-radius:10px; padding:14px; }
  .card h2 { margin:0 0 10px; font-size:15px; }
  img.receipt { width:240px; border:1px solid #d1d5db; image-rendering:pixelated; display:block; margin:0 auto; }
  table { border-collapse:collapse; width:100%; font-size:13px; }
  th,td { border-bottom:1px solid #f0f0f0; padding:7px 6px; text-align:left; vertical-align:middle; }
  th { color:var(--muted); font-weight:600; white-space:nowrap; }
  .mono { font-family:ui-monospace,Menlo,monospace; }
  .tag { display:inline-block; padding:1px 7px; border-radius:999px; font-size:11px; color:#fff; white-space:nowrap; }
  .tag.ok { background:var(--green); } .tag.review { background:var(--amber); }
  .tag.done { background:#6b7280; } .tag.frozen { background:var(--red); }
  .tag.bad { background:#7f1d1d; }
  .conf { font-size:12px; }
  .conf.low { color:var(--amber); font-weight:bold; }
  .qtyctrl { display:inline-flex; align-items:center; gap:4px; }
  .qtyctrl button { padding:2px 9px; font-size:14px; background:#e5e7eb; color:#111; }
  .qtyctrl input { width:42px; text-align:center; padding:4px; }
  .alert { margin:0 22px 12px; padding:10px 14px; border-radius:8px; font-size:13px; display:none; }
  .alert.err { display:block; background:#fde7e9; color:var(--red); border:1px solid #f3b4ba; }
  .alert.ok { display:block; background:#e3f6e8; color:var(--green); border:1px solid #a6e3b8; }
  .confirm-box { margin-top:12px; border:2px solid var(--red); border-radius:10px; padding:14px; background:#fff7f7; display:none; }
  .confirm-box.show { display:block; }
  .confirm-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:8px 18px; font-size:13px; margin:8px 0 12px; }
  .confirm-grid b { font-size:16px; color:var(--red); }
  .voucher-preview { margin-top:14px; }
  .modal-bg { position:fixed; inset:0; background:rgba(0,0,0,.45); display:none; align-items:center; justify-content:center; z-index:50; }
  .modal-bg.show { display:flex; }
  .modal { background:#fff; border-radius:12px; width:min(860px,92vw); max-height:86vh; overflow:auto; padding:20px; }
  .modal h3 { margin-top:0; }
  .report-kv { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:8px; margin:10px 0; }
  .report-kv div { background:#f8fafc; border:1px solid var(--line); border-radius:8px; padding:8px 10px; font-size:13px; }
  .pill-pass { color:var(--green); font-weight:bold; } .pill-fail { color:var(--red); font-weight:bold; }
  .muted { color:var(--muted); font-size:12px; }
  .row-actions { white-space:nowrap; }
  .banner-corr { background:#fffbeb; border:1px solid #fcd34d; color:#92400e; padding:8px 12px; border-radius:8px; font-size:13px; margin-bottom:10px; display:none; }
  .banner-corr.show { display:block; }
  details { margin-top:8px; } summary { cursor:pointer; font-size:13px; color:var(--blue); }
  .scroll { max-height:420px; overflow:auto; }
</style>
</head>
<body>
<header>
  <h1>售后部分退货台</h1>
  <span class="sub">可退行直接来自固定识读模型输出的行号 · 金额 · 置信度；折行自动合并为同一条实付行</span>
</header>
<div class="bar">
  <label>票号 <input type="text" id="ticket" value="T001"></label>
  <label>柜台
    <select id="counter">
      <option>C01</option><option>C02</option><option>C07</option><option>C08</option><option>C31</option><option>C32</option>
    </select>
  </label>
  <button onclick="loadTicket()">扫码识读票面</button>
  <button class="ghost" onclick="runReplay()">回放 60 笔退货记录</button>
  <button class="ghost" onclick="setupScenario()">补图纠正·冻结场景</button>
  <button class="ghost" onclick="demoRace()">双柜机抢最后一件</button>
  <span id="snapMeta" class="muted"></span>
</div>
<div id="alert" class="alert"></div>
<div class="wrap">
  <div class="card">
    <h2>票面行框（固定模型标注）</h2>
    <img id="receiptImg" class="receipt" alt="小票标注图">
    <div class="muted" id="imgMeta" style="margin-top:6px"></div>
    <div class="banner-corr" id="corrBanner"></div>
  </div>
  <div class="card">
    <h2>票面明细行 · 选择退货件数</h2>
    <div class="scroll">
    <table>
      <thead><tr>
        <th>模型行号</th><th>商品 / 折行合并</th><th>置信度</th>
        <th>原价</th><th>票面实付</th><th>数量/已退/剩余</th><th>状态</th><th>操作</th>
      </tr></thead>
      <tbody id="rows"><tr><td colspan="8" class="muted">输入票号后点击“扫码识读票面”</td></tr></tbody>
    </table>
    </div>
    <div class="confirm-box" id="confirmBox">
      <div style="font-weight:bold;font-size:15px;">核对退货信息并确认</div>
      <div class="confirm-grid" id="confirmGrid"></div>
      <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
        <button class="primary" id="confirmBtn" onclick="doConfirm()">确认退货 · 当场打印凭条</button>
        <button class="ghost" onclick="cancelConfirm()">取消</button>
        <span class="muted" id="confirmHint"></span>
      </div>
    </div>
    <div class="voucher-preview" id="voucherPreview"></div>
  </div>
</div>

<div class="modal-bg" id="modalBg">
  <div class="modal">
    <h3 id="modalTitle">回放报告</h3>
    <div id="modalBody"></div>
    <div style="text-align:right;margin-top:14px;"><button class="ghost" onclick="closeModal()">关闭</button></div>
  </div>
</div>

<script>
let CURRENT = null;      // 当前 /api/returnable 响应
let PENDING = null;      // 待确认行选择
function esc(s){ return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c])); }
function yuan(c){ return (c/100).toFixed(2); }
function showAlert(msg, ok){ const el=document.getElementById("alert"); el.className="alert "+(ok?"ok":"err"); el.textContent=msg; }
function clearAlert(){ document.getElementById("alert").className="alert"; document.getElementById("alert").textContent=""; }
async function postJSON(u, body){
  const r = await fetch(u, {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body||{})});
  const data = await r.json().catch(()=>({error:{message:"响应解析失败"}}));
  return {status:r.status, data};
}
async function getJSON(u){ const r=await fetch(u); return r.json(); }

function confCell(l){
  if (l.confidence_min==null) return '<span class="muted">—</span>';
  const cls = l.confidence_min < 0.9 ? "low" : "";
  const title = (l.digit_scores||[]).map(x=>x.toFixed(4)).join(" ");
  return `<span class="conf ${cls}" title="逐位置信度：${esc(title)}">最低 ${l.confidence_min.toFixed(3)}<br><span class="muted">均 ${(l.confidence_mean??0).toFixed(3)}</span></span>`;
}
function statusTag(l){
  if (l.frozen) return '<span class="tag frozen">已冻结</span>';
  if (l.remaining_qty<=0) return '<span class="tag done">已退完</span>';
  if (l.review_required) return '<span class="tag review">低置信待复核</span>';
  if (l.returnable) return '<span class="tag ok">可退</span>';
  return '<span class="tag bad">不可退</span>';
}
function renderRows(data){
  CURRENT = data;
  document.getElementById("snapMeta").textContent =
    `快照 ${data.snapshot.snapshot_id} · 权重 ${data.snapshot.weights_checksum.slice(0,12)}… · 冻结于 ${data.snapshot.created_at||""}`;
  document.getElementById("imgMeta").textContent =
    `来源 ${data.snapshot.image_ref?.rel || data.snapshot.image_ref?.ref || "上传图"}`;
  document.getElementById("receiptImg").src = `/api/image?ticket=${encodeURIComponent(data.ticket_id)}&_=${Date.now()}`;
  const tb = document.getElementById("rows");
  if (!data.lines.length){ tb.innerHTML='<tr><td colspan="8" class="muted">该票无商品明细行（空白票或识读无商品）</td></tr>'; return; }
  tb.innerHTML = data.lines.map(l => {
    const fold = l.folded_line_nos.length
      ? `<div class="muted">折行合并 ${l.line_nos.map(n=>"L"+n).join("+")}</div>` : "";
    const maxQ = l.remaining_qty;
    const ctrl = l.returnable
      ? `<span class="qtyctrl"><button onclick="stepQty('${l.line_key}',-1)">−</button>
         <input id="q-${l.line_key}" type="number" min="1" max="${maxQ}" value="1">
         <button onclick="stepQty('${l.line_key}',1)">+</button></span>`
      : `<span class="muted">—</span>`;
    const btn = l.returnable
      ? `<button class="primary" onclick="askConfirm('${l.line_key}')">选此${l.qty>1?'件':'行'}退货</button>`
      : `<button disabled>不可退</button>`;
    return `<tr>
      <td class="mono">${l.line_nos.map(n=>"L"+n).join("<br>")}</td>
      <td><b>${esc(l.name)}</b>${fold}</td>
      <td>${confCell(l)}</td>
      <td class="mono">${yuan(l.unit_cents)}</td>
      <td class="mono">${yuan(l.paid_cents)}</td>
      <td class="mono">共${l.qty} / 已退${l.returned_qty} / <b>剩${l.remaining_qty}</b></td>
      <td>${statusTag(l)}</td>
      <td class="row-actions">${ctrl}<br style="margin:4px">${btn}</td>
    </tr>`;
  }).join("");
  document.getElementById("confirmBox").classList.remove("show");
  document.getElementById("voucherPreview").innerHTML="";
}
function stepQty(key, d){
  const el=document.getElementById("q-"+key); let v=parseInt(el.value||"1",10)+d;
  const l=CURRENT.lines.find(x=>x.line_key===key);
  v=Math.max(1,Math.min(l.remaining_qty,v)); el.value=v;
}
async function loadTicket(){
  clearAlert(); cancelConfirm();
  const tid=document.getElementById("ticket").value.trim();
  if(!tid){ showAlert("请输入票号", false); return; }
  const data = await getJSON(`/api/returnable?ticket=${encodeURIComponent(tid)}&counter=${encodeURIComponent(document.getElementById("counter").value)}`);
  if (data.error){ showAlert(data.error.message||"识读失败", false); return; }
  renderRows(data);
  if (data.reused_snapshot) showAlert("该票已扫码冻结过，当前展示的是同一份已确认票面快照与最新退货进度。", true);
}
function askConfirm(key){
  const l=CURRENT.lines.find(x=>x.line_key===key);
  const qty=Math.max(1,Math.min(l.remaining_qty, parseInt(document.getElementById("q-"+key).value||"1",10)));
  PENDING={line:l,qty};
  const refund = l.unit_cents*qty; // 整除叙事用例；末件尾差由服务端分摊
  document.getElementById("confirmGrid").innerHTML = `
    <div>商品：<b>${esc(l.name)}</b></div>
    <div>模型行号：<span class="mono">${l.line_nos.map(n=>"L"+n).join(" + ")}</span></div>
    <div>单件原价：<span class="mono">${yuan(l.unit_cents)} 元</span>（共 ${l.qty} 件）</div>
    <div>票面实付：<span class="mono">${yuan(l.paid_cents)} 元</span></div>
    <div>已退件数：${l.returned_qty} 件（本次退 ${qty} 件，退完后 ${l.returned_qty+qty} 件）</div>
    <div>本次退款：<b>${yuan(refund)} 元</b></div>
    <div>最低置信度：<span class="mono">${l.confidence_min==null?"—":l.confidence_min.toFixed(4)}</span>${l.review_required?' <span class="tag review">请对照纸票复核</span>':''}</div>
    <div>柜台：${esc(document.getElementById("counter").value)}</div>`;
  document.getElementById("confirmHint").textContent = "确认后生成回执并可打印退款凭条；重复扫码不会重复退款。";
  document.getElementById("confirmBtn").disabled=false;
  document.getElementById("confirmBox").classList.add("show");
  document.getElementById("confirmBox").scrollIntoView({behavior:"smooth", block:"nearest"});
}
function cancelConfirm(){ PENDING=null; document.getElementById("confirmBox").classList.remove("show"); }
async function doConfirm(){
  if(!PENDING) return;
  const btn=document.getElementById("confirmBtn"); btn.disabled=true;
  const l=PENDING.line;
  const idem = `UI-${CURRENT.ticket_id}-${l.line_key}-${Date.now()}-${Math.random().toString(36).slice(2,7)}`;
  const {status,data} = await postJSON("/api/confirm", {
    ticket_id: CURRENT.ticket_id, snapshot_id: CURRENT.snapshot.snapshot_id,
    line_key: l.line_key, qty: PENDING.qty,
    counter_id: document.getElementById("counter").value,
    idempotency_key: idem, scan_id: idem
  });
  btn.disabled=false;
  if (!data.ok){
    showAlert(`退货被拒绝 [${data.error?.code||status}]：${data.error?.message||"未知错误"}`, false);
    return;
  }
  const r=data.receipt;
  showAlert(`${r.reused?"重复扫码：返回原回执 ":"退货确认成功："}${r.receipt_no}，退款 ${r.refund_yuan} 元，库存入账 ${r.inventory_posting.posting_id}`, true);
  document.getElementById("voucherPreview").innerHTML =
    `<div class="card" style="border-color:#1a7f37;">
       <h2>退款凭条已生成</h2>
       <div class="mono" style="font-size:12px;white-space:pre-wrap;background:#f8fafc;border:1px solid var(--line);border-radius:8px;padding:10px;">${esc(data.voucher_text)}</div>
       <div style="margin-top:10px;display:flex;gap:8px;flex-wrap:wrap;">
         <a href="/voucher/${r.return_id}?autoprint=1" target="_blank"><button class="primary">打印退款凭条</button></a>
         <button class="ghost" onclick="loadTicket()">刷新行状态</button>
       </div>
     </div>`;
  cancelConfirm();
  await loadTicketKeepAlert();
}
async function loadTicketKeepAlert(){
  const tid=document.getElementById("ticket").value.trim();
  const data = await getJSON(`/api/returnable?ticket=${encodeURIComponent(tid)}&counter=${encodeURIComponent(document.getElementById("counter").value)}`);
  if (data.ok!==false && !data.error) renderRows(data);
}
function openModal(title, html){ document.getElementById("modalTitle").textContent=title; document.getElementById("modalBody").innerHTML=html; document.getElementById("modalBg").classList.add("show"); }
function closeModal(){ document.getElementById("modalBg").classList.remove("show"); }
document.getElementById("modalBg").addEventListener("click", e => { if(e.target.id==="modalBg") closeModal(); });

async function runReplay(){
  showAlert("正在回放 60 笔记录（含双进程混批核对，约数秒）…", true);
  const {data} = await postJSON("/api/replay", {});
  if (!data.ok && !data.gates){ showAlert("回放失败："+(data.error?.message||""), false); return; }
  const rp=data.replay, g=data.gates||rp.gates;
  const row = (k,label)=>`<div>${label}：${g[k]?`<span class="pill-pass">通过</span>`:`<span class="pill-fail">未过</span>`}</div>`;
  let html = `<div class="report-kv">
    <div>记录数：<b>${rp.checks.record_count}</b>（新回执 ${rp.checks.new_receipts} / 重复回原回执 ${rp.checks.duplicate_receipt_replays} / 拒绝 ${rp.checks.rejected_count}）</div>
    <div>累计退款：<b>${rp.reconciliation.total_refunded_yuan} 元</b>（${rp.reconciliation.total_refunded_cents} 分）</div>
    <div>P95 确认耗时：<b class="mono">${rp.latency.p95_ms} ms</b>（门槛 150）</div>
    <div>P50 / max：<span class="mono">${rp.latency.p50_ms} / ${rp.latency.max_ms} ms</span></div>
    ${rp.mixed_batch?`<div>混批置信度最大偏移：<b class="mono">${rp.mixed_batch.max_score_diff.toFixed(6)}</b> / ${rp.mixed_batch.threshold}（${rp.mixed_batch.tickets}票 ${rp.mixed_batch.compared_digits}位）</div>`:""}
  </div>
  <div class="report-kv">
    ${row("records_60","60 笔记录")}${row("idempotency","重复扫码幂等")}
    ${row("concurrency_single_winner","双柜机抢件仅一次成功")}${row("money_cent_exact","累计退款逐分扣合")}
    ${row("p95_under_150ms","P95 &lt; 150ms")}${row("mixed_score_offset_under_00002","混批偏移 &lt; 0.0002")}
  </div>`;
  if (data.correction_scenario){
    const cs=data.correction_scenario;
    html += `<h3>补图纠正 / 冻结 / 异票同商品场景：${cs.ok?'<span class="pill-pass">通过</span>':'<span class="pill-fail">失败</span>'}</h3><table>`+
      Object.entries(cs.checks).map(([k,v])=>`<tr><td>${k}</td><td>${v?'<span class="pill-pass">true</span>':'<span class="pill-fail">false</span>'}</td></tr>`).join("")+`</table>`;
  }
  html += `<details><summary>并发组明细</summary><table><tr><th>组</th><th>目标</th><th>结果</th></tr>`+
    rp.checks.concurrency_groups.map(c=>`<tr><td class="mono">${c.group}</td><td class="mono">${c.target}</td><td>${c.results.map(r=>`${r.record_id}:${r.ok?(r.reused?"重复":"成功 "+r.return_id):("拒绝 "+r.code)}`).join("<br>")}</td></tr>`).join("")+`</table></details>`;
  openModal("60 笔退货回放报告", html);
  showAlert("回放完成，总体验收："+(data.ok?"PASS":"FAIL"), data.ok);
}
async function setupScenario(){
  clearAlert();
  const {data} = await postJSON("/api/scenario/correction/setup", {});
  if (!data.ok){ showAlert("场景载入失败："+(data.error?.message||""), false); return; }
  document.getElementById("ticket").value = "T021";
  await loadTicket();
  const b=document.getElementById("corrBanner");
  b.classList.add("show");
  b.innerHTML = `补图纠正场景已就绪：T021 的 <b>L9</b>（蓝月亮折行 L9+L10）补图把金额 42.90 纠正为 43.90，
    但原快照仍是 42.90 且 L9 已被柜台 <b>C07</b> 冻结（先前 C01 已退 1 件 14.30，不受新图影响）。
    用 C08 对 L9 发起退货会被拒绝；改扫 <a href="#" onclick="document.getElementById('ticket').value='T022';loadTicket();return false;">T022</a>
    的同商品（L7+L8 折行合并，9.50）可正常售后。`;
  document.getElementById("counter").value="C08";
  showAlert("场景已载入：可尝试对 T021 L9 退货（应被冻结拒绝），再切到 T022 同商品行退货。", true);
}
async function demoRace(){
  showAlert("正在让两台柜机同时提交同一单最后一件…", true);
  const {data} = await postJSON("/api/demo/race", {});
  if (!data.ok){ showAlert("并发演示失败："+(data.error?.message||""), false); return; }
  const rs=data.results;
  openModal("双柜机并发抢最后一件", `<div class="report-kv">
    <div>目标：<span class="mono">${data.target.ticket_id} ${data.target.line_key}</span>（剩余 1 件）</div>
    <div>账本该行已退件数：<b>${data.line_returned_qty}</b></div>
  </div><table><tr><th>柜机</th><th>结果</th><th>回执/错误码</th><th>退款(分)</th><th>耗时ms</th></tr>`+
    rs.map(r=>`<tr><td>${r.counter_id}</td><td>${r.ok?'<span class="pill-pass">退成</span>':'<span class="pill-fail">被拒</span>'}</td>
      <td class="mono">${r.ok?r.return_id:r.code}</td><td class="mono">${r.refund_cents??"—"}</td><td class="mono">${r.latency_ms}</td></tr>`).join("")+
    `</table><p class="muted">结论：只允许退成一次，严防重退。</p>`);
  showAlert(data.ok ? "并发抢件演示：仅一笔退成。" : "并发演示未达预期，请查看报告。", data.ok);
}
loadTicket();
</script>
</body></html>"""


class ReturnsHandler(BaseHTTPRequestHandler):
    server_version = "ReceiptReturns/1.0"

    def log_message(self, *args):  # 静音
        pass

    def __init__(self, *args, service: ReturnService | None = None, **kwargs):
        self.service = service or _default_service()
        super().__init__(*args, **kwargs)

    def _send(self, code: int, ctype: str, body: bytes, extra_headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra_headers or []):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: dict, code: int = 200):
        self._send(code, "application/json; charset=utf-8",
                   json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8"))

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length <= 0:
            return {}
        if length > 16 * 1024 * 1024:
            raise ReturnError("请求体过大", code="BODY_TOO_LARGE", http_status=413)
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        q = parse_qs(parsed.query)
        try:
            if parsed.path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", _PAGE.encode("utf-8"))
                return
            if parsed.path.startswith("/voucher/"):
                rid = parsed.path.rsplit("/", 1)[-1]
                receipt = self.service.get_receipt(rid)
                self._send(200, "text/html; charset=utf-8",
                           render_voucher_html(receipt).encode("utf-8"))
                return
            if parsed.path == "/api/returnable":
                tid = q.get("ticket", [""])[0]
                counter = q.get("counter", ["COUNTER-01"])[0]
                if not tid:
                    raise ReturnError("缺少 ticket 参数", code="BAD_REQUEST", http_status=400)
                data = self.service.scan_ticket(tid, counter_id=counter)
                self._json(data)
                return
            if parsed.path.startswith("/api/receipt/"):
                rid = parsed.path.rsplit("/", 1)[-1]
                r = self.service.get_receipt(rid)
                self._json({"ok": True, "receipt": r,
                            "voucher_text": render_voucher_text(r),
                            "voucher_html": render_voucher_html(r)})
                return
            if parsed.path == "/api/image":
                tid = q.get("ticket", [""])[0]
                state = self.service.store.read()
                sid = (state["tickets"].get(tid, [None]) or [None])[-1]
                catalog = self.service.catalog()
                rel = catalog[tid]["image"]
                img = Image.open(config.DATA_DIR / rel)
                if sid and sid in state["snapshots"]:
                    png = render_annotated(img, state["snapshots"][sid]["result"])
                else:
                    import base64 as _b64
                    from .model import recognize
                    result = recognize(img, tid).to_dict()
                    png = render_annotated(img, result)
                self._send(200, "image/png", png)
                return
            if parsed.path == "/api/health":
                self._json({"ok": True, "service": "returns", "schema": "receiptbench-returns/1"})
                return
            self._json({"ok": False, "error": {"code": "NOT_FOUND", "message": parsed.path}}, 404)
        except ReturnError as exc:
            self._json({"ok": False, "error": exc.to_dict()}, exc.http_status)
        except Exception as exc:  # noqa: BLE001
            self._json({"ok": False, "error": {"code": "INTERNAL", "message": repr(exc)}}, 500)

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            body = self._read_json()
            if parsed.path == "/api/confirm":
                req = ReturnRequest.from_dict(body)
                receipt = self.service.confirm_return(req)
                self._json({"ok": True, "receipt": receipt,
                            "voucher_text": render_voucher_text(receipt),
                            "voucher_html": render_voucher_html(receipt)},
                           200 if not receipt.get("reused") else 200)
                return
            if parsed.path == "/api/freeze":
                out = self.service.freeze_line(
                    body["snapshot_id"], body["line_key"],
                    counter_id=body.get("counter_id", "COUNTER-01"),
                    reason=body.get("reason", "另一柜台复核冻结"))
                self._json({"ok": True, **out})
                return
            if parsed.path == "/api/release":
                out = self.service.release_freeze(
                    body["snapshot_id"], body["line_key"],
                    counter_id=body.get("counter_id", "COUNTER-01"))
                self._json({"ok": True, **out})
                return
            if parsed.path == "/api/supplement":
                kwargs: dict = {"version": body.get("version"),
                                "against_snapshot_id": body.get("snapshot_id"),
                                "counter_id": body.get("counter_id", "COUNTER-01"),
                                "label": body.get("label", "扫描补图")}
                if body.get("image_b64"):
                    kwargs["image_bytes"] = base64.b64decode(body["image_b64"])
                elif body.get("image_path"):
                    kwargs["image_path"] = body["image_path"]
                else:
                    sup = config.DATA_DIR / "returns" / "supplements" / "T021_v2_amount_fix.png"
                    kwargs["image_path"] = sup
                out = self.service.scan_supplement(body["ticket_id"], **kwargs)
                self._json({"ok": True, **out})
                return
            if parsed.path == "/api/scenario/correction/setup":
                report = run_correction_scenario(service=self.service)
                self._json({"ok": report["ok"], "report": report})
                return
            if parsed.path == "/api/demo/race":
                self._json(self._demo_race())
                return
            if parsed.path == "/api/replay":
                if body.get("records"):
                    dataset = {"records": body["records"],
                               "sales_overlay": body.get("sales_overlay", {})}
                    report = run_replay(dataset, mixed_check=bool(body.get("mixed", False)))
                else:
                    dataset = load_dataset()
                    report = run_replay(dataset, mixed_check=bool(body.get("mixed", True)))
                scenario = run_correction_scenario() if body.get("with_scenario", True) else None
                gates = dict(report["gates"])
                if scenario:
                    gates["correction_scenario"] = scenario["ok"]
                self._json({"ok": all(gates.values()), "gates": gates,
                            "replay": report, "correction_scenario": scenario})
                return
            self._json({"ok": False, "error": {"code": "NOT_FOUND", "message": parsed.path}}, 404)
        except ReturnError as exc:
            self._json({"ok": False, "error": exc.to_dict()}, exc.http_status)
        except Exception as exc:  # noqa: BLE001
            self._json({"ok": False, "error": {"code": "INTERNAL", "message": repr(exc)}}, 500)

    def _demo_race(self) -> dict:
        """在独立临时账本上让两个柜台并发抢同一 qty=1 行的最后一件。"""
        import tempfile
        from concurrent.futures import ThreadPoolExecutor
        from .returns_fixtures import build_sales_overlay

        dataset = load_dataset()
        target = dataset["race_target"]
        overlay = dataset["sales_overlay"] or build_sales_overlay()
        svc = ReturnService(Path(tempfile.mkdtemp(prefix="rb-race-")) / "ledger.json")
        scan = svc.scan_ticket(target["ticket_id"], sales=overlay.get(target["ticket_id"]),
                               counter_id="DEMO")
        sid = scan["snapshot"]["snapshot_id"]
        barrier = threading.Barrier(2)

        def one(counter: str, idem: str):
            barrier.wait(timeout=10)
            req = ReturnRequest(ticket_id=target["ticket_id"], line_key=target["line_key"],
                                 qty=1, counter_id=counter, idempotency_key=idem,
                                 scan_id=idem, snapshot_id=sid)
            t0 = __import__("time").perf_counter()
            try:
                r = svc.confirm_return(req)
                return {"counter_id": counter, "ok": True, "return_id": r["return_id"],
                        "refund_cents": r["refund_cents"],
                        "latency_ms": round((__import__("time").perf_counter() - t0) * 1000, 3)}
            except ReturnError as e:
                return {"counter_id": counter, "ok": False, "code": e.code,
                        "message": e.message,
                        "latency_ms": round((__import__("time").perf_counter() - t0) * 1000, 3)}

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda a: one(*a), [("C31", "DEMO-RACE-A"),
                                                       ("C32", "DEMO-RACE-B")]))
        state = svc.store.read()
        ls = state["line_state"][f"{sid}::{target['line_key']}"]
        winners = [r for r in results if r["ok"]]
        return {"ok": len(winners) == 1 and ls["returned_qty"] == 1,
                "target": target, "results": results,
                "line_returned_qty": ls["returned_qty"]}


_DEFAULT_SERVICE: ReturnService | None = None
_SERVICE_LOCK = threading.Lock()


def _default_service() -> ReturnService:
    global _DEFAULT_SERVICE
    with _SERVICE_LOCK:
        if _DEFAULT_SERVICE is None:
            import os
            ledger = os.environ.get("RETURNS_LEDGER")
            _DEFAULT_SERVICE = ReturnService(ledger) if ledger else ReturnService()
        return _DEFAULT_SERVICE


def build_server(service: ReturnService | None = None, host: str = "127.0.0.1",
                 port: int = 8001) -> ThreadingHTTPServer:
    svc = service or _default_service()

    class _Handler(ReturnsHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, service=svc, **kwargs)

    return ThreadingHTTPServer((host, port), _Handler)


def serve(host: str = "127.0.0.1", port: int = 8001) -> None:
    httpd = build_server(host=host, port=port)
    print(f"售后部分退货台已启动：http://{host}:{port} （Ctrl+C 停止）")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main() -> int:
    import argparse
    p = argparse.ArgumentParser(description="售后部分退货 Web 台")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    args = p.parse_args()
    serve(args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
