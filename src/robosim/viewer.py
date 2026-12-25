"""シミュレータの画面を手元のブラウザに出す小さなサーバー。

127.0.0.1 だけで待ち受けるので、同じ PC のブラウザからしか見えない。
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .sim import Sim

PAGE = """<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><title>ロボットシミュレータ</title>
<style>
:root{--navy:#203864;--line:#d5d8de;--soft:#eef2f8;--red:#b3261e}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,"Yu Gothic UI","Hiragino Sans",sans-serif;background:#f4f4f2;color:#222}
main{display:grid;grid-template-columns:minmax(0,1.05fr) minmax(300px,1fr) minmax(280px,.95fr);gap:14px;max-width:1900px;margin:0 auto;padding:16px;height:100vh}
@media(max-width:900px){main{grid-template-columns:1fr;height:auto}}
.left,.right,.mid{min-height:0;display:flex;flex-direction:column;gap:12px}
img{width:100%;border-radius:6px;background:#000;display:block}
.row{display:flex;gap:16px;align-items:baseline;flex-wrap:wrap}
.big{font-size:28px;font-weight:600;color:var(--navy)}
.muted{color:#555;font-size:14px}
h2{font-size:15px;margin:0 0 6px;color:var(--navy)}
.panel{background:#fff;border:1px solid var(--line);border-radius:6px;padding:12px;min-height:0;overflow:auto}
#tree,#acts,#codeP{flex:1 1 auto}
.chart{margin:4px 0 18px}
.chart>.title{font-size:13px;color:#555;margin-bottom:4px}
.fl{display:flex;flex-direction:column;align-items:center}
.n{border:2px solid #c3c7cf;background:#f1f2f4;color:#8a8f99;border-radius:4px;padding:6px 12px;font-size:14px;text-align:center;max-width:260px}
.n small{display:block;font-size:12px;margin-top:1px}
.n.term{border-radius:18px;font-weight:600}
.n.call{border-left-width:7px;border-right-width:7px;border-style:double}
.n.jump{border-radius:14px;border-style:dashed;font-size:13px;padding:3px 10px}
.n.dec{border:0;background:#d9dce2;padding:10px 26px;clip-path:polygon(18px 0,calc(100% - 18px) 0,100% 50%,calc(100% - 18px) 100%,18px 100%,0 50%)}
.n.on{border-color:var(--navy);background:var(--navy);color:#fff;box-shadow:0 0 0 3px #c9d6ee}
.n.dec.on{background:var(--navy);box-shadow:none}
.n.seen{border-color:#8fa3c8;background:#eef2f8;color:#203864}
.n.dec.seen{background:#c9d6ee}
.n.on,.n.dec.on{color:#fff}
.n .now{display:block;font-size:12px;margin-top:3px;padding-top:3px;border-top:1px solid #ffffff66}
.grp{margin-top:10px;border:2px solid #c3c7cf;border-radius:8px;padding:0 12px 10px;display:flex;flex-direction:column;align-items:center}
.grp.on{border-color:var(--navy)}
.grp>.gt{position:relative;z-index:1;font-size:13px;font-weight:600;color:#8a8f99;background:#fff;padding:0 8px;margin-top:-10px;text-align:center;max-width:280px}
.grp>.gt small{display:block;font-weight:400;font-size:12px}
.grp.on>.gt{color:var(--navy)}
#code{font-family:Consolas,"BIZ UDGothic",monospace;font-size:13px;line-height:1.55;white-space:pre;margin:0}
#code .l{display:block;padding:0 6px;border-left:4px solid transparent;color:#444}
#code .l i{display:inline-block;width:26px;color:#aaa;font-style:normal;text-align:right;margin-right:10px}
#code .l.stack{background:var(--soft);border-left-color:#8fa3c8}
#code .l.cur{background:var(--navy);color:#fff;border-left-color:var(--navy)}
#code .l.cur i{color:#c9d6ee}
#code .c{color:#7a8a6a}#code .l.cur .c{color:#dfe8d2}
svg.flow{display:block;margin:0 auto;max-width:100%;height:auto}
svg.flow .s-idle{fill:#fff;stroke:#c9cdd5;stroke-width:1.5}
svg.flow .s-seen{fill:#e4ebf7;stroke:#7d93bd;stroke-width:1.5}
svg.flow .s-on{fill:#203864;stroke:#203864;stroke-width:1.5;filter:drop-shadow(0 0 5px #20386488)}
svg.flow .dash{stroke-dasharray:5 4}
svg.flow text.t{font-size:14px;fill:#9aa0aa}svg.flow text.ts{font-size:12px;fill:#a6abb4}
svg.flow text.seen{fill:#203864}svg.flow text.on{fill:#fff;font-weight:600}svg.flow text.ts.on{font-weight:400}
svg.flow .e{fill:none;stroke:#aab1be;stroke-width:1.6;stroke-linejoin:round}
svg.flow .ahp{fill:#aab1be}
svg.flow .grp{fill:#f7f8fa;stroke:#c3c7cf;stroke-width:1.5;stroke-dasharray:6 4}
svg.flow .grp.on{stroke:#203864}
svg.flow text.gt{font-size:13px;font-weight:600;fill:#6b7280}svg.flow text.gt.on{fill:#203864}
svg.flow .grp.ng{stroke:#c0392b;fill:#fdf0ee}svg.flow text.gb{font-size:12px;fill:#6b7280}svg.flow text.gb.ng{fill:#c0392b;font-weight:600}
svg.flow text.lab{font-size:12px;fill:#6b7280}
#nowBar{font-size:14px;color:#203864;background:#eef2f8;border-radius:5px;padding:5px 10px;margin:0 0 8px;min-height:30px}
.ar{width:2px;height:14px;background:#c3c7cf;position:relative}
.ar:after{content:"";position:absolute;left:-4px;bottom:-1px;border:5px solid transparent;border-top:6px solid #c3c7cf;border-bottom:0}
.ar.on{background:var(--navy)}.ar.on:after{border-top-color:var(--navy)}
.brs{display:flex;gap:10px;align-items:stretch;border-top:2px solid #c3c7cf;border-bottom:2px solid #c3c7cf;margin-top:6px}
.br{display:flex;flex-direction:column;align-items:center;padding:0 6px 8px;min-width:70px}
.br>.lab{font-size:12px;color:#8a8f99;background:#fff;padding:0 6px;margin-top:-9px}
.br.on>.lab{color:var(--navy);font-weight:600}
.br>.rest{flex:1;width:2px;background:#c3c7cf;min-height:10px}
.lp{border-left:2px solid #c3c7cf;border-bottom:2px solid #c3c7cf;border-radius:0 0 0 8px;padding:0 10px 22px 16px;position:relative;align-self:stretch}
.lp.on{border-color:var(--navy)}
.lp>.back{position:absolute;left:4px;bottom:2px;font-size:12px;color:#8a8f99}
.lp.on>.back{color:var(--navy)}
.chips{display:flex;flex-wrap:wrap;gap:4px;margin:6px 0 2px;justify-content:center;max-width:300px}
.chip{font-size:12px;border:1px solid #b8bec9;border-radius:10px;padding:1px 8px;color:#555;background:#fff}
.chip.done{background:#dfe5ef;border-color:#dfe5ef;color:#222}
.chip.running{background:var(--navy);border-color:var(--navy);color:#fff}
.chip.error{background:var(--red);border-color:var(--red);color:#fff}
.act{display:grid;grid-template-columns:46px 1fr;gap:8px;padding:6px 4px;border-bottom:1px solid #eee;font-size:14px}
.act.running{background:var(--soft)}
.act .t{color:#777;font-variant-numeric:tabular-nums}
.act .why{color:#444;font-size:13px}
.act .res{font-weight:600;color:var(--navy)}.act .res.ng{color:var(--red)}
.act .rule{color:#777;font-size:12px}
.cams{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.codeHead{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px}.codeHead h2{margin:0 auto 0 0}
.codeHead button{font:inherit;font-size:13px;padding:5px 12px;border:1px solid var(--navy);border-radius:5px;background:#fff;color:var(--navy);cursor:pointer}
.codeHead button:hover:enabled{background:var(--soft)}.codeHead button:disabled{border-color:var(--line);color:#8a8f99;cursor:default}
#codeMsg{flex-basis:100%;font-size:13px;color:#555}#codeMsg:empty{display:none}
.cams figure{margin:0}.cams figcaption{font-size:12px;color:#666;margin-top:2px;text-align:center}
pre{background:#fff;border:1px solid var(--line);border-radius:6px;padding:10px;white-space:pre-wrap;max-height:70px;overflow:auto;font-size:13px;margin:0}
</style></head><body><main>
<div class="left">
  <img src="/stream" alt="シミュレータの画面">
  <div class="cams">
    <figure><img src="/stream?cam=overhead" alt="上のカメラの映像"><figcaption>上のカメラ（scene.objects() が見ている絵）</figcaption></figure>
    <figure><img src="/stream?cam=hand" alt="手のカメラの映像"><figcaption>手のカメラ（robot.look_closer() が見ている絵）</figcaption></figure>
  </div>
  <div class="row"><span class="big" id="score">-</span><span id="msg" class="muted"></span></div>
  <div class="row muted"><span id="detail"></span></div>
  <div class="row muted"><span id="task"></span><span id="time"></span></div>
  <pre id="log"></pre>
  <div class="panel" id="acts"><h2>動きの記録</h2><div id="actBody"></div></div>
</div>
<div class="mid">
  <div class="panel" id="tree"><h2>ルールの流れ図</h2><div id="nowBar"></div><div id="treeBody">プログラムを実行すると、ここに流れ図が出ます</div></div>
</div>
<div class="right">
  <div class="panel" id="codeP"><div class="codeHead"><h2>プログラム</h2>
    <button id="saveBtn" disabled title="最後に走らせたプログラムを .py ファイルとして保存する">ファイルに保存</button>
    <button id="copyBtn" disabled title="最後に走らせたプログラムの文字を全部コピーする">コピー</button>
    <span id="codeMsg" role="status"></span></div><div id="code"></div></div>
</div>
</main><script>
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let LINES = [], LOOPS = {}, CALLS = {}, RES = {}, SEEN = new Set(), STAGE = '', JUDGE = false;
const on = n => LINES.some(l => l >= n.a && l <= n.b);
const G = 26;
const cv = document.createElement('canvas').getContext('2d');
function tw(t, size){ cv.font = (size || 14) + 'px system-ui,"Yu Gothic UI","Hiragino Sans",sans-serif'; return cv.measureText(String(t)).width; }
function wrap(t, n){ const out = []; t = String(t || ''); for (let i = 0; i < t.length; i += n) out.push(t.slice(i, i + n)); return out; }
function st(n){
  const here = n.type === 'if' ? LINES.includes(n.a) && (!n.act || JUDGE) : on(n) && !(n.do && JUDGE);
  return here ? 'on' : SEEN.has(n.a) ? 'seen' : 'idle';
}
function txt(cx, y, main, subs, cls){
  let s = `<text class="t ${cls}" x="${cx}" y="${y}" text-anchor="middle">${esc(main)}</text>`;
  subs.forEach((l, i) => { s += `<text class="ts ${cls}" x="${cx}" y="${y + 17 * (i + 1)}" text-anchor="middle">${esc(l)}</text>`; });
  return s;
}
function edge(pts, arrow){ return `<polyline class="e" points="${pts.map(p => p.join(',')).join(' ')}"${arrow ? ' marker-end="url(#ah)"' : ''}/>`; }
function lab(x, y, t, anchor){ return `<text class="lab" x="${x}" y="${y}" text-anchor="${anchor || 'start'}">${esc(t)}</text>`; }

function boxB(n){
  const subs = wrap(n.why, 16), cls = st(n);
  const w = Math.max(120, tw(n.text) + 36, ...subs.map(l => tw(l, 12) + 28)), h = 38 + 17 * subs.length;
  return {l: w / 2, r: w / 2, h, term: false, draw: (cx, y) =>
    `<rect class="s-${cls}" x="${cx - w / 2}" y="${y}" width="${w}" height="${h}" rx="7"/>` + txt(cx, y + 24, n.text, subs, cls)};
}
function pillB(text, cls, term, dashed){
  const w = tw(text) + 40, h = 32;
  return {l: w / 2, r: w / 2, h, term, draw: (cx, y) =>
    `<rect class="s-${cls}${dashed ? ' dash' : ''}" x="${cx - w / 2}" y="${y}" width="${w}" height="${h}" rx="16"/>` + txt(cx, y + 21, text, [], cls)};
}
function diamond(text, subs, cls, minw){
  const tw0 = Math.max(tw(text), minw || 0, ...subs.map(l => tw(l, 12)));
  const w = tw0 * 1.45 + 44, h = 58 + 17 * subs.length;
  return {w, h, draw: (cx, y) =>
    `<polygon class="s-${cls}" points="${cx},${y} ${cx + w / 2},${y + h / 2} ${cx},${y + h} ${cx - w / 2},${y + h / 2}"/>`
    + txt(cx, y + h / 2 + 5 - 8.5 * subs.length, text, subs, cls)};
}
// 途中でルールを抜ける所（return）。箱は作らず、矢印をルールの枠の右の通り道へ伸ばし、枠の出口へつなぐ
const FRAMES = [];
function exitB(n){
  return {l: 0, r: 0, h: 16, term: true, ex: true, noin: true, draw: (cx, y) => {
    const f = FRAMES[FRAMES.length - 1];
    if (!f) return '';
    return edge([[cx, y], [cx, y + 10], [f.gx, y + 10], [f.gx, f.yb - 6], [f.cx + 4, f.yb - 6]], true);
  }};
}
function seqB(list){
  const bs = list.map(block);
  const h = bs.reduce((a, b) => a + (b.noin ? b.h : G + b.h), 0);
  const cut = bs.findIndex(b => b.term);
  return {l: Math.max(0, ...bs.map(b => b.l)), r: Math.max(0, ...bs.map(b => b.r)), h, term: cut >= 0, ex: bs.some(b => b.ex), draw: (cx, y) => {
    let s = '', yy = y;
    for (const b of bs){
      if (b.noin){ s += b.draw(cx, yy); break; }
      s += edge([[cx, yy], [cx, yy + G - 2]], true) + b.draw(cx, yy + G); yy += G + b.h; if (b.term) break;
    }
    return s;
  }};
}
function ifB(n){
  const d = diamond(n.text, [], st(n)), Y = seqB(n.yes), N = seqB(n.no);
  const nx = Math.max(d.w / 2, Y.r) + 34 + (n.no.length ? N.l : 0);
  const yb = d.h + Y.h, nb = d.h / 2 + N.h, M = Math.max(yb, nb) + G / 2;
  return {l: Math.max(d.w / 2, Y.l), r: nx + Math.max(N.r, 12), h: M, term: Y.term && N.term, ex: Y.ex || N.ex, draw: (cx, y) => {
    let s = d.draw(cx, y) + Y.draw(cx, y + d.h) + lab(cx + 8, y + d.h + 15, 'はい') + lab(cx + d.w / 2 + 6, y + d.h / 2 - 7, 'いいえ');
    s += edge([[cx + d.w / 2, y + d.h / 2], [cx + nx, y + d.h / 2]]) + N.draw(cx + nx, y + d.h / 2);
    if (!Y.term) s += edge([[cx, y + yb], [cx, y + M]]);
    if (!N.term) s += edge([[cx + nx, y + nb], [cx + nx, y + M], [cx + 3, y + M]], true);
    return s;
  }};
}
function loopB(n){
  const its = (LOOPS[n.name] || {}).iterations || [];
  const cur = its.findIndex(i => i.state === 'running');
  const prog = !its.length ? 'まだある？' : cur >= 0 ? `まだある？（${its.length}個中 ${cur + 1}個目）` : `まだある？（${its.filter(i => i.state === 'done').length} / ${its.length} 済み）`;
  const d = diamond(n.text, [prog], on(n) ? 'on' : SEEN.has(n.a) ? 'seen' : 'idle', tw('まだある？（00個中 00個目）', 12)), B = seqB(n.body);
  const lx = Math.max(d.w / 2, B.l) + 24, rx = Math.max(d.w / 2 + tw('もうない', 12) + 14, B.r + 24);
  const bb = d.h + B.h;
  return {l: lx + 4, r: rx + 4, h: bb + G, term: false, ex: B.ex, draw: (cx, y) => {
    let s = d.draw(cx, y) + B.draw(cx, y + d.h) + lab(cx + 8, y + d.h + 15, 'ある') + lab(cx + d.w / 2 + 6, y + d.h / 2 - 7, 'もうない');
    s += edge([[cx, y + bb], [cx, y + bb + G / 2], [cx - lx, y + bb + G / 2], [cx - lx, y + d.h / 2], [cx - d.w / 2 - 3, y + d.h / 2]], true);
    s += edge([[cx + d.w / 2, y + d.h / 2], [cx + rx, y + d.h / 2], [cx + rx, y + bb + G], [cx, y + bb + G]]);
    return s;
  }};
}
function callB(n){
  const R = RES[n.text] || {ok: 0, fail: 0, last: ''};
  const B = seqB(n.body || []), pad = 16, cls = (on(n) ? 'on' : '') + (R.last === 'fail' || R.last === 'error' ? ' ng' : '');
  const badge = (R.ok || R.fail) ? `できた ${R.ok}・できなかった ${R.fail}` : '';
  const gut = B.ex ? 14 : 0;  // 途中で抜ける矢印の通り道（枠の右の内側）
  const l = Math.max(B.l + pad, tw(n.text, 13) + 36), r = Math.max(B.r + pad + gut, 60), h = 14 + B.h + pad + (B.ex ? 6 : 0);
  return {l, r, h, term: false, draw: (cx, y) => {
    FRAMES.push({gx: cx + r - 9, yb: y + h, cx});
    const body = B.draw(cx, y + 14);
    FRAMES.pop();
    return `<rect class="grp ${cls}" x="${cx - l}" y="${y}" width="${l + r}" height="${h}" rx="10"><title>${esc(n.description || '')}</title></rect>`
    + `<text class="gt ${cls}" x="${cx - l + 12}" y="${y + 19}">${esc(n.text)}</text>`
    + (badge ? `<text class="gb ${R.fail ? 'ng' : ''}" x="${cx + r - 10}" y="${y + 19}" text-anchor="end">${badge}</text>` : '') + edge([[cx, y], [cx, y + 14]]) + body
    + (B.term ? '' : edge([[cx, y + 14 + B.h], [cx, y + h]]));
  }};
}
function block(n){
  if (n.type === 'if') return ifB(n);
  if (n.type === 'loop') return loopB(n);
  if (n.type === 'call') return callB(n);
  if (n.type === 'exit') return exitB(n);
  if (n.type === 'jump') return pillB(n.text, st(n), true, true);
  return boxB(n);
}
function chart(c, running){
  if (!c.body.length) return '';
  const start = pillB('はじまり', running ? 'on' : 'seen', false), body = seqB(c.body), end = pillB('終わり', (!running && SEEN.size) ? 'on' : 'idle', false);
  const pad = 14, l = Math.max(start.l, body.l, end.l) + pad, r = Math.max(start.r, body.r, end.r) + pad;
  const H = pad + start.h + body.h + (body.term ? 0 : G + end.h) + pad, cx = l;
  let s = start.draw(cx, pad) + body.draw(cx, pad + start.h);
  if (!body.term) s += edge([[cx, pad + start.h + body.h], [cx, pad + start.h + body.h + G - 2]], true) + end.draw(cx, pad + start.h + body.h + G);
  return `<svg class="flow" viewBox="0 0 ${l + r} ${H}" width="${l + r}" height="${H}"><defs><marker id="ah" markerWidth="9" markerHeight="9" refX="7" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" class="ahp"/></marker></defs>${s}</svg>`;
}
function collect(n){
  if (n.kind === 'loop') LOOPS[n.name] = n; else CALLS[n.name] = (CALLS[n.name] || 0) + n.calls;
  if (n.kind === 'rule'){ const r = RES[n.name] || (RES[n.name] = {ok: 0, fail: 0, last: ''}); r.ok += n.ok || 0; r.fail += n.fail || 0; if (n.last) r.last = n.last; }
  (n.children || []).forEach(collect);
}
let CODE = '', FILE = 'program.py', msgTimer = 0;
function codeMsg(t){ const m = document.getElementById('codeMsg'); m.textContent = t; clearTimeout(msgTimer); msgTimer = setTimeout(() => { m.textContent = ''; }, 6000); }
document.getElementById('saveBtn').onclick = () => {
  const a = document.createElement('a'), url = URL.createObjectURL(new Blob([CODE], {type: 'text/x-python'}));
  a.href = url; a.download = FILE; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
  codeMsg(`${FILE} をダウンロードしました`);
};
document.getElementById('copyBtn').onclick = async () => {
  try{ await navigator.clipboard.writeText(CODE); codeMsg('プログラムを全部コピーしました'); }
  catch(e){ codeMsg('コピーできませんでした。「ファイルに保存」を使ってください'); }
};
let lastTree = '', lastActs = '', lastCode = '';
async function tick(){
  try{
    const s = await (await fetch('/status')).json();
    const sc = s.score || {};
    document.getElementById('score').textContent = sc.text ? sc.text : sc.count !== undefined ? `箱に ${sc.count} 個` : sc.total ? `${sc.correct} / ${sc.total} 個` : '-';
    document.getElementById('detail').textContent = sc.detail || '';
    document.getElementById('msg').textContent = s.message;
    document.getElementById('task').textContent = s.task ? `課題: ${s.task}（配置 ${s.seed}）` : '';
    document.getElementById('time').textContent = `シミュレーション時間 ${s.sim_time.toFixed(1)} 秒`;
    document.getElementById('log').textContent = s.log_tail || '';
    const tr = s.trace || {};
    LINES = tr.lines || []; LOOPS = {}; CALLS = {}; RES = {}; SEEN = new Set(tr.seen || []);
    const run = (tr.actions || []).filter(a => a.state === 'running').pop();
    STAGE = run ? (run.stage || '') : ''; JUDGE = !!tr.judging;
    document.getElementById('nowBar').textContent = run ? 'いま: ' + run.text + (STAGE ? ' ― ' + STAGE : '') : (s.running ? (JUDGE ? 'いま: 結果を確かめている' : 'いま: 次にすることを決めている') : '');
    CODE = s.code || ''; FILE = s.file || 'program.py';
    document.getElementById('saveBtn').disabled = document.getElementById('copyBtn').disabled = !CODE;
    const cur = LINES[LINES.length - 1];
    const ch = (s.code || '').split('\\n').map((t, i) => {
      const k = t.indexOf('#');
      const body = k >= 0 ? esc(t.slice(0, k)) + `<span class="c">${esc(t.slice(k))}</span>` : esc(t);
      return `<span class="l ${i + 1 === cur ? 'cur' : LINES.includes(i + 1) ? 'stack' : ''}"><i>${i + 1}</i>${body || ' '}</span>`;
    }).join('');
    if (ch !== lastCode){ document.getElementById('code').innerHTML = ch; lastCode = ch;
      const c = document.querySelector('#code .cur'); if (c) c.scrollIntoView({block:'nearest'}); }
    ((tr.tree && tr.tree.children) || []).forEach(collect);
    const flow = s.flow || [];
    const th = flow.length ? flow.map(c => chart(c, s.running)).join('') : '<span class="muted">プログラムを実行すると、ここに流れ図が出ます</span>';
    if (th !== lastTree){ document.getElementById('treeBody').innerHTML = th; lastTree = th;
      const ons = document.querySelectorAll('#treeBody rect.s-on, #treeBody polygon.s-on'); if (ons.length) ons[ons.length - 1].scrollIntoView({block:'nearest'}); }
    const ah = (tr.actions || []).map(a => `<div class="act ${a.state}"><div class="t">${a.t.toFixed(1)}秒</div><div>`
      + `<div>${esc(a.text)}${a.result ? ` <span class="res ${a.result.includes('なかった') ? 'ng' : ''}">→ ${esc(a.result)}</span>` : ''}</div>`
      + (a.why ? `<div class="why">理由: ${esc(a.why)}</div>` : '') + (a.rule ? `<div class="rule">ルール: ${esc(a.rule)}</div>` : '') + '</div></div>').join('');
    if (ah !== lastActs){ const box = document.getElementById('acts'); document.getElementById('actBody').innerHTML = ah; box.scrollTop = box.scrollHeight; lastActs = ah; }
  }catch(e){ document.getElementById('msg').textContent = 'シミュレータにつながっていません'; }
}
setInterval(tick, 300); tick();
</script></body></html>
"""


def _handler(sim: Sim):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # 標準出力・標準エラーを汚さない
            pass

        def do_GET(self):
            try:
                if self.path == "/":
                    self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
                elif self.path == "/status":
                    self._send(200, "application/json", json.dumps(asdict(sim.status), ensure_ascii=False).encode("utf-8"))
                elif self.path == "/stream":
                    self._stream()
                elif self.path.startswith("/stream?cam="):
                    cam = self.path.split("=", 1)[1]
                    if cam in ("overhead", "hand"):
                        self._stream_cam(cam)
                    else:
                        self._send(404, "text/plain", b"not found")
                else:
                    self._send(404, "text/plain", b"not found")
            except (BrokenPipeError, ConnectionError, OSError):
                pass

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _stream(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = -1
            idle = 0.0
            while True:
                if sim.frame_id != last and sim.latest_jpeg:
                    last, jpeg = sim.frame_id, sim.latest_jpeg
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    idle = 0.0
                else:
                    time.sleep(0.02)
                    idle += 0.02
                    if idle > 2.0 and sim.latest_jpeg:  # 止まっているあいだも接続を保つ
                        last = -1

        def _stream_cam(self, cam: str) -> None:
            """上のカメラか手のカメラの映像。見ているあいだだけ、シミュレータに描いてもらう。"""
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = -1
            idle = 0.0
            while True:
                sim.cam_wanted[cam] = time.perf_counter()
                fid, jpeg = sim.cam_frame_id.get(cam, 0), sim.cam_jpeg.get(cam)
                if jpeg and fid != last:
                    last = fid
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    idle = 0.0
                else:
                    time.sleep(0.05)
                    idle += 0.05
                    if idle > 2.0 and jpeg:
                        last = -1

    return Handler


def start_viewer(sim: Sim, port: int = 8765) -> str:
    """サーバーを別スレッドで起動して URL を返す。ポートが使われていれば次の番号を試す。"""
    for p in range(port, port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", p), _handler(sim))
        except OSError:
            continue
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, name="viewer", daemon=True).start()
        return f"http://127.0.0.1:{p}/"
    raise RuntimeError("画面用のポートを開けませんでした")
