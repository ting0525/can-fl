(() => {
  'use strict';
  const D = JSON.parse(document.getElementById('evidence').textContent);
  const LOCAL = window.REPORT_LOCAL !== false;
  if (!LOCAL) document.documentElement.classList.add('is-artifact');

  /* ---------------- helpers ---------------- */
  const $ = (id) => document.getElementById(id);
  const $q = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const esc = (v) => String(v).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmt = (x, n = 4) => Number(x).toFixed(n);
  const num = (x) => Number(x).toLocaleString('en-US');
  const pretty = (x) => JSON.stringify(x, null, 2);
  const hex2 = (b) => b.toString(16).padStart(2, '0');
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const T = {};
  const later = (key, ms, fn) => { (T[key] = T[key] || []).push(setTimeout(fn, reduceMotion ? 0 : ms)); };
  const clearT = (key) => { (T[key] || []).forEach(clearTimeout); T[key] = []; };
  const replay = (el) => {
    if (!el) return;
    el.classList.add('prep');
    void el.offsetWidth;
    requestAnimationFrame(() => requestAnimationFrame(() => el.classList.remove('prep')));
  };
  const PLAY = {};
  const ICON = '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5.5v13l11-6.5z"/></svg>';
  const playBtn = (key, label) => `<button class="play" type="button" data-play="${key}">${ICON}${label}</button>`;
  const SPC = '<span class="sp" aria-hidden="true"></span>';
  const tdisp = (t) => esc(String(t)).replace(/Ġ/g, SPC).replace(/Ċ/g, '<span class="nlg">↵</span>');
  const tplain = (t) => String(t).replace(/Ġ/g, '␣').replace(/Ċ/g, '↵');
  const safe = (name, fn) => { try { fn(); } catch (e) { console.error('render ' + name, e); } };

  // JSON with syntax colours; arrays of numbers stay on one line, arrays of strings go one per line
  function jhtml(v, ind = 0) {
    const pad = '  '.repeat(ind);
    if (v === null || v === undefined) return '<span class="jb">null</span>';
    if (typeof v === 'boolean') return `<span class="jb">${v}</span>`;
    if (typeof v === 'number') return `<span class="jn">${String(v)}</span>`;
    if (typeof v === 'string') return `<span class="js">${esc(JSON.stringify(v))}</span>`;
    if (Array.isArray(v)) {
      if (!v.length) return '[]';
      const isPrim = (a) => a.every((x) => x === null || typeof x !== 'object');
      const shortStr = (a) => a.every((x) => typeof x !== 'string' || x.length <= 10);
      if (isPrim(v) && shortStr(v)) return '[' + v.map((x) => jhtml(x)).join(', ') + ']';
      if (v.length <= 16 && v.every((x) => Array.isArray(x) && x.length <= 8 && isPrim(x))) return '[' + v.map((x) => jhtml(x)).join(', ') + ']';
      return '[\n' + v.map((x) => pad + '  ' + jhtml(x, ind + 1)).join(',\n') + '\n' + pad + ']';
    }
    const ks = Object.keys(v);
    return '{\n' + ks.map((k) => `${pad}  <span class="jk">"${esc(k)}"</span>: ${jhtml(v[k], ind + 1)}`).join(',\n') + '\n' + pad + '}';
  }
  function oc(fn, title, body, badge = '') {
    return `<div class="oc"><div class="oc-head"><span class="t">${badge}<span class="fn">${esc(fn)}</span>${title ? `<span>${esc(title)}</span>` : ''}</span><button class="copy" type="button">複製</button></div><pre>${body}</pre></div>`;
  }

  const KW = new Set(['def', 'return', 'for', 'in', 'if', 'else', 'elif', 'while', 'import', 'from', 'with', 'as', 'not', 'and', 'or', 'None', 'True', 'False', 'class', 'lambda', 'continue', 'break', 'raise', 'try', 'except', 'nonlocal', 'is']);
  const escT = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  function hlPy(line) {
    let out = '';
    let i = 0;
    const n = line.length;
    while (i < n) {
      const ch = line[i];
      if (ch === '#') { out += `<span class="cm">${escT(line.slice(i))}</span>`; break; }
      if (ch === '"' || ch === "'") {
        let j = i + 1;
        while (j < n && line[j] !== ch) { if (line[j] === '\\') j++; j++; }
        j = Math.min(n, j + 1);
        out += `<span class="st">${escT(line.slice(i, j))}</span>`;
        i = j;
        continue;
      }
      if (/[A-Za-z_]/.test(ch)) {
        let j = i + 1;
        while (j < n && /[A-Za-z0-9_]/.test(line[j])) j++;
        const w = line.slice(i, j);
        out += KW.has(w) ? `<span class="kw">${w}</span>` : escT(w);
        i = j;
        continue;
      }
      out += escT(ch);
      i++;
    }
    return out;
  }
  const code = (target, key) => {
    const c = D.code[key];
    const el = $(target);
    if (!c || !el) return;
    const rows = c.text.split('\n').map((ln, i) => `<div class="cl"><span class="no">${c.start + i}</span><span>${hlPy(ln)}</span></div>`).join('');
    el.innerHTML = `<details class="more"><summary>看原始程式 · <small>${esc(c.file)}:${c.start}</small></summary><div class="body"><div class="codeblock">${rows}</div></div></details>`;
  };

  /* ---------------- shared data ---------------- */
  const A = D.selected[0];
  const B = D.selected[1];
  const S = D.segments[0];
  const F = D.forward;
  const W = D.window;
  const caseName = (m) => (m === A.msg ? 'A' : m === B.msg ? 'B' : '');
  const caseKey = (m) => (m === A.msg ? 'ka' : m === B.msg ? 'kb' : '');
  const badge = (c) => `<span class="${c.msg === A.msg ? 'pa' : 'pb'}">${caseName(c.msg)}</span>`;
  const caseHead = (c) => `<div class="case-head"><strong>${badge(c)}報文 ${caseName(c.msg)} · 窗口第 ${c.msg} 筆</strong><span class="small">原檔第 ${num(c.line)} 行</span></div>`;
  const frameFor = (c) => ({ ts: c.ts, can_id: c.can_id, dlc: c.dlc, data: c.payload, injected: false });
  const tokenIndices = (c) => S.msg.map((m, i) => (m === c.msg ? i : -1)).filter((i) => i >= 0);
  const rawParts = (c) => c.raw.match(/^(\(\S+\))\s+(\S+)\s+([0-9A-Fa-f]+)#([0-9A-Fa-f]+)$/);
  const bt = F.tokens.filter((x) => x.segment === 0 && x.msg === B.msg);
  const pB = bt.map((x) => x.probability);
  const lineStarts = [];
  { let p = 0; for (const l of S.text.split('\n')) { lineStarts.push(p); p += l.length + 1; } }
  const PART = {
    public: { c: 'var(--g-public)', label: 'public 15%' },
    val: { c: 'var(--g-val)', label: 'val 5%' },
    local: { c: 'var(--g-local)', label: 'local 剩餘約60%' },
    test: { c: 'var(--g-test)', label: 'test 20%' },
  };

  /* ---------------- watch panel values ---------------- */
  const WATCH = {
    overview: [A.raw, B.raw, `原檔第 ${num(A.line)} 行`, `原檔第 ${num(B.line)} 行`],
    raw: [A.raw, B.raw, `原檔第 ${num(A.line)} 行`, `原檔第 ${num(B.line)} 行`],
    frames: [JSON.stringify(frameFor(A)), JSON.stringify(frameFor(B)), 'Frames 裡的一筆', 'Frames 裡的一筆'],
    segment: [`Δt ≈ ${fmt(A.gap, 6)} ms → 文字間隔 ${Math.floor(A.gap + 0.5)}`, `Δt ≈ ${fmt(B.gap, 6)} ms → 文字間隔 ${Math.floor(B.gap + 0.5)}`, `上一次同 ID：原檔第 ${num(A.previous_line)} 行`, `上一次同 ID：原檔第 ${num(B.previous_line)} 行`],
    blocks: [`第 ${W.block_index} 塊 · ${W.block.part} · frames[${num(W.block.start)}:${num(W.block.end)}]`, `第 ${W.block_index} 塊 · ${W.block.part} · frames[${num(W.block.start)}:${num(W.block.end)}]`, 'A/B 所在資料塊', 'A/B 所在資料塊'],
    windows: [`窗口第 ${A.msg} 筆`, `窗口第 ${B.msg} 筆`, `原檔第 ${num(W.first_line)}～${num(W.last_line)} 行`, `原檔第 ${num(W.first_line)}～${num(W.last_line)} 行`],
    text: [A.text, B.text, 'ID＋bytes＋同 ID 間隔', 'ID＋bytes＋同 ID 間隔'],
    encode: [`段 0 · 第 ${A.msg} 行`, `段 0 · 第 ${B.msg} 行`, 'base = 0', 'base = 0'],
    tokenizer: [JSON.stringify(tokenIndices(A).map((i) => S.ids[i])), JSON.stringify(tokenIndices(B).map((i) => S.ids[i])), `${tokenIndices(A).length} 個 tokens`, `${tokenIndices(B).length} 個 tokens`],
    mapping: [`msg = ${A.msg}（token ${tokenIndices(A)[0]}–${tokenIndices(A).slice(-1)[0]}）`, `msg = ${B.msg}（token ${tokenIndices(B)[0]}–${tokenIndices(B).slice(-1)[0]}）`, '', ''],
    mask: ['本次未抽中 · labels = -100', `[MASK] × ${tokenIndices(B).length} · labels = 原 token IDs`, '', ''],
    forward: ['本次沒被遮', `p(正確原文) ${fmt(Math.min(...pB), 3)}–${fmt(Math.max(...pB), 3)}`, '', `${bt.length} 個被遮 token`],
    training: ['不計 loss', `NLL ${fmt(Math.min(...bt.map((x) => x.nll)), 4)}–${fmt(Math.max(...bt.map((x) => x.nll)), 4)}`, '', `本批 loss ${fmt(F.loss, 6)}`],
    validation: ['—', '—', '驗證資料不更新參數', ''],
    scoring: [fmt(D.score.messages[A.msg], 6), fmt(D.score.messages[B.msg], 6), `group ${A.msg % 8}`, `group ${B.msg % 8}`],
    threshold: ['—', '—', '下方為教學例題', ''],
    auc: ['—', '—', '四窗口數學例題', ''],
    audit: [A.raw, B.raw, `原檔第 ${num(A.line)} 行`, `原檔第 ${num(B.line)} 行`],
  };

  /* ---------------- 00 overview: film strip ---------------- */
  safe('film', () => {
    const tokRow = (c) => tokenIndices(c).map((i) => tdisp(S.tokens[i])).join('<span class="muted">|</span>');
    const cols = [
      ['raw', '原始報文', [esc(A.raw.split(' ')[2]), `原檔第 ${num(A.line)} 行`], [esc(B.raw.split(' ')[2]), `原檔第 ${num(B.line)} 行`]],
      ['frames', 'read_log()', [`can_id ${A.can_id} · data [${A.payload.join(' ')}]`, `ts ${A.ts.toFixed(6)}`], [`can_id ${B.can_id} · data [${B.payload.join(' ')}]`, `ts ${B.ts.toFixed(6)}`]],
      ['segment', '同 ID 間隔', [`Δt ≈ ${fmt(A.gap, 6)} ms`, `上一次同 ID：第 ${num(A.previous_line)} 行`], [`Δt ≈ ${fmt(B.gap, 6)} ms`, `上一次同 ID：第 ${num(B.previous_line)} 行`]],
      ['text', '報文文字', [esc(A.text), ''], [esc(B.text), '']],
      ['tokenizer', 'tokens', [tokRow(A), `${tokenIndices(A).length} 個 tokens`], [tokRow(B), `${tokenIndices(B).length} 個 tokens`]],
      ['mask', '整筆遮蓋', ['本次未抽中', 'labels = -100'], [`[MASK] × ${tokenIndices(B).length}`, 'labels = 原 token IDs']],
      ['forward', '模型預測', ['本次沒被遮', ''], [`p(正確原文) ${fmt(Math.min(...pB), 3)}–${fmt(Math.max(...pB), 3)}`, `${bt.length} 個被遮 token`]],
      ['scoring', '報文分數', [fmt(D.score.messages[A.msg], 6), `group ${A.msg % 8}`], [fmt(D.score.messages[B.msg], 6), `group ${B.msg % 8}`]],
    ];
    let h = '<div class="fh"></div>';
    cols.forEach((c) => { h += `<div class="fh"><a href="#${c[0]}">${esc($(c[0]).dataset.step)}<i>${esc(c[1])}</i></a></div>`; });
    h += '<div class="lane"><span class="pa">A</span></div>';
    cols.forEach((c, i) => { h += `<div class="cell ra" style="--i:${i}">${c[2][0]}${c[2][1] ? `<span class="sub">${esc(c[2][1])}</span>` : ''}</div>`; });
    h += '<div class="lane"><span class="pb">B</span></div>';
    cols.forEach((c, i) => { h += `<div class="cell rb" style="--i:${i}">${c[3][0]}${c[3][1] ? `<span class="sub">${esc(c[3][1])}</span>` : ''}</div>`; });
    $('filmGrid').innerHTML = h;
    PLAY.film = () => replay($('film'));
  });

  /* ---------------- 01 raw ---------------- */
  safe('raw', () => {
    const lines = D.near.filter((n) => n.line >= 71744 && n.line <= 71760).map((n) => {
      const cls = n.line === A.line ? 'hA' : n.line === B.line ? 'hB' : 'dim';
      return `<div class="ln ${cls}"><span class="no">${n.line}</span><span>${esc(n.raw)}</span></div>`;
    }).join('');
    const rawCase = (c) => {
      const p = rawParts(c);
      const f = [[p[1], '時間戳（秒）', ''], [p[2], '介面', ''], [p[3], 'CAN ID', 'idf'], ['#', '', ''], [p[4], '8 個 payload bytes', '']];
      return `<article class="lanebox ${caseKey(c.msg)}">${caseHead(c)}
        <div class="anat">${f.map((x, i) => `<div class="f ${x[2]}" data-i="${i}">${esc(x[0])}${x[1] ? `<span>${x[1]}</span>` : ''}</div>`).join('')}</div>
        <div class="row small muted"><span>時間戳：${c.ts.toFixed(6)} 秒</span><span>CAN ID：0x${c.can_hex}</span></div>
        <div class="bytes">${c.payload.map((b, i) => `<div class="byte" data-b="${i}"><span class="hx">${hex2(b).toUpperCase()}</span><span class="ix">byte ${i}</span></div>`).join('')}</div>
      </article>`;
    };
    $('vis-raw').innerHTML = `<div class="vis-bar"><p class="cap">原始檔第 71,744～71,760 行，亮起來的兩行是報文 A 和 B。下方把同一行拆成欄位。</p>${playBtn('raw', '拆解欄位')}</div>
      <div class="term" id="term">${lines}</div>
      <div class="grid2">${D.selected.map(rawCase).join('')}</div>`;
    PLAY.raw = () => {
      clearT('raw');
      const fs = $$('#vis-raw .anat .f');
      const bs = $$('#vis-raw .byte');
      fs.forEach((f) => f.classList.remove('lit'));
      bs.forEach((b) => { b.style.transform = ''; });
      [0, 1, 2, 3, 4].forEach((i) => later('raw', 200 + i * 520, () => $$(`#vis-raw .anat .f[data-i="${i}"]`).forEach((f) => f.classList.add('lit'))));
      for (let j = 0; j < 8; j++) later('raw', 2900 + j * 130, () => $$(`#vis-raw .byte[data-b="${j}"]`).forEach((b) => { b.style.transform = 'translateY(-3px)'; }));
      later('raw', 4400, () => { fs.forEach((f) => f.classList.remove('lit')); bs.forEach((b) => { b.style.transform = ''; }); });
    };
    $('source-name').textContent = 'ambient_dyno_drive_basic_long.log';
    $('source-summary').textContent = `共 ${num(D.capture.count)} 筆報文；A/B 相距 ${B.line - A.line} 筆，兩筆中間的其他報文仍保留在完整窗口內。`;
    $('source-evidence').innerHTML = `<p class="mono wrap small">${esc(D.provenance.raw_path)}</p><p class="hash">SHA-256：${D.provenance.raw_sha256}</p><p class="small">本頁保留原始完整行；未改寫ID、payload或時間戳。byte索引由0開始。</p>`;
    code('code-read', 'read');
  });

  /* ---------------- 02 frames ---------------- */
  safe('frames', () => {
    const lane = (c, k) => {
      const p = rawParts(c);
      const bytes = c.payload.map((b, i) => `<div class="byte" style="--i:${i}"><span class="hx">${hex2(b).toUpperCase()}</span><span class="dc">${b}</span><span class="ix">byte ${i}</span></div>`).join('');
      return `<div class="lanebox ${k}">${caseHead(c)}
        <div class="conv">
          <span class="from">${esc(p[1])}</span><span class="op">去掉括號 float()</span><span class="to" style="--i:0">ts = ${c.ts}</span>
          <span class="from">${esc(p[3])}</span><span class="op">int(·, 16)</span><span class="to" style="--i:1">can_id = ${c.can_id}</span>
          <span class="from">（固定）</span><span class="op">ROAD 讀取器</span><span class="to" style="--i:2">dlc = ${c.dlc}</span>
          <span class="from">（先設）</span><span class="op">讀入時</span><span class="to" style="--i:3">injected = False</span>
          <span class="from">${esc(p[4])}</span><span class="op">bytes.fromhex()</span><span class="to" style="--i:4">data（上：十六進位，下：數值）</span>
        </div>
        <div class="bytes">${bytes}</div></div>`;
    };
    $('vis-frames').innerHTML = `<div class="vis-bar"><p class="cap">左邊是檔案裡的字串，右邊是讀進來的數值。按播放看每個欄位怎麼換。</p>${playBtn('frames', '播放字串 → 數值')}</div><div class="grid2">${lane(A, 'ka')}${lane(B, 'kb')}</div>`;
    PLAY.frames = () => replay($('vis-frames'));
    $('frames-cases').innerHTML = D.selected.map((c) => oc('read_log()', `回傳的 Frames 中，報文 ${caseName(c.msg)} 那一筆`, jhtml(frameFor(c)), badge(c))).join('');
    $('frames-full').innerHTML = jhtml({ ts: W.ts, can_id: W.can_id, dlc: W.dlc, data: W.data, injected: W.injected });
  });

  /* ---------------- 03 segment & gaps ---------------- */
  safe('segment', () => {
    $('segment-summary').innerHTML = `<p>此錄製實際產生 <strong>${D.capture.segments.length} 個連續片段</strong>。</p><div class="mono small wrap">${D.capture.segments.map((s) => `${esc(s.name)}：${num(s.count)}筆`).join('<br>')}</div>`;
    const near = D.near.filter((n) => n.line >= 71705 && n.line <= 71757);
    const ts0 = Math.floor(near[0].ts);
    const rel = (t) => t - ts0;
    const t0 = rel(near[0].ts) - 0.0006;
    const t1 = rel(near[near.length - 1].ts) + 0.0006;
    const Wd = 1000, L = 150, R = 24, top = 60;
    const x = (t) => L + ((rel(t) - t0) / (t1 - t0)) * (Wd - L - R);
    const yA = top + 40, yB = top + 134, yO = top + 214, H = yO + 62;
    let s = `<svg class="chart" id="gapSvg" viewBox="0 0 ${Wd} ${H}" role="img" aria-label="同 ID 間隔時間軸">`;
    [[yA, `0x${A.can_hex}（A 的 ID）`, 'fa'], [yB, `0x${B.can_hex}（B 的 ID）`, 'fb'], [yO, '其他 ID', '']].forEach(([y, lbl, cls]) => {
      s += `<line class="grid" x1="${L}" x2="${Wd - R}" y1="${y}" y2="${y}"/><text x="${L - 10}" y="${y + 4}" text-anchor="end" class="${cls}">${lbl}</text>`;
    });
    for (let tk = Math.ceil(t0 * 200) / 200; tk <= t1 + 1e-9; tk += 0.005) {
      const xx = L + ((tk - t0) / (t1 - t0)) * (Wd - L - R);
      s += `<line class="grid" x1="${xx}" x2="${xx}" y1="${top + 10}" y2="${yO + 18}" stroke-dasharray="2 4"/><text x="${xx}" y="${H - 6}" text-anchor="middle">${(ts0 + tk).toFixed(3)}</text>`;
    }
    const bnd = D.segment_start_ts + 15 * W.block_index;
    const xb = x(bnd);
    s += `<line class="boundary" x1="${xb}" x2="${xb}" y1="${top - 30}" y2="${yO + 22}"/><text x="${xb - 6}" y="${top - 20}" text-anchor="end" class="lbl-strong">15 秒塊邊界（片段第 ${15 * W.block_index} 秒）：左邊第 ${W.block_index - 1} 塊，右邊第 ${W.block_index} 塊</text>`;
    near.forEach((n) => {
      const xx = x(n.ts);
      const isA = n.can_id === A.can_id, isB = n.can_id === B.can_id;
      const y = isA ? yA : isB ? yB : yO;
      const cls = isA ? 'tick-a' : isB ? 'tick-b' : 'tick-o';
      const hh = isA || isB ? 16 : 10;
      s += `<line class="${cls} gt" data-x="${xx.toFixed(1)}" x1="${xx}" x2="${xx}" y1="${y - hh}" y2="${y + hh}"><title>原檔第 ${n.line} 行 · 0x${n.can_id.toString(16).padStart(3, '0')} · ${n.ts.toFixed(6)} 秒</title></line>`;
    });
    const brk = (c, y, cls, tcls) => {
      const xa = x(c.previous_ts), xb2 = x(c.ts), yy = y - 28;
      const nearRight = xb2 > Wd - R - 90;
      const nearB = !nearRight && Math.abs(xb2 - xb) < 70;
      return `<path class="${cls} gb" pathLength="1" d="M${xa} ${y - 18} V${yy} H${xb2} V${y - 18}"/>
        <text x="${(xa + xb2) / 2}" y="${yy - 7}" text-anchor="middle" class="${tcls} gl">Δt ≈ ${fmt(c.gap, 6)} ms</text>
        <text x="${xa}" y="${y + 32}" text-anchor="middle">原檔第 ${num(c.previous_line)} 行</text>
        <text x="${nearRight ? xb2 + 6 : nearB ? xb2 + 8 : xb2}" y="${y + 32}" text-anchor="${nearRight ? 'end' : nearB ? 'start' : 'middle'}" class="${tcls}">${caseName(c.msg)} · 第 ${num(c.line)} 行</text>`;
    };
    s += brk(A, yA, 'brk-a', 'fa') + brk(B, yB, 'brk-b', 'fb');
    s += `<line class="cursor" id="gapCursor" x1="${L}" x2="${L}" y1="${top - 6}" y2="${yO + 22}" opacity="0"/></svg>`;
    $('vis-gap').innerHTML = `<div class="vis-bar"><p class="cap">原檔第 71,705～71,757 行的時間軸（單位：秒）。每根短線是一筆報文；上兩條只放跟 A、B 同 ID 的報文。</p>${playBtn('gap', '掃過時間軸')}</div><div style="overflow-x:auto">${s}</div>`;
    PLAY.gap = () => {
      clearT('gap');
      const svg = $('gapSvg');
      const cur = $('gapCursor');
      const ticks = $$('.gt', svg), brs = $$('.gb', svg), lbls = $$('.gl', svg);
      if (reduceMotion) return;
      ticks.forEach((t) => { t.style.transition = 'none'; t.style.opacity = '0.08'; });
      brs.forEach((b) => { b.style.transition = 'none'; b.style.strokeDasharray = '1'; b.style.strokeDashoffset = '1'; });
      lbls.forEach((l) => { l.style.transition = 'none'; l.style.opacity = '0'; });
      cur.setAttribute('opacity', '1');
      const n = 65, x0 = L, x1 = Wd - R;
      let k = 0;
      const step = () => {
        const xx = x0 + ((x1 - x0) * k) / n;
        cur.setAttribute('x1', xx); cur.setAttribute('x2', xx);
        ticks.forEach((t) => { if (+t.dataset.x <= xx) { t.style.transition = 'opacity .2s'; t.style.opacity = ''; } });
        [A, B].forEach((c, i) => {
          if (x(c.ts) <= xx && brs[i].style.strokeDashoffset === '1') {
            brs[i].style.transition = 'stroke-dashoffset .6s'; brs[i].style.strokeDashoffset = '0';
            lbls[i].style.transition = 'opacity .4s .3s'; lbls[i].style.opacity = '1';
          }
        });
        k++;
        if (k <= n) later('gap', 40, step);
        else later('gap', 400, () => { cur.setAttribute('opacity', '0'); brs.forEach((b) => { b.style.strokeDasharray = ''; b.style.strokeDashoffset = ''; }); lbls.forEach((l) => { l.style.opacity = ''; }); });
      };
      step();
    };
    $('split-output').innerHTML = oc('_split() → Segment', '本錄製的片段，以及 A、B 在片段裡的同 ID 間隔（索引 = 窗口 start + 窗口內編號）', jhtml({
      name: D.capture.segments[0].name,
      'len(frames)': D.capture.segments[0].count,
      [`gaps[${W.start + A.msg}]（A）`]: A.gap,
      [`gaps[${W.start + B.msg}]（B）`]: B.gap,
    }));
    $('gap-cases').innerHTML = D.selected.map((c) => `<div class="lanebox ${caseKey(c.msg)} gapcase">${caseHead(c)}
      <div class="small muted">上一次同 ID 0x${c.can_hex}：原檔第${num(c.previous_line)}行</div>
      <div class="flowv"><span>${c.previous_ts.toFixed(6)} 秒</span><span class="arrow">↓ 同ID再次出現</span><span>${c.ts.toFixed(6)} 秒</span></div>
      <div class="sum">Δt ≈ ${fmt(c.gap, 6)} ms\n文字間隔：${Math.floor(c.gap + 0.5)}</div>
      <p class="small muted">先前同ID報文位於本窗口與本15秒塊之前；間隔照整個片段計算。小數末位可能受浮點表示影響。</p></div>`).join('');
    code('code-split', 'split');
  });

  /* ---------------- 04 blocks ---------------- */
  safe('blocks', () => {
    let seed = 11;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    const order = D.blocks.map((_, i) => [rnd(), i]).sort((a, b) => a[0] - b[0]).map((p) => p[1]);
    const delay = [];
    order.forEach((bi, k) => { delay[bi] = k; });
    const btns = D.blocks.map((b, i) => `<button class="blk ${b.part}${i === W.block_index ? ' current' : ''}" type="button" data-block="${i}" style="--c:${PART[b.part].c};--d:${delay[i]}" title="第${i}塊 · ${b.part} · ${num(b.end - b.start)}筆 · 約第 ${i * 15}–${(i + 1) * 15} 秒" aria-label="第${i}塊 ${b.part}，${b.end - b.start}筆">${i}</button>`).join('');
    $('vis-blocks').innerHTML = `<div class="vis-bar"><p class="cap">本錄製的所有資料塊 · 深色外框是示範窗口所在塊。點任何一塊看它的內容。</p>${playBtn('blocks', '播放分組')}</div>
      <div class="blockgrid" id="blockgrid">${btns}</div>
      <div class="legend">${Object.values(PART).map((p) => `<span><i style="--c:${p.c}"></i>${p.label}</span>`).join('')}</div>
      <div class="selout" id="block-selection" aria-live="polite"></div>`;
    const showBlock = (i) => {
      const b = D.blocks[i];
      $$('#blockgrid .blk').forEach((x) => x.classList.toggle('sel', +x.dataset.block === i));
      $('block-selection').innerHTML = `_make_blocks_v2()[${i}] → 第${i}塊 · <strong>${esc(b.part)}</strong> · segment=${b.seg} · frames[${num(b.start)}:${num(b.end)}] · ${num(b.end - b.start)}筆。${i === W.block_index ? 'A/B 所在資料塊。' : ''}`;
    };
    $('blockgrid').addEventListener('click', (e) => { const b = e.target.closest('[data-block]'); if (b) showBlock(+b.dataset.block); });
    showBlock(W.block_index);
    PLAY.blocks = () => { replay($('blockgrid')); later('blocks', 84 * 14 + 500, () => showBlock(W.block_index)); };
    $('block-stats').innerHTML = D.capture.block_summary.map((x) => `<tr><td><span class="tag ${x.part}">${x.part}</span></td><td class="n">${x.blocks}</td><td class="n">${num(x.frames)}</td><td class="n">${num(x.windows)}</td></tr>`).join('');
    code('code-blocks', 'blocks');
  });

  /* ---------------- 05 windows ---------------- */
  safe('windows', () => {
    const cells = W.rows.map((r, i) => {
      const k = i === A.msg ? ' ca' : i === B.msg ? ' cb' : '';
      return `<button class="mc wcell${k}" type="button" data-msg="${i}" aria-label="窗口第${i}筆${caseName(i) ? '，報文' + caseName(i) : ''}"><span class="ix">${i}${caseName(i) ? ' ' + caseName(i) : ''}</span>${W.can_id[i].toString(16).padStart(3, '0')}</button>`;
    }).join('');
    $('vis-windows').innerHTML = `<div class="vis-bar"><div id="window-info"><strong>本例窗口：public</strong><div class="small muted">Segment ${W.segment} · start=${num(W.start)} · 原檔第${num(W.first_line)}～${num(W.last_line)}行</div></div>${playBtn('windows', '播放切窗口')}</div>
      <div><div class="small muted" style="margin-bottom:6px">第 ${W.block_index} 塊（public）從頭每 128 筆切一個窗口，黑框是本例窗口（條紋為示意，不是實際窗口數）</div><div class="wstrip"><span class="w0"></span></div></div>
      <div class="mgrid" id="wgrid">${cells}</div>
      <div class="legend"><span><i style="--c:var(--a)"></i>報文 A</span><span><i style="--c:var(--b)"></i>報文 B</span><span>格子裡是 CAN ID（十六進位；例如 354 是 0x354，不是報文 B 的十進位 354），點任何一格看那筆報文</span></div>
      <div class="selout" id="window-selection" aria-live="polite"></div>`;
    const showMsg = (i) => {
      $$('#wgrid .mc').forEach((x) => x.classList.toggle('sel', +x.dataset.msg === i));
      $('window-selection').innerHTML = `窗口第${i}筆 · 原檔第${num(W.first_line + i)}行<br><strong>${esc(W.rows[i])}</strong>`;
    };
    $('wgrid').addEventListener('click', (e) => { const b = e.target.closest('[data-msg]'); if (b) showMsg(+b.dataset.msg); });
    showMsg(A.msg);
    PLAY.windows = () => {
      clearT('win');
      const cs = $$('#wgrid .mc');
      if (reduceMotion) return;
      cs.forEach((c) => { c.style.transition = 'none'; c.style.opacity = '0'; c.style.transform = 'scale(.6)'; });
      void document.body.offsetWidth;
      cs.forEach((c, i) => later('win', 150 + i * 12, () => { c.style.transition = ''; c.style.opacity = ''; c.style.transform = ''; }));
    };
    $('window-output').classList.add('one');
    $('window-output').innerHTML = oc('make_windows()', '回傳的這個窗口（只記錄來源位置）', jhtml({ seg: W.segment, start: W.start, part: W.part, label: 0, n_inj: 0 }));
    code('code-windows', 'windows');
  });

  /* ---------------- 06 text ---------------- */
  safe('text', () => {
    const textCase = (c) => `<div class="lanebox ${caseKey(c.msg)}">${caseHead(c)}
      <span class="label">原本的數值</span>
      <div class="mono small wrap">ID=${c.can_id}<br>data=[${c.payload.join(', ')}]<br>gap_ms=${fmt(c.gap, 6)}</div>
      <div class="conv-rows">
        <span class="from r" data-r="0">${c.can_id}</span><span class="op">:04x</span><span class="to" style="color:var(--f-id)">${c.can_hex}</span>
        <span class="from r" data-r="1">[${c.payload.join(', ')}]</span><span class="op">各 :02x</span><span class="to" style="color:var(--f-pay)">${c.payload.map(hex2).join(' ')}</span>
        <span class="from r" data-r="2">${fmt(c.gap, 6)} ms</span><span class="op">四捨五入</span><span class="to" style="color:var(--f-gap)">${Math.floor(c.gap + 0.5)}</span>
      </div>
      <div class="muted small">↓ message_text()</div>
      <div class="fmt-line" data-format="${c.msg}"><span class="fid">${c.can_hex}</span><span class="fpay">${c.payload.map(hex2).join(' ')}</span><span class="fgap">${Math.floor(c.gap + 0.5)}</span></div>
      <div class="small muted">藍：ID十六進位 · 綠：bytes十六進位 · 黃：間隔十進位</div></div>`;
    $('vis-text').innerHTML = `<div class="vis-bar"><span id="format-status" class="status" aria-live="polite">三種欄位使用不同的格式</span>${playBtn('format', '播放數值 → 文字')}</div><div class="grid2">${D.selected.map(textCase).join('')}</div>`;
    const labels = ['ID：十進位數值 → 四位十六進位文字', 'payload：8個數值 → 各兩位十六進位文字', '間隔：毫秒 → 四捨五入的十進位文字'];
    PLAY.format = () => {
      clearT('format');
      $$('[data-format] span').forEach((x) => { x.classList.add('dim'); x.classList.remove('pop'); });
      $$('#vis-text .conv-rows .r').forEach((x) => x.classList.remove('lit'));
      $('format-status').textContent = '開始轉換';
      [0, 1, 2].forEach((n) => later('format', 700 + n * 900, () => {
        $$('[data-format]').forEach((el) => { const sp = el.children[n]; sp.classList.remove('dim'); void sp.offsetWidth; sp.classList.add('pop'); });
        $$('#vis-text .conv-rows .r').forEach((x) => x.classList.toggle('lit', +x.dataset.r === n));
        $('format-status').textContent = labels[n];
      }));
      later('format', 700 + 3 * 900, () => { $('format-status').textContent = '完成：欄位用空格接成一行'; $$('#vis-text .conv-rows .r').forEach((x) => x.classList.remove('lit')); });
    };
    $('text-full').innerHTML = jhtml(W.rows);
    code('code-window-lines', 'window_lines');
    code('code-text', 'text');
  });

  /* ---------------- 07 encode ---------------- */
  safe('encode', () => {
    const boxes = D.segments.map((s, i) => {
      const rows = Array.from({ length: 32 }, (_, j) => { const m = i * 32 + j; return `<div class="r${m === A.msg ? ' ra' : m === B.msg ? ' rb' : ''}" title="窗口第${m}筆：${esc(W.rows[m])}"></div>`; }).join('');
      return `<div class="segcol" style="--i:${i}"><h4><span>段 ${i}</span></h4><div class="meta">窗口第${i * 32}～${i * 32 + 31}筆</div><div class="rows">${rows}</div><div class="segbar"><span style="width:${((s.ids.length / 449) * 100).toFixed(1)}%"></span></div><div class="meta">${s.ids.length} tokens（含特殊token）</div><div class="meta">owner=${s.win} · base=${i * 32}</div></div>`;
    }).join('');
    const lines = S.text.split('\n');
    const mini = lines.slice(0, 10).map((l, j) => (j === A.msg ? `<span class="hA">${esc(l)}</span>` : j === B.msg ? `<span class="hB">${esc(l)}</span>` : esc(l)) + '<span class="nl">↵</span>').join('\n') + '\n…';
    $('vis-encode').innerHTML = `<div class="vis-bar"><p class="cap">128 筆分成 4 段，每段 32 行。每條細線是一行報文文字；A、B 都在段 0。</p>${playBtn('encode', '播放分段')}</div>
      <div class="segs4" id="segs4">${boxes}</div>
      <div><span class="label">段 0 真正送進 tokenizer 的字串（前 10 行，↵ 是換行）</span><div class="lines-mini">${mini}</div></div>`;
    PLAY.encode = () => replay($('segs4'));
    $('joined-text').textContent = S.text;
    code('code-encode', 'encode');
  });

  /* ---------------- 08 tokenizer ---------------- */
  safe('tokenizer', () => {
    const tokenButton = (i, j) => `<button class="tok" type="button" data-ti="${i}" style="--i:${j}" aria-label="token ${esc(tplain(S.tokens[i]))}，ID ${S.ids[i]}，報文${S.msg[i]}"><span class="t">${tdisp(S.tokens[i])}</span><span class="i">${S.ids[i]}</span></button>`;
    $('vis-tokens').innerHTML = `<div class="vis-bar"><p class="cap">每個方塊是一個 token：上排是 token，下排是 ID。點任何一個 token，下方會標出它在原字串的位置。</p>${playBtn('tokens', '播放拆分')}</div>
      <div class="grid2" id="token-cases">${D.selected.map((c) => `<div class="lanebox ${caseKey(c.msg)}">${caseHead(c)}<div class="mono small wrap">${esc(c.text)}</div><div class="toks split">${tokenIndices(c).map((i, j) => tokenButton(i, j)).join('')}</div><span class="small muted">完整列出本筆的 ${tokenIndices(c).length} 個 tokens，上排是token，下排是ID。</span></div>`).join('')}</div>`;
    PLAY.tokens = () => replay($('token-cases'));
    const tokenDetail = (i) => {
      const [a, b] = S.offsets[i];
      const before = S.text.slice(Math.max(0, a - 12), a), hit = S.text.slice(a, b), after = S.text.slice(b, Math.min(S.text.length, b + 12));
      const show = (t) => esc(t).replace(/\n/g, '↵');
      $('token-detail').innerHTML = `<div class="chips"><span class="chip" style="font-size:14px">${tdisp(S.tokens[i])}</span><span class="chip">ID ${S.ids[i]}</span><span class="chip">offset (${a}, ${b})</span><span class="chip">msg ${S.msg[i]}</span></div>
        <p class="ctx">${show(before)}<mark>${esc(hit).replace(/ /g, SPC).replace(/\n/g, '↵')}</mark>${show(after)}</p>
        <div class="small muted">offset 是第一段完整字串內的位置，起點包含、終點不包含。這是查表結果，非模型預測。</div>`;
      $$('#token-cases .tok').forEach((x) => x.classList.toggle('sel', +x.dataset.ti === i));
    };
    $('token-cases').addEventListener('click', (e) => { const b = e.target.closest('[data-ti]'); if (b) tokenDetail(+b.dataset.ti); });
    tokenDetail(tokenIndices(A)[0]);
    $('token-output').innerHTML = D.selected.map((c) => {
      const ii = tokenIndices(c);
      return oc('tok(texts[0], return_offsets_mapping=True)', `第一段的第 ${ii[0]}～${ii.slice(-1)[0]} 個 token（tokens 欄由 convert_ids_to_tokens 換回字串）`, jhtml({ input_ids: ii.map((i) => S.ids[i]), tokens: ii.map((i) => S.tokens[i]), offset_mapping: ii.map((i) => S.offsets[i]) }), badge(c));
    }).join('');
    code('code-teacher', 'teacher');
  });

  /* ---------------- 09 mapping ---------------- */
  safe('mapping', () => {
    $('vis-mapping').innerHTML = `<div class="vis-bar"><div class="row"><label for="map-case">查看報文</label><select id="map-case"><option value="0">報文 A</option><option value="1">報文 B</option></select></div>${playBtn('mapping', '依序對照每個 token')}</div>
      <div><span class="label">字元對照表：上排小字是整段文字的位置，中間是字元，下排是報文標籤（msg）</span><div class="chargrid" id="mapping-chars"></div></div>
      <div><span class="label">這筆報文的 tokens（點一下，看它的字元）</span><div class="toks" id="mapping-tokens"></div></div>
      <div class="note" id="mapping-detail" aria-live="polite"></div>`;
    const mapSelect = (i) => {
      const [a, b] = S.offsets[i];
      $$('#mapping-chars .ch').forEach((x) => x.classList.toggle('active', +x.dataset.offset >= a && +x.dataset.offset < b));
      $$('#mapping-tokens .tok').forEach((x) => x.classList.toggle('sel', +x.dataset.ti === i));
      $('mapping-detail').innerHTML = `token <code>${tdisp(S.tokens[i])}</code> → offset <code>(${a}, ${b})</code> → 字元對照表 → <strong>第 ${S.msg[i]} 筆報文</strong>。<div class="small muted">本段base=0；其他段再加32、64、96。</div>`;
    };
    const mapRender = () => {
      const c = D.selected[+$('map-case').value];
      const ls = lineStarts[c.msg];
      $('mapping-chars').innerHTML = [...c.text].map((ch, i) => `<div class="ch" data-offset="${ls + i}" title="位置 ${ls + i} · 字元「${ch === ' ' ? '空格' : esc(ch)}」· msg ${c.msg}"><small>${ls + i}</small><span>${ch === ' ' ? SPC : esc(ch)}</span><small class="m">${c.msg}</small></div>`).join('');
      $('mapping-tokens').className = 'toks ' + caseKey(c.msg);
      $('mapping-tokens').innerHTML = tokenIndices(c).map((i) => `<button class="tok" type="button" data-ti="${i}"><span class="t">${tdisp(S.tokens[i])}</span><span class="i">${S.ids[i]}</span></button>`).join('');
      mapSelect(tokenIndices(c)[0]);
    };
    $('map-case').addEventListener('change', () => { clearT('map'); mapRender(); });
    $('mapping-tokens').addEventListener('click', (e) => { const b = e.target.closest('[data-ti]'); if (b) { clearT('map'); mapSelect(+b.dataset.ti); } });
    mapRender();
    PLAY.mapping = () => {
      clearT('map');
      const c = D.selected[+$('map-case').value];
      tokenIndices(c).forEach((i, j) => later('map', j * 650, () => mapSelect(i)));
      later('map', tokenIndices(c).length * 650 + 200, () => mapSelect(tokenIndices(c)[0]));
    };
    $('seq-output').innerHTML = D.selected.map((c) => oc('encode() → Seq', `報文 ${caseName(c.msg)} 在 Seq 裡的完整 IDs 與 msg 對照`, jhtml({ message: c.msg, win: S.win, ids: tokenIndices(c).map((i) => S.ids[i]), msg: tokenIndices(c).map((i) => S.msg[i]) }), badge(c))).join('');
    code('code-char', 'char');
    code('code-tokenmap', 'tokenmap');
  });

  /* ---------------- 10 mask ---------------- */
  safe('mask', () => {
    let masked = false;
    $('vis-mask').innerHTML = `<div class="mask-ctrl"><button class="play" id="mask-toggle" type="button" aria-pressed="false">${ICON}套用本次遮蓋</button><span class="small muted">第一段抽中：<span id="chosen-list">${S.chosen.join('、')}</span>（閃爍只是示意，最後亮起的 5 筆是固定 seed 0 實際抽中的）</span></div>
      <div class="mgrid" id="mask-grid"></div>
      <div class="legend"><span><i style="--c:var(--mask)"></i>本次被抽中、整筆遮住</span><span><i style="--c:var(--a)"></i>報文 A</span><span><i style="--c:var(--b)"></i>報文 B</span></div>
      <div class="grid2" id="mask-cases"></div>`;
    const render = (flip) => {
      $('mask-grid').innerHTML = Array.from({ length: 32 }, (_, i) => {
        const k = i === A.msg ? ' ca' : i === B.msg ? ' cb' : '';
        const on = masked && S.chosen.includes(i) ? ' on' : '';
        return `<div class="mc${k}${on}" title="窗口第${i}筆：${esc(W.rows[i])}"><span class="ix">${i}${caseName(i) ? ' ' + caseName(i) : ''}</span>${W.can_id[i].toString(16).padStart(3, '0')}</div>`;
      }).join('');
      $('mask-cases').innerHTML = D.selected.map((c) => {
        const ii = tokenIndices(c);
        const toks = ii.map((i, j) => (masked && c.masked
          ? `<span class="tok msk mflip" style="--i:${j}"><span class="t">[MASK]</span><span class="i">${S.masked_input[i]}</span></span>`
          : `<span class="tok"><span class="t">${tdisp(S.tokens[i])}</span><span class="i">${S.ids[i]}</span></span>`)).join('');
        const inp = ii.map((i) => (masked ? S.masked_input[i] : S.ids[i]));
        const lab = ii.map((i) => S.labels[i]);
        return `<div class="lanebox ${caseKey(c.msg)}">${caseHead(c)}<div><span class="tag ${c.masked ? 'demo' : ''}">${c.masked ? '本次被抽中' : '本次未抽中'}</span></div>
          <div class="toks">${toks}</div>
          <span class="label">${masked ? '送入模型的 inp' : '遮蓋前的 ids'}</span><pre class="json">${jhtml(inp)}</pre>
          <span class="label">labels（真正答案，只在被抽中位置保留）</span><pre class="json">${jhtml(lab)}</pre></div>`;
      }).join('');
      $('mask-toggle').innerHTML = `${ICON}${masked ? '還原原文，重新比較' : '套用本次遮蓋'}`;
      $('mask-toggle').setAttribute('aria-pressed', String(masked));
      if (flip && !reduceMotion) {
        const fl = $$('#mask-cases .mflip');
        fl.forEach((t) => { t.style.transition = 'none'; t.style.opacity = '0'; t.style.transform = 'rotateX(90deg)'; });
        void document.body.offsetWidth;
        fl.forEach((t, j) => later('mask', j * 70, () => { t.style.transition = ''; t.style.opacity = ''; t.style.transform = ''; }));
      }
    };
    const apply = () => {
      clearT('mask');
      if (masked || reduceMotion) { masked = !masked; render(false); return; }
      const cs = $$('#mask-grid .mc');
      let k = 0;
      const spin = () => {
        cs.forEach((c) => c.classList.remove('peek'));
        for (let j = 0; j < 5; j++) cs[Math.floor(Math.random() * 32)].classList.add('peek');
        if (++k < 12) later('mask', 90, spin);
        else { masked = true; render(true); }
      };
      spin();
    };
    $('mask-toggle').addEventListener('click', apply);
    render(false);
    PLAY.mask = () => { masked = false; render(false); later('mask', 300, apply); };
    code('code-mask', 'mask');
  });

  /* ---------------- 11 forward ---------------- */
  safe('forward', () => {
    const L = D.padded.input[0].length;
    const M = D.provenance.model_config;
    const pad = D.segments.map((s, i) => `<div class="padrow"><span>段${i}：${s.ids.length}</span><div class="padbar"><span class="tk" style="width:${((s.ids.length / L) * 100).toFixed(2)}%"></span></div><span>補${L - s.ids.length} PAD</span></div>`).join('');
    const tensors = [['input IDs', F.input_shape, '段數 × 補齊後tokens'], ['hidden states', F.hidden_shape, '段數 × tokens × hidden維度'], ['masked logits', F.logits_shape, '被遮tokens × 詞表大小']]
      .map(([l, s, t]) => `<div class="tensor"><span class="lbl">${l}</span><div class="shape">[${s.join(', ')}]</div><div class="axis">${t}</div></div>`).join('');
    const layers = Array.from({ length: M.num_hidden_layers }, (_, i) => `<i title="第 ${i + 1} 層"></i>`).join('');
    $('vis-forward').innerHTML = `<div class="vis-bar"><p class="cap">4 段補到同樣長度後一起送進模型。深色是真的 token，斜線是補上的 [PAD]。</p>${playBtn('forward', '播放一次推論')}</div>
      <div class="padrows" id="padrows">${pad}<div class="small muted">本報告將這4段放同一個教學batch；實際訓練每批最多16段。補齊後長度${L}。labels補-100。</div></div>
      <div class="tensors">${tensors}</div>
      <div class="pipe" id="pipe">
        <div class="pnode" data-n="0">token IDs<br>＋attention mask</div><span class="arrow" aria-hidden="true">→</span>
        <div class="pnode core" data-n="1">ModernBERT<br>${M.num_hidden_layers} 層／hidden ${M.hidden_size}<div class="layers" id="layers">${layers}</div></div><span class="arrow" aria-hidden="true">→</span>
        <div class="pnode" data-n="2">取 h[sel]<br>只選需還原的位置</div><span class="arrow" aria-hidden="true">→</span>
        <div class="pnode" data-n="3">MLM head<br>詞表分數 logits</div>
      </div>`;
    PLAY.forward = () => {
      clearT('fwd');
      replay($('padrows'));
      const nodes = $$('#pipe .pnode');
      const ls = $$('#layers i');
      nodes.forEach((n) => n.classList.remove('lit'));
      later('fwd', 900, () => nodes[0].classList.add('lit'));
      later('fwd', 1500, () => { nodes[0].classList.remove('lit'); nodes[1].classList.add('lit'); });
      ls.forEach((l, i) => later('fwd', 1600 + i * 60, () => { ls.forEach((x) => x.classList.remove('run')); l.classList.add('run'); }));
      later('fwd', 1700 + ls.length * 60, () => { ls.forEach((x) => x.classList.remove('run')); nodes[1].classList.remove('lit'); nodes[2].classList.add('lit'); });
      later('fwd', 2500 + ls.length * 60, () => { nodes[2].classList.remove('lit'); nodes[3].classList.add('lit'); });
      later('fwd', 3500 + ls.length * 60, () => nodes[3].classList.remove('lit'));
    };
    $('forward-token').innerHTML = bt.map((x, i) => `<option value="${i}">${esc(tplain(x.token))} · ID ${x.target}</option>`).join('');
    $('predictLbl').textContent = `逐個看 ${bt.length} 個 token`;
    const prediction = () => {
      const x = bt[+$('forward-token').value];
      const hp = x.hidden_preview;
      const hmax = Math.max(...hp.map((v) => Math.abs(v)));
      $('prediction-detail').innerHTML = `<p class="small">正確原文：<strong class="mono">${tdisp(x.token)}</strong> · 原始ID ${x.target} · 第${x.token_index}個token位置</p>
        <span class="label">模型機率最高的三個候選</span>
        <div class="bars">${x.top3.map((z) => `<div class="brow${z.id === x.target ? '' : ' alt'}"><span class="tl">${tdisp(z.token)}</span><div class="track"><span class="fill" style="width:${(100 * z.p).toFixed(2)}%"></span></div><span class="pv">${fmt(100 * z.p, 2)}%</span></div>`).join('')}</div>
        <div class="sum">p(正確原文) = ${fmt(x.probability, 6)}\nNLL = −ln(p) = ${fmt(x.nll, 6)}</div>
        <details class="more"><summary>此位置hidden向量的前8維（完整維度768）</summary><div class="body"><div class="hstrip">${hp.map((v) => `<span style="background:color-mix(in srgb, ${v >= 0 ? 'var(--a)' : 'var(--b)'} ${Math.round((Math.abs(v) / hmax) * 70)}%, var(--surface-2))">${v.toFixed(2)}</span>`).join('')}</div><pre class="json">${jhtml(hp)}</pre></div></details>`;
    };
    $('forward-token').addEventListener('change', () => { clearT('pred'); prediction(); });
    prediction();
    PLAY.predict = () => {
      clearT('pred');
      bt.forEach((_, i) => later('pred', i * 1100, () => { $('forward-token').value = String(i); prediction(); }));
    };
    $('forward-json').innerHTML = jhtml({ input_shape: F.input_shape, hidden_shape: F.hidden_shape, selected_shape: F.selected_shape, logits_shape: F.logits_shape, loss: F.loss, nll: F.nll, tokens: F.tokens });
    code('code-forward', 'forward');
  });

  /* ---------------- 12 loss & accumulation ---------------- */
  safe('training', () => {
    const Wd = 760, H = 320, L = 56, R = 24, top = 18, bot = 46, ymax = 1.2;
    const sx = (p) => L + p * (Wd - L - R);
    const sy = (v) => top + (1 - Math.min(v, ymax) / ymax) * (H - top - bot);
    let s = `<svg class="chart" id="lossSvg" viewBox="0 0 ${Wd} ${H}" role="img" aria-label="報文 B 的 ${bt.length} 個被遮 token：機率越低，NLL 越大">`;
    for (let v = 0; v <= ymax + 1e-9; v += 0.3) s += `<line class="grid" x1="${L}" x2="${Wd - R}" y1="${sy(v)}" y2="${sy(v)}"/><text x="${L - 8}" y="${sy(v) + 4}" text-anchor="end">${v.toFixed(1)}</text>`;
    for (let p = 0.25; p <= 1.0001; p += 0.25) s += `<text x="${sx(p)}" y="${H - bot + 18}" text-anchor="middle">${p.toFixed(2)}</text>`;
    s += `<line class="axis" x1="${L}" x2="${Wd - R}" y1="${sy(0)}" y2="${sy(0)}"/><text x="${(L + Wd - R) / 2}" y="${H - 6}" text-anchor="middle">p(正確原文)</text><text x="14" y="${top + 6}" transform="rotate(-90 14 ${top + 6})" text-anchor="end">NLL = −ln(p)</text>`;
    let d = '';
    const p0 = Math.exp(-ymax);
    for (let k = 0; k <= 200; k++) { const p = p0 + ((1 - p0) * k) / 200; d += (k ? 'L' : 'M') + sx(p).toFixed(1) + ' ' + sy(-Math.log(p)).toFixed(1); }
    s += `<path class="line-1" d="${d}"/>`;
    bt.forEach((x, j) => {
      s += `<g class="ld" data-j="${j}" style="transform:translate(${sx(x.probability)}px, ${sy(x.nll)}px);transition:transform .8s cubic-bezier(.3,.7,.2,1) ${j * 50}ms"><circle r="6" class="dot-b"/><title>${esc(tplain(x.token))}：p=${fmt(x.probability, 6)}，NLL=${fmt(x.nll, 6)}</title></g>`;
    });
    s += '</svg>';
    $('loss-formula').textContent = `loss = 所有 ${F.nll.length} 個被遮 token 的 NLL 平均\n     = ${fmt(F.loss, 6)}`;
    $('vis-loss').innerHTML = `<div class="vis-bar"><p class="cap">報文 B 的 ${bt.length} 個被遮 token（數值同上一章）。橫軸是模型給原文的機率，縱軸是 NLL：機率越低，點越高。</p>${playBtn('loss', '播放機率 → NLL')}</div>
      <div style="max-width:780px">${s}</div>`;
    PLAY.loss = () => {
      clearT('loss');
      const gs = $$('#lossSvg .ld');
      gs.forEach((g) => { const x = bt[+g.dataset.j]; g.style.transform = `translate(${sx(x.probability)}px, ${sy(0)}px)`; });
      later('loss', 700, () => gs.forEach((g) => { const x = bt[+g.dataset.j]; g.style.transform = `translate(${sx(x.probability)}px, ${sy(x.nll)}px)`; }));
    };
    const buckets = Array.from({ length: 4 }, (_, i) => `<div class="bucket" data-bucket="${i}">小批次${i + 1}<br><code>loss / 4</code><br>backward()</div>`).join('<span class="arrow" aria-hidden="true">＋</span>');
    $('vis-accum').innerHTML = `<h3>梯度累積：四個小批次才更新一次</h3>
      <div class="accum">${buckets}<span class="arrow" aria-hidden="true">→</span><div class="update" id="update-state">clip → opt.step()<br>更新參數<div class="meter"><i id="accum-meter"></i></div></div></div>
      <div class="vis-bar"><span id="accum-status" class="status" aria-live="polite">動畫顯示原碼的執行順序，不產生或修改權重</span>${playBtn('accum', '播放一次參數更新')}</div>`;
    PLAY.accum = () => {
      clearT('accum');
      $$('[data-bucket]').forEach((x) => x.classList.remove('filled'));
      $('update-state').classList.remove('pulse');
      $('accum-meter').style.width = '0';
      $('accum-status').textContent = '開始累積梯度';
      for (let n = 0; n < 4; n++) {
        later('accum', 600 + n * 800, () => {
          $q(`[data-bucket="${n}"]`).classList.add('filled');
          $('accum-meter').style.width = `${(n + 1) * 25}%`;
          $('accum-status').textContent = `累積第${n + 1}批梯度；尚未更新參數`;
        });
      }
      later('accum', 600 + 4 * 800, () => { $('update-state').classList.add('pulse'); $('accum-status').textContent = 'clip → optimizer更新 → scheduler → zero_grad，準備下一輪'; });
      later('accum', 600 + 4 * 800 + 2000, () => { $('update-state').classList.remove('pulse'); $('accum-meter').style.width = '0'; $$('[data-bucket]').forEach((x) => x.classList.remove('filled')); });
    };
    code('code-train', 'train');
  });

  /* ---------------- 13 validation (teaching numbers) ---------------- */
  safe('validation', () => {
    const pts = [[0, 2.0, true], [100, 1.5, true], [200, 1.2, true], [300, 1.4, false]];
    const Wd = 760, H = 260, L = 56, R = 140, top = 20, bot = 42;
    const sx = (s) => L + (s / 300) * (Wd - L - R);
    const sy = (v) => top + (1 - v / 2.4) * (H - top - bot);
    let s = `<svg class="chart" id="valSvg" viewBox="0 0 ${Wd} ${H}" role="img" aria-label="教學示意：驗證 loss 2.0、1.5、1.2、1.4，保留第 200 次">`;
    [0, 0.8, 1.6, 2.4].forEach((v) => { s += `<line class="grid" x1="${L}" x2="${Wd - R}" y1="${sy(v)}" y2="${sy(v)}"/><text x="${L - 8}" y="${sy(v) + 4}" text-anchor="end">${v.toFixed(1)}</text>`; });
    pts.forEach(([st]) => { s += `<text x="${sx(st)}" y="${H - bot + 18}" text-anchor="middle">${st}</text>`; });
    s += `<path class="line-2 vl" pathLength="1" d="${pts.map((p, i) => `${i ? 'L' : 'M'}${sx(p[0])} ${sy(p[1])}`).join('')}" style="stroke-dasharray:1;stroke-dashoffset:0"/>`;
    pts.forEach(([st, v, saved], i) => {
      s += `<g class="vp" data-i="${i}"><circle cx="${sx(st)}" cy="${sy(v)}" r="${saved ? 7 : 5}" class="${saved ? 'best' : 'dot-m'}"/><text x="${sx(st)}" y="${sy(v) - 14}" text-anchor="middle" class="lbl-strong">${v.toFixed(1)}</text></g>`;
    });
    s += `<text x="${sx(200)}" y="${sy(1.2) + 26}" text-anchor="middle" class="lbl-strong">best＝第200次</text><text x="${sx(300) + 14}" y="${sy(1.4) + 4}" style="fill:var(--mask-ink)">沒更低，不覆寫</text><text x="${(L + Wd - R) / 2}" y="${H - 4}" text-anchor="middle">更新次數（示意）</text></svg>`;
    $('vis-val').innerHTML = `<div class="vis-bar"><p class="cap">把下方「保存規則」表格畫成圖：空心圓是被保存成 best 的版本，紅點是比之前高、不保存。數字是教學示意。</p>${playBtn('val', '播放保存規則')}</div><div style="max-width:780px">${s}</div>`;
    PLAY.val = () => {
      clearT('val');
      const path = $q('#valSvg .vl');
      const ps = $$('#valSvg .vp');
      const rows = $$('#val-rows tr');
      path.style.transition = 'none'; path.style.strokeDashoffset = '1';
      ps.forEach((p) => { p.style.transition = 'none'; p.style.opacity = '0'; });
      rows.forEach((r) => r.classList.remove('lit', 'off'));
      void document.body.offsetWidth;
      path.style.transition = 'stroke-dashoffset 3.2s linear'; path.style.strokeDashoffset = '0';
      ps.forEach((p, i) => later('val', i * 1000, () => {
        p.style.transition = 'opacity .3s'; p.style.opacity = '1';
        rows.forEach((r) => r.classList.remove('lit'));
        rows[i].classList.add(pts[i][2] ? 'lit' : 'off');
      }));
      later('val', 4600, () => rows.forEach((r) => r.classList.remove('lit', 'off')));
    };
    code('code-val', 'val');
  });

  /* ---------------- 14 scoring ---------------- */
  safe('scoring', () => {
    $('vis-group').innerHTML = `<div class="vis-bar"><div class="row"><label for="group">目前遮哪一組</label><select id="group">${Array.from({ length: 8 }, (_, i) => `<option value="${i}">第${i}組 · msg % 8 = ${i}</option>`).join('')}</select></div>${playBtn('group', '播放 8 組')}</div>
      <div class="mgrid" id="group-grid"></div>
      <div class="small" id="group-detail" aria-live="polite"></div>`;
    const renderGroup = () => {
      const g = +$('group').value;
      $('group-grid').innerHTML = Array.from({ length: 32 }, (_, i) => {
        const k = i === A.msg ? ' ca' : i === B.msg ? ' cb' : '';
        return `<div class="mc${k}${i % 8 === g ? ' on' : ''}"><span class="ix">${i}${caseName(i) ? ' ' + caseName(i) : ''}</span>g${i % 8}</div>`;
      }).join('');
      $('group-detail').textContent = `第一段同時遮：${Array.from({ length: 32 }, (_, i) => i).filter((i) => i % 8 === g).join('、')}。其餘三段也各自做8組；每次實際上下文仍限於各段32筆。`;
    };
    $('group').addEventListener('change', () => { clearT('group'); renderGroup(); });
    renderGroup();
    PLAY.group = () => {
      clearT('group');
      for (let g = 0; g < 8; g++) later('group', g * 700, () => { $('group').value = String(g); renderGroup(); });
      later('group', 8 * 700, () => { $('group').value = '0'; renderGroup(); });
    };
    $('score-cases').innerHTML = D.selected.map((c) => `<div class="lanebox ${caseKey(c.msg)}">${caseHead(c)}<div class="metric-case num">${fmt(D.score.messages[c.msg], 6)}</div><div class="small muted">本筆 tokens 的分組遮 NLL 平均 · group ${c.msg % 8}</div></div>`).join('');
    const sc = D.score.messages;
    const mx = Math.max(...sc);
    const top5 = D.score.top5_indices;
    const grid = sc.map((v, i) => {
      const pct = Math.round((v / mx) * 85);
      const k = i === A.msg ? ' ca' : i === B.msg ? ' cb' : '';
      return `<div class="sc${top5.includes(i) ? ' top' : ''}${k}" style="background:color-mix(in srgb, var(--mask) ${pct}%, var(--surface-2));color:${pct > 62 ? '#fff' : 'var(--ink)'}" title="第${i}筆報文分數 ${v}：${esc(W.rows[i])}"><small>#${i}${caseName(i) ? ' ' + caseName(i) : ''}</small>${fmt(v, 2)}</div>`;
    }).join('');
    const Wd = 1000, H = 260, L = 46, R = 16, top = 26, bot = 34, ymax = 4.5;
    const sy = (v) => top + (1 - v / ymax) * (H - top - bot);
    const bw = (Wd - L - R) / 128;
    const ord = sc.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
    let s = `<svg class="chart" id="topSvg" viewBox="0 0 ${Wd} ${H}" role="img" aria-label="128 個報文分數由高到低排列，最高 5 筆的平均是窗口分數">`;
    for (let v = 0; v <= ymax; v += 1.5) s += `<line class="grid" x1="${L}" x2="${Wd - R}" y1="${sy(v)}" y2="${sy(v)}"/><text x="${L - 8}" y="${sy(v) + 4}" text-anchor="end">${v.toFixed(1)}</text>`;
    ord.forEach(([v, i], k) => {
      const fill = i === A.msg ? 'var(--a)' : i === B.msg ? 'var(--b)' : top5.includes(i) ? 'var(--mask)' : 'var(--line-2)';
      const xx = L + k * bw;
      s += `<rect class="sbar" x="${(xx + 0.6).toFixed(1)}" y="${sy(v).toFixed(1)}" width="${Math.max(1, bw - 1.2).toFixed(1)}" height="${(sy(0) - sy(v)).toFixed(1)}" fill="${fill}" rx="1"><title>第 ${k + 1} 高 · 報文 #${i} · ${fmt(v, 4)}</title></rect>`;
      if (i === A.msg || i === B.msg) s += `<text x="${xx + bw / 2}" y="${sy(v) - 8}" text-anchor="middle" class="${i === A.msg ? 'fa' : 'fb'}">${caseName(i)}</text>`;
    });
    s += `<line x1="${L}" x2="${L + 5 * bw + 110}" y1="${sy(D.score.window)}" y2="${sy(D.score.window)}" stroke="var(--mask)" stroke-width="1.5" stroke-dasharray="5 4"/><text x="${L + 5 * bw + 116}" y="${sy(D.score.window) + 4}" class="lbl-strong">最高5筆平均 = ${fmt(D.score.window, 6)}</text>`;
    s += `<text x="${L}" y="${H - 8}">分數最高</text><text x="${Wd - R}" y="${H - 8}" text-anchor="end">分數最低</text></svg>`;
    $('vis-scores').innerHTML = `<div class="vis-bar"><p class="cap">此真實窗口的128個報文分數 · 外框標出最高5筆（A、B 另用自己的顏色框出）</p>${playBtn('scores', '播放排序取 top-5')}</div>
      <div class="scoregrid" id="score-grid">${grid}</div>
      <div class="sum" id="top5-formula">最高5筆：#${top5.join('、#')}\n(${D.score.top5.map((x) => fmt(x, 4)).join(' + ')}) / 5\n窗口分數 = ${fmt(D.score.window, 6)}</div>
      <div><span class="label">同樣 128 個分數，由高到低排</span><div style="overflow-x:auto">${s}</div></div>`;
    PLAY.scores = () => {
      clearT('scores');
      const bars = $$('#topSvg .sbar');
      const cells = $$('#score-grid .sc');
      if (reduceMotion) return;
      cells.forEach((c) => { c.style.transition = 'none'; c.style.opacity = '.15'; });
      bars.forEach((b) => { b.style.transition = 'none'; b.style.transformBox = 'fill-box'; b.style.transformOrigin = 'bottom'; b.style.transform = 'scaleY(0)'; });
      void document.body.offsetWidth;
      cells.forEach((c, i) => later('scores', i * 8, () => { c.style.transition = 'opacity .25s'; c.style.opacity = ''; }));
      bars.forEach((b, k) => later('scores', 1200 + k * 9, () => { b.style.transition = 'transform .3s'; b.style.transform = ''; }));
    };
    code('code-score', 'score');
    code('code-top5', 'top5');
  });

  /* ---------------- 15 threshold & 16 ROC (teaching example) ---------------- */
  safe('threshold', () => {
    const toy = [{ name: 'N1', attack: false, s: 0.2 }, { name: 'N2', attack: false, s: 0.6 }, { name: 'A1', attack: true, s: 0.5 }, { name: 'A2', attack: true, s: 0.9 }];
    $('vis-threshold').innerHTML = `<div class="slider-row"><label for="threshold-slider">門檻</label><input id="threshold-slider" type="range" min="0" max="1" step="0.01" value="0.60"><output id="threshold-value" for="threshold-slider">0.60</output>${playBtn('threshold', '播放門檻掃描')}</div>
      <div class="thr-rows" id="threshold-bars"></div>
      <div id="confusion" aria-live="polite"></div>`;
    const pts = [[0, 0], [0, 0.5], [0.5, 0.5], [0.5, 1], [1, 1]];
    const x = (v) => 65 + v * 370, y = (v) => 305 - v * 250;
    const line = pts.map(([a, b]) => `${x(a)},${y(b)}`).join(' ');
    $('vis-roc').innerHTML = `<div class="vis-bar"><p class="cap">橫軸：FPR＝正常被誤報的比例；縱軸：TPR＝攻擊被抓到的比例。</p>${playBtn('roc', '播放畫出 ROC')}</div>
      <svg class="chart" id="roc" viewBox="0 0 500 370" role="img" aria-label="四窗口教學資料的ROC曲線，AUC為0.75">
        <polygon id="rocArea" points="${x(0)},${y(0)} ${line} ${x(1)},${y(0)}" class="area-2" style="transition:opacity .6s"/>
        <line class="diag" x1="65" y1="305" x2="435" y2="55"/>
        <polyline id="rocLine" points="${line}" class="line-2" pathLength="1" style="stroke-width:3;stroke-dasharray:1;stroke-dashoffset:0"/>
        <path d="M65 45 V305 H450" class="axis"/>
        <text x="15" y="47">TPR</text><text x="426" y="345">FPR</text>
        ${[0, 0.5, 1].map((v) => `<text x="${x(v)}" y="325" text-anchor="middle">${v}</text><text x="48" y="${y(v) + 4}" text-anchor="end">${v}</text>`).join('')}
        <text x="280" y="244" text-anchor="middle" class="lbl-strong" style="font-size:22px;fill:var(--b-ink)">AUC = 0.75</text>
        <circle id="rocPoint" r="7" class="dot-m" style="transition:cx .2s, cy .2s"/>
        <text x="70" y="365" style="font-size:11px">紅點隨上一節門檻移動；曲線與面積保持不變</text>
      </svg>`;
    const draw = () => {
      const th = +$('threshold-slider').value;
      $('threshold-value').textContent = fmt(th, 2);
      let tp = 0, fp = 0, tn = 0, fn = 0;
      $('threshold-bars').innerHTML = toy.map((t) => {
        const pred = t.s > th;
        if (t.attack) { if (pred) tp++; else fn++; } else if (pred) fp++; else tn++;
        const outcome = t.attack ? (pred ? '抓到' : '漏報') : (pred ? '誤報' : '正常');
        const good = outcome === '抓到' || outcome === '正常';
        return `<div class="thr"><span>${t.name} ${t.attack ? '攻擊' : '正常'}</span><div class="trk"><span class="v ${t.attack ? 'a' : 'n'}" style="width:${t.s * 100}%"></span><i class="line" style="left:${th * 100}%"></i></div><span class="res ${good ? 'good' : 'bad'}">${t.s} ${outcome}</span></div>`;
      }).join('');
      $('confusion').innerHTML = `<div class="cm"><div><b>${tp}</b><span>TP 抓到的攻擊</span></div><div><b>${fp}</b><span>FP 誤報的正常</span></div><div><b>${tn}</b><span>TN 正常判正常</span></div><div><b>${fn}</b><span>FN 漏報的攻擊</span></div></div><p class="cm-sum">TPR ${(tp / 2) * 100}% · FPR ${(fp / 2) * 100}%</p>`;
      const pt = $('rocPoint');
      pt.setAttribute('cx', x(fp / 2));
      pt.setAttribute('cy', y(tp / 2));
    };
    $('threshold-slider').addEventListener('input', () => { clearT('thr'); draw(); });
    draw();
    PLAY.threshold = () => {
      clearT('thr');
      const seq = [];
      for (let v = 0; v <= 100; v += 2) seq.push(v / 100);
      for (let v = 100; v >= 60; v -= 2) seq.push(v / 100);
      seq.forEach((v, i) => later('thr', i * 70, () => { $('threshold-slider').value = String(v); draw(); }));
    };
    PLAY.roc = () => {
      clearT('roc');
      const ln = $('rocLine'), ar = $('rocArea');
      if (reduceMotion) return;
      ln.style.transition = 'none'; ln.style.strokeDashoffset = '1'; ar.style.opacity = '0';
      void document.body.offsetWidth;
      ln.style.transition = 'stroke-dashoffset 1.8s ease-out'; ln.style.strokeDashoffset = '0';
      later('roc', 1700, () => { ar.style.opacity = ''; });
    };
    code('code-metrics', 'metrics');
  });

  /* ---------------- 17 audit ---------------- */
  safe('audit', () => {
    const P = D.provenance;
    $('provenance').innerHTML = `<p>原始錄製：<code>${esc(P.raw_path)}</code></p><p class="hash">SHA-256 ${P.raw_sha256}</p>
      <p>原檔行號：A ${A.line}、B ${B.line}。窗口範圍：${W.first_line}～${W.last_line}。</p>
      <p>示範模型：<code>${esc(P.checkpoint)}</code>，訓練commit <code>${esc(P.checkpoint_config.commit)}</code>。</p>
      <p class="hash">權重 SHA-256 ${P.model_sha256}<br>tokenizer SHA-256 ${P.tokenizer_sha256}</p>
      <p>執行環境：Python ${esc(P.python)}／Torch ${esc(P.torch)}／CPU FP32。執行時間：${esc(D.generated)}。</p>
      <p>重現：<code>trace_report.py</code>讀取本機原始資料與既有權重；<code>build_report.py</code>將<code>evidence.json</code>與模板組成此單檔HTML。原研究程式與權重未修改。上一句是第一版的做法；這一版由 <code>v2/build_v2.py</code> 以同一份 <code>evidence.json</code> 組成，01 的原始檔片段與 03 的時間軸另由 <code>v2/trace_extra.py</code> 唯讀讀取原始檔第 1 行與第 71,700～71,760 行（<code>v2/evidence-extra.json</code>，產生時核對過原檔 SHA-256）。</p>
      <details class="more"><summary>原始程式SHA-256</summary><div class="body"><pre class="json">${jhtml(P.source_hashes)}</pre></div></details>`;
    $('seq-full').innerHTML = jhtml(S);
    $('scores-full').innerHTML = jhtml(D.score);
  });

  /* ---------------- local-only buttons (removed from artifact.html by build_v2.py) ---------------- */
  /*LOCAL-ONLY-START*/
  const download = () => {
    const u = URL.createObjectURL(new Blob([pretty(D)], { type: 'application/json;charset=utf-8' }));
    const a = document.createElement('a');
    a.href = u; a.download = 'canfl-teacher-flow-evidence.json'; a.click();
    setTimeout(() => URL.revokeObjectURL(u), 1000);
  };
  if (LOCAL) {
    $('download').addEventListener('click', download);
    $('download2').addEventListener('click', download);
    $('print').addEventListener('click', () => window.print());
  }
  /*LOCAL-ONLY-END*/

  /* ---------------- navigation ---------------- */
  const chapters = $$('main > .chapter');
  safe('nav', () => {
    const groups = [['', ['overview']], ['01 資料整理', ['raw', 'frames', 'segment', 'blocks', 'windows']], ['02 模型輸入', ['text', 'encode', 'tokenizer', 'mapping', 'mask']], ['03 MLM 訓練', ['forward', 'training', 'validation']], ['04 異常偵測', ['scoring', 'threshold', 'auc']], ['附錄', ['audit']]];
    $('nav').innerHTML = groups.map(([g, ids]) => (g ? `<div class="sg">${g}</div>` : '') + ids.map((id) => {
      const el = $(id);
      return `<a href="#${id}" data-id="${id}"><b>${el.dataset.step}</b><span>${esc(el.dataset.title)}</span></a>`;
    }).join('')).join('');
  });
  let current = '';
  const setWatch = (id) => {
    const w = WATCH[id] || WATCH.overview;
    ['watchA', 'watchB', 'watchCapA', 'watchCapB'].forEach((k, i) => {
      const el = $(k);
      if (!el || el.textContent === w[i]) return;
      el.textContent = w[i];
      if (i < 2) { el.classList.add('flash'); setTimeout(() => el.classList.remove('flash'), 450); }
    });
    $('watchStep').textContent = $(id).dataset.step;
  };
  const setCurrent = (id) => {
    if (id === current) return;
    current = id;
    $$('#nav a').forEach((a) => a.classList.toggle('on', a.dataset.id === id));
    const on = $q('#nav a.on');
    if (on && !document.body.classList.contains('present')) {
      const rail = $('rail');
      const r = on.getBoundingClientRect(), rr = rail.getBoundingClientRect();
      if (r.top < rr.top + 200 || r.bottom > rr.bottom - 20) rail.scrollTop += r.top - rr.top - 240;
    }
    setWatch(id);
    const idx = chapters.findIndex((s) => s.id === id);
    $('progFill').style.width = ((idx / (chapters.length - 1)) * 100).toFixed(1) + '%';
    $('progLbl').textContent = `${$(id).dataset.step} / 17`;
  };
  const pickVisible = () => {
    if (document.body.classList.contains('present')) return;
    const mid = window.innerHeight * 0.35;
    let best = chapters[0];
    for (const c of chapters) { if (c.getBoundingClientRect().top <= mid) best = c; }
    setCurrent(best.id);
  };
  let ticking = false;
  window.addEventListener('scroll', () => { if (!ticking) { ticking = true; requestAnimationFrame(() => { ticking = false; pickVisible(); }); } }, { passive: true });
  window.addEventListener('resize', pickVisible);
  setCurrent('overview');

  /* ---------------- buttons ---------------- */
  document.addEventListener('click', (e) => {
    const pb = e.target.closest('[data-play]');
    if (pb && PLAY[pb.dataset.play]) { PLAY[pb.dataset.play](); return; }
    const cp = e.target.closest('.copy');
    if (cp) {
      const pre = cp.closest('.oc').querySelector('pre');
      const done = () => { cp.textContent = '已複製'; setTimeout(() => { cp.textContent = '複製'; }, 1200); };
      const fallback = () => { const r = document.createRange(); r.selectNodeContents(pre); const s = window.getSelection(); s.removeAllRanges(); s.addRange(r); cp.textContent = '已選取，按 Ctrl+C'; setTimeout(() => { cp.textContent = '複製'; }, 1800); };
      try { navigator.clipboard.writeText(pre.textContent).then(done, fallback); } catch (err) { fallback(); }
      return;
    }
    if (e.target.closest('#nav a') && document.body.classList.contains('nav-open')) {
      document.body.classList.remove('nav-open');
      $('menuBtn').setAttribute('aria-expanded', 'false');
    }
  });
  $('menuBtn').addEventListener('click', () => { const open = document.body.classList.toggle('nav-open'); $('menuBtn').setAttribute('aria-expanded', String(open)); });
  const root = document.documentElement;
  try { const t = localStorage.getItem('can-flow-theme'); if (t === 'light' || t === 'dark') root.dataset.theme = t; } catch (e) { /* storage unavailable */ }
  $('themeBtn').addEventListener('click', () => {
    const isDark = root.dataset.theme ? root.dataset.theme === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches;
    root.dataset.theme = isDark ? 'light' : 'dark';
    try { localStorage.setItem('can-flow-theme', root.dataset.theme); } catch (e) { /* storage unavailable */ }
  });

  /* ---------------- presentation mode ---------------- */
  let pIdx = 0;
  const playKeyOf = (ch) => { if (ch.dataset.autoplay) return ch.dataset.autoplay; const b = ch.querySelector('[data-play]'); return b ? b.dataset.play : null; };
  const showChapter = (i, autoplay = true) => {
    pIdx = Math.max(0, Math.min(chapters.length - 1, i));
    chapters.forEach((c, j) => c.classList.toggle('on', j === pIdx));
    $('present-count').textContent = `${pIdx + 1} / ${chapters.length}`;
    $('prev').disabled = pIdx === 0;
    $('next').disabled = pIdx === chapters.length - 1;
    try { window.scrollTo({ top: 0, behavior: 'instant' }); } catch (e) { window.scrollTo(0, 0); }
    current = '';
    setCurrent(chapters[pIdx].id);
    const key = playKeyOf(chapters[pIdx]);
    if (autoplay && key && PLAY[key]) setTimeout(() => PLAY[key](), 380);
  };
  const presentation = (on) => {
    if (on) {
      pIdx = Math.max(0, chapters.findIndex((c) => c.id === current));
      document.body.classList.add('present');
      $('presentLbl').textContent = '結束報告';
      showChapter(pIdx);
    } else {
      document.body.classList.remove('present');
      chapters.forEach((c) => c.classList.remove('on'));
      $('presentLbl').textContent = '開始報告';
      const el = chapters[pIdx];
      requestAnimationFrame(() => el.scrollIntoView({ block: 'start' }));
    }
  };
  $('present').addEventListener('click', () => presentation(!document.body.classList.contains('present')));
  $('exit').addEventListener('click', () => presentation(false));
  $('prev').addEventListener('click', () => showChapter(pIdx - 1));
  $('next').addEventListener('click', () => showChapter(pIdx + 1));
  $('pPlay').addEventListener('click', () => { const key = playKeyOf(chapters[pIdx]); if (key && PLAY[key]) PLAY[key](); });
  $('nav').addEventListener('click', (e) => {
    const a = e.target.closest('[data-id]');
    if (a && document.body.classList.contains('present')) { e.preventDefault(); showChapter(chapters.findIndex((c) => c.id === a.dataset.id)); }
  });
  document.addEventListener('keydown', (e) => {
    if (!document.body.classList.contains('present')) return;
    if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;
    if (e.key === 'ArrowRight' || e.key === 'PageDown') { e.preventDefault(); showChapter(pIdx + 1); }
    else if (e.key === 'ArrowLeft' || e.key === 'PageUp') { e.preventDefault(); showChapter(pIdx - 1); }
    else if (e.key === 'Escape') { e.preventDefault(); presentation(false); }
    else if (e.key === 'p' || e.key === 'P') { const key = playKeyOf(chapters[pIdx]); if (key && PLAY[key]) PLAY[key](); }
  });
  window.reportState = { data: D, chapters: chapters.length };
})();
