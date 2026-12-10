/* HTML for each screen. Pure functions of the state; main.js puts the strings on the page.
   Anything that comes from the user's file or from the server goes through esc(). */
import { STAGES, MODES, STATE_LABEL, LIMITS, FAQ, DEMO_TABLES, ICON } from './content.js';

export const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
export const fmt = (n) => (n == null || Number.isNaN(n) ? '–' : Math.round(n).toLocaleString('en-US'));
const pct = (x) => (x == null ? '–' : `${(x * 100).toFixed(x < 0.1 ? 1 : 0)}%`);
export const cellKey = (c) => `${c.row}:${c.column}`;
/* "about 9 min", "about 40 s", "about 1 h 5 min" */
export function fmtDur(sec) {
  if (sec == null) return '';
  if (sec < 60) return `about ${Math.max(5, Math.round(sec / 5) * 5)} s`;
  const m = Math.round(sec / 60);
  return m < 60 ? `about ${m} min` : `about ${Math.floor(m / 60)} h ${m % 60} min`;
}
const ago = (t) => { const d = Date.now() / 1000 - t; return d < 90 ? 'just now' : d < 3600 ? `${Math.round(d / 60)} min ago` : d < 86400 ? `${Math.round(d / 3600)} h ago` : `${Math.round(d / 86400)} d ago`; };
const show = (v) => (v === '' || v == null ? 'empty' : v);

export function topBar(S, isMock) {
  const ph = S.phase;
  return `<header class="top hasnav in ${ph === 'results' ? 'solid' : ''}">
    <button class="logo" data-act="home" aria-label="ContextGuard home">ContextGuard.</button>
    <button class="link menubtn" data-act="menu" aria-expanded="${S.menu ? 'true' : 'false'}" aria-controls="mainnav">${S.menu ? 'Close' : 'Menu'}</button>
    <nav aria-label="Main" id="mainnav" class="${S.menu ? 'open' : ''}">
      ${ph === 'home' ? '<button class="link" data-act="about">How it works</button>' : ''}
      <button class="link ${ph === 'upload' ? 'on' : ''}" data-act="upload" ${ph === 'upload' ? 'aria-current="page"' : ''}>Clean a table</button>
      <button class="link ${ph === 'results' ? 'on' : ''}" data-act="results" ${S.ranOnce ? '' : 'disabled'} ${ph === 'results' ? 'aria-current="page"' : ''}>Results</button>
      ${S.user ? `<button class="link ${ph === 'jobs' ? 'on' : ''}" data-act="jobs" ${ph === 'jobs' ? 'aria-current="page"' : ''}>My jobs</button>` : ''}
      ${S.user && !isMock && S.user !== 'local' ? `<span class="tag" title="Signed in with an access code">${esc(S.user)} <button class="link" data-act="signout" style="padding:0;margin-left:4px">Sign out</button></span>` : ''}
      ${ph !== 'home' ? `<span class="tag" id="modetag"><span class="dot d-ac"></span>${MODES[S.mode].short}</span>` : ''}
      ${isMock ? `<span class="tag" style="color:#F5B48B" title="The app replays stored results for the demo tables"><span class="dot d-or"></span>Demo data${S.canLeaveDemo ? ' <button class="link" data-act="exitdemo" style="padding:0;margin-left:4px">Leave</button>' : ''}</span>` : ''}
      ${!isMock && ((S.job && S.job.stages === 'standin') || (S.summary && S.summary.standin)) ? '<span class="tag" style="color:#F5B48B" title="The server has no detector stage or model connected yet; these results are not ContextGuard\'s"><span class="dot d-or"></span>Stand-in stages</span>' : ''}
    </nav>
  </header>`;
}

export function vIntro() {
  return `<div class="loader" id="loader" role="progressbar" aria-label="Loading" aria-valuemin="0" aria-valuemax="100">
      <span class="counter" id="cnt">000</span><span class="loadlabel">% loaded</span></div>
    <div class="introcap" id="icap" aria-live="polite"></div>
    <button class="ghost skipintro" data-act="skipintro">Skip intro</button>`;
}

export function vHome(S, isMock) {
  return topBar(S, isMock) + `<main id="main">
    ${S.about ? '' : `<div style="position:fixed;left:0;right:0;top:calc(var(--ty) + var(--tf)*0.5);text-align:center;z-index:3;pointer-events:none"><p class="lab ts in i2 hometag" style="color:var(--cream);opacity:.75">Finds the wrong cells · repairs only what holds up</p></div>`}
    <div class="homebot"${S.about ? ' style="display:none"' : ''}>
      <p class="lab hint ts in i4" style="color:var(--cream);opacity:.5">Move the light</p>
      <button class="pill in i3" data-act="upload">Clean a table <span class="ar">→</span></button>
      <p class="lab stat ts in i4" style="text-align:right;color:var(--cream);opacity:.6">F1 0.507 on five unseen tables<br>Raha 0.454 with 20 labels</p>
    </div>
  </main>` + (S.about ? vAbout() : '');
}

function vAbout() {
  const lim = LIMITS.map(([n, r, f1, note]) => {
    const k = Math.round(f1 * 20); let d = '';
    for (let j = 0; j < 20; j++) d += `<i class="${j < k ? (f1 < 0.5 ? 'w' : 'f') : ''}"></i>`;
    return `<div style="display:flex;align-items:center;gap:24px;flex-wrap:wrap;padding:20px 0;border-top:1px solid var(--line)"><div style="flex:1 1 140px"><div class="serif" style="font-size:24px">${n}</div><p class="lab" style="margin-top:4px">${r} of cells wrong</p></div><div style="flex:2 1 240px;display:flex;align-items:center;gap:16px"><span class="fd">${d}</span><span class="mono">${f1.toFixed(3)}</span></div><p class="small" style="flex:3 1 260px">${note}</p></div>`;
  }).join('');
  const faq = FAQ.map(([q, a]) => `<details><summary>${q}${ICON.plus}</summary><p class="body">${a}</p></details>`).join('');
  const st = [['Verified', 's-v', 'd-sa', '2017-13-02', '2017-02-13', 'A rule file you supplied confirms the repair, independently of the model.'], ['Not verified', 's-n', 'd-st', 'Manchestre', 'Manchester', 'The repair passed the confidence gate, but no rule covers this column.'], ['Needs review', 's-r', 'd-or', 'empty', '2', 'The model was not sure enough, so the cell is held back for you.']]
    .map(([n, c, d, o, w, b], i) => `<div class="frame blk in i${i + 3}"><span class="st ${c}"><span class="dot ${d}"></span>${n}</span><div class="mono" style="font-size:17px"><span class="strike faint">${o}</span> <span class="faint">→</span> ${w}</div><p class="small">${b}</p></div>`).join('');
  return `<div class="sheet" role="dialog" aria-modal="true" aria-label="How ContextGuard works"><div style="max-width:1100px;margin:0 auto;padding:96px clamp(16px,4vw,64px)">
    <div style="display:flex;justify-content:space-between;align-items:center"><p class="lab"><b>00</b>How it works</p><button class="ghost" data-act="closeabout">Close</button></div>
    <h2 class="serif cream in" style="font-size:clamp(48px,7vw,104px);line-height:1;margin:32px 0 0;max-width:900px">A wrong repair is worse than a missed one.</h2>
    <p class="body in i1" style="max-width:620px;margin-top:24px">So every change carries its evidence, and anything uncertain waits for you. ContextGuard reads each suspicious cell with its column and related rows, proposes a repair and labels how it was checked.</p>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px;margin-top:56px">${st}</div>
    <p class="lab" style="margin-top:72px"><b>01</b>Where it holds up, and where it does not</p>
    <p class="small" style="margin-top:8px;max-width:620px">The final pipeline, run once on five tables it never saw during training or model choice.</p>
    <div style="margin-top:16px">${lim}</div>
    <p class="lab" style="margin-top:72px"><b>02</b>Questions</p>
    <div style="margin-top:16px">${faq}</div>
    <div style="display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap;margin-top:56px"><p class="lab">ContextGuard · Group 1 · DSAI Lab project, IIT Madras BS in Data Science and Applications</p><a class="link" href="https://github.com/SidhaarthShree07/Group-1-DS-and-AI-Lab-Project">Source code</a></div>
  </div></div>`;
}

export function vSignIn(S) {
  return `<div class="signin in">
      <h1 class="serif cream ts" style="font-size:clamp(32px,3.6vw,48px);line-height:1;margin:0">Enter your access code</h1>
      <p class="small ts">ContextGuard runs on the team's GPU, so each person gets a code. Ask the team if you do not have one.</p>
      <form class="field" data-form="signin" autocomplete="off">
        <label class="lab" for="code">Access code</label>
        <input id="code" name="code" type="password" spellcheck="false" placeholder="Your access code" maxlength="256" autocomplete="off" required>
        ${S.codeError ? `<div class="err" role="alert">${ICON.warn}<p class="small" style="color:#F5B48B">${esc(S.codeError)}</p></div>` : ''}
        <button class="pill" type="submit" style="align-self:flex-start;margin-top:8px" ${S.signingIn ? 'disabled' : ''}>${S.signingIn ? 'Checking…' : 'Continue <span class="ar">→</span>'}</button>
      </form>
      <div class="trydemo ts">
        <p class="lab">No code?</p>
        <p class="small">Watch a full run on a demo table instead. It plays in your browser for about two minutes, with the waiting game, and then you can review and edit every flagged cell.</p>
        <button class="ghost" data-act="trydemo" style="align-self:flex-start">Try the demo <span class="ar">→</span></button>
      </div>
    </div>`;
}

export function vJobs(S, isMock) {
  const rows = (S.jobs || []).map((j) => {
    const st = j.status === 'done' ? ['Done', 's-v', 'd-sa'] : j.status === 'failed' ? ['Failed', 's-r', 'd-or'] : [j.queue_position ? `Waiting · ${j.queue_position} ahead` : 'Running', 's-n', 'd-st'];
    const right = j.status === 'done' ? 'Open results →' : j.status === 'failed' ? esc(j.error || '') : fmtDur(j.eta_seconds) + ' left';
    return `<button class="jobrow" data-act="openjob" data-id="${esc(j.job_id)}">
      <span class="mono ell" style="font-size:14px">${esc(j.file_name || j.job_id)}</span>
      <span class="st ${st[1]}"><span class="dot ${st[2]}"></span>${st[0]}</span>
      <span class="lab">${MODES[j.mode] ? MODES[j.mode].short : ''}</span>
      <span class="bar" style="height:1px"><i style="transform:scaleX(${j.progress || 0})"></i></span>
      <span class="small faint ell" style="text-align:right">${j.created ? ago(j.created) : ''} · ${right}</span>
    </button>`;
  }).join('');
  return topBar(S, isMock) + `<main id="main" class="res">
    <p class="lab"><b>05</b>My jobs</p>
    <h1 class="serif cream" style="font-size:clamp(44px,5vw,72px);line-height:1;margin:16px 0 0">Your tables</h1>
    <p class="small" style="margin-top:12px;max-width:560px">Jobs keep running on the server when you close this page. Come back here, or to the job's link, to see the results. Results are kept for 24 hours.</p>
    ${S.jobsError ? `<div class="err" role="alert" style="margin-top:24px">${ICON.warn}<p class="small" style="color:#F5B48B">${esc(S.jobsError)}</p></div>` : ''}
    <div class="jobsl">${rows || (S.jobs ? '<p class="small faint" style="padding:24px 0">No tables yet. <button class="link" data-act="upload">Clean a table</button></p>' : '<div class="loading" aria-busy="true"><span class="sk" style="height:48px"></span><span class="sk" style="height:48px"></span></div>')}</div>
  </main>`;
}

export function vUpload(S, isMock, maxMB) {
  if (S.needCode) return topBar(S, isMock) + `<main id="main"><div class="dropzone signzone">${vSignIn(S)}</div></main>`;
  if (!S.fileInfo || S.loadingFile) {
    const body = S.loadingFile
      ? '<p class="lab" style="color:var(--cream)">Reading the file</p><div style="width:100%;display:flex;flex-direction:column;gap:8px"><span class="sk" style="height:12px;width:40%"></span><span class="sk" style="height:20px"></span><span class="sk" style="height:20px"></span></div>'
      : `<h1 class="serif cream ts in" style="font-size:clamp(32px,3.6vw,52px);line-height:1;margin:0;white-space:nowrap">Drop a table into the frame</h1>
         <p class="small ts in i1">A table up to ${maxMB} MB: CSV, Excel, JSON or Parquet. Anything else than CSV is converted for you.</p>
         <div class="in i2"><button class="pill" data-act="pick">Add a file <span class="ar">→</span></button></div>
         <div class="in i3" style="display:flex;gap:8px;flex-wrap:wrap;justify-content:center;align-items:center"><span class="lab">Or a demo table</span>${DEMO_TABLES.map((n) => `<button class="ghost" data-act="demo" data-file="${esc(n)}" style="text-transform:none;letter-spacing:.02em">${esc(n)}</button>`).join('')}</div>
         ${S.fileError ? `<div class="err in" role="alert">${ICON.warn}<p class="small" style="color:#F5B48B">${esc(S.fileError)}</p></div>` : ''}`;
    return topBar(S, isMock) + `<main id="main"><div class="dropzone">${body}</div></main>`;
  }
  const fi = S.fileInfo;
  const cols = fi.header.slice(0, 3);
  const prev = fi.preview.map((r) => `<tr>${cols.map((_, i) => `<td>${esc(show(r[i]))}</td>`).join('')}</tr>`).join('');
  const opts = Object.entries(MODES).map(([id, m]) => `<button class="opt ${S.mode === id ? 'on' : ''}" data-act="mode" data-mode="${id}" aria-pressed="${S.mode === id}"><span class="ix">${m.idx}</span><span><span class="nm">${m.name}</span>${id === 'review' ? ' <span class="lab" style="display:inline;margin-left:8px">default</span>' : ''}<div class="ds">${m.ds}</div></span></button>`).join('');
  return topBar(S, isMock) + `<main id="main" class="upwrap">
    <div class="modehead" id="modehead">${modeHead(S)}</div>
    <aside class="upcol left frame fo i2" aria-label="File">
      <p class="lab"><b>01</b>File</p>
      <div><div class="serif cream" style="font-size:26px;line-height:32px;word-break:break-all">${esc(fi.name)}</div><p class="lab" style="margin-top:8px">${fi.converted ? `${fmt(fi.sizeKB)} KB · converted to CSV when you start` : `${fmt(fi.rows)} rows · ${fi.cols} columns · ${fmt(fi.sizeKB)} KB · ${fi.delimiter}`}</p></div>
      ${fi.converted ? '<p class="small">This file is not a CSV, so there is no preview here. The server turns it into a table first; for an Excel file with several sheets, the first sheet with data is cleaned.</p>' : `<table class="mini"><thead><tr>${cols.map((c) => `<th>${esc(c)}</th>`).join('')}</tr></thead><tbody>${prev}</tbody></table>`}
      <hr class="rule">
      <p class="lab"><b>02</b>Rule file</p>
      <p class="small" id="rulesnote">${rulesNote(S)}</p>
      <div style="display:flex;gap:8px;flex-wrap:wrap">${S.rulesFile ? `<span class="tag"><span class="dot d-sa"></span>${esc(S.rulesFile.name)}</span><button class="link" data-act="norules">Remove</button>` : '<button class="ghost" data-act="pickrules">Add rule file</button>'}</div>
      <div style="margin-top:auto;display:flex;flex-direction:column;gap:16px"><hr class="rule"><button class="link" data-act="remove" style="align-self:flex-start">Use another file</button></div>
    </aside>
    <aside class="upcol right frame fo i3" aria-label="Repair mode">
      <p class="lab"><b>03</b>How repairs are applied</p>
      <div id="opts">${opts}</div>
      <p class="small" id="mwarn" style="color:#F5B48B">${modeWarn(S)}</p>
      ${S.fileError ? `<div class="err" role="alert">${ICON.warn}<p class="small" style="color:#F5B48B">${esc(S.fileError)}</p></div>` : ''}
      <div style="margin-top:auto;display:flex;flex-direction:column;gap:12px"><hr class="rule"><button class="pill" data-act="start" style="justify-content:center;width:100%" ${S.starting ? 'disabled' : ''}>${S.starting ? 'Uploading…' : 'Start cleaning <span class="ar">→</span>'}</button><p class="lab" style="text-align:center">The table shows this mode live</p></div>
    </aside>
  </main>`;
}
/* what the rule file does in the chosen mode: it never changes what is flagged, only which repairs count as verified */
export function rulesNote(S) {
  const f = S.rulesFile ? `${esc(S.rulesFile.name)} is attached. ` : '';
  if (S.mode === 'verified') return S.rulesFile
    ? `${f}Needed in this mode: only the repairs its rules confirm are applied.`
    : 'Needed in this mode. Only repairs a rule file confirms are applied, so without one nothing is applied.';
  const lead = S.rulesFile ? f : 'Optional in this mode. ';
  if (S.mode === 'automatic') return `${lead}Every repair that passes the gate is applied either way. The rules mark repairs as verified, and if the table checks fail, only the verified repairs are applied${S.rulesFile ? '.' : '; without a rule file, none are.'}`;
  return `${lead}Nothing is applied either way. The rules mark repairs as verified, so you can accept the trusted ones together with "Accept all verified".`;
}
export const modeWarn = (S) => (S.mode === 'verified' && !S.rulesFile ? 'No rule file is attached, so nothing will be applied.' : S.mode === 'automatic' ? 'If the table checks do not pass, nothing is applied until you choose to; only the repairs your rules confirm are applied.' : '');
export function modeHead(S) {
  const M = MODES[S.mode];
  return `<div class="swapin"><p class="lab ts"><b>${M.idx}</b>Mode</p><h1 class="serif cream ts">${M.name}</h1><p class="small ts" style="max-width:520px;margin:0 auto">${M.line}</p></div>`;
}

export function vRun(S) {
  return `<header class="top in">
      <button class="logo" data-act="home" aria-label="ContextGuard home">ContextGuard.</button>
      <div style="display:flex;gap:16px;align-items:center;flex-wrap:wrap"><span class="tag" style="color:var(--cream)">${esc(S.fileInfo ? S.fileInfo.name : '')}</span><span class="tag"><span class="dot d-ac"></span>${MODES[S.mode].short}</span><span class="tag mono" id="pct">0%</span><span class="tag eta" id="eta"></span></div>
      <div style="display:flex;gap:8px;align-items:center"><span id="runbtn"></span></div>
    </header>
    <main id="main">
      <div id="fx" aria-hidden="true"></div>
      <div id="gamehost"></div>
      <div class="runhead" id="runhead" aria-live="polite"></div>
      <div class="runfoot">
        <div class="counts" id="counts"></div>
        <div class="segs" id="segs">${STAGES.map((s) => `<div class="seg"><div class="tr"><i></i></div><span>${s.name} <span class="t" style="opacity:.7"></span></span></div>`).join('')}</div>
      </div>
    </main>`;
}

/* the heading block and side panels for one run stage; idx 6 = finished */
export function runCaption(S) {
  const idx = S.runStage, done = S.runDone, ex = (S.job && S.job.examples) || {};
  if (S.runError) {
    return { head: '', fx: '', btn: '<button class="ghost" data-act="upload">Back</button>',
      err: `<div class="runerr frame in" role="alert"><p class="lab" style="color:#F5B48B">The run stopped</p><p class="body" style="color:var(--text)">${esc(S.runError)}</p><div style="display:flex;gap:8px"><button class="pill" data-act="start">Try again <span class="ar">→</span></button><button class="ghost" data-act="upload">Change file</button></div></div>` };
  }
  let k, title, body, extra = '', fx = '';
  if (done) {
    k = 'Finished'; title = 'Ready for your review';
    body = S.mode === 'review' ? 'Safe mode. Nothing has been applied. Every proposed repair hovers over its cell and waits for you.' : S.mode === 'verified' ? 'Repairs your rules confirm have settled into the table. The rest hover, waiting for you.' : 'Repairs that passed the gate have settled. The cells the gate held still wait for you.';
  } else {
    const s = STAGES[Math.max(0, idx)];
    k = `Stage ${Math.max(0, idx) + 1} of 6`; title = s.title; body = s.body(fmt(S.fileInfo ? S.fileInfo.rows : 0));
  }
  const sid = done ? 'done' : STAGES[Math.max(0, idx)].id;
  if (sid === 'model' && ex.model) {
    let tAt = 1.4;
    const typed = (rows) => rows.map(([a, b, c]) => { const line = `<div style="display:flex;flex-direction:column;gap:2px;padding:10px 0;border-top:1px solid var(--line)"><span class="ty lab" style="animation-delay:${tAt.toFixed(2)}s">${a}</span><span style="color:${c}">${[...String(b)].map((ch, i) => `<span class="ty" style="animation-delay:${(tAt + 0.1 + i * 0.02).toFixed(3)}s">${ch === ' ' ? '&nbsp;' : esc(ch)}</span>`).join('')}</span></div>`; tAt += 0.1 + String(b).length * 0.02 + 0.2; return line; }).join('');
    const m = ex.model;
    const left = typed([['cell', m.cell, '#F5B48B'], ['column', m.column, 'var(--muted)'], ['same row', m.same_row, 'var(--muted)']]);
    tAt += 0.5;
    const right = typed([['is it wrong', m.is_error, 'var(--text)'], ['what should it be', m.repair, '#C8E6B0'], ['weakest token', m.weakest, '#C8E6B0']]);
    fx = `<div class="mside l in i2"><p class="lab"><b>in</b>Context sent to the model</p>${left}</div><div class="mside r in i4"><p class="lab"><b>out</b>Model answer</p>${right}</div>`;
  }
  if (sid === 'gate') {
    extra = '<div class="grule"><i></i><b style="left:80%"></b><b style="left:90%"></b><span style="left:80%">0.8</span><span style="left:90%">0.9</span></div>';
    if (ex.gate && ex.gate.length) {
      extra += `<div style="display:grid;grid-template-columns:repeat(${Math.min(2, ex.gate.length)},minmax(0,220px));gap:32px;margin-top:4px;text-align:left">${ex.gate.slice(0, 2).map((g) => { const [lab, cls, dot, col] = g.proposed ? ['Proposed', 's-v', 'd-sa', '#A8D58B'] : ['Held', 's-r', 'd-or', '#F08A4B']; return `<div><div style="display:flex;justify-content:space-between;gap:8px"><span class="mono ts" style="font-size:12px">${esc(g.cell)}</span><span class="st ${cls}"><span class="dot ${dot}"></span>${lab}</span></div><div class="gauge"><i style="background:var(--muted);transform:scaleX(${g.p_error})"></i><b style="left:80%"></b></div><div class="gauge" style="margin-top:10px"><i style="background:${col};transform:scaleX(${g.p_repair_min})"></i><b style="left:90%"></b></div><p class="lab ts" style="margin-top:8px">P(error) ${g.p_error.toFixed(2)} · token ${g.p_repair_min.toFixed(2)}</p></div>`; }).join('')}</div>`;
    }
  }
  let tHTML = esc(title);
  if (sid === 'read') tHTML = [...title].map((ch, i) => `<span class="ch" style="animation-delay:${(i * 0.035).toFixed(3)}s">${ch === ' ' ? '&nbsp;' : ch}</span>`).join('');
  if (sid === 'model') tHTML = title.split(' ').map((wd, i) => `<span class="wd" style="animation-delay:${(i * 0.24).toFixed(2)}s">${wd}</span>`).join(' ') + '<span class="caret"></span>';
  const head = `<div class="tx-${sid}" style="display:flex;flex-direction:column;align-items:center;gap:12px"><p class="lab ts in" style="color:var(--acc)">${k}</p><h1 class="serif cream ts">${tHTML}</h1>${body ? `<p class="small ts in i3" style="max-width:560px">${body}</p>` : ''}<div class="in i3">${extra}</div>${done ? '<button class="pill" data-act="results" style="margin-top:12px">Review flagged cells <span class="ar">→</span></button>' : ''}</div>`;
  const btn = done ? '<button class="ghost" data-act="results">Results →</button>' : '<button class="ghost" data-act="skiprun">Skip ahead</button>';
  return { head, fx, btn, err: '' };
}

export function runCounts(S) {
  const c = (S.job && S.job.counts) || {};
  const sm = S.summary;
  const val = (k, smk) => (c[k] != null ? c[k] : sm && sm[smk] != null ? sm[smk] : null);
  const cnt = [['Rows read', val('rows', 'rows'), 'var(--text)'], ['Cells checked', val('cells_checked', 'cells_checked'), 'var(--text)'], ['Candidates', val('candidates', 'candidates'), '#F5B48B'], ['Flagged', val('flagged', 'flagged'), '#F5B48B'], ['Proposed', val('proposed', 'repaired'), '#C8E6B0'], ['Held', val('held', 'needs_review'), '#F5B48B'], ['Verified', val('verified', 'verified'), '#C8E6B0']];
  /* flagged comes from the model's answers and the rest from the gate, so they stay empty until those stages finish */
  const later = { Flagged: 'after the model', Proposed: 'after the gate', Held: 'after the gate', Verified: 'after the gate' };
  /* while the model answers: live counts over the cells answered so far (the gate's thresholds), final after the gate */
  const lv = S.job && S.job.model && S.job.model.live;
  const live = lv ? { Flagged: lv.flagged, Proposed: lv.strong, Held: Math.max(0, lv.flagged - lv.strong) } : {};
  return cnt.map(([l, v, col]) => {
    let body;
    if (v == null && live[l] != null && !S.runDone && !S.runError) body = `<span class="v" style="color:${col}">${fmt(live[l])}<small class="sofar">so far</small></span>`;
    else if (v == null && later[l] && !S.runDone && !S.runError) body = `<span class="v later">${later[l]}</span>`;
    else body = `<span class="v" style="color:${col}">${fmt(v)}</span>`;
    return `<div><span class="lab">${l}</span>${body}</div>`;
  }).join('');
}

export function vResults(S, isMock) {
  const sm = S.summary;
  if (!sm) {
    return topBar(S, isMock) + `<main id="main" class="res">${S.resultsError
      ? `<div class="err" role="alert">${ICON.warn}<p class="small" style="color:#F5B48B">${esc(S.resultsError)}</p></div><div style="margin-top:16px"><button class="ghost" data-act="results">Try again</button></div>`
      : '<p class="lab"><b>04</b>Results</p><div class="loading" aria-busy="true" aria-label="Loading results"><span class="sk" style="height:72px;width:50%"></span><span class="sk" style="height:120px"></span><span class="sk" style="height:220px"></span></div>'}</main>`;
  }
  const stats = [['Cells checked', sm.cells_checked, `${fmt(sm.rows)} rows × ${fmt(sm.columns)} columns`, 'var(--cream)'], ['Flagged as wrong', sm.flagged, 'P(error) of 0.5 or more', '#F5B48B'], ['Repairs proposed', sm.repaired, sm.rules_file ? `${fmt(sm.verified)} verified · ${fmt(sm.not_verified)} not verified` : 'No rule file, so none can be verified', '#C8E6B0'], ['Needs review', sm.needs_review, 'Held back by the gate', '#F5B48B']];
  const perEntries = Object.entries(sm.per_column || {}).sort((a, b) => b[1] - a[1]);
  const maxCol = Math.max(1, ...perEntries.map((e) => e[1]));
  const per = perEntries.slice(0, 10).map(([n, v]) => { const k = Math.round(v / maxCol * 28); let d = ''; for (let j = 0; j < 28; j++) d += `<i class="${j < k ? 'f' : ''}"></i>`; return `<div style="display:flex;align-items:center;gap:12px"><span class="mono faint ell" style="font-size:11px;width:84px">${esc(n)}</span><span class="cdots">${d}</span><span class="mono" style="font-size:12px;width:40px;text-align:right">${fmt(v)}</span></div>`; }).join('');
  const ss = sm.stage_seconds || {};
  const maxS = Math.max(0.001, ...STAGES.map((s) => ss[s.id] || 0));
  const times = STAGES.filter((s) => ss[s.id] != null).map((s) => `<div><div style="display:flex;justify-content:space-between"><span class="lab">${s.name}</span><span class="mono" style="font-size:12px">${ss[s.id].toFixed(1)} s</span></div><div class="bar"><i style="transform:scaleX(${Math.max(ss[s.id] / maxS, 0.015)})"></i></div></div>`).join('') || '<p class="small faint">The server did not report stage times.</p>';
  const hasChecks = !!sm.checks;
  const ck = sm.checks || {};
  const checks = [['Estimated error rate', 'EM estimate, no labels used', pct(ck.error_rate)], ['Busiest detector column', ck.d2_column ? `D2 fires on ${pct(ck.d2_fire_rate)} of ${esc(ck.d2_column)} · filter at 50%` : 'D2 fire rate in the busiest column', pct(ck.d2_fire_rate)], ['Repairs already in their column', 'Proposed values seen elsewhere in the column', pct(ck.repairs_in_column)]];
  const passed = ck.passed !== false;
  return topBar(S, isMock) + `<main id="main" class="res">
    <div style="display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap" class="in">
      <div><p class="lab"><b>04</b>Results</p><h1 class="serif cream ts" style="font-size:clamp(44px,5.6vw,88px);line-height:1;margin:16px 0 0;word-break:break-all">${esc(sm.file_name || (S.fileInfo && S.fileInfo.name) || '')}</h1>
      <div style="display:flex;gap:24px;flex-wrap:wrap;margin-top:16px"><span class="tag"><span class="dot d-ac"></span>${MODES[sm.mode || S.mode].name}</span><span class="tag">${sm.rules_file ? esc(sm.rules_file) : 'no rule file'}</span>${sm.total_seconds != null ? `<span class="tag">Finished in ${sm.total_seconds.toFixed(1)} s</span>` : ''}</div></div>
      <div style="display:flex;gap:8px"><button class="ghost" data-act="upload">New table</button><button class="ghost" data-act="start" ${S.fileInfo ? '' : 'disabled'}>Run again</button></div>
    </div>
    <div class="stats in i1">${stats.map(([l, v, s, c]) => `<div><span class="lab">${l}</span><span class="v" style="color:${c}">${fmt(v)}</span><span class="small faint">${s}</span></div>`).join('')}</div>
    <div class="grid3">
      <section class="frame blk in i2" aria-label="Table checks"><div style="display:flex;justify-content:space-between"><p class="lab"><b>A</b>Table checks</p>${hasChecks ? `<span class="st ${passed ? 's-v' : 's-r'}"><span class="dot ${passed ? 'd-sa' : 'd-or'}"></span>${passed ? 'Passed' : 'Caution'}</span>` : ''}</div>
        ${hasChecks ? `<p class="small faint">Computed without labels, before anything is applied.</p>
        ${checks.map(([a, b, c]) => `<div class="kv"><div><div style="font-size:14px">${a}</div><p class="lab" style="margin-top:4px;text-transform:none;letter-spacing:.02em">${b}</p></div><span class="serif" style="font-size:28px">${c}</span></div>`).join('')}
        <p class="small" style="color:${passed ? '#C8E6B0' : '#F5B48B'}">${passed ? 'These checks look like the tables where ContextGuard held up.' : 'These checks look like the tables where ContextGuard did not hold up. Review every repair before you use the file.'} ${S.mode === 'review' ? 'This run used safe mode.' : ''}</p>
        ${sm.held_by_checks ? `<div id="holdnote"><p class="small">Automatic mode is on, but these checks did not pass, so only the repairs your rules confirm were applied. ContextGuard is not built for tables like this, but it is your call.</p><button class="ghost" data-act="applygate" style="margin-top:12px">Apply the repairs that passed the gate</button></div>` : ''}` : '<p class="small faint">The stored demo results do not include the table checks. They are computed when the job API runs the full pipeline on a table.</p>'}</section>
      <section class="frame blk in i3" aria-label="Flagged per column"><p class="lab"><b>B</b>Flagged per column</p>${per || '<p class="small faint">No flagged cells.</p>'}</section>
      <section class="frame blk in i4" aria-label="Time per stage"><p class="lab"><b>C</b>Time per stage</p>${times}</section>
    </div>
    <section style="margin-top:64px" aria-label="Flagged cells">
      <div style="display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap">
        <div><p class="lab"><b>D</b>Flagged cells</p><p class="small faint" style="margin-top:8px" id="decsum"></p></div>
        <div style="display:flex;gap:24px;align-items:center;flex-wrap:wrap"><div class="tabs" role="tablist" id="tabs"></div><button class="ghost" data-act="accver" id="accver">Accept all verified</button></div>
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:16px;margin-top:24px;align-items:flex-start">
        <div class="frame rows" style="flex:999 1 640px;min-width:0" id="rows"></div>
        <aside class="frame blk" style="flex:1 1 320px" id="detail" aria-label="Cell details"></aside>
      </div>
    </section>
    <section class="frame blk" style="margin-top:64px" aria-label="Downloads"><p class="lab"><b>E</b>Download</p><div id="dls"></div></section>
  </main>`;
}

/* old and new value with the changed middle marked, so a one-letter fix (Bernando -> Bernardo) is easy to see */
function marked(oldV, newV) {
  const a = String(oldV ?? ''), b = String(newV ?? '');
  if (!a || !b || a === b) return [esc(show(a)), esc(b)];
  let i = 0; while (i < a.length && i < b.length && a[i] === b[i]) i++;
  let j = 0; while (j < a.length - i && j < b.length - i && a[a.length - 1 - j] === b[b.length - 1 - j]) j++;
  const part = (t, cls) => esc(t.slice(0, i)) + (t.length - j > i ? `<mark class="${cls}">${esc(t.slice(i, t.length - j))}</mark>` : '') + esc(t.slice(t.length - j));
  return [part(a, 'm-old'), part(b, 'm-new')];
}
const same = (c) => String(c.old_value ?? '').trim() === String(c.new_value ?? '').trim();
const bigSize = (t) => { const n = String(t || '').length; return n <= 12 ? 44 : n <= 18 ? 34 : n <= 26 ? 26 : 20; };

const DEC = { accepted: ['Accepted', 'dec-acc'], rejected: ['Rejected', 'dec-rej'], applied: ['Applied by mode', 'dec-app'], own: ['Your fix', 'dec-acc'] };
const own = (c) => c.decision === 'accepted' && c.user_value != null;

export function resultsParts(S) {
  const all = S.cells;   // the server sends only the cells of the open tab
  const list = all;
  /* counts for the whole job (from the summary), not only the cells loaded so far */
  const sm = S.summary || {};
  const n = (st) => (sm[st] != null ? sm[st] : all.filter((c) => c.state === st).length);
  const tabs = [['all', 'All', sm.flagged ?? (S.filter === 'all' ? S.cellsTotal : all.length)], ['verified', 'Verified', n('verified')], ['not_verified', 'Not verified', n('not_verified')], ['needs_review', 'Needs review', n('needs_review')]]
    .map(([id, nm, c]) => `<button class="link ${S.filter === id ? 'on' : ''}" role="tab" aria-selected="${S.filter === id}" data-act="filter" data-f="${id}">${nm} <span style="opacity:.6">${c}</span></button>`).join('');
  const head = '<div class="row h lab"><span>Row</span><span>Column</span><span>Old value</span><span></span><span>Proposed</span><span>State</span><span>P(error)</span><span>Decision</span></div>';
  const rows = list.length ? list.map((c) => {
    const k = cellKey(c), L = STATE_LABEL[c.state] || STATE_LABEL.needs_review, d = c.decision || 'pending';
    return `<div class="row ${k === S.sel ? 'sel' : ''}" data-act="sel" data-k="${esc(k)}" tabindex="0" role="button" aria-label="Row ${esc(c.row)}, ${esc(c.column)}: ${esc(show(c.old_value))} to ${esc(c.new_value)}, ${L[0]}">
      <span class="mono faint" style="font-size:12px">${esc(c.row)}</span><span class="mono faint ell" style="font-size:12px">${esc(c.column)}</span>
      ${(() => { const nv = own(c) ? c.user_value : c.new_value, [o, w] = marked(c.old_value, nv); return `<span class="mono ell strike faint" style="font-size:14px">${o}</span><span class="faint">→</span>${!own(c) && same(c) ? '<span class="mono ell faint" style="font-size:12px">no change</span>' : `<span class="mono ell" style="font-size:14px">${w}</span>`}`; })()}
      <span class="st ${L[1]}"><span class="dot ${L[2]}"></span>${L[0]}</span>
      <span style="display:flex;align-items:center;gap:8px"><span class="mb"><i style="transform:scaleX(${Number(c.p_error) || 0})"></i></span><span class="mono" style="font-size:12px">${(Number(c.p_error) || 0).toFixed(2)}</span></span>
      <span style="display:flex;gap:8px;align-items:center">${d === 'pending' ? `<button class="ib a" data-act="dec" data-k="${esc(k)}" data-v="accepted" aria-label="Accept repair">${ICON.check}</button><button class="ib r" data-act="dec" data-k="${esc(k)}" data-v="rejected" aria-label="Reject repair">${ICON.x}</button>` : `<span class="dec ${(DEC[own(c) ? 'own' : d] || DEC.applied)[1]}">${(DEC[own(c) ? 'own' : d] || DEC.applied)[0]}</span><button class="link" data-act="dec" data-k="${esc(k)}" data-v="pending">Undo</button>`}</span>
    </div>`;
  }).join('') : S.tabLoading ? '<div style="padding:48px 16px;text-align:center"><p class="small faint">Loading…</p></div>' : '<div style="padding:48px 16px;text-align:center"><p style="font-size:16px">No cells in this state</p><p class="small faint" style="margin-top:8px">Pick another filter, or add a rule file and run again to get verified repairs.</p></div>';
  const more = S.cells.length && S.cells.length < S.cellsTotal ? `<div class="more"><button class="ghost" data-act="more">Load more · ${fmt(S.cellsTotal - S.cells.length)} left</button></div>` : '';

  const s = all.find((c) => cellKey(c) === S.sel) || all[0];
  let detail = '<p class="small faint">Pick a cell to see its evidence.</p>';
  if (s) {
    const L = STATE_LABEL[s.state] || STATE_LABEL.needs_review, k = cellKey(s), pm = Number(s.p_repair_min) || 0, noTok = s.p_repair_min == null || s.p_repair_min === '' || String(s.new_value ?? '') === '', pe = Number(s.p_error) || 0;
    const rv = s.row_values ? Object.entries(s.row_values).map(([cn, v]) => `<div style="display:flex;justify-content:space-between;gap:12px;padding:4px 0;border-top:1px solid var(--line)"><span class="mono faint" style="font-size:11px">${esc(cn)}</span><span class="mono ell" style="font-size:11px;color:${cn === s.column ? '#C8E6B0' : 'var(--muted)'}">${esc(cn === s.column ? (own(s) ? s.user_value : s.new_value) : show(v))}</span></div>`).join('') : '';
    detail = `<div class="swapin" style="display:flex;flex-direction:column;gap:20px">
      <div style="display:flex;justify-content:space-between;gap:8px"><span class="lab">Row ${esc(s.row)} · ${esc(s.column)}</span><span class="st ${L[1]}"><span class="dot ${L[2]}"></span>${L[0]}</span></div>
      ${(() => { const [o, w] = marked(s.old_value, s.new_value); return same(s)
        ? `<div><div class="mono" style="font-size:16px">${esc(show(s.old_value))}</div><p class="small faint" style="margin-top:8px">The model flagged this cell but proposed the same value, so there is nothing to apply. Type the right value below, or reject it to clear it.</p></div>`
        : `<div><div class="mono strike faint" style="font-size:16px;overflow-wrap:anywhere">${o}</div><div class="serif cream" style="font-size:${bigSize(s.new_value)}px;line-height:1.1;margin-top:8px;overflow-wrap:anywhere">${w}</div></div>`; })()}
      <div><div style="display:flex;justify-content:space-between"><span class="lab">P(error) · flags 0.5 · proposes 0.8</span><span class="mono" style="font-size:12px">${pe.toFixed(2)}</span></div><div class="gauge"><i style="background:var(--muted);transform:scaleX(${pe})"></i><b style="left:50%;opacity:.4"></b><b style="left:80%"></b></div></div>
      <div><div style="display:flex;justify-content:space-between"><span class="lab">Weakest token · needs 0.9</span><span class="mono" style="font-size:12px">${noTok ? '–' : pm.toFixed(2)}</span></div><div class="gauge"><i style="background:${noTok || pm >= 0.9 ? '#A8D58B' : '#F08A4B'};transform:scaleX(${noTok ? 0 : pm})"></i><b style="left:90%"></b></div></div>
      <div><p class="lab">Evidence</p><p class="small" style="margin-top:8px">${esc(s.evidence || 'No evidence was returned for this cell.')}</p></div>
      ${rv ? `<div><p class="lab">Row ${esc(s.row)}</p><div style="margin-top:8px">${rv}</div></div>` : ''}
      ${own(s) ? `<div><p class="lab">Your fix</p><div class="serif cream" style="font-size:${bigSize(s.user_value)}px;line-height:1.1;margin-top:8px;overflow-wrap:anywhere">${esc(s.user_value)}</div><p class="small faint" style="margin-top:6px">This goes into the cleaned CSV instead of the model's value. Undo or Reject drops it.</p></div>` : ''}
      <form class="ownfix" data-form="own" data-k="${esc(k)}" autocomplete="off"><label class="lab" for="own-${esc(k)}">${same(s) ? 'The model found an error but no better value. Type the right one' : 'Or type the right value yourself'}</label>
        <div style="display:flex;gap:8px;margin-top:8px"><input id="own-${esc(k)}" name="own" maxlength="2000" value="${esc(own(s) ? s.user_value : '')}" placeholder="${esc(same(s) ? show(s.old_value) : s.new_value)}"><button class="ghost" type="submit">Use mine</button></div></form>
      <div style="display:flex;gap:8px"><button class="ghost" style="flex:1;justify-content:center;color:#C8E6B0" data-act="dec" data-k="${esc(k)}" data-v="accepted">Accept</button><button class="ghost" style="flex:1;justify-content:center;color:#F5B48B" data-act="dec" data-k="${esc(k)}" data-v="rejected">Reject</button></div>
    </div>`;
  }
  const cnt = (d) => all.filter((c) => (c.decision || 'pending') === d).length;
  const acc = cnt('accepted'), rej = cnt('rejected'), app = cnt('applied'), pen = cnt('pending');
  const tabName = { all: 'flagged', verified: 'verified', not_verified: 'not verified', needs_review: 'needing review' }[S.filter] || 'flagged';
  const decsum = `Showing ${fmt(all.length)} of ${fmt(S.cellsTotal || all.length)} ${tabName} · ${acc} accepted · ${rej} rejected · ${app ? app + ' applied by mode · ' : ''}${pen} waiting`;
  const dls = [['cleaned', 'Cleaned CSV', 'Your table with the accepted and applied repairs and your own fixes. Everything else is unchanged.'], ['changes', 'Change log', 'Every flagged cell: old value, the model\'s value, your own fix if you typed one, the final value, state, confidence and evidence.'], ['review', 'Review list', 'The cells that still wait for a decision.']]
    .map(([f, a, b]) => `<div style="display:flex;align-items:center;gap:16px;flex-wrap:wrap;padding:16px 0;border-top:1px solid var(--line)"><div style="flex:1 1 240px"><div class="serif" style="font-size:24px">${a}</div><p class="small faint" style="margin-top:4px">${b}</p></div><button class="ghost" data-act="dl" data-f="${f}">Download</button></div>`).join('');
  return { tabs, rows: head + rows + more, detail, decsum, dls, noVerified: !all.some((c) => c.state === 'verified' && (c.decision || 'pending') === 'pending') };
}

/* the button into the game: three rings of dots around a glowing core */
export function portal() {
  const ring = (cls, r, n, rad, col, op) => `<g class="p-ring ${cls}"><g>${Array.from({ length: n }, (_, i) => {
    const a = (i / n) * Math.PI * 2;
    return `<circle cx="${(36 + Math.cos(a) * r).toFixed(2)}" cy="${(36 + Math.sin(a) * r).toFixed(2)}" r="${rad}" fill="${col}" opacity="${(op * (0.45 + 0.55 * ((i % 3) / 2))).toFixed(2)}"/>`;
  }).join('')}</g></g>`;
  return `<button class="portal" data-act="game" aria-label="Step inside: Clean Run, a short game while your table is cleaned">
      <span class="p-orb" aria-hidden="true"><svg viewBox="0 0 72 72">${ring('p-r1', 34, 36, 0.9, 'var(--cream)', 0.7)}${ring('p-r2', 25, 22, 1.2, 'var(--acc)', 0.9)}${ring('p-r3', 15, 12, 1.5, '#F08A4B', 1)}</svg><span class="p-core"></span></span>
      <span class="p-txt"><span class="lab"><b>while you wait</b></span><span class="p-t">Step inside<span class="ar">→</span></span><span class="small faint">Clean Run, a short game</span></span>
    </button>`;
}
