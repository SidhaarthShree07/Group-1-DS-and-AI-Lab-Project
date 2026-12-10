/* ContextGuard web front end: screens, actions, intro and the run driver.
   The run screen follows the job API: each stage animation plays at least its own length, and a stage only
   starts once the server has reached it. While the server is still busy, Detect and Model keep looping. */
import { S, REDUCED } from './state.js';
import { STAGES, MAX_STAGE, MODES, DEMO_RULES } from './content.js';
import { api, IS_MOCK, MAX_UPLOAD_MB, POLL_MS, useDemo, leaveDemo, CAN_LEAVE_DEMO } from './api/index.js';
import { readCsv } from './csv.js';
import { createGame } from './game.js';
import * as V from './views.js';
import { G, initGL, setView, onFrame, setFormation, aim, ripple, modeFx, resetFx, finalFx, demoFx, shine, stageFx, now, hasGL, prepareWord, placeTitle } from './engine/engine.js';

const $ = (q, el = document) => el.querySelector(q);

/* ---------------- what the 3D scene should show ---------------- */
setView(() => {
  const ph = S.phase, inApp = (ph === 'upload' && !!S.fileInfo) || ph === 'run' || ph === 'results';
  return {
    phase: ph, mode: S.mode, inApp,
    palette: MODES[ph === 'home' || ph === 'intro' ? 'review' : S.mode],
    homeLit: ph === 'home' && S.ready && !S.about,
    results: ph === 'results' || ph === 'jobs',
    dust: IN.phase !== 'load'
  };
});

/* ---------------- intro: ring, messy table, wipe, word, title ---------------- */
const IN = { phase: 'load', t: 0, fontsOk: false };
function introStep(t) {
  const v = G.v, cur = G.cur;
  if (IN.phase === 'load') {
    const LOAD = REDUCED ? 0 : 1.8, p = Math.min(1, Math.max(0, t) / Math.max(LOAD, 0.001));
    v.load = 1 - Math.pow(1 - p, 2.2);
    const el = $('#cnt'); if (el) el.textContent = String(Math.round(v.load * 100)).padStart(3, '0');
    if (p >= 1 && IN.fontsOk && t > LOAD + 0.38) {
      IN.phase = 'mess'; IN.t = t; v.wipeX = -9; cur.mess = 1; G.tg.mess = 1;
      setFormation('table', 2.4); aim('introTable'); introCap('A table arrives with errors in it');
      const ld = $('#loader'); if (ld) ld.classList.add('gone');
    }
  } else if (IN.phase === 'mess') {
    cur.ring = Math.max(0, 1 - (t - IN.t) / 1.4);
    if (t - IN.t > 2.8) { IN.phase = 'wipe'; IN.t = t; v.wipeOn = 1; introCap('ContextGuard reads every cell in context'); }
  } else if (IN.phase === 'wipe') {
    const f = Math.min(1, (t - IN.t) / 2.0); v.wipeX = -3.4 + f * 6.8;
    if (f >= 1) { IN.phase = 'hold'; IN.t = t; v.wipeOn = 0; v.wipeX = 9; introCap('and repairs only what holds up'); }
  } else if (IN.phase === 'hold') {
    if (t - IN.t > 1.0) { IN.phase = 'word'; IN.t = t; G.tg.mess = 0; setFormation('word', 2.4); aim('word'); introCap(''); }
  } else if (IN.phase === 'word') {
    if (t - IN.t > 2.2 && !IN.shone) { IN.shone = true; shine(); }
    if (t - IN.t > 4.3) { IN.phase = 'land'; IN.t = t; $('#title').classList.add('on'); setFormation('table', 2.8); aim('home'); }
  } else if (IN.phase === 'land') {
    if (t - IN.t > 0.9 && !S.ready) { S.ready = true; S.phase = 'home'; render(); }
    if (t - IN.t > 3) IN.phase = 'done';
  }
}
function introCap(text) {
  const el = $('#icap'); if (!el) return;
  el.innerHTML = text ? `<p class="lab ts" style="color:var(--cream);opacity:.75">${text}</p>` : '';
}
function skipIntro() {
  if (IN.phase === 'done') return;
  IN.phase = 'done';
  if (G.v) { G.v.load = 1; G.cur.ring = 0; G.tg.mess = 0; G.cur.mess = 0; G.v.wipeOn = 0; G.v.wipeX = 9; G.form = ''; setFormation('table', 1.2); aim('home'); }
  $('#title').classList.add('on');
  S.ready = true; S.phase = 'home'; render();
}

/* ---------------- run: polling and the stage driver ---------------- */
let RUN = null;
function stopRun() { if (RUN) { clearInterval(RUN.poll); RUN.active = false; } }

async function poll() {
  if (!RUN || !RUN.active) return;
  try {
    const job = await api.getJob(RUN.jobId);
    if (!RUN || !RUN.active) return;
    S.job = job; RUN.status = job.status;
    if (S.fileInfo && !S.fileInfo.rows && job.counts && job.counts.rows) S.fileInfo.rows = job.counts.rows;
    if (job.status === 'failed') { failRun(job.error || 'The job failed on the server. Try again, or try a smaller file.'); }
    runUpdate();
  } catch (e) {
    if (e.status === 401) { S.needCode = true; S.user = null; failRun(e.message); }
    else if (e.status === 404 || e.status === 503) failRun(e.message);
    /* other errors: keep polling, the next request may succeed */
  }
}
function failRun(msg) { stopRun(); S.runError = msg; S.running = false; runCaption(); if (GAME) GAME.finish('failed', msg); notify('ContextGuard: the run stopped', msg); }

/* tell the person when a long job ends while they are in another tab */
function notify(title, body) {
  if (!document.hidden) return;
  document.title = `${title.includes('stopped') ? 'Stopped' : 'Done'} · ContextGuard`;
  try { if ('Notification' in window && Notification.permission === 'granted') new Notification(title, { body, icon: '/favicon.svg' }); } catch (e) { /* not supported */ }
}
document.addEventListener('visibilitychange', () => { if (!document.hidden) document.title = 'ContextGuard'; });

/* the waiting game: a portal on the run screen for jobs that will take more than a minute.
   Stepping in pauses nothing on the server; the game shows the job's progress and says when the table is ready. */
let GAME = null;
function gameStatus() {
  const j = S.job || {}, st = STAGES[Math.min(S.runStage, STAGES.length - 1)];
  if (S.runError) return { failed: true, msg: S.runError, pct: 0, text: 'The run stopped' };
  if (S.runDone) return { done: true, pct: 1, text: 'Your table is ready' };
  const pct = Math.min(1, j.progress || 0);
  return { pct, text: `Your table · ${st ? st.name : ''} · ${Math.round(pct * 100)}%${j.eta_seconds != null ? ` · ${V.fmtDur(j.eta_seconds)} left` : ''}` };
}
function openGame(btn) {
  if (!GAME) GAME = createGame({ status: gameStatus, reduced: REDUCED, onResults: () => { if (S.jobId) go('results'); } });
  const r = btn ? btn.querySelector('.p-orb').getBoundingClientRect() : null;
  if (btn) btn.classList.add('go');
  setTimeout(() => { if (btn) btn.classList.remove('go'); }, 1400);
  GAME.enter(r ? r.left + r.width / 2 : undefined, r ? r.top + r.height / 2 : undefined);
}
function closeGame() { if (GAME) { GAME.destroy(); GAME = null; } }
/* the portal appears once a run is estimated at over a minute and stays for the rest of the run */
function gameButton() {
  const host = $('#gamehost'); if (!host) return;
  const long = S.job && S.job.eta_seconds != null && S.job.eta_seconds > 60;
  if (long && RUN) RUN.wasLong = true;
  const show = RUN && RUN.wasLong && !S.runError; /* after the table is ready the game can still be finished */
  if (show && !host.firstElementChild) host.innerHTML = V.portal();
  else if (!show && host.firstElementChild && !(GAME && GAME.isOpen())) host.innerHTML = '';
}

function runStep(t) {
  if (!RUN || !RUN.active) return;
  /* a stage's time is real time between drawn frames, but a gap of more than 1 s (the window was hidden or behind
     another app, so nothing was drawn) counts as 1 s: a stage never ends unseen, you always get its whole animation,
     at least st.ms long; a slow machine drawing few frames still runs at real speed */
  const gap = RUN.lastT == null ? 0 : Math.min(1, Math.max(0, t - RUN.lastT));
  RUN.lastT = t;
  RUN.el = (RUN.el || 0) + gap * 1000;
  const m = S.job && S.job.model;
  let maxStage = MAX_STAGE[RUN.status] ?? 0;
  /* the model stage starts when the model starts answering, not while the job waits for approval or the GPU */
  if (RUN.status === 'model' && m && m.phase && m.phase !== 'answering') maxStage = 2;
  if (RUN.vs < STAGES.length) {
    const st = STAGES[RUN.vs], el = RUN.el;
    const minDone = el >= st.ms || RUN.skip;
    if (minDone && RUN.vs + 1 <= maxStage) { enterStage(RUN.vs + 1, t); return; }
    let f = Math.min(1, el / st.ms);
    /* the stage bar only moves forward: real progress in the model stage, otherwise it eases towards the end and
       waits there for the server (it never fills and starts again) */
    let bar = el < st.ms ? 0.92 * el / st.ms : 0.92 + 0.07 * (1 - Math.exp(-(el - st.ms) / 8000));
    if (st.id === 'model' && m && m.total && (!m.phase || m.phase === 'answering')) bar = Math.max(0.02, Math.min(1, m.done / m.total));
    /* waiting on the server: scanning and thinking keep going, the rest hold their last frame */
    if (el >= st.ms && (st.id === 'detect' || st.id === 'model')) f = (el % st.ms) / st.ms;
    S.runF = bar; stageFx(RUN.vs, f);
    if (t - (RUN.last || 0) > 0.12) { RUN.last = t; segUpdate(); }
  }
}
function enterStage(idx, t) {
  RUN.vs = idx; RUN.vsT0 = t; RUN.el = 0; S.runStage = idx; S.runF = 0; /* the new stage's bar starts empty, not at the last stage's value */
  aim(idx < STAGES.length ? STAGES[idx].id : 'done');
  if (idx >= STAGES.length) { finishRun(); return; }
  stageFx(idx, 0); runCaption(); segUpdate();
}
async function finishRun() {
  stopRun(); finalFx(); shine();
  S.runDone = true; S.running = false; S.ranOnce = true;
  try { S.summary = await api.getSummary(S.jobId); } catch (e) { /* the results screen retries */ }
  runCaption(); runUpdate();
  if (GAME) GAME.finish('done');
  notify('ContextGuard: your table is ready', `${S.fileInfo ? S.fileInfo.name : 'The table'} has finished. Open the tab to review the repairs.`);
}

function runCaption() {
  const parts = V.runCaption(S);
  const head = $('#runhead'), fx = $('#fx'), btn = $('#runbtn');
  if (head) head.innerHTML = parts.err || parts.head;
  if (fx) fx.innerHTML = parts.err ? '' : parts.fx;
  if (btn) btn.innerHTML = parts.btn;
}
function runUpdate() {
  const c = $('#counts'); if (c) c.innerHTML = V.runCounts(S);
  const p = $('#pct'); if (p) p.textContent = `${Math.round(Math.min(1, (S.job && S.job.progress) || (S.runDone ? 1 : 0)) * 100)}%`;
  const eta = $('#eta');
  if (eta) {
    const j = S.job || {};
    const m = j.model;
    const live = m && m.phase ? (m.phase === 'answering' ? `model: ${m.done} of ${m.total} cells · ` : `model: ${m.phase} · `) : '';
    eta.textContent = S.runDone || S.runError || j.eta_seconds == null ? '' : `${live}${V.fmtDur(j.eta_seconds)} left${j.queue_position ? ` · ${j.queue_position} ${j.queue_position === 1 ? 'job' : 'jobs'} ahead` : ''}`;
  }
  gameButton();
  segUpdate();
}
function segUpdate() {
  const idx = S.runDone ? STAGES.length : S.runStage, ss = (S.job && S.job.stage_seconds) || (S.summary && S.summary.stage_seconds) || {};
  document.querySelectorAll('#segs .seg').forEach((el, i) => {
    el.className = 'seg ' + (i < idx ? 'past' : i === idx ? 'on' : '');
    el.querySelector('i').style.transform = `scaleX(${i < idx ? 1 : i === idx ? S.runF : 0})`;
    el.querySelector('.t').textContent = i < idx && ss[STAGES[i].id] != null ? `${ss[STAGES[i].id].toFixed(1)} s` : '';
  });
}

async function start() {
  if (!S.file || S.starting) return;
  S.starting = true; S.fileError = ''; if (S.phase === 'upload') render();
  let res;
  try { res = await api.createJob({ file: S.file, rulesFile: S.rulesFile, mode: S.mode, tableName: S.fileInfo.name.replace(/\.[A-Za-z0-9]+$/, '') }); }
  catch (e) {
    S.starting = false;
    if (e.status === 401) { S.needCode = true; S.user = null; S.codeError = e.message; } else S.fileError = e.message;
    if (S.phase !== 'upload') go('upload'); else render();
    return;
  }
  S.starting = false;
  stopRun(); closeGame();
  Object.assign(S, { jobId: res.job_id, job: null, summary: null, cells: [], cellsTotal: 0, cellsPage: 1, runStage: 0, runF: 0, runDone: false, runError: '', running: true, filter: 'all', tabLoading: false, sel: null, about: false, phase: 'run' });
  resetFx(); if (G.v) G.v.rowIn = -0.05;
  setFormation('table', 1.6); ripple();
  RUN = { active: true, jobId: res.job_id, status: 'queued', vs: 0, vsT0: now(), skip: false, last: 0, poll: setInterval(poll, POLL_MS) };
  aim('read');
  setHash(res.job_id);
  render(); scrollTo({ top: 0 });
  poll();
  /* long table: ask once whether to send a notification when it is done (this click is the user's gesture) */
  if (S.fileInfo && S.fileInfo.rows * S.fileInfo.cols > 2000 && 'Notification' in window && Notification.permission === 'default') {
    try { Notification.requestPermission(); } catch (e) { /* not supported */ }
  }
  if (!hasGL()) { /* no WebGL: no animation to wait for */ RUN.skip = true; }
}

/* ---------------- leave and come back: job links, My jobs, sign in ---------------- */
function setHash(id) {
  const h = id ? `#/job/${id}` : ' ';
  try { history.replaceState(null, '', id ? h : location.pathname + location.search); } catch (e) { /* ignore */ }
}
async function openJob(id) {
  let job;
  try { job = await api.getJob(id); }
  catch (e) {
    if (e.status === 401) { S.needCode = true; S.pendingJob = id; go('upload'); return; }
    toast(e.message, true); setHash(null); return;
  }
  stopRun(); closeGame();
  Object.assign(S, { jobId: id, job, summary: null, cells: [], cellsTotal: 0, cellsPage: 1, runError: '', filter: 'all', tabLoading: false, sel: null, mode: job.mode || S.mode,
    fileInfo: S.fileInfo && S.jobId === id ? S.fileInfo : { name: job.file_name || 'table.csv', rows: (job.counts && job.counts.rows) || 0, cols: 0, header: [], preview: [] } });
  setHash(id);
  if (job.status === 'done') { S.ranOnce = true; go('results'); return; }
  if (job.status === 'failed') { S.runError = job.error || 'The job failed on the server.'; }
  const vs = Math.max(0, MAX_STAGE[job.status] ?? 0);
  Object.assign(S, { phase: 'run', runStage: vs, runF: 0, runDone: false, running: job.status !== 'failed' });
  resetFx(); setFormation('table', 1.6);
  for (let i = 0; i < vs; i++) stageFx(i, 1);
  RUN = { active: job.status !== 'failed', jobId: id, status: job.status, vs, vsT0: now(), skip: false, last: 0, poll: job.status !== 'failed' ? setInterval(poll, POLL_MS) : null };
  aim(STAGES[vs] ? STAGES[vs].id : 'done');
  render(); scrollTo({ top: 0 });
}
async function loadJobs() {
  S.jobsError = '';
  try { S.jobs = await api.listJobs(); }
  catch (e) { if (e.status === 401) { S.needCode = true; S.user = null; go('upload'); return; } S.jobsError = e.message; S.jobs = S.jobs || []; }
  if (S.phase === 'jobs') render();
}
async function checkMe() {
  try { const who = await api.me(); S.user = who.name; S.needCode = false; }
  catch (e) {
    /* 401: a code is needed. Any other failure (the service is off, no connection, a proxy page instead of JSON) must not
       look like being signed in, so the sign-in screen shows with the reason and the demo button stays available */
    if (!IS_MOCK) { S.needCode = true; S.user = null; if (e.status !== 401) S.codeError = e.status ? e.message : 'Could not reach the cleaning service right now. Check your connection, then reload the page. You can still try the demo below.'; }
  }
}
async function signIn(code) {
  S.signingIn = true; S.codeError = ''; render();
  api.setCode(code.trim());
  try {
    const who = await api.me();
    S.user = who.name; S.needCode = false;
    toast(`Signed in as ${who.name}.`);
  } catch (e) {
    api.setCode(''); S.codeError = e.status === 401 ? e.message : `Could not check the code: ${e.message}`;
  }
  S.signingIn = false; render();
  if (S.user && S.pendingJob) { const id = S.pendingJob; S.pendingJob = null; openJob(id); }
}
function route() {
  const m = location.hash.match(/^#\/job\/([a-z0-9-]{4,40})$/i);
  if (m && S.ready && m[1] !== S.jobId) openJob(m[1]);
}
addEventListener('hashchange', route);

/* ---------------- results ---------------- */
async function loadResults() {
  S.resultsError = '';
  try {
    if (!S.summary) S.summary = await api.getSummary(S.jobId);
    const page = await api.getCells(S.jobId, { state: tabState(), page: 1, pageSize: 50 });
    S.cells = page.cells; S.cellsTotal = page.total; S.cellsPage = 1;
    if (!S.cells.some((c) => V.cellKey(c) === S.sel)) S.sel = S.cells[0] ? V.cellKey(S.cells[0]) : null;
  } catch (e) { S.resultsError = e.message; }
  if (S.phase === 'results') { render(); }
}
/* each tab asks the server for its own cells, so "Load more" counts only the cells of that tab */
const tabState = () => (S.filter === 'all' ? '' : S.filter);
async function showTab(f) {
  S.filter = f; S.cells = []; S.cellsTotal = 0; S.tabLoading = true; resultsParts();
  const want = f;
  try {
    const page = await api.getCells(S.jobId, { state: tabState(), page: 1, pageSize: 50 });
    if (S.filter !== want) return;   // another tab was picked meanwhile
    S.cells = page.cells; S.cellsTotal = page.total; S.cellsPage = 1;
    if (!S.cells.some((c) => V.cellKey(c) === S.sel)) S.sel = S.cells[0] ? V.cellKey(S.cells[0]) : null;
  } catch (e) { toast(e.message, true); }
  if (S.filter === want) { S.tabLoading = false; resultsParts(); }
}
async function loadMore() {
  try {
    const page = await api.getCells(S.jobId, { state: tabState(), page: S.cellsPage + 1, pageSize: 50 });
    S.cells = S.cells.concat(page.cells); S.cellsTotal = page.total; S.cellsPage += 1; resultsParts();
  } catch (e) { toast(e.message, true); }
}
function resultsParts() {
  const p = V.resultsParts(S);
  $('#tabs').innerHTML = p.tabs; $('#rows').innerHTML = p.rows; $('#detail').innerHTML = p.detail;
  $('#decsum').textContent = p.decsum; $('#dls').innerHTML = p.dls; $('#accver').disabled = p.noVerified;
}
/* the table checks failed in automatic mode, so the repairs waited: apply every repair that passed the gate, on the
   server's whole list (not only the cells loaded on screen) */
async function applyGate(button) {
  button.disabled = true;
  try {
    const pending = [];
    for (const state of ['verified', 'not_verified']) {
      for (let page = 1; ; page++) {
        const result = await api.getCells(S.jobId, { state, page, pageSize: 500 });
        for (const cell of result.cells) {
          if ((cell.decision || 'pending') === 'pending') pending.push({ row: cell.row, column: cell.column, decision: 'accepted' });
        }
        if (page * 500 >= result.total) break;
      }
    }
    for (let i = 0; i < pending.length; i += 500) await api.postDecisions(S.jobId, pending.slice(i, i + 500));
    S.cells.forEach((c) => {
      if (c.state !== 'needs_review' && (c.decision || 'pending') === 'pending') c.decision = 'accepted';
    });
    resultsParts();
    const note = $('#holdnote');
    if (note) note.innerHTML = `<p class="small">${pending.length} repairs that passed the gate were applied.</p>`;
    toast(`${pending.length} repairs applied.`);
  } catch (e) { button.disabled = false; toast(e.message, true); }
}

async function decide(list) {
  const before = S.cells.map((c) => ({ ...c }));
  list.forEach(({ key, decision, value }) => {
    const c = S.cells.find((x) => V.cellKey(x) === key);
    if (!c) return;
    c.decision = decision;
    if (value != null) c.user_value = value; else if (decision !== 'accepted') delete c.user_value;
  });
  resultsParts();
  try {
    await api.postDecisions(S.jobId, list.map(({ key, decision, value }) => {
      const c = S.cells.find((x) => V.cellKey(x) === key);
      return { row: c.row, column: c.column, decision, ...(value != null ? { value } : {}) };
    }));
    return true;
  } catch (e) { S.cells = before; resultsParts(); toast(e.message, true); return false; }
}
async function downloadFile(kind) {
  try {
    const { blob, filename } = await api.download(S.jobId, kind);
    const url = URL.createObjectURL(blob), a = document.createElement('a');
    a.href = url; a.download = filename; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
    toast(`${filename} downloaded.`);
  } catch (e) { toast(e.message, true); }
}

/* ---------------- files ---------------- */
async function takeFile(file, keepRules) {
  if (!keepRules && !DEMO_RULES[file.name]) S.rulesFile = null;
  S.loadingFile = true; S.fileError = ''; S.fileInfo = null; S.file = null; render();
  try {
    const [info] = await Promise.all([readCsv(file, MAX_UPLOAD_MB), new Promise((r) => setTimeout(r, REDUCED ? 0 : 700))]);
    S.file = file; S.fileInfo = info; S.loadingFile = false;
    setFormation('table', 2.4); aim('loaded'); demoFx(); ripple();
  } catch (e) { S.loadingFile = false; S.fileError = e.message; }
  render();
}
async function takeDemo(name) {
  try {
    const r = await fetch(`/demo/${encodeURIComponent(name)}`);
    if (!r.ok) throw new Error(`The demo table ${name} could not be loaded.`);
    const blob = await r.blob();
    const rulesName = DEMO_RULES[name];
    if (rulesName) {
      const rr = await fetch(`/demo/${encodeURIComponent(rulesName)}`);
      if (rr.ok) S.rulesFile = new File([await rr.blob()], rulesName, { type: 'application/yaml' });
    }
    await takeFile(new File([blob], name, { type: 'text/csv' }));
  } catch (e) { S.fileError = e.message; render(); }
}
/* "Try the demo" on the access-code screen: switch this tab to the stored demo results, load the Beers demo table
   with its rule file and start a run in safe mode, so nothing is applied until the visitor accepts it */
async function tryDemo() {
  useDemo();
  Object.assign(S, { needCode: false, codeError: '', user: 'demo', canLeaveDemo: CAN_LEAVE_DEMO, mode: 'review', pendingJob: null });
  setBody(); modeFx('review');
  go('upload');
  await takeDemo('beers_demo.csv');
  if (S.file && !S.fileError) { await new Promise((r) => setTimeout(r, REDUCED ? 0 : 1400)); if (S.phase === 'upload' && S.file) start(); }
}

/* ---------------- screens ---------------- */
function setBody() {
  const ph = S.phase;
  document.body.className = 'm-' + (ph === 'home' || ph === 'intro' ? 'review' : S.mode)
    + (ph === 'home' && S.ready && !S.about ? ' homecur' : '')
    + (ph === 'upload' && S.fileInfo && !S.loadingFile ? ' sides' : '')
    + (ph === 'intro' || (ph === 'upload' && !S.fileInfo) ? ' noscrim' : '')
    + (ph === 'upload' && S.needCode ? ' signing' : '')
    + (S.menu ? ' menuopen' : '');
  $('#title').classList.toggle('on', (ph === 'home' && !S.about) || (ph === 'intro' && IN.phase === 'land'));
}
function render() {
  setBody();
  const app = $('#app'), ph = S.phase;
  if (ph === 'intro') app.innerHTML = V.vIntro();
  else if (ph === 'home') app.innerHTML = V.vHome(S, IS_MOCK);
  else if (ph === 'upload') app.innerHTML = V.vUpload(S, IS_MOCK, MAX_UPLOAD_MB);
  else if (ph === 'run') { app.innerHTML = V.vRun(S); runCaption(); runUpdate(); }
  else if (ph === 'results') { app.innerHTML = V.vResults(S, IS_MOCK); if (S.summary && !S.resultsError) resultsParts(); }
  else if (ph === 'jobs') app.innerHTML = V.vJobs(S, IS_MOCK);
}
function toast(msg, bad) {
  const old = $('.toast'); if (old) old.remove();
  const d = document.createElement('div'); d.className = 'toast frame'; d.setAttribute('role', bad ? 'alert' : 'status');
  d.innerHTML = `<span class="dot ${bad ? 'd-or' : 'd-sa'}"></span><span class="small" style="color:var(--text)">${V.esc(msg)}</span>`;
  document.body.appendChild(d); setTimeout(() => d.remove(), 4200);
}

function go(ph) {
  if (ph !== 'run') { stopRun(); closeGame(); }
  if (ph === 'home' || ph === 'upload' || ph === 'jobs') setHash(null);
  if (ph === 'jobs') { resetFx(); setFormation('table', 1.6); aim('results'); S.jobs = null; loadJobs(); }
  if (ph === 'home') { resetFx(); setFormation('table', 2.2); aim('home'); }
  if (ph === 'upload') { resetFx(); if (S.fileInfo) { setFormation('table', 2.2); aim('loaded'); demoFx(); } else { setFormation('portal', 2.2); aim('portal'); } }
  if (ph === 'results') { finalFx(); setFormation('table', 1.6); aim('results'); S.runDone = true; S.running = false; S.ranOnce = true; }
  S.phase = ph; S.about = false; render(); scrollTo({ top: 0, behavior: 'smooth' });
  if (ph === 'results') setHash(S.jobId);
  if (ph === 'results' && (!S.summary || !S.cells.length)) loadResults();
}

/* ---------------- events ---------------- */
document.addEventListener('click', (e) => {
  const a = e.target.closest('[data-act]'); if (!a || a.disabled) return;
  const act = a.dataset.act;
  if (act === 'menu') { S.menu = !S.menu; render(); return; }
  if (S.menu) { S.menu = false; if (!['home', 'upload', 'results', 'jobs', 'about', 'signout'].includes(act)) render(); }
  if (act === 'home') go('home');
  else if (act === 'upload') go('upload');
  else if (act === 'results') { if (S.jobId) go('results'); }
  else if (act === 'jobs') go('jobs');
  else if (act === 'openjob') openJob(a.dataset.id);
  else if (act === 'game') openGame(a);
  else if (act === 'signout') { api.setCode(''); S.user = null; S.needCode = true; toast('Signed out.'); go('upload'); }
  else if (act === 'about') { S.about = true; render(); }
  else if (act === 'closeabout') { S.about = false; render(); }
  else if (act === 'skipintro') skipIntro();
  else if (act === 'pick') $('#pick-csv').click();
  else if (act === 'demo') takeDemo(a.dataset.file);
  else if (act === 'trydemo') tryDemo();
  else if (act === 'exitdemo') { leaveDemo(); location.hash = ''; location.reload(); }
  else if (act === 'pickrules') $('#pick-rules').click();
  else if (act === 'norules') { S.rulesFile = null; render(); }
  else if (act === 'remove') { S.file = null; S.fileInfo = null; S.rulesFile = null; resetFx(); setFormation('portal', 2); aim('portal'); render(); }
  else if (act === 'mode') {
    const m = a.dataset.mode; if (m === S.mode) return;
    S.mode = m; setBody(); modeFx(m);
    document.querySelectorAll('.opt').forEach((o) => { const on = o.dataset.mode === m; o.classList.toggle('on', on); o.setAttribute('aria-pressed', on); });
    $('#modehead').innerHTML = V.modeHead(S); $('#mwarn').textContent = V.modeWarn(S);
    const rn = $('#rulesnote'); if (rn) rn.innerHTML = V.rulesNote(S);
    const tag = $('#modetag'); if (tag) tag.innerHTML = `<span class="dot d-ac"></span>${MODES[m].short}`;
  }
  else if (act === 'start') start();
  else if (act === 'skiprun') { if (RUN) { RUN.skip = true; api.skip(RUN.jobId); poll(); } }
  else if (act === 'filter') { if (a.dataset.f !== S.filter) showTab(a.dataset.f); }
  else if (act === 'sel') { if (e.target.closest('[data-act="dec"]')) return; S.sel = a.dataset.k; resultsParts(); }
  else if (act === 'dec') { e.stopPropagation(); decide([{ key: a.dataset.k, decision: a.dataset.v }]); }
  else if (act === 'accver') { decide(S.cells.filter((c) => c.state === 'verified' && (c.decision || 'pending') === 'pending').map((c) => ({ key: V.cellKey(c), decision: 'accepted' }))); toast('All verified repairs accepted.'); }
  else if (act === 'applygate') applyGate(a);
  else if (act === 'more') loadMore();
  else if (act === 'dl') downloadFile(a.dataset.f);
});
document.addEventListener('keydown', (e) => {
  if ((e.key === 'Enter' || e.key === ' ') && e.target.matches && e.target.matches('.row[data-act="sel"]')) { e.preventDefault(); e.target.click(); }
  if (e.key === 'Escape' && S.about) { S.about = false; render(); }
});
document.addEventListener('submit', (e) => {
  if (e.target.matches('[data-form="signin"]')) { e.preventDefault(); const v = e.target.elements.code.value; if (v.trim()) signIn(v); }
  /* the user's own fix for a flagged cell: saved as an accepted decision with their value */
  if (e.target.matches('[data-form="own"]')) {
    e.preventDefault();
    const v = e.target.elements.own.value;
    if (!v.trim()) { toast('Type the value this cell should have.', true); return; }
    decide([{ key: e.target.dataset.k, decision: 'accepted', value: v.trim() }]).then((ok) => ok && toast('Your value is saved. It goes into the cleaned CSV.'));
  }
});
$('#pick-csv').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) takeFile(f); });
$('#pick-rules').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) { S.rulesFile = f; render(); } });
/* drag a CSV anywhere onto the upload screen */
addEventListener('dragover', (e) => { if (S.phase === 'upload' && !S.fileInfo) { e.preventDefault(); document.body.classList.add('dz-active'); } });
addEventListener('dragleave', (e) => { if (!e.relatedTarget) document.body.classList.remove('dz-active'); });
addEventListener('drop', (e) => { document.body.classList.remove('dz-active'); if (S.phase === 'upload' && !S.fileInfo) { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) takeFile(f); } });

/* ---------------- boot ---------------- */
render();
if (IS_MOCK && CAN_LEAVE_DEMO) Object.assign(S, { canLeaveDemo: true, user: 'demo' }); /* the tab chose the demo earlier */
checkMe().then(() => { if (/^#\/job\//.test(location.hash)) { skipIntro(); route(); } });
onFrame((t) => { if (IN.phase !== 'done') introStep(t); runStep(t); });
const ok = initGL($('#gl'));
const fontsReady = document.fonts && document.fonts.load ? Promise.all([document.fonts.load('300 380px "Geist"'), document.fonts.ready]).catch(() => {}) : Promise.resolve();
fontsReady.then(() => { if (ok) prepareWord(); placeTitle(); IN.fontsOk = true; });
setTimeout(() => { IN.fontsOk = true; }, 3000);
if (!ok) { IN.phase = 'done'; S.ready = true; S.phase = 'home'; placeTitle(); $('#title').classList.add('on'); render(); }
