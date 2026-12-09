/* The functions of client.js on stored results, used when VITE_API_URL is empty (no job API).

   The three demo tables in public/demo/ each come with a <name>.results.json: what the final pipeline found when it ran
   on that table (scripts/build_demo_results.py). A "run" here replays those results with the stage timings of the
   animation, so the whole app can be shown without a server. Only the demo tables can be run this way; the time per
   stage is the animation's, not a measurement. */

/* ms each backend status lasts in the replay, matched to the stage animations */
const PHASES = [['queued', 2600], ['detecting', 7600], ['model', 5200], ['gate', 7000]];
/* the guided demo ("Try the demo" without an access code) runs at about the pace of a real job, roughly two minutes,
   so the model stage, the live counts and the waiting game can all be seen */
const GUIDED = [['queued', 4000], ['detecting', 18000], ['model', 80000], ['gate', 12000]];
const sum = (phases) => phases.reduce((total, phase) => total + phase[1], 0);
let guided = false;
export function setGuided(on) { guided = !!on; }
const phasesOf = (job) => (job.guided ? GUIDED : PHASES);
const totalOf = (job) => sum(phasesOf(job));

const jobs = new Map();
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/* demo runs and their accept/reject choices survive a page refresh: they are kept in this browser (localStorage) */
const STORE = 'contextguard.demo-runs';
const KEEP = ['id', 't0', 'guided', 'mode', 'rules', 'rulesName', 'file', 'table', 'decisions', 'values', 'skipped'];
function save() {
  try {
    const list = [...jobs.values()].slice(-20).map((job) => Object.fromEntries(KEEP.map((k) => [k, job[k]])));
    localStorage.setItem(STORE, JSON.stringify(list));
  } catch (e) { /* private mode or full storage: runs stay for this page only */ }
}
async function restore() {
  let list = [];
  try { list = JSON.parse(localStorage.getItem(STORE) || '[]'); } catch (e) { return; }
  for (const saved of Array.isArray(list) ? list : []) {
    if (!saved || typeof saved.id !== 'string' || typeof saved.file !== 'string') continue;
    const stored = await loadStored(saved.file);
    if (!stored) continue;
    let text = '';
    try { text = await (await fetch(`/demo/${encodeURIComponent(saved.file)}`)).text(); } catch (e) { /* no table text */ }
    jobs.set(saved.id, { ...saved, decisions: saved.decisions || {}, values: saved.values || {}, stored, text });
  }
}
const restoring = restore();

function fail(message, status) {
  const error = new Error(message);
  error.status = status;
  return error;
}
async function findJob(id) {
  await restoring;
  const job = jobs.get(id);
  if (!job) throw fail('This job no longer exists. Upload the table again.', 404);
  return job;
}

/* a CSV text as a list of rows; handles quoted cells with commas, quotes and line breaks */
function parseCsv(text) {
  const rows = [];
  let row = [];
  let cell = '';
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++; }
      else if (ch === '"') quoted = false;
      else cell += ch;
    } else if (ch === '"') {
      quoted = true;
    } else if (ch === ',') {
      row.push(cell);
      cell = '';
    } else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++;
      row.push(cell);
      rows.push(row);
      row = [];
      cell = '';
    } else {
      cell += ch;
    }
  }
  if (cell !== '' || row.length) { row.push(cell); rows.push(row); }
  return rows;
}
function toCsv(rows) {
  const lines = [];
  for (const row of rows) {
    const cells = [];
    for (const value of row) {
      const text = String(value);
      cells.push(/[",\n\r]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text);
    }
    lines.push(cells.join(','));
  }
  return lines.join('\n') + '\n';
}

async function loadStored(fileName) {
  const stem = fileName.replace(/\.csv$/i, '');
  try {
    const response = await fetch(`/demo/${encodeURIComponent(stem)}.results.json`);
    if (!response.ok) return null;
    const type = response.headers.get('content-type') || '';
    if (!type.includes('json')) return null; /* a dev server answers unknown files with the home page */
    return await response.json();
  } catch (e) {
    return null;
  }
}

function statusOf(job) {
  const phases = phasesOf(job);
  if (job.skipped) return { status: 'done', frac: 1, idx: phases.length };
  let t = Date.now() - job.t0;
  for (let i = 0; i < phases.length; i++) {
    if (t < phases[i][1]) return { status: phases[i][0], frac: t / phases[i][1], idx: i };
    t -= phases[i][1];
  }
  return { status: 'done', frac: 1, idx: phases.length };
}

export async function createJob({ file, rulesFile, mode, tableName }) {
  await restoring;
  await wait(350);
  const stored = await loadStored(file.name);
  if (!stored) {
    throw fail('No job API is connected, so only the demo tables can run. Pick one of the demo tables, or start the job API to clean your own file.', 400);
  }
  const id = 'demo-' + Math.random().toString(36).slice(2, 8);
  const isGuided = guided;
  const text = await file.text();
  jobs.set(id, {
    id, t0: Date.now(), guided: isGuided, mode, rules: !!rulesFile && !!stored.rules_file, rulesName: rulesFile ? rulesFile.name : null,
    file: file.name, table: tableName || file.name, decisions: {}, values: {}, stored, text
  });
  save();
  return { job_id: id };
}

/* the model stage's side panel and the gate gauges show one real cell each */
function examplesOf(stored) {
  const cells = stored.cells;
  const proposed = cells.filter((c) => c.state !== 'needs_review' && c.new_value !== '');
  const held = cells.filter((c) => c.state === 'needs_review');
  const pick = proposed[0] || cells[0];
  if (!pick) return {};
  const others = Object.entries(pick.row_values).filter(([name]) => name !== pick.column).slice(0, 2).map(([, value]) => value);
  const inColumn = cells.filter((c) => c.column === pick.column).length;
  const gate = [{ cell: `row ${pick.row} · ${pick.column}`, p_error: pick.p_error, p_repair_min: pick.p_repair_min ?? 0, proposed: pick.state !== 'needs_review' }];
  if (held[0]) gate.push({ cell: `row ${held[0].row} · ${held[0].column}`, p_error: held[0].p_error, p_repair_min: held[0].p_repair_min ?? 0, proposed: false });
  return {
    model: {
      cell: `row ${pick.row} · ${pick.column} · "${pick.old_value}"`,
      column: `${inColumn} flagged cells in this column`,
      same_row: others.join(' · '),
      is_error: `yes · p_error ${pick.p_error.toFixed(2)}`,
      repair: pick.new_value === '' ? 'none' : `"${pick.new_value}"`,
      weakest: pick.p_repair_min == null ? '–' : pick.p_repair_min.toFixed(2)
    },
    gate
  };
}

export async function getJob(id) {
  const job = await findJob(id);
  const s = statusOf(job);
  const TOTAL_MS = totalOf(job);
  const elapsed = job.skipped ? TOTAL_MS : Math.min(TOTAL_MS, Date.now() - job.t0);
  const f = (i) => (s.idx > i ? 1 : s.idx === i ? s.frac : 0);
  const T = job.stored.counts;
  const verified = job.rules ? T.verified : 0;
  const done = s.status === 'done';
  return {
    job_id: id, status: s.status, mode: job.mode, progress: elapsed / TOTAL_MS, file_name: job.file, created: job.t0 / 1000,
    queue_position: done ? null : 0, eta_seconds: done ? null : Math.round((TOTAL_MS - elapsed) / 1000),
    counts: {
      rows: Math.round(job.stored.rows * f(0)),
      cells_checked: Math.round(T.cells_checked * Math.min(1, f(1) * 1.6)),
      candidates: Math.round(T.candidates * Math.min(1, f(1) * 1.6)),
      flagged: Math.round(T.flagged * f(2)),
      proposed: Math.round(T.proposed * f(3)),
      held: Math.round(T.held * f(3)),
      verified: Math.round(verified * (done ? 1 : Math.max(0, f(3) - 0.5) * 2))
    },
    /* the guided demo shows the model answering cell by cell, like a real job */
    ...(job.guided && s.status === 'model' ? { model: { phase: 'answering', done: Math.round(T.candidates * s.frac), total: T.candidates } } : {}),
    stage_seconds: done && job.stored.model_seconds ? { model: job.stored.model_seconds } : {},
    warnings: [],
    examples: examplesOf(job.stored),
    stored: true
  };
}

function defaultDecision(job, state) {
  if (state === 'needs_review') return 'pending';
  if (job.mode === 'automatic') return 'applied';
  if (job.mode === 'verified' && state === 'verified') return 'applied';
  return 'pending';
}
function cellsOf(job) {
  const out = [];
  for (const cell of job.stored.cells) {
    /* without the rule file attached nothing can be verified */
    const state = cell.state === 'verified' && !job.rules ? 'not_verified' : cell.state;
    const key = `${cell.row}:${cell.column}`;
    const own = (job.values || {})[key];
    out.push({ ...cell, state, decision: job.decisions[key] || defaultDecision(job, state), ...(own != null ? { user_value: own } : {}) });
  }
  return out;
}

export async function getCells(id, { state = '', page = 1, pageSize = 50 } = {}) {
  await wait(250);
  const job = await findJob(id);
  const all = cellsOf(job).filter((c) => !state || c.state === state);
  return { cells: all.slice((page - 1) * pageSize, page * pageSize), total: all.length, total_flagged: job.stored.counts.flagged, page, page_size: pageSize };
}

export async function postDecisions(id, decisions) {
  await wait(120);
  const job = await findJob(id);
  if (statusOf(job).status !== 'done') throw fail('The job has not finished yet.', 409);
  job.values = job.values || {};
  for (const d of decisions) {
    if (d.value != null && d.decision !== 'accepted') throw fail('Your own value can only come with an accepted decision.', 400);
    const key = `${d.row}:${d.column}`;
    job.decisions[key] = d.decision;
    if (d.value != null) job.values[key] = String(d.value);
    else if (d.decision !== 'accepted') delete job.values[key];
  }
  save();
  return { saved: decisions.length };
}

export async function getSummary(id) {
  await wait(300);
  const job = await findJob(id);
  const T = job.stored.counts;
  const verified = job.rules ? T.verified : 0;
  return {
    job_id: id, file_name: job.file, mode: job.mode, rules_file: job.rulesName,
    rows: job.stored.rows, columns: job.stored.columns.length, cells_checked: T.cells_checked, candidates: T.candidates, flagged: T.flagged,
    repaired: T.proposed, verified, not_verified: T.proposed - verified, needs_review: T.held,
    per_column: job.stored.per_column,
    stage_seconds: job.stored.model_seconds ? { model: job.stored.model_seconds } : {},
    demo: true
  };
}

/* what the cleaned table holds: the user's own fix, else the accepted or applied repair, else the old value */
const finalValue = (c) => (c.decision === 'accepted' || c.decision === 'applied' ? (c.user_value ?? c.new_value) : c.old_value);

export async function download(id, file) {
  const job = await findJob(id);
  const cells = cellsOf(job);
  const base = job.file.replace(/\.csv$/i, '');
  if (file === 'changes') {
    const header = ['row', 'column', 'old_value', 'new_value', 'user_value', 'final_value', 'state', 'p_error', 'p_repair_min', 'decision', 'evidence'];
    const body = cells.map((c) => [c.row, c.column, c.old_value, c.new_value, c.user_value ?? '', finalValue(c), c.state, c.p_error, c.p_repair_min ?? '', c.decision, c.evidence]);
    return { filename: `${base}_changes.csv`, blob: new Blob([toCsv([header, ...body])], { type: 'text/csv' }) };
  }
  if (file === 'review') {
    const header = ['row', 'column', 'old_value', 'proposed', 'state', 'evidence'];
    const body = cells.filter((c) => c.decision === 'pending').map((c) => [c.row, c.column, c.old_value, c.new_value, c.state, c.evidence]);
    return { filename: `${base}_review.csv`, blob: new Blob([toCsv([header, ...body])], { type: 'text/csv' }) };
  }
  /* the cleaned table: the uploaded file with the accepted and applied repairs written in */
  const rows = parseCsv(job.text);
  const header = rows[0];
  for (const c of cells) {
    if (c.decision !== 'accepted' && c.decision !== 'applied') continue;
    const column = header.indexOf(c.column);
    if (column >= 0 && rows[c.row + 1]) rows[c.row + 1][column] = finalValue(c);
  }
  return { filename: `${base}_cleaned.csv`, blob: new Blob([toCsv(rows)], { type: 'text/csv' }) };
}

export function skip(id) {
  const job = jobs.get(id);
  if (job) { job.skipped = true; save(); }
}

export const getCode = () => '';
export const setCode = () => {};
export async function me() { return { name: 'demo', open: true }; }
export async function listJobs() {
  await restoring;
  const out = [];
  for (const id of jobs.keys()) out.push(await getJob(id));
  return out.reverse();
}
