/* Client for the ContextGuard job API (see API.md). Every function returns parsed JSON or throws ApiError
   with a message that can be shown to the user as it is. */

let BASE = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '');
export function setBase(url) { BASE = (url || '').replace(/\/$/, ''); }
const KEY = 'contextguard.access';

/* the person's access code: kept only in this tab (sessionStorage, gone when the tab closes), never in the page's
   code or in any build setting; sent as X-Access-Code with every request over HTTPS */
try { localStorage.removeItem(KEY); } catch (e) { /* older versions kept it here */ }
export function getCode() { try { return sessionStorage.getItem(KEY) || ''; } catch (e) { return ''; } }
export function setCode(code) { try { if (code) sessionStorage.setItem(KEY, code); else sessionStorage.removeItem(KEY); } catch (e) { /* private mode */ } }

export class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

const DEFAULT_MSG = {
  400: 'The file was not accepted. Check that it is a CSV under the size limit and try again.',
  404: 'This job no longer exists on the server. Upload the table again.',
  409: 'The job has not finished yet. Wait for it to finish, then try again.',
  503: 'The model service is not available right now. Try again in a few minutes.'
};

async function req(path, opts = {}) {
  let r;
  const headers = { ...(opts.headers || {}) };
  const code = getCode();
  if (code) headers['X-Access-Code'] = code;
  headers['ngrok-skip-browser-warning'] = '1'; /* ngrok's free plan otherwise answers browsers with a warning page; other hosts ignore it */
  try { r = await fetch(BASE + path, { ...opts, headers }); }
  catch (e) { throw new ApiError(0, 'Could not reach the cleaning service. Check your connection and try again.'); }
  if (!r.ok) {
    let msg = '';
    try { msg = (await r.json()).error || ''; } catch (e) { /* not JSON */ }
    throw new ApiError(r.status, msg || DEFAULT_MSG[r.status] || `The cleaning service answered with an error (${r.status}).`);
  }
  return r;
}
const json = async (path, opts) => (await req(path, opts)).json();

/* GET /me: who the access code belongs to; 401 when a code is needed or wrong */
export const me = () => json('/me');

/* GET /jobs: the caller's jobs, newest first */
export const listJobs = async () => (await json('/jobs')).jobs;

/* POST /jobs: multipart with file, mode, optional table_name and optional rules */
export async function createJob({ file, rulesFile, mode, tableName }) {
  const fd = new FormData();
  fd.append('file', file, file.name);
  fd.append('mode', mode);
  if (tableName) fd.append('table_name', tableName);
  if (rulesFile) fd.append('rules', rulesFile, rulesFile.name);
  return json('/jobs', { method: 'POST', body: fd });
}

/* GET /jobs/{id}: status, progress, stage_seconds, warnings, mode, optional counts and examples */
export const getJob = (id) => json(`/jobs/${encodeURIComponent(id)}`);

/* GET /jobs/{id}/cells: one page of flagged cells */
export function getCells(id, { state = '', page = 1, pageSize = 50 } = {}) {
  const q = new URLSearchParams({ page: String(page), page_size: String(pageSize) });
  if (state) q.set('state', state);
  return json(`/jobs/${encodeURIComponent(id)}/cells?${q}`);
}

/* POST /jobs/{id}/decisions: [{row, column, decision}] */
export const postDecisions = (id, decisions) => json(`/jobs/${encodeURIComponent(id)}/decisions`, {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ decisions })
});

/* GET /jobs/{id}/summary */
export const getSummary = (id) => json(`/jobs/${encodeURIComponent(id)}/summary`);

/* GET /jobs/{id}/download?file=cleaned|changes|review */
export async function download(id, file) {
  const r = await req(`/jobs/${encodeURIComponent(id)}/download?file=${encodeURIComponent(file)}`);
  const cd = r.headers.get('Content-Disposition') || '';
  const m = cd.match(/filename="?([^";]+)"?/i);
  return { blob: await r.blob(), filename: m ? m[1] : `${file}.csv` };
}

/* nothing to fast forward on a real server: the run screen just stops waiting on the animation */
export function skip() {}
