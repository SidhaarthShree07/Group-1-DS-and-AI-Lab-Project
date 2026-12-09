/* The dot engine: WebGL, no libraries. About 22,400 dots form a table (20 rows x 8 cells), a loading ring,
   the word ContextGuard, or the drop frame. Screens never touch WebGL; they call the functions exported here. */
import { VS, FS } from './shaders.js';
import { REDUCED } from '../state.js';

export const G = {};
const R_ = 20, C_ = 8, PER = 140, NT = R_ * C_ * PER, ND = 700, N = NT + ND + 1;
const CW = 0.62, CH = 0.2, GX = 0.06, GY = 0.07;
const TW = C_ * CW + (C_ - 1) * GX, TH = R_ * CH + (R_ - 1) * GY;
/* which cells of the decorative table are candidates: 1 verified, 2 not verified, 3 held, 4 false flag */
const KINDS = { '3,2': 1, '4,4': 1, '5,1': 2, '5,5': 2, '6,5': 1, '7,2': 2, '7,6': 3, '8,0': 1, '9,4': 3, '2,4': 4, '1,6': 4, '12,3': 1, '13,6': 2, '15,1': 3, '16,4': 1, '17,7': 2, '18,2': 4, '11,0': 2 };
const FOCUS = [4, 4];
export const WORD_W = 5.0, WORD_Y = 1.45;

const hex = (h) => { const n = parseInt(h.slice(1), 16); return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255]; };
function rng(seed) { let a = seed >>> 0; return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

/* the screen layer tells the engine what to show through this view object, read every frame */
let view = () => ({ phase: 'intro', mode: 'review', inApp: false, homeLit: false, results: false });
let hooks = [];
export function setView(fn) { view = fn; }
export function onFrame(fn) { hooks.push(fn); }

export function initGL(canvas) {
  G.cv = canvas;
  let gl = null;
  try { gl = canvas.getContext('webgl', { antialias: false, alpha: false, powerPreference: 'high-performance' }); } catch (e) { gl = null; }
  if (!gl) return false;
  G.gl = gl;
  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(s)); return s; };
  const pr = gl.createProgram();
  gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(pr);
  if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) { console.error(gl.getProgramInfoLog(pr)); G.gl = null; return false; }
  gl.useProgram(pr); G.pr = pr;
  buildData();
  G.U = {};
  ['uPV', 'uRot', 'uOff', 'uScale', 'uTime', 'uMorph', 'uSize', 'uRing', 'uLoad', 'uDim', 'uEnergy', 'uAspect', 'uDust', 'uTableF', 'uSnap', 'uPtr', 'uPtrOn', 'uLight', 'uLightOn', 'uHomeWipe', 'uCand', 'uScanY', 'uScanOn', 'uLift', 'uGateY', 'uGateOn', 'uValidX', 'uValidOn', 'uCtx', 'uModelT', 'uShine', 'uRowIn', 'uRipT', 'uMess', 'uWipeX', 'uWipeOn', 'uJolt', 'uFocusP', 'uCellSz', 'uSdim', 'uMW', 'uFocus', 'uCore', 'uInk', 'uWarm', 'uSage', 'uSteel', 'uCream']
    .forEach((n) => { G.U[n] = gl.getUniformLocation(pr, n); });
  gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
  G.cur = { rot: [0, 0, 0], off: [0, 0, 0], scale: [1, 1], D: 9, dim: 0, ink: hex('#c9d4b8'), bg: hex('#0f110d'), energy: 0.22, ptr: [0, 0], ptrOn: 0, light: [-1.4, 1.2, 2.2], lightOn: 0, lift: 0, ctx: 0, dust: 0, homeWipe: 0, ring: 1, tableF: 0, snap: 0, mw: [0, 0, 0], mess: 1 };
  G.tg = JSON.parse(JSON.stringify(G.cur));
  G.v = { load: 0, scanY: -1, scanOn: 0, cand: 0, gateY: -1, gateOn: 0, validX: -1, validOn: 0, modelT: 0, shine: 99, rowIn: 2, ripT: -99, wipeX: -9, wipeOn: 0, liftT: 0, ctxT: 0, sdimT: 0 };
  G.m0 = 0; G.mdur = 0.001; G.form = 'ring'; G.lastPtr = -99; G.prev = 0; G.clock = 0; G.jolt = 0; G.joltRate = 3; G.sdim = 0;
  resize();
  addEventListener('resize', resize);
  addEventListener('pointermove', onPtr); addEventListener('pointerdown', onPtr);
  G.start0 = performance.now() / 1000;
  requestAnimationFrame(frame);
  return true;
}

function buildData() {
  const gl = G.gl, rnd = rng(20261129);
  G.lens = []; for (let r = 0; r < R_; r++) { G.lens.push([]); for (let c = 0; c < C_; c++) G.lens[r].push(0.3 + rnd() * 0.62); }
  const aR = new Float32Array(N), info = new Float32Array(N * 4), mess = new Float32Array(N * 4);
  const from = new Float32Array(N * 3), to = new Float32Array(N * 3);
  G.cellOf = new Int32Array(NT); G.sub = new Float32Array(NT * 3);
  const cellMess = [];
  for (let k = 0; k < R_ * C_; k++) { const r = Math.floor(k / C_), c = k % C_; const dirty = (KINDS[r + ',' + c] ? 1 : 0) || (rnd() < 0.16 ? 1 : 0); cellMess.push({ dx: (rnd() - 0.5) * 0.5, dy: (rnd() - 0.5) * 0.22, dz: (rnd() - 0.5) * 0.6, dirty, spread: dirty ? 0.25 : 0.04 }); }
  let i = 0;
  for (let r = 0; r < R_; r++) for (let c = 0; c < C_; c++) for (let k = 0; k < PER; k++) {
    aR[i] = rnd(); info[i * 4] = r / (R_ - 1); info[i * 4 + 1] = c / (C_ - 1); info[i * 4 + 2] = KINDS[r + ',' + c] || 0; info[i * 4 + 3] = rnd();
    G.cellOf[i] = r * C_ + c; G.sub[i * 3] = rnd(); G.sub[i * 3 + 1] = rnd(); G.sub[i * 3 + 2] = k < 108 ? 0 : 1;
    const m = cellMess[r * C_ + c];
    mess[i * 4] = m.dx + (rnd() - 0.5) * m.spread; mess[i * 4 + 1] = m.dy + (rnd() - 0.5) * m.spread; mess[i * 4 + 2] = m.dz + (rnd() - 0.5) * m.spread; mess[i * 4 + 3] = m.dirty;
    i++;
  }
  for (let d = 0; d < ND; d++) { aR[i] = rnd(); info[i * 4 + 2] = 9; info[i * 4 + 3] = rnd(); const x = -9 + rnd() * 18, y = -6 + rnd() * 12, z = -6 + rnd() * 8; from[i * 3] = to[i * 3] = x; from[i * 3 + 1] = to[i * 3 + 1] = y; from[i * 3 + 2] = to[i * 3 + 2] = z; i++; }
  aR[i] = 0.5; info[i * 4 + 2] = 8; info[i * 4 + 3] = 0.5;
  G.aR = aR; G.info = info; G.from = from; G.to = to;
  const ring = formation('ring'); from.set(ring); to.set(ring);
  const mk = (arr, size, name, dyn) => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, arr, dyn ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW); const loc = gl.getAttribLocation(G.pr, name); if (loc >= 0) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0); } return b; };
  G.bFrom = mk(from, 3, 'aFrom', true); G.bTo = mk(to, 3, 'aTo', true); mk(info, 4, 'aInfo'); mk(aR, 1, 'aR'); mk(mess, 4, 'aMess');
}

/* sample the wordmark into points; sized by the ink actually drawn so the dot word matches the HTML title */
export function prepareWord() {
  const cv = document.createElement('canvas'); cv.width = 3200; cv.height = 520;
  const x = cv.getContext('2d');
  x.fillStyle = '#fff'; x.textAlign = 'center'; x.textBaseline = 'middle';
  x.font = '300 380px "Geist", system-ui, sans-serif';
  try { x.letterSpacing = (-0.055 * 380).toFixed(1) + 'px'; } catch (e) { /* older browsers */ }
  x.fillText('ContextGuard', cv.width / 2, cv.height / 2);
  const d = x.getImageData(0, 0, cv.width, cv.height).data;
  const pts = []; let x0 = 1e9, x1 = -1e9;
  for (let py = 0; py < cv.height; py += 2) for (let px = 0; px < cv.width; px += 2) if (d[(py * cv.width + px) * 4 + 3] > 120) { pts.push(px, py); if (px < x0) x0 = px; if (px > x1) x1 = px; }
  const ink = Math.max(1, x1 - x0);
  G.wordRatio = ink / 380;
  G.word = { pts, w: ink, cx: (x0 + x1) / 2, cy: cv.height / 2 };
}

function formation(name) {
  const out = new Float32Array(N * 3); out.set(G.to || out);
  const aR = G.aR, info = G.info;
  if (name === 'ring') {
    for (let i = 0; i < NT; i++) { const th = Math.PI / 2 - aR[i] * Math.PI * 2, rad = 1.3 * (1 + (info[i * 4 + 3] - 0.5) * 0.06); out[i * 3] = Math.cos(th) * rad; out[i * 3 + 1] = Math.sin(th) * rad; out[i * 3 + 2] = (G.sub[i * 3] - 0.5) * 0.04; }
    return out;
  }
  if (name === 'word') {
    if (!G.word) prepareWord();
    const { pts, w, cx, cy } = G.word, n = pts.length / 2, sc = WORD_W / w;
    for (let i = 0; i < NT; i++) { const j = Math.floor(G.sub[i * 3] * n) * 2; out[i * 3] = (pts[j] - cx) * sc + (G.sub[i * 3 + 1] - 0.5) * 0.008; out[i * 3 + 1] = -(pts[j + 1] - cy) * sc + WORD_Y + (aR[i] - 0.5) * 0.008; out[i * 3 + 2] = (info[i * 4 + 3] - 0.5) * 0.06; }
    return out;
  }
  if (name === 'portal') {
    const w = 5.2, h = 3.7, rr = 0.28, ex = w - 2 * rr, ey = h - 2 * rr, arcL = Math.PI * rr / 2, P = 2 * ex + 2 * ey + 4 * arcL;
    for (let i = 0; i < NT; i++) {
      const u = G.sub[i * 3], v = G.sub[i * 3 + 1], q = info[i * 4 + 3];
      let x = 0, y = 0; const z = (q - 0.5) * 0.05;
      if (q < 0.82) {
        let s = u * P; const j = (v - 0.5) * 0.06;
        if (s < ex) { x = -ex / 2 + s; y = h / 2 + j; }
        else if ((s -= ex) < arcL) { const a = s / rr; x = ex / 2 + Math.sin(a) * (rr + j); y = ey / 2 + Math.cos(a) * (rr + j); }
        else if ((s -= arcL) < ey) { x = w / 2 + j; y = ey / 2 - s; }
        else if ((s -= ey) < arcL) { const a = s / rr; x = ex / 2 + Math.cos(a) * (rr + j); y = -ey / 2 - Math.sin(a) * (rr + j); }
        else if ((s -= arcL) < ex) { x = ex / 2 - s; y = -h / 2 + j; }
        else if ((s -= ex) < arcL) { const a = s / rr; x = -ex / 2 - Math.sin(a) * (rr + j); y = -ey / 2 - Math.cos(a) * (rr + j); }
        else if ((s -= arcL) < ey) { x = -w / 2 + j; y = -ey / 2 + s; }
        else { s -= ey; const a = Math.min(s / rr, Math.PI / 2); x = -ex / 2 - Math.cos(a) * (rr + j); y = ey / 2 + Math.sin(a) * (rr + j); }
      } else {
        const seg = Math.floor(u * 3), f = v, jx = (aR[i] - 0.5) * 0.03;
        if (seg === 0) { x = jx; y = 0.55 + f * 0.75; } else if (seg === 1) { x = -0.3 * f + jx; y = 1.3 - 0.3 * f; } else { x = 0.3 * f + jx; y = 1.3 - 0.3 * f; }
      }
      out[i * 3] = x; out[i * 3 + 1] = y; out[i * 3 + 2] = z;
    }
    return out;
  }
  for (let i = 0; i < NT; i++) {
    const cell = G.cellOf[i], r = Math.floor(cell / C_), c = cell % C_;
    const x0 = -TW / 2 + c * (CW + GX), y0 = TH / 2 - r * (CH + GY);
    const u = G.sub[i * 3], v = G.sub[i * 3 + 1], bg = G.sub[i * 3 + 2];
    let x, y;
    if (bg < 0.5) { const L = G.lens[r][c] * (CW - 0.08); x = x0 + 0.04 + u * L; y = y0 - CH / 2 + (v - 0.5) * CH * 0.44; }
    else { x = x0 + u * CW; y = y0 - v * CH; }
    out[i * 3] = x; out[i * 3 + 1] = y; out[i * 3 + 2] = (aR[i] - 0.5) * 0.02;
  }
  return out;
}

/* morph every dot from wherever it is now to a new formation: 'ring', 'table', 'word' or 'portal' */
export function setFormation(name, dur, force) {
  if (!G.gl || (G.form === name && !force)) return;
  const gl = G.gl, aR = G.aR, mp = (G.clock - G.m0) / G.mdur;
  for (let i = 0; i < NT; i++) { const t = Math.min(1, Math.max(0, (mp - aR[i] * 0.45) / 0.55)); const e = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; for (let k = 0; k < 3; k++) { const j = i * 3 + k; G.from[j] += (G.to[j] - G.from[j]) * e; } }
  G.to.set(formation(name).subarray(0, NT * 3));
  gl.bindBuffer(gl.ARRAY_BUFFER, G.bFrom); gl.bufferSubData(gl.ARRAY_BUFFER, 0, G.from.subarray(0, NT * 3));
  gl.bindBuffer(gl.ARRAY_BUFFER, G.bTo); gl.bufferSubData(gl.ARRAY_BUFFER, 0, G.to.subarray(0, NT * 3));
  G.m0 = G.clock; G.mdur = REDUCED ? 0.001 : dur; G.form = name;
  G.tg.tableF = name === 'table' ? 1 : 0;
}

function preset(name) {
  const narrow = G.W < 900;
  const P = {
    intro: { rot: [0, 0, 0], off: [0, 0, 0], scale: [1, 1], D: 9, dim: 0 },
    introTable: { rot: [-0.42, 0, 0], off: [0, -0.1, 0], scale: [1, 1], D: 10, dim: 0 },
    word: { rot: [0, 0, 0], off: [0, 0, 0], scale: [1, 1], D: 9, dim: 0 },
    home: { rot: [-1.16, 0, 0], off: [0, -1.55, 0], scale: [2.3, 1.55], D: 9, dim: 0 },
    portal: { rot: [0, 0, 0], off: [0, -0.15, 0], scale: [1, 1], D: 9, dim: 0 },
    loaded: { rot: [-0.9, 0, 0], off: [0, -0.75, 0], scale: [1, 1], D: narrow ? 12 : 11.4, dim: narrow ? 0.35 : 0 },
    read: { rot: [-0.95, 0, 0], off: [0, -0.55, 0], scale: [1, 1], D: 11.8, dim: 0 },
    detect: { rot: [-1.1, 0, 0], off: [0, -0.45, 0], scale: [1, 1], D: 11.4, dim: 0 },
    context: { rot: [-0.78, 0, 0], off: [0, 0, 0], scale: [1, 1], D: 6.2, dim: 0 },
    model: { rot: [-0.7, 0, 0], off: [0, -1.25, 0], scale: [1, 1], D: 11.6, dim: 0 },
    gate: { rot: [-1.02, 0, 0], off: [0, -0.5, 0], scale: [1, 1], D: 11.4, dim: 0 },
    validate: { rot: [-0.88, 0, 0], off: [0, -0.55, 0], scale: [1, 1], D: 11.6, dim: 0 },
    done: { rot: [-0.95, 0, 0], off: [0, -0.55, 0], scale: [1, 1], D: 11.8, dim: 0 },
    results: { rot: [-1.22, 0, 0], off: [0, -2.1, -1], scale: [2.3, 1.55], D: 9.5, dim: 0.55 }
  };
  return P[name] || P.home;
}

/* move the camera to a named view */
export function aim(name) {
  if (!G.tg) return;
  const p = preset(name);
  G.tg.rot = p.rot.slice(); G.tg.off = p.off.slice(); G.tg.scale = p.scale.slice(); G.tg.D = p.D; G.tg.dim = p.dim;
  if (name === 'context') {
    const M = rotM(p.rot);
    const fx = -TW / 2 + FOCUS[1] * (CW + GX) + CW * 0.5, fy = TH / 2 - FOCUS[0] * (CH + GY) - CH * 0.5;
    const wx = M[0] * fx + M[3] * fy, wy = M[1] * fx + M[4] * fy, wz = M[2] * fx + M[5] * fy;
    G.tg.off = [-wx * 0.85, -wy * 0.85 - 0.35, -wz * 0.85];
  }
}
function rotM([x, y, z]) {
  const cx = Math.cos(x), sx = Math.sin(x), cy = Math.cos(y), sy = Math.sin(y), cz = Math.cos(z), sz = Math.sin(z);
  const Rx = [1, 0, 0, 0, cx, sx, 0, -sx, cx], Ry = [cy, 0, -sy, 0, 1, 0, sy, 0, cy], Rz = [cz, sz, 0, -sz, cz, 0, 0, 0, 1];
  const mul = (a, b) => { const o = new Array(9); for (let c = 0; c < 3; c++) for (let r = 0; r < 3; r++) o[c * 3 + r] = a[r] * b[c * 3] + a[3 + r] * b[c * 3 + 1] + a[6 + r] * b[c * 3 + 2]; return o; };
  return mul(Rz, mul(Ry, Rx));
}
function camD(D) { return D * Math.max(1, 1.45 / (G.W / G.H)); }

function resize() {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  G.W = innerWidth; G.H = innerHeight; G.dpr = dpr;
  if (G.cv) { G.cv.width = Math.round(G.W * dpr); G.cv.height = Math.round(G.H * dpr); }
  placeTitle();
}
/* the HTML title sits exactly where the dot word was, so the hand off is seamless */
export function placeTitle() {
  const t = document.getElementById('title'); if (!t) return;
  if (!G.W) { G.W = innerWidth; G.H = innerHeight; }
  const ppu = G.H / (2 * camD(9) * Math.tan(Math.PI / 12));
  const ratio = G.wordRatio || 5.05;
  const fs = WORD_W * ppu / ratio, top = G.H / 2 - WORD_Y * ppu;
  t.style.fontSize = fs.toFixed(1) + 'px';
  t.style.top = top.toFixed(1) + 'px';
  document.documentElement.style.setProperty('--ty', top + 'px');
  document.documentElement.style.setProperty('--tf', fs + 'px');
}
function onPtr(e) { if (!G.W) return; G.tg.ptr = [(e.clientX / G.W) * 2 - 1, -((e.clientY / G.H) * 2 - 1)]; G.lastPtr = G.clock; }

/* ---------- effects the screens trigger ---------- */
export function ripple() { if (G.v) G.v.ripT = G.clock; }
/* safe: a slow ripple; verified: the dots jolt and click onto the grid; automatic: a sharp shock */
export function modeFx(m) {
  if (!G.v || REDUCED) return;
  if (m === 'review') { G.v.ripT = G.clock; }
  else if (m === 'verified') { G.jolt = 0.5; G.joltRate = 7; }
  else { G.jolt = 0.3; G.joltRate = 2.2; G.v.ripT = G.clock; }
}
export function resetFx() { if (G.v) Object.assign(G.v, { sdimT: 0, scanY: -1, scanOn: 0, cand: 0, gateY: -1, gateOn: 0, validX: -1, validOn: 0, modelT: 0, rowIn: 2, liftT: 0, ctxT: 0 }); }
export function finalFx() { if (G.v) Object.assign(G.v, { sdimT: 0, scanY: 2, scanOn: 0, cand: 1, gateY: 2, gateOn: 0, validX: 2, validOn: 1, modelT: 1, rowIn: 2, liftT: 1, ctxT: 0 }); }
/* on the upload screen the loaded table already shows what the chosen mode does */
export const demoFx = finalFx;
export function shine() { if (!REDUCED) G.shineT0 = G.clock; }
/* stage visuals: f is the progress inside the stage, 0..1 */
export function stageFx(idx, f) {
  const v = G.v; if (!v) return;
  if (idx === 0) { v.rowIn = -0.05 + 1.15 * f; }
  if (idx === 1) { v.rowIn = 2; v.cand = 1; v.scanOn = 1; v.scanY = -0.05 + 1.15 * f; v.liftT = 1; }
  if (idx === 2) { v.scanOn = 0; v.scanY = 2; v.ctxT = f < 0.82 ? 1 : 0; }
  if (idx === 3) { v.ctxT = 0; v.modelT = f; }
  if (idx === 4) { v.modelT = 1; v.sdimT = 1; v.gateY = -0.02 + 1.04 * f; }
  if (idx === 5) { v.gateY = 2; v.validOn = 1; v.sdimT = f < 0.85 ? 1 : 0; v.validX = -0.02 + 1.04 * f; }
  if (idx < 4 || idx > 5) v.sdimT = 0;
}
export function now() { return G.clock || 0; }
export function hasGL() { return !!G.gl; }

/* ---------- frame ---------- */
function frame(ts) {
  const gl = G.gl; if (!gl) return;
  const t = Math.max(0, ts / 1000 - G.start0), dt = Math.min(0.05, Math.max(0, t - G.prev));
  G.prev = t; G.clock = t;
  const v = G.v, cur = G.cur, tg = G.tg;
  for (const h of hooks) h(t, dt);
  if (G.shineT0 !== undefined) { const sp = (t - G.shineT0) / 2.2; if (sp >= 1) { v.shine = 99; G.shineT0 = undefined; } else v.shine = 4.6 - (1 - (1 - sp) * (1 - sp)) * 9.2; }

  const vw = view();
  tg.ink = hex(vw.palette.ink); tg.bg = hex(vw.palette.bg); tg.energy = vw.inApp ? vw.palette.energy : 0.22;
  tg.mw = vw.inApp ? vw.palette.w.slice() : [0, 0, 0];
  tg.snap = vw.inApp && vw.mode === 'verified' ? 1 : 0;
  tg.homeWipe = vw.homeLit ? 1 : 0;
  tg.dust = vw.dust ? 1 : 0;
  const idle = t - G.lastPtr > 2.2;
  if (idle) tg.ptr = [0.62 * Math.sin(t * 0.45), 0.32 * Math.cos(t * 0.33)];
  tg.ptrOn = vw.homeLit ? 1 : vw.results ? 0 : 0.5;
  tg.lightOn = vw.homeLit ? 1 : 0;

  const E = (r) => (REDUCED ? 1 : 1 - Math.exp(-dt * r)), L = (a, b, k) => a + (b - a) * k;
  const kc = E(1.6), ks = E(1.9);
  for (let j = 0; j < 3; j++) { cur.rot[j] = L(cur.rot[j], tg.rot[j], ks); cur.off[j] = L(cur.off[j], tg.off[j], ks); cur.ink[j] = L(cur.ink[j], tg.ink[j], kc); cur.bg[j] = L(cur.bg[j], tg.bg[j], kc); cur.mw[j] = L(cur.mw[j], tg.mw[j], E(1.4)); }
  for (let j = 0; j < 2; j++) cur.scale[j] = L(cur.scale[j], tg.scale[j], ks);
  cur.D = L(cur.D, tg.D, ks); cur.dim = L(cur.dim, tg.dim, kc); cur.energy = L(cur.energy, tg.energy, kc);
  cur.ptr[0] = L(cur.ptr[0], tg.ptr[0], idle ? E(1.5) : E(5)); cur.ptr[1] = L(cur.ptr[1], tg.ptr[1], idle ? E(1.5) : E(5));
  cur.ptrOn = L(cur.ptrOn, tg.ptrOn, E(4)); cur.lightOn = L(cur.lightOn, tg.lightOn, E(3));
  cur.homeWipe = L(cur.homeWipe, tg.homeWipe, E(2)); cur.dust = L(cur.dust, tg.dust, E(0.8));
  cur.lift = L(cur.lift, v.liftT, E(3)); cur.ctx = L(cur.ctx, v.ctxT, E(3));
  cur.tableF = L(cur.tableF, tg.tableF, E(2.2)); cur.snap = L(cur.snap, tg.snap, E(1.6)); cur.mess = L(cur.mess, tg.mess, E(2.5));
  G.jolt *= Math.exp(-dt * G.joltRate); G.sdim = L(G.sdim, v.sdimT, E(2.5));

  const W = G.W, H = G.H, aspect = W / H, Dc = camD(cur.D);
  const f = 1 / Math.tan(Math.PI / 12), nr = 0.1, fr = 100, nf = 1 / (nr - fr), A = (fr + nr) * nf, B = 2 * fr * nr * nf;
  const PV = new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, A, -1, 0, 0, B - Dc * A, Dc]);
  const rot = rotM([cur.rot[0] - cur.ptr[1] * 0.05, cur.rot[1] + cur.ptr[0] * 0.08, cur.rot[2]]);
  const ld = Dc - 2.2, th = Math.tan(Math.PI / 12), lt = [cur.ptr[0] * ld * th * aspect, cur.ptr[1] * ld * th, 2.2];
  for (let j = 0; j < 3; j++) cur.light[j] = L(cur.light[j], lt[j], E(6));

  gl.viewport(0, 0, G.cv.width, G.cv.height);
  gl.clearColor(cur.bg[0], cur.bg[1], cur.bg[2], 1); gl.clear(gl.COLOR_BUFFER_BIT);
  const U = G.U, time = REDUCED ? 0 : t;
  gl.uniformMatrix4fv(U.uPV, false, PV); gl.uniformMatrix3fv(U.uRot, false, new Float32Array(rot));
  gl.uniform3f(U.uOff, ...cur.off); gl.uniform2f(U.uScale, ...cur.scale);
  gl.uniform1f(U.uTime, time); gl.uniform1f(U.uMorph, (t - G.m0) / G.mdur); gl.uniform1f(U.uSize, 34 * G.dpr);
  gl.uniform1f(U.uRing, cur.ring); gl.uniform1f(U.uLoad, v.load); gl.uniform1f(U.uDim, cur.dim); gl.uniform1f(U.uEnergy, cur.energy);
  gl.uniform1f(U.uAspect, aspect); gl.uniform1f(U.uDust, cur.dust); gl.uniform1f(U.uTableF, cur.tableF); gl.uniform1f(U.uSnap, cur.snap);
  gl.uniform2f(U.uPtr, ...cur.ptr); gl.uniform1f(U.uPtrOn, cur.ptrOn); gl.uniform3f(U.uLight, ...cur.light); gl.uniform1f(U.uLightOn, cur.lightOn);
  gl.uniform1f(U.uHomeWipe, cur.homeWipe); gl.uniform1f(U.uCand, v.cand); gl.uniform1f(U.uScanY, v.scanY); gl.uniform1f(U.uScanOn, v.scanOn);
  gl.uniform1f(U.uLift, cur.lift); gl.uniform1f(U.uGateY, v.gateY); gl.uniform1f(U.uGateOn, v.gateOn); gl.uniform1f(U.uValidX, v.validX); gl.uniform1f(U.uValidOn, v.validOn);
  gl.uniform1f(U.uCtx, cur.ctx); gl.uniform1f(U.uModelT, v.modelT); gl.uniform1f(U.uShine, v.shine); gl.uniform1f(U.uRowIn, v.rowIn); gl.uniform1f(U.uRipT, REDUCED ? -99 : v.ripT);
  gl.uniform1f(U.uJolt, G.jolt); gl.uniform1f(U.uSdim, G.sdim);
  gl.uniform3f(U.uFocusP, -TW / 2 + FOCUS[1] * (CW + GX) + CW / 2, TH / 2 - FOCUS[0] * (CH + GY) - CH / 2, 0); gl.uniform2f(U.uCellSz, CW, CH);
  gl.uniform1f(U.uMess, cur.mess); gl.uniform1f(U.uWipeX, v.wipeX); gl.uniform1f(U.uWipeOn, v.wipeOn);
  gl.uniform3f(U.uMW, ...cur.mw);
  gl.uniform2f(U.uFocus, FOCUS[0] / (R_ - 1), FOCUS[1] / (C_ - 1)); gl.uniform3f(U.uCore, 0, 0.6, 1.9);
  gl.uniform3fv(U.uInk, cur.ink); gl.uniform3fv(U.uWarm, hex('#F08A4B')); gl.uniform3fv(U.uSage, hex('#A8D58B')); gl.uniform3fv(U.uSteel, hex('#8FA9C4')); gl.uniform3fv(U.uCream, hex('#f0e5c8'));
  gl.drawArrays(gl.POINTS, 0, N);
  requestAnimationFrame(frame);
}
