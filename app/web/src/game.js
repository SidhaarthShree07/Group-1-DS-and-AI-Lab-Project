/* Clean Run: the game for long runs, in the app's dot style.
   The portal button on the run screen dives into it: the app falls back into the distance and the game comes
   out of the portal. You run down the clean lane of a table: jump the dirty cells, steer round the broken
   columns, pick up clean values; a blue rule ring cleans whatever you hit. "Back to your table" rewinds out
   of it into the portal again, and the game waits, paused, until you step back in.

   createGame({ status, onResults, reduced }) -> { enter(x, y), exit(then), finish(kind, msg), destroy(), isOpen() } */

const LANES = [-1.25, 0, 1.25];
const ROW = 1.5, FAR = 72, D = 6, CAMH = 1.7;
const BEST_KEY = 'contextguard.cleanrun.best';
const EASE_IN = 'cubic-bezier(.7,0,.2,1)', EASE_OUT = 'cubic-bezier(.2,.8,.2,1)';
const BACK_FAR = 'perspective(1000px) translateZ(-900px)';   /* straight back, no tilt: a tilted page reads as paper turning */

const rand = (a, b) => a + Math.random() * (b - a);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const smooth = (a, b, v) => { const t = clamp((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const hash = (a, b) => { const s = Math.sin(a * 127.1 + b * 311.7) * 43758.5453; return s - Math.floor(s); };
const REWIND_ICON = '<svg width="18" height="12" viewBox="0 0 18 12" aria-hidden="true"><path d="M8 0v12L0 6zM18 0v12L10 6z" fill="currentColor"/></svg>';

export function createGame({ status, onResults, reduced = false } = {}) {
  const root = document.createElement('div');
  root.id = 'warp'; root.hidden = true; root.tabIndex = -1;
  root.setAttribute('role', 'dialog'); root.setAttribute('aria-label', 'Clean Run, a game while your table is cleaned');
  root.innerHTML = `<canvas class="w-cv" aria-hidden="true"></canvas>
    <div class="w-hud">
      <div class="w-top">
        <button class="w-back" data-w="back">${REWIND_ICON}<span>Back to your table</span></button>
        <div class="w-score"><span class="lab">Score</span><b class="w-s">0</b></div>
        <div class="w-right"><span class="lab">Best <b class="w-best">0</b></span><span class="w-lives" aria-label="Lives"></span></div>
      </div>
      <div class="w-msg" aria-live="polite"></div>
      <div class="w-bot">
        <div class="w-done"></div>
        <div class="w-job"><span class="lab w-jobt">Your table</span><div class="w-bar"><i></i></div></div>
      </div>
    </div>`;
  document.body.appendChild(root);
  const cv = root.querySelector('canvas'), c = cv.getContext('2d');
  const $ = (s) => root.querySelector(s);
  const $score = $('.w-s'), $best = $('.w-best'), $lives = $('.w-lives'), $msg = $('.w-msg'), $done = $('.w-done'), $jobt = $('.w-jobt'), $bar = $('.w-bar i');

  let best = 0; try { best = Number(localStorage.getItem(BEST_KEY) || 0); } catch (e) { /* private mode */ }
  $best.textContent = best;

  /* ---------- state ---------- */
  let W = 0, H = 0, dpr = 1, cx = 0, hy = 0, F = 1;
  let mode = 'closed';            /* closed | in | open | out: the dive in and the rewind out */
  let state = 'ready';            /* ready | count | play | over */
  let raf = 0, last = 0, clock = 0, introT = 0, outroT = 0, countT = 0, playT = 0;
  let dist = 0, speed = 4, lane = 1, px = 0, py = 0, vy = 0, camX = 0;
  let lives = 3, inv = 0, shield = 0, combo = 1, bonus = 0, nextAt = 30, shake = 0, flash = 0, hitT = 0;
  let objs = [], parts = [];
  let origin = { x: innerWidth / 2, y: innerHeight / 2 }, bgAnims = [], wAnims = [], jobDone = null;
  const stars = Array.from({ length: 150 }, () => ({ u: rand(-1.2, 1.2), v: Math.pow(Math.random(), 1.6), p: rand(0, 6.28), a: rand(0.12, 0.5) }));
  const streaks = Array.from({ length: 240 }, () => ({ a: rand(0, 6.283), r: Math.pow(Math.random(), 2) * 0.5, s: rand(0.6, 1.6) }));
  let COL = {};

  const score = () => Math.floor(Math.max(0, dist - 30) / ROW) + bonus;
  function readColours() {
    const cs = getComputedStyle(document.body), v = (n, d) => cs.getPropertyValue(n).trim() || d;
    COL = { bg: v('--bg', '#0f110d'), acc: v('--acc', '#DCE6CC'), cream: v('--cream', '#f0e5c8'), text: v('--text', '#ECEADF'),
      warm: '#F08A4B', red: '#E2603E', sage: '#A8D58B', steel: '#8FA9C4' };
  }
  function size() {
    dpr = Math.min(devicePixelRatio || 1, 2); W = innerWidth; H = innerHeight;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    cx = W / 2; hy = H * 0.36;
    F = Math.min(H * 0.26, W * 0.18) * D;            /* scale at the player: the track fills about 70% of the width */
  }
  addEventListener('resize', () => { if (mode !== 'closed') size(); });

  function resetRun() {
    dist = 0; speed = 4; lane = 1; px = 0; py = 0; vy = 0; lives = 3; inv = 0; shield = 0; combo = 1; bonus = 0;
    nextAt = 30; objs = []; parts = []; playT = 0; shake = 0; flash = 0;
    $score.textContent = '0'; livesHud();
  }
  function livesHud() { $lives.innerHTML = [0, 1, 2].map((i) => `<i class="${i < lives ? 'on' : ''}"></i>`).join(''); }

  /* ---------- messages in the HUD ---------- */
  function msg(kind) {
    if (kind === 'ready') {
      $msg.innerHTML = `<div class="w-card">
        <p class="lab"><b>while your table is cleaned</b></p>
        <h2 class="w-title">Clean Run</h2>
        <p class="small">Run the clean lane. Jump the dirty cells, steer round the broken columns, pick up the clean values. A blue rule ring cleans whatever you hit.</p>
        <p class="lab w-keys"><span>← →</span> lane <span>Space</span> jump <span>Esc</span> back</p>
        <button class="pill" data-w="start">Start running <span class="ar">→</span></button>
        <p class="small faint w-touch">On a phone: swipe to change lane, tap to jump.</p></div>`;
    } else if (kind === 'over') {
      const s = score(), rec = s > 0 && s >= best;
      $msg.innerHTML = `<div class="w-card">
        <p class="lab"><b>${rec ? 'new best' : 'run over'}</b></p>
        <h2 class="w-title">The table got messy</h2>
        <p class="w-big">${s}</p>
        <p class="lab">Best <b>${best}</b></p>
        <button class="pill" data-w="start">Run again <span class="ar">→</span></button></div>`;
    } else $msg.innerHTML = '';
  }

  /* ---------- the run ---------- */
  function start() {
    if (state === 'play' || state === 'count') return;
    if (state === 'over') resetRun();
    state = 'count'; countT = 3; msg('');
  }
  function jump() { if (py <= 0.001) { vy = 6.6; burst(px, 0.1, 0, COL.acc, 6, 1.2); } }
  function steer(d) { lane = clamp(lane + d, 0, 2); }

  function spawn() {
    const z = FAR, r = Math.random(), lanes = [0, 1, 2].sort(() => Math.random() - 0.5);
    const add = (type, ln, dz = 0) => objs.push({ type, lane: ln, z: z + dz, pz: z + dz, seed: Math.random() * 10, gone: false });
    if (r < 0.4) { add('blot', lanes[0]); if (Math.random() < 0.6) add('gem', lanes[1]); }
    else if (r < 0.6) { add('blot', lanes[0]); add('blot', lanes[1]); }
    else if (r < 0.8 && dist > 90) { add('wall', lanes[0]); if (Math.random() < 0.6) add('blot', lanes[1]); else add('gem', lanes[2]); }
    else if (r < 0.93) { for (let i = 0; i < 5; i++) add('gem', lanes[0], i * 2.4); if (Math.random() < 0.5) add('blot', lanes[1], 4); }
    else if (shield <= 0 && dist > 150) add('ring', lanes[0]);
    else add('blot', lanes[0]);
    nextAt = dist + Math.max(8, 18 - speed * 0.35) + rand(0, 7);
  }

  function crossed(o) {
    const same = Math.abs(px - LANES[o.lane]) < 0.7;
    if (!same) return;
    if (o.type === 'gem') { o.gone = true; bonus += 5 * combo; combo = Math.min(5, combo + 1); burst(LANES[o.lane], 0.8, 0, COL.sage, 14, 2.2); return; }
    if (o.type === 'ring') { o.gone = true; shield = 7; burst(LANES[o.lane], 0.9, 0, COL.steel, 22, 3); return; }
    if (o.type === 'blot' && py > 0.5) { bonus += combo; return; } /* cleared it */
    if (shield > 0) { o.gone = true; bonus += 3; burst(LANES[o.lane], 0.5, 0, COL.sage, 18, 3); return; }
    if (inv > 0) return;
    o.gone = true; lives -= 1; inv = 1.4; combo = 1; shake = 0.45; flash = 1; hitT = clock;
    burst(LANES[o.lane], 0.5, 0, COL.warm, 26, 3.4); livesHud();
    if (lives <= 0) over();
  }
  function over() {
    state = 'over';
    const s = score();
    if (s > best) { best = s; $best.textContent = best; try { localStorage.setItem(BEST_KEY, String(best)); } catch (e) { /* ignore */ } }
    msg('over');
  }
  function burst(x, y, z, col, n, pow) {
    for (let i = 0; i < n; i++) parts.push({ x, y, z, vx: rand(-1, 1) * pow, vy: rand(0.2, 1.4) * pow, vz: rand(-1, 1) * pow * 0.6, life: rand(0.4, 0.9), max: 0.9, col, r: rand(0.025, 0.05) });
  }

  function update(dt) {
    clock += dt;
    if (mode === 'in') introT += dt;
    if (mode === 'out') outroT += dt;
    let v;
    if (mode === 'out') v = -60 * Math.sin(Math.min(1, outroT / 1.2) * Math.PI);   /* rewind: the table runs backwards */
    else if (state === 'play') { playT += dt; speed = Math.min(28, 10 + playT * 0.17); v = speed; }
    else if (state === 'over') { speed *= Math.pow(0.08, dt); v = speed; }
    else v = 4;
    if (mode === 'in') v += 70 * Math.pow(1 - Math.min(1, introT / 1.1), 2);
    if (state === 'count' && mode === 'open') { countT -= dt; if (countT <= 0) { state = 'play'; playT = Math.max(playT, 0); speed = 10; } }

    dist += v * dt;
    if (state === 'play' && dist >= nextAt) spawn();
    for (const o of objs) {
      o.pz = o.z; o.z -= v * dt;
      if (state === 'play' && !o.gone && o.pz > 0 && o.z <= 0) crossed(o);
    }
    objs = objs.filter((o) => !o.gone && o.z > -D + 0.4 && o.z < FAR + 30);

    vy -= 24 * dt; py = Math.max(0, py + vy * dt); if (py === 0) vy = Math.max(0, vy);
    px += (LANES[lane] - px) * Math.min(1, dt * 14);
    camX += (px * 0.35 - camX) * Math.min(1, dt * 6);
    inv = Math.max(0, inv - dt); shield = Math.max(0, shield - dt); shake = Math.max(0, shake - dt * 1.6); flash = Math.max(0, flash - dt * 2.2);

    for (const p of parts) { p.life -= dt; p.vy -= 6 * dt; p.x += p.vx * dt; p.y = Math.max(0, p.y + p.vy * dt); p.z += p.vz * dt - v * dt; }
    parts = parts.filter((p) => p.life > 0 && p.z > -D + 0.5);
    if (state === 'play' && mode === 'open' && Math.random() < 0.7) parts.push({ x: px + rand(-0.08, 0.08), y: 0.45 + py + rand(-0.1, 0.1), z: 0, vx: 0, vy: rand(-0.3, 0.3), vz: -1.5, life: 0.35, max: 0.35, col: shield > 0 ? COL.steel : COL.acc, r: 0.02 });

    if (state === 'play') $score.textContent = score();
  }

  /* ---------- drawing ---------- */
  function P(x, y, z) { const s = F / (z + D); return [cx + (x - camX) * s, hy + (CAMH - y) * s, s]; }
  function dot(x, y, z, r, col, a) {
    if (z + D < 0.5) return;
    const [sx, sy, s] = P(x, y, z), rr = Math.max(0.6, r * s);
    if (sx < -20 || sx > W + 20 || sy < -20 || sy > H + 20) return;
    c.globalAlpha = clamp(a, 0, 1); c.fillStyle = col;
    if (rr < 1.3) c.fillRect(sx - rr, sy - rr, rr * 2, rr * 2);
    else { c.beginPath(); c.arc(sx, sy, rr, 0, 6.2832); c.fill(); }
  }
  const fade = (z) => Math.pow(clamp(1 - z / FAR, 0, 1), 1.3);

  function drawSky() {
    const g = c.createLinearGradient(0, hy - 140, 0, hy + 40);
    g.addColorStop(0, 'rgba(0,0,0,0)'); g.addColorStop(0.78, COL.acc); g.addColorStop(1, 'rgba(0,0,0,0)');
    c.globalAlpha = 0.07; c.fillStyle = g; c.fillRect(0, hy - 140, W, 180);
    for (const st of stars) {
      c.globalAlpha = st.a * (0.6 + 0.4 * Math.sin(clock * 1.5 + st.p)); c.fillStyle = COL.cream;
      const x = cx + st.u * W * 0.55 - camX * 24, y = hy * (1 - st.v) * 0.96;
      c.fillRect(x, y, 1.4, 1.4);
    }
    c.globalAlpha = 0.25; c.fillStyle = COL.acc; c.fillRect(0, hy, W, 1);
  }
  function drawFloor() {
    const off = ((dist % ROW) + ROW) % ROW, base = Math.floor(dist / ROW);
    for (let i = Math.ceil(FAR / ROW); i >= 0; i--) {
      const z = i * ROW - off; if (z < -1.6) continue;
      const f = fade(z), row = base + i;
      for (let k = -18; k <= 18; k++) {
        const x = k * 0.3125, ak = Math.abs(k);
        if (ak === 2 || ak === 6) dot(x, 0, z, 0.03, COL.acc, 0.6 * f);
        else if (ak < 6) dot(x, 0, z, 0.022, COL.cream, 0.2 * f);
        else {
          const h = hash(row, k);
          if (h < 0.07) dot(x, 0.02 + 0.05 * Math.sin(clock * 3 + h * 50), z, 0.034, COL.warm, 0.55 * f);
          else dot(x, 0, z, 0.02, COL.cream, 0.09 * f);
        }
      }
    }
  }
  function drawObj(o) {
    const lx = LANES[o.lane], f = fade(o.z), t = clock + o.seed;
    if (o.type === 'blot') {
      for (let a = 0; a < 4; a++) for (let b = 0; b < 3; b++) for (let d = 0; d < 2; d++) {
        const j = Math.sin(t * 9 + a * 3 + b * 5) * 0.025;
        dot(lx + (a - 1.5) * 0.22 + j, 0.08 + b * 0.19, o.z + d * 0.28, 0.05, (a + b) % 3 ? COL.warm : COL.red, 0.95 * f);
      }
    } else if (o.type === 'wall') {
      for (let a = 0; a < 5; a++) for (let b = 0; b < 8; b++) {
        const glitch = hash(Math.floor(t * 6) + b, o.seed) < 0.12 ? rand(-0.12, 0.12) : 0;
        dot(lx + (a - 2) * 0.21 + glitch, 0.1 + b * 0.23, o.z, 0.055, b % 2 ? COL.red : COL.warm, 0.95 * f);
      }
    } else if (o.type === 'gem') {
      const bob = Math.sin(t * 3) * 0.08;
      for (let b = -2; b <= 2; b++) {
        const r = 0.26 * (1 - Math.abs(b) / 2.6), n = b === 0 ? 8 : 5;
        for (let i = 0; i < n; i++) { const a = i / n * 6.283 + t * 2.4; dot(lx + Math.cos(a) * r, 0.78 + b * 0.12 + bob, o.z + Math.sin(a) * r, 0.045, COL.sage, 0.95 * f); }
      }
      dot(lx, 0.78 + bob, o.z, 0.11, COL.sage, 0.25 * f);
    } else if (o.type === 'ring') {
      for (let i = 0; i < 20; i++) { const a = i / 20 * 6.283, sp = t * 2; dot(lx + Math.cos(a) * 0.45 * Math.cos(sp), 0.9 + Math.sin(a) * 0.45, o.z + Math.cos(a) * 0.45 * Math.sin(sp), 0.05, COL.steel, f); }
      dot(lx, 0.9, o.z, 0.16, COL.steel, 0.18 * f);
    }
  }
  function drawPlayer() {
    if (inv > 0 && Math.floor(clock * 14) % 2) return;
    const y = 0.4 + py, [sx, sy, s] = P(px, y, 0);
    const g = c.createRadialGradient(sx, sy, 0, sx, sy, s * 0.2);
    g.addColorStop(0, COL.text); g.addColorStop(0.25, COL.acc); g.addColorStop(1, 'rgba(0,0,0,0)');
    c.globalAlpha = 0.95; c.fillStyle = g; c.beginPath(); c.arc(sx, sy, s * 0.2, 0, 6.2832); c.fill();
    for (let i = 0; i < 14; i++) { const a = i / 14 * 6.283 + clock * 4; dot(px + Math.cos(a) * 0.24, y + Math.sin(a) * 0.07, Math.sin(a) * 0.24, 0.022, COL.acc, 0.9); }
    if (shield > 0) {
      const on = shield > 1.5 || Math.floor(clock * 10) % 2;
      if (on) for (let i = 0; i < 22; i++) { const a = i / 22 * 6.283, sp = clock * 3; dot(px + Math.cos(a) * 0.42 * Math.cos(sp), y + Math.sin(a) * 0.42, Math.cos(a) * 0.42 * Math.sin(sp), 0.024, COL.steel, 0.9); }
    }
    /* shadow on the floor */
    const [, fy] = P(px, 0, 0); c.globalAlpha = 0.25 / (1 + py); c.fillStyle = COL.acc;
    c.beginPath(); c.ellipse(sx, fy, s * 0.16, s * 0.035, 0, 0, 6.2832); c.fill();
  }
  function drawParts() { for (const p of parts) dot(p.x, p.y, p.z, p.r, p.col, p.life / p.max); }

  function drawWarpIn() {
    const e = Math.min(1, introT / 1.1), R = Math.hypot(W, H) * 0.6;
    c.globalCompositeOperation = 'lighter';
    for (const s of streaks) {
      const r0 = (s.r + Math.pow(e, 1.6) * 1.6 * s.s) * R, len = (30 + 260 * Math.sin(e * Math.PI)) * s.s;
      c.globalAlpha = (1 - e) * 0.8; c.strokeStyle = COL.cream; c.lineWidth = 1.2;
      c.beginPath(); c.moveTo(cx + Math.cos(s.a) * r0, hy + Math.sin(s.a) * r0 * 0.8);
      c.lineTo(cx + Math.cos(s.a) * (r0 + len), hy + Math.sin(s.a) * (r0 + len) * 0.8); c.stroke();
    }
    c.globalCompositeOperation = 'source-over';
    c.globalAlpha = 1 - smooth(0.25, 1, e); c.fillStyle = COL.bg; c.fillRect(0, 0, W, H);
  }
  function drawRewind() {
    const k = Math.sin(Math.min(1, outroT / 1.2) * Math.PI), out = smooth(0.5, 1.4, outroT);
    for (let i = 0; i < 9; i++) {
      const y = rand(0, H), h = rand(3, 34), o = rand(-1, 1) * 46 * k * (1 - out);
      c.globalAlpha = 1; c.drawImage(cv, 0, Math.round(y * dpr), cv.width, Math.round(h * dpr), o, y, W, h);
    }
    c.globalAlpha = 0.16 * (0.4 + k) * (1 - out); c.fillStyle = '#000';
    for (let y = 0; y < H; y += 3) c.fillRect(0, y, W, 1);
    c.globalAlpha = 0.06 * k; c.fillStyle = COL.acc; c.fillRect(0, 0, W, H);
    /* the streaks of the dive in, running back into the centre */
    if (out > 0) {
      const e = 1 - out, Rm = Math.hypot(W, H) * 0.6;
      c.globalCompositeOperation = 'lighter'; c.strokeStyle = COL.cream; c.lineWidth = 1.2;
      for (const s of streaks) {
        const r0 = (s.r + Math.pow(e, 1.6) * 1.6 * s.s) * Rm, len = (30 + 260 * Math.sin(out * Math.PI)) * s.s;
        c.globalAlpha = Math.sin(out * Math.PI) * 0.7;
        c.beginPath(); c.moveTo(cx + Math.cos(s.a) * r0, hy + Math.sin(s.a) * r0 * 0.8);
        c.lineTo(cx + Math.cos(s.a) * (r0 + len), hy + Math.sin(s.a) * (r0 + len) * 0.8); c.stroke();
      }
      c.globalCompositeOperation = 'source-over';
    }
    /* the rewind mark and a time code running back */
    const x = cx, y = H * 0.2, ma = 0.85 * (1 - smooth(0.4, 0.75, outroT));
    if (ma <= 0) return;
    c.globalAlpha = ma; c.fillStyle = COL.text;
    c.beginPath(); c.moveTo(x - 2, y - 14); c.lineTo(x - 2, y + 14); c.lineTo(x - 26, y); c.fill();
    c.beginPath(); c.moveTo(x + 24, y - 14); c.lineTo(x + 24, y + 14); c.lineTo(x, y); c.fill();
    const secs = Math.max(0, playT * (1 - Math.min(1, outroT / 0.75)));
    c.font = '500 12px "Geist Mono", monospace'; c.textAlign = 'center'; c.fillStyle = COL.acc;
    c.fillText(`REWIND   ${String(Math.floor(secs / 60)).padStart(2, '0')}:${String(Math.floor(secs % 60)).padStart(2, '0')}:${String(Math.floor((secs * 30) % 30)).padStart(2, '0')}`, x, y + 40);
  }
  function drawCount() {
    const n = Math.ceil(countT), fr = countT - Math.floor(countT);
    c.globalAlpha = Math.min(1, fr * 2.5); c.fillStyle = COL.text; c.textAlign = 'center';
    c.font = `300 ${Math.round(110 + (1 - fr) * 40)}px "Geist", system-ui, sans-serif`;
    c.fillText(String(n), cx, H * 0.42);
    c.font = '500 11px "Geist Mono", monospace'; c.globalAlpha = 0.7; c.fillStyle = COL.acc;
    c.fillText(playT > 0 ? 'CONTINUING YOUR RUN' : 'GET READY', cx, H * 0.42 + 40);
  }

  function draw() {
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.globalAlpha = 1; c.globalCompositeOperation = 'source-over'; c.fillStyle = COL.bg; c.fillRect(0, 0, W, H);
    c.save();
    if (shake > 0) c.translate(rand(-1, 1) * 16 * shake, rand(-1, 1) * 10 * shake);
    drawSky(); drawFloor();
    c.globalCompositeOperation = 'lighter';
    objs.slice().sort((a, b) => b.z - a.z).forEach((o) => { if (!o.gone) drawObj(o); });
    drawParts(); drawPlayer();
    c.globalCompositeOperation = 'source-over';
    c.restore();
    if (flash > 0) {
      const g = c.createRadialGradient(cx, H / 2, Math.min(W, H) * 0.3, cx, H / 2, Math.max(W, H) * 0.75);
      g.addColorStop(0, 'rgba(240,138,75,0)'); g.addColorStop(1, 'rgba(240,138,75,0.5)');
      c.globalAlpha = flash; c.fillStyle = g; c.fillRect(0, 0, W, H);
    }
    if (state === 'count' && mode === 'open') drawCount();
    if (mode === 'in') drawWarpIn();
    if (mode === 'out') drawRewind();
    c.globalAlpha = 1;
  }

  function frame(now) {
    if (mode === 'closed') return;
    const dt = Math.min(0.05, (now - last) / 1000); last = now;
    update(dt); draw();
    raf = requestAnimationFrame(frame);
  }

  /* ---------- the job, at the bottom of the game ---------- */
  let jobTimer = 0;
  function jobHud() {
    const s = status ? status() : null; if (!s) return;
    $bar.style.transform = `scaleX(${clamp(s.pct || 0, 0, 1)})`;
    $jobt.textContent = s.text || 'Your table';
    if ((s.done || s.failed) && !jobDone) finish(s.done ? 'done' : 'failed', s.msg);
  }
  function finish(kind, text) {
    jobDone = kind;
    $done.innerHTML = kind === 'done'
      ? `<div class="w-ready frame"><span class="dot d-sa"></span><span class="lab"><b>your table is ready</b></span><button class="pill" data-w="results">${REWIND_ICON} Rewind to the results</button></div>`
      : `<div class="w-ready frame"><span class="dot d-or"></span><span class="small">${text ? String(text).replace(/</g, '&lt;') : 'The run stopped.'}</span><button class="ghost" data-w="back">Back to your table</button></div>`;
  }

  /* ---------- input ---------- */
  function onKey(e) {
    if (mode !== 'open') return;
    const k = e.key;
    if (k === 'Escape') { e.preventDefault(); exit(); return; }
    if (e.target.closest && e.target.closest('button') && (k === 'Enter' || k === ' ')) return; /* let a focused button work */
    if (k === 'ArrowLeft' || k === 'a' || k === 'A') { e.preventDefault(); if (state === 'play') steer(-1); }
    else if (k === 'ArrowRight' || k === 'd' || k === 'D') { e.preventDefault(); if (state === 'play') steer(1); }
    else if (k === ' ' || k === 'ArrowUp' || k === 'w' || k === 'W') { e.preventDefault(); if (state === 'play') jump(); else if (state !== 'count') start(); }
    else if (k === 'ArrowDown') e.preventDefault();
  }
  addEventListener('keydown', onKey);
  let p0 = null;
  cv.addEventListener('pointerdown', (e) => { p0 = { x: e.clientX, y: e.clientY }; });
  cv.addEventListener('pointerup', (e) => {
    if (!p0 || mode !== 'open') return;
    const dx = e.clientX - p0.x, dy = e.clientY - p0.y; p0 = null;
    if (state !== 'play') { if (state !== 'count' && Math.hypot(dx, dy) < 12) start(); return; }
    if (Math.abs(dx) > 30 && Math.abs(dx) > Math.abs(dy)) steer(dx > 0 ? 1 : -1);
    else jump();
  });
  root.addEventListener('click', (e) => {
    const b = e.target.closest('[data-w]'); if (!b) return;
    const w = b.dataset.w;
    if (w === 'start') start();
    else if (w === 'back') exit();
    else if (w === 'results') exit(() => onResults && onResults());
  });

  /* ---------- the dive in and the rewind out ---------- */
  const behind = () => [document.getElementById('gl'), document.getElementById('app'), ...document.querySelectorAll('.scrim')].filter(Boolean);
  const originOf = (el) => { const r = el.getBoundingClientRect(); return `${origin.x - r.left}px ${origin.y - r.top}px`; };
  const cancelAll = (list) => { list.forEach((a) => { try { a.cancel(); } catch (e) { /* gone */ } }); list.length = 0; };

  function enter(x, y) {
    if (mode !== 'closed') return;
    origin = { x: x ?? innerWidth / 2, y: y ?? innerHeight / 2 };
    readColours(); size();
    mode = 'in'; introT = 0; root.hidden = false; root.classList.remove('hud-on');
    document.body.classList.add('in-game');
    const app = document.getElementById('app'); if (app) app.inert = true;
    if (state === 'play') { state = 'count'; countT = 3; }
    if (state === 'ready') msg('ready'); else if (state === 'over') msg('over'); else msg('');
    jobHud(); clearInterval(jobTimer); jobTimer = setInterval(jobHud, 300);
    cancelAll(bgAnims); cancelAll(wAnims);
    const R = Math.hypot(Math.max(origin.x, W - origin.x), Math.max(origin.y, H - origin.y)) + 40;
    if (reduced) {
      wAnims.push(root.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 300, fill: 'both' }));
      behind().forEach((el) => bgAnims.push(el.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 300, fill: 'forwards' })));
      introT = 1.1;
    } else {
      behind().forEach((el) => {
        el.style.transformOrigin = originOf(el);
        bgAnims.push(el.animate([{ transform: 'none', filter: 'none', opacity: 1 }, { transform: BACK_FAR, filter: 'blur(10px)', opacity: 0 }], { duration: 1100, easing: EASE_IN, fill: 'forwards' }));
      });
      const at = `at ${origin.x}px ${origin.y}px`;
      wAnims.push(root.animate([{ clipPath: `circle(0px ${at})` }, { clipPath: `circle(${R}px ${at})` }], { duration: 1050, delay: 120, easing: 'cubic-bezier(.65,0,.35,1)', fill: 'both' }));
      cv.style.transformOrigin = `${origin.x}px ${origin.y}px`;
      wAnims.push(cv.animate([{ transform: 'scale(2.4)', filter: 'brightness(2.2)' }, { transform: 'scale(1)', filter: 'none' }], { duration: 1300, delay: 120, easing: EASE_OUT, fill: 'both' }));
    }
    last = performance.now(); cancelAnimationFrame(raf); raf = requestAnimationFrame(frame);
    setTimeout(() => { if (mode !== 'in') return; mode = 'open'; root.classList.add('hud-on'); root.focus({ preventScroll: true }); }, reduced ? 320 : 1150);
  }

  function exit(then) {
    if (mode !== 'open') return;
    mode = 'out'; outroT = 0; root.classList.remove('hud-on');
    const done = () => {
      mode = 'closed'; cancelAnimationFrame(raf); clearInterval(jobTimer);
      root.hidden = true; cancelAll(wAnims); cancelAll(bgAnims);
      document.body.classList.remove('in-game');
      const app = document.getElementById('app'); if (app) app.inert = false;
      const portal = document.querySelector('.portal'); if (portal) { portal.classList.add('back'); setTimeout(() => portal.classList.remove('back'), 900); portal.focus({ preventScroll: true }); }
      if (then) then();
    };
    if (reduced) {
      cancelAll(wAnims); wAnims.push(root.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 300, fill: 'forwards' }));
      cancelAll(bgAnims); behind().forEach((el) => bgAnims.push(el.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 300, fill: 'forwards' })));
      setTimeout(done, 320); return;
    }
    /* out of the world: the dive in played backwards. The game shrinks back into the portal while the view
       flies out through it, and the app glides forward from the distance, with no turn and no bounce. */
    const at = `at ${origin.x}px ${origin.y}px`, R = Math.hypot(Math.max(origin.x, W - origin.x), Math.max(origin.y, H - origin.y)) + 40;
    const SMOOTH = 'cubic-bezier(.65,0,.35,1)';
    setTimeout(() => {
      cancelAll(wAnims);
      cv.style.transformOrigin = `${origin.x}px ${origin.y}px`;
      wAnims.push(root.animate([{ clipPath: `circle(${R}px ${at})` }, { clipPath: `circle(36px ${at})`, opacity: 1, offset: 0.88 }, { clipPath: `circle(0px ${at})`, opacity: 0 }],
        { duration: 1050, easing: SMOOTH, fill: 'forwards' }));
      wAnims.push(cv.animate([{ transform: 'scale(1)', filter: 'none' }, { transform: 'scale(2.4)', filter: 'brightness(2.2)' }],
        { duration: 1050, easing: 'cubic-bezier(.7,0,.84,0)', fill: 'forwards' }));
    }, 560);
    setTimeout(() => {
      cancelAll(bgAnims);
      behind().forEach((el) => {
        el.style.transformOrigin = originOf(el);
        bgAnims.push(el.animate([
          { transform: BACK_FAR, filter: 'blur(10px)', opacity: 0 },
          { transform: 'perspective(1000px) translateZ(0px)', filter: 'blur(0px)', opacity: 1 }
        ], { duration: 1150, easing: 'cubic-bezier(.22,1,.36,1)', fill: 'forwards' }));
      });
    }, 500);
    setTimeout(done, 1680);
  }

  function destroy() {
    mode = 'closed'; cancelAnimationFrame(raf); clearInterval(jobTimer);
    cancelAll(wAnims); cancelAll(bgAnims);
    removeEventListener('keydown', onKey);
    document.body.classList.remove('in-game');
    const app = document.getElementById('app'); if (app) app.inert = false;
    root.remove();
  }

  resetRun();
  return { enter, exit, finish, destroy, isOpen: () => mode !== 'closed' };
}
