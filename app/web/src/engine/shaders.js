/* Dot shaders. One draw call renders every dot; the table, the word, the ring and the drop frame are
   positions in aFrom/aTo, and every stage effect is a uniform. */
export const VS = `
precision highp float;
attribute vec3 aFrom; attribute vec3 aTo; attribute vec4 aInfo; attribute float aR; attribute vec4 aMess;
uniform mat4 uPV; uniform mat3 uRot; uniform vec3 uOff; uniform vec2 uScale;
uniform float uTime, uMorph, uSize, uRing, uLoad, uDim, uEnergy, uAspect, uDust, uTableF, uSnap;
uniform vec2 uPtr; uniform float uPtrOn; uniform vec3 uLight; uniform float uLightOn;
uniform float uHomeWipe, uCand, uScanY, uScanOn, uLift, uGateY, uGateOn, uValidX, uValidOn, uCtx, uModelT, uShine, uRowIn, uRipT;
uniform float uMess, uWipeX, uWipeOn, uJolt;
uniform vec3 uMW;
uniform vec2 uFocus; uniform vec3 uCore; uniform vec3 uFocusP; uniform vec2 uCellSz; uniform float uSdim;
uniform vec3 uInk, uWarm, uSage, uSteel, uCream;
varying vec3 vCol; varying float vA;
float eio(float t){ return t < 0.5 ? 4.0*t*t*t : 1.0 - pow(-2.0*t + 2.0, 3.0) / 2.0; }
void main(){
  float kind = aInfo.z; float r2 = aInfo.w; float row = aInfo.x; float col = aInfo.y;
  if (kind > 8.5) {
    vec3 d = aTo;
    d.y = mod(d.y + uTime*(0.03 + aR*0.05) + 6.0, 12.0) - 6.0;
    d.x += sin(uTime*0.2 + aR*40.0) * 0.15;
    vec4 cd = uPV * vec4(d, 1.0);
    gl_Position = cd;
    gl_PointSize = uSize * 0.75 * (0.5 + aR) / cd.w;
    vCol = uInk * (0.1 + aR*0.18) * uDust; vA = 1.0;
    return;
  }
  if (kind > 7.5) {
    vec4 cl = uPV * vec4(uLight, 1.0);
    gl_Position = cl;
    gl_PointSize = uSize * 8.0 * uLightOn / cl.w;
    vCol = uCream * 0.6 * uLightOn; vA = 1.0;
    return;
  }
  float t = clamp((uMorph - aR*0.45) / 0.55, 0.0, 1.0);
  float e = eio(t);
  vec3 home = aTo;
  vec3 p = mix(aFrom, aTo, e);
  float tf = uTableF;
  float k1 = step(0.5, kind) * step(kind, 1.5);
  float k2 = step(1.5, kind) * step(kind, 2.5);
  float k3 = step(2.5, kind) * step(kind, 3.5);
  float k4 = step(3.5, kind) * step(kind, 4.5);
  float anyK = (k1 + k2 + k3 + k4) * tf;
  float aux = fract(aR * 7.137);

  /* intro mess, cleaned by a wipe that moves left to right */
  float cl = 1.0 - smoothstep(uWipeX - 0.25, uWipeX + 0.25, home.x);
  float messAmt = uMess * (1.0 - cl) * tf;
  p += aMess.xyz * messAmt;

  /* run states */
  float cand = anyK * uCand * step(row, uScanY);
  /* each cell has its own moment: the gate resolves cells in order of confidence, not row by row */
  float hh = fract(sin(row*91.3 + col*17.7 + 3.1) * 43758.5453);
  float res = cand * smoothstep(hh*0.9, hh*0.9 + 0.06, uGateY);
  float gfl = cand * exp(-pow((uGateY - hh*0.9 - 0.03) * 16.0, 2.0));
  float vfl = uValidOn * res * k1 * exp(-pow((uValidX - hh*0.9 - 0.03) * 14.0, 2.0));
  /* gate: each cell bursts as it is decided; validate: confirmed cells pop outward and settle */
  p.z += vfl * 0.3 + gfl * 0.12;
  p += aMess.xyz * (gfl * 0.35 + vfl * 0.45) * tf;
  p += aMess.xyz * uJolt * tf;
  /* read: rows stream in from the left, one after another */
  float rowVis = mix(1.0, smoothstep(row - 0.06, row + 0.01, uRowIn), tf);
  p.x -= (1.0 - rowVis) * 4.5;
  p.z += (1.0 - rowVis) * 0.9;
  /* context: the focus cell's own dots form a dotted frame around it,
     and dots from its row and column travel into it */
  float fR = 1.0 - step(0.022, abs(row - uFocus.x));
  float fC = 1.0 - step(0.06, abs(col - uFocus.y));
  float aux2 = fract(aR * 13.71);
  float isF = fR * fC * tf;
  float ft = aux2 * 4.0; float fs = floor(ft); float ff = fract(ft);
  vec2 hw = uCellSz * vec2(0.78, 1.25);
  vec2 per = fs < 0.5 ? vec2(-hw.x + ff*2.0*hw.x, hw.y) : fs < 1.5 ? vec2(hw.x, hw.y - ff*2.0*hw.y) : fs < 2.5 ? vec2(hw.x - ff*2.0*hw.x, -hw.y) : vec2(-hw.x, -hw.y + ff*2.0*hw.y);
  p.xy = mix(p.xy, uFocusP.xy + per, isF * step(aux, 0.5) * uCtx);
  float trav = step(aux, 0.22) * max(fR, fC) * (1.0 - fR*fC) * tf * uCtx;
  float tp = fract(uTime*0.42 + aR*3.0);
  vec3 tpos = mix(home, uFocusP, smoothstep(0.0, 1.0, tp)) + vec3(0.0, 0.0, sin(tp*3.14159) * 0.45);
  p = mix(p, tpos, trav);
  float applied = res * (k1 * (uMW.y + uMW.z) + k2 * uMW.z);
  float pend = res * (k1 + k2) - applied;
  float ghost = step(aux, 0.55);
  float liftAmt = uLift * (cand * (1.0 - res) + res * k3 + pend * ghost * (1.5 + 0.25*sin(uTime*1.3 + col*4.0)));
  p.z += liftAmt * 0.42;

  /* model swirl */
  float lt = clamp((uModelT - r2*0.5) / 0.5, 0.0, 1.0);
  float bell = sin(lt * 3.14159) * cand;
  vec3 sph = normalize(vec3(sin(aR*91.7), cos(aR*57.3), sin(aR*23.1 + 1.0)) + vec3(0.001)) * (0.18 + 0.3*r2);
  p = mix(p, uCore + sph, bell * 0.94);

  /* scale for floor views, lattice snap for verified mode, flow for automatic */
  p.xy *= uScale;
  vec2 q = vec2(floor(p.x / 0.036 + 0.5) * 0.036, floor(p.y / 0.034 + 0.5) * 0.034);
  p.xy = mix(p.xy, q, uSnap * tf * e * (1.0 - bell));
  p.x += sin(uTime*2.4 + home.y*5.0 + aR*6.0) * 0.045 * uMW.z * tf;
  p.z += sin(row*14.0 - uTime*4.2) * 0.09 * uMW.z * tf;
  p.z += sin(uTime*(1.2 + uEnergy*2.6) + aR*60.0) * (0.006 + uEnergy*0.016);
  float age = uTime - uRipT;
  float rd = length(home.xy);
  float wave = 0.0;
  if (age > 0.0 && age < 5.0) wave = sin(rd*4.0 - age*8.0) * exp(-age*0.8) * exp(-pow(rd - age*2.6, 2.0) * 1.2) * tf;
  p.z += wave * 0.24;
  vec3 arc = vec3(sin(aR*40.0 + uTime*0.3), cos(aR*31.0), 0.9 + r2*1.4) * sin(e * 3.14159) * 0.45;
  vec3 w = uRot * p + uOff + arc;
  vec4 c = uPV * vec4(w, 1.0);
  gl_Position = c;

  float b = 0.32 + r2*0.12;
  vec3 colr = uInk;
  /* home: dirty cells, a band wipes them clean, they slowly go dirty again */
  float ph = fract(uTime*0.11 - (col*0.5 + row*0.3));
  float hk = (k1 + k2 + k3) * uHomeWipe * tf;
  float homeDirty = hk * smoothstep(0.28, 0.4, ph);
  float homeFix = hk * (1.0 - smoothstep(0.02, 0.3, ph));
  float band = uHomeWipe * tf * exp(-pow(min(ph, 1.0 - ph) * 18.0, 2.0));
  /* intro dirt */
  float introDirt = uMess * (1.0 - cl) * aMess.w * tf;
  float introFix = uMess * cl * aMess.w * tf * (1.0 - smoothstep(0.0, 1.2, uWipeX - home.x));
  float wb = uWipeOn * exp(-pow((home.x - uWipeX) * 3.0, 2.0)) * tf;

  float orange = clamp(homeDirty + introDirt + cand*(1.0 - res) + res*k3 + pend*(1.0 - ghost)*0.8, 0.0, 1.0);
  float sageA = clamp(homeFix + introFix + applied*k1 + pend*ghost*k1, 0.0, 1.0);
  float steelA = clamp(applied*k2 + pend*ghost*k2, 0.0, 1.0);
  colr = mix(colr, uWarm, orange);
  colr = mix(colr, uSage, sageA);
  colr = mix(colr, uSteel, steelA);
  b *= 1.0 + orange*1.8 + sageA*1.4 + steelA*1.1 + wave*3.0;
  b *= 1.0 - pend*(1.0 - ghost)*0.45;
  b *= 1.0 + pend*ghost*0.4*sin(uTime*1.6 + aR*6.0);
  b *= 1.0 + res*k3*0.5*sin(uTime*4.0);
  float flash = vfl;
  b += flash*2.6 + gfl*2.2;
  colr = mix(colr, uCream, clamp(gfl, 0.0, 1.0) * 0.5);
  colr = mix(colr, uCream, clamp(flash, 0.0, 1.0) * 0.6);
  float sc = uScanOn * exp(-pow((row - uScanY) * 16.0, 2.0)) * tf;
  float gs = 0.0;
  /* while the gate and the rules work, everything that is not a candidate steps back */
  b *= 1.0 - uSdim * 0.55 * (1.0 - cand) * tf;
  b += (sc + gs + wb) * 1.4;
  colr = mix(colr, uCream, clamp(sc + gs + wb, 0.0, 1.0) * 0.55);
  b += band * 1.3;
  colr = mix(colr, uCream, band * 0.5);
  /* verified: a rule beam sweeps across the columns */
  float bx = fract(uTime*0.16) * 1.4 - 0.2;
  float beam = uMW.y * tf * exp(-pow((col - bx) * 7.0, 2.0));
  float rowLine = uMW.y * tf * 0.35 * (1.0 - smoothstep(0.0, 0.25, abs(fract(row*19.0 + 0.5) - 0.5)));
  b += beam * 1.8 + beam * applied * 2.2 + rowLine * 0.3;
  colr = mix(colr, mix(uSteel, uCream, 0.5), beam * 0.6);
  /* automatic: fast diagonal sweeps */
  float pa = fract(uTime*0.33 - (col*0.6 + row*0.3));
  float bandA = uMW.z * tf * exp(-pow(min(pa, 1.0 - pa) * 14.0, 2.0));
  b += bandA * 1.8 + bandA * applied * 2.0;
  /* safe: proposals glow softly while they wait */
  b += uMW.x * pend * ghost * 0.6;
  colr = mix(colr, uCream, bandA * 0.4);
  /* context highlight */
  float hl = max(fR, fC) * uCtx * tf;
  float fc = fR * fC * uCtx * tf;
  b += trav * 1.6;
  colr = mix(colr, mix(uSage, uCream, 0.4), trav * 0.8);
  b *= (1.0 - uCtx*0.6*tf) + hl*1.6 + fc*1.6*(0.7 + 0.3*sin(uTime*5.0));
  colr = mix(colr, uSage, hl * (1.0 - fc) * 0.55);
  b += bell * 1.5;
  colr = mix(colr, uCream, bell * 0.5);
  float s = (home.y - home.x*0.5) - uShine;
  float sh = exp(-s*s*1.4);
  b += sh * 1.2;
  colr = mix(colr, uCream, sh * 0.55);
  vec2 nd = c.xy / c.w;
  vec2 dd = (nd - uPtr) * vec2(uAspect, 1.0);
  float pl = exp(-dot(dd, dd) * 9.0) * uPtrOn;
  b += pl * 1.1;
  colr = mix(colr, uCream, pl * 0.35);
  b *= mix(0.25, 1.0, smoothstep(19.0, 8.0, c.w));
  b *= 1.0 - uDim*0.62;
  b *= rowVis;
  float litR = step(aR, uLoad);
  b = mix(b, mix(0.12, 1.1, litR), uRing);
  colr = mix(colr, uCream, uRing * litR * 0.7);
  vA = mix(0.75, 1.0, e);
  gl_PointSize = uSize * (0.45 + r2*r2*1.3) * (1.0 + sh*0.6 + pl*0.4 + bell*0.6 + wb*0.5) / c.w;
  vCol = colr * b;
}`;
export const FS = `
precision mediump float;
varying vec3 vCol; varying float vA;
void main(){ vec2 q = gl_PointCoord - 0.5; float r2 = dot(q, q); if (r2 > 0.25) discard; float a = exp(-16.0*r2) * vA; gl_FragColor = vec4(vCol * a, 1.0); }`;
