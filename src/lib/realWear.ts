/**
 * 360° 실사 아바타(스플랫)에 2D 옷 사진 입히기 — 서버 없이 휴대폰에서
 *
 * 1) 원래 입고 있던 옷은 지움 (몸통·소매·목 부분의 점을 숨김)
 * 2) 내 몸 모양(몸통 단면·어깨 윗면·팔·목)으로 "거리장"을 만들고, 사이즈 여유만큼 띄운
 *    하나로 이어진 천 표면을 뽑음 → 어깨·겨드랑이·목이 매끈하게 이어짐 (따로 만든 관을 붙이지 않음)
 * 3) 옷 사진에서는 원단 색·무늬만 가져옴 (사진 속 그늘·주름·꺾인 자세는 지움) → 내 몸 기준 조명으로 다시 입체감
 */
import type { ClothItem, ClothSize, Profile } from './types';
import { sleeveOf } from './types';
import { garmentDims } from './sizing';
import { loadImage } from './image';
import { extractSurface } from './garmentSurface';

export type V3 = [number, number, number];
export interface RealJoints { shR: V3; shL: V3; elR: V3; elL: V3; wrR: V3; wrL: V3; hipR?: V3; hipL?: V3 }
export interface RealAvatarLike { ply: ArrayBuffer; heightM: number; headY: number; joints?: RealJoints; labels?: Uint8Array }

const C0 = 0.28209479177387814;
type RGB = [number, number, number];

// ---------- PLY ----------
interface Ply { header: string; f32: Float32Array; n: number; stride: number; off: Record<string, number> }

function parsePly(buf: ArrayBuffer): Ply {
  const head = new TextDecoder().decode(new Uint8Array(buf, 0, Math.min(8192, buf.byteLength)));
  const end = head.indexOf('end_header\n');
  if (end < 0) throw new Error('PLY 헤더를 읽지 못했어요');
  const header = head.slice(0, end + 'end_header\n'.length);
  let n = 0, k = 0;
  const off: Record<string, number> = {};
  for (const l of header.split('\n')) {
    const t = l.trim().split(/\s+/);
    if (t[0] === 'element' && t[1] === 'vertex') n = +t[2];
    if (t[0] === 'property') {
      if (t[1] !== 'float') throw new Error('지원하지 않는 PLY 형식이에요');
      off[t[2]] = k++;
    }
  }
  const base = new TextEncoder().encode(header).length;
  return { header, f32: new Float32Array(buf.slice(base, base + n * k * 4)), n, stride: k, off };
}

// ---------- 작은 수학 ----------
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a: V3) => Math.hypot(a[0], a[1], a[2]);
const norm = (a: V3): V3 => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
const smooth01 = (v: number, a: number, b: number) => { const t = clamp((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
/** 부드러운 합집합 (k = 이음 반경) */
const smin = (a: number, b: number, k: number) => {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
};
const hash2 = (x: number, y: number) => { const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453; return s - Math.floor(s); };
/** 값 잡음 (-1..1) — 규칙적이지 않은 주름용 */
const vnoise = (x: number, y: number) => {
  const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi;
  const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
  const a = hash2(xi, yi), b = hash2(xi + 1, yi), c = hash2(xi, yi + 1), d = hash2(xi + 1, yi + 1);
  return (a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v) * 2 - 1;
};

/** 2D 볼록 껍질 → 각도 칸마다 중심에서 껍질까지 거리 (빈 칸도 채워짐). 각도 0 = 앞(+w), +π/2 = 왼쪽(+u) */
function hullRadii(pts: [number, number][], NA: number): Float32Array | null {
  if (pts.length < 3) return null;
  const p = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cr = (o: number[], a: number[], b: number[]) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo: [number, number][] = [], hi: [number, number][] = [];
  for (const q of p) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (let i = p.length - 1; i >= 0; i--) { const q = p[i]; while (hi.length >= 2 && cr(hi[hi.length - 2], hi[hi.length - 1], q) <= 0) hi.pop(); hi.push(q); }
  const h = lo.slice(0, -1).concat(hi.slice(0, -1));
  if (h.length < 3) return null;
  const out = new Float32Array(NA);
  for (let i = 0; i < NA; i++) {
    const th = ((i + 0.5) / NA) * 2 * Math.PI - Math.PI;
    const dx = Math.sin(th), dy = Math.cos(th);
    let best = 0;
    for (let e = 0; e < h.length; e++) {
      const a = h[e], b = h[(e + 1) % h.length];
      const ex = b[0] - a[0], ey = b[1] - a[1];
      const den = dx * ey - dy * ex;
      if (Math.abs(den) < 1e-12) continue;
      const t = (a[0] * ey - a[1] * ex) / den;
      const s = (a[0] * dy - a[1] * dx) / den;
      if (t > 0 && s >= -1e-6 && s <= 1 + 1e-6) best = Math.max(best, t);
    }
    out[i] = best;
  }
  return out;
}

/** 링 격자(행 × 각도) 부드럽게: 각도 방향은 돌아가며 */
function smoothGrid(g: Float32Array, NR: number, NA: number, kr: number, ka: number) {
  const t = new Float32Array(g.length), o = new Float32Array(g.length);
  for (let j = 0; j < NR; j++) for (let i = 0; i < NA; i++) {
    let s = 0;
    for (let d = -ka; d <= ka; d++) s += g[j * NA + ((i + d + NA) % NA)];
    t[j * NA + i] = s / (2 * ka + 1);
  }
  for (let j = 0; j < NR; j++) for (let i = 0; i < NA; i++) {
    let s = 0, c = 0;
    for (let d = -kr; d <= kr; d++) { const jj = j + d; if (jj >= 0 && jj < NR) { s += t[jj * NA + i]; c++; } }
    o[j * NA + i] = s / c;
  }
  return o;
}

// ---------- 옷 사진: 그늘 빼고 원단 색만 ----------
/**
 * 사진 속 조명(밝은 쪽·그늘·주름)과 마네킹 자세의 꺾임은 옷 색이 아니므로 지움.
 * 색 무리(최대 4개: 바탕색·패널·줄무늬 등)로 나눠, 무리마다 고르게 밝은 대표색 + 아주 잔 원단 결만 남김.
 * 밝기는 로그로 눌러서 비교 → 같은 남색의 밝은 곳/그늘은 한 무리, 회색 패널은 다른 무리
 */
export function flattenShading(px: Uint8ClampedArray, W: number, H: number): { lab: Int8Array; rep: RGB[]; K: number } | null {
  const N = W * H;
  const mask = new Uint8Array(N);
  let gy0 = H, gy1 = 0, nOn = 0;
  for (let p = 0; p < N; p++) if (px[p * 4 + 3] >= 128) { mask[p] = 1; nOn++; const y = (p / W) | 0; if (y < gy0) gy0 = y; if (y > gy1) gy1 = y; }
  if (nOn < 200) return null;
  const T = new Float32Array(N);
  /** 상자 흐림 (가로·세로) */
  const box = (src: Float32Array, dst: Float32Array, R: number) => {
    for (let y = 0; y < H; y++) { let s = 0; for (let x = -R; x <= R; x++) if (x >= 0 && x < W) s += src[y * W + x]; for (let x = 0; x < W; x++) { T[y * W + x] = s; const a2 = x - R, b2 = x + R + 1; if (a2 >= 0) s -= src[y * W + a2]; if (b2 < W) s += src[y * W + b2]; } }
    for (let x = 0; x < W; x++) { let s = 0; for (let y = -R; y <= R; y++) if (y >= 0 && y < H) s += T[y * W + x]; for (let y = 0; y < H; y++) { dst[y * W + x] = s; const a2 = y - R, b2 = y + R + 1; if (a2 >= 0) s -= T[a2 * W + x]; if (b2 < H) s += T[b2 * W + x]; } }
  };
  const Mf = new Float32Array(N);
  for (let p = 0; p < N; p++) Mf[p] = mask[p];
  const tmp = new Float32Array(N), tmp2 = new Float32Array(N), Ms = new Float32Array(N);
  /** 옷 안쪽만 흐림 (R 반경, k번) */
  const blurM = (src: Float32Array, dst: Float32Array, R: number, k: number) => {
    for (let p = 0; p < N; p++) tmp[p] = mask[p] ? src[p] : 0;
    for (let i = 0; i < k; i++) { box(tmp, tmp2, R); tmp.set(tmp2); }
    for (let p = 0; p < N; p++) tmp2[p] = Mf[p];
    const mm = new Float32Array(N);
    for (let i = 0; i < k; i++) { box(tmp2, mm, R); tmp2.set(mm); }
    for (let p = 0; p < N; p++) dst[p] = mask[p] && tmp2[p] > 1e-6 ? tmp[p] / tmp2[p] : 0;
  };
  // 잡티를 충분히 줄인 색 → 색감(밝기와 무관) 계산용
  const rgbS = [new Float32Array(N), new Float32Array(N), new Float32Array(N)];
  for (let c = 0; c < 3; c++) { for (let p = 0; p < N; p++) Ms[p] = px[p * 4 + c]; blurM(Ms, rgbS[c], 2, 2); }
  const lumS = new Float32Array(N), c1 = new Float32Array(N), c2 = new Float32Array(N);
  for (let p = 0; p < N; p++) {
    const l = (rgbS[0][p] + rgbS[1][p] + rgbS[2][p]) / 3, k = 100 / (l + 10);
    lumS[p] = l; c1[p] = (rgbS[0][p] - rgbS[2][p]) * k; c2[p] = (rgbS[0][p] + rgbS[2][p] - 2 * rgbS[1][p]) * k;
  }
  // 아주 어두운 곳(주변 밝은 곳의 절반 미만)은 색감을 믿기 어려움 → 나중에 주변 무리를 따름
  const R2 = Math.max(6, Math.round((gy1 - gy0) * 0.03));
  const mx = new Float32Array(N);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let m = 0; for (let d = -R2; d <= R2; d++) { const xx = x + d; if (xx >= 0 && xx < W && mask[y * W + xx]) m = Math.max(m, lumS[y * W + xx]); } T[y * W + x] = m; }
  for (let x = 0; x < W; x++) for (let y = 0; y < H; y++) { let m = 0; for (let d = -R2; d <= R2; d++) { const yy = y + d; if (yy >= 0 && yy < H) m = Math.max(m, T[yy * W + x]); } mx[y * W + x] = m; }
  const reliable = new Uint8Array(N);
  for (let p = 0; p < N; p++) if (mask[p] && lumS[p] >= 6 && lumS[p] >= 0.5 * mx[p]) reliable[p] = 1;
  const D = 3;
  const fe = (p: number, o: Float64Array | number[], oi: number) => { o[oi] = c1[p]; o[oi + 1] = c2[p]; o[oi + 2] = 12 * Math.log(lumS[p] + 12); };
  const idx: number[] = [];
  const step = Math.max(1, Math.round(Math.sqrt(nOn / 20000)));
  for (let p = 0; p < N; p += step) if (reliable[p]) idx.push(p);
  const ns = idx.length;
  if (ns < 100) return null;
  const Sf = new Float64Array(ns * D);
  for (let i = 0; i < ns; i++) fe(idx[i], Sf, i * D);
  const d2 = (a: Float64Array | number[], ai: number, b: Float64Array | number[], bi: number) => { let s = 0; for (let k = 0; k < D; k++) { const d = a[ai + k] - b[bi + k]; s += d * d; } return s; };
  let seed = 12345;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
  let K = 7;
  let C: number[] = [];
  {
    const first = Math.floor(rnd() * ns);
    for (let k = 0; k < D; k++) C.push(Sf[first * D + k]);
    const md = new Float64Array(ns).fill(Infinity);
    while (C.length / D < K) {
      const last = C.length / D - 1;
      let tot = 0;
      for (let i = 0; i < ns; i++) { md[i] = Math.min(md[i], d2(Sf, i * D, C, last * D)); tot += md[i]; }
      let r = rnd() * tot, pick = ns - 1;
      for (let i = 0; i < ns; i++) { r -= md[i]; if (r <= 0) { pick = i; break; } }
      for (let k = 0; k < D; k++) C.push(Sf[pick * D + k]);
    }
  }
  const asg = new Int32Array(ns);
  const assign = () => { for (let i = 0; i < ns; i++) { let m = Infinity, mi = 0; for (let c = 0; c < K; c++) { const d = d2(Sf, i * D, C, c * D); if (d < m) { m = d; mi = c; } } asg[i] = mi; } };
  for (let it = 0; it < 15; it++) {
    assign();
    const acc = new Float64Array(K * (D + 1));
    for (let i = 0; i < ns; i++) { const c = asg[i]; for (let k = 0; k < D; k++) acc[c * (D + 1) + k] += Sf[i * D + k]; acc[c * (D + 1) + D]++; }
    for (let c = 0; c < K; c++) if (acc[c * (D + 1) + D] > 0) for (let k = 0; k < D; k++) C[c * D + k] = acc[c * (D + 1) + k] / acc[c * (D + 1) + D];
  }
  assign();
  {
    const cnt = new Array(K).fill(0);
    for (let i = 0; i < ns; i++) cnt[asg[i]]++;
    for (let c = K - 1; c >= 0; c--) if (cnt[c] === 0) { C.splice(c * D, D); cnt.splice(c, 1); K--; }
    for (;;) {
      let pa = -1, pb = -1, pd = Infinity;
      for (let a2 = 0; a2 < K; a2++) for (let b2 = a2 + 1; b2 < K; b2++) {
        let score = Math.sqrt(d2(C, a2 * D, C, b2 * D));
        const cd = Math.hypot(C[a2 * D] - C[b2 * D], C[a2 * D + 1] - C[b2 * D + 1]);
        const chromatic = Math.min(Math.hypot(C[a2 * D], C[a2 * D + 1]), Math.hypot(C[b2 * D], C[b2 * D + 1])) > 25;
        if (chromatic && cd < 11) score = Math.min(score, cd);
        if (Math.min(cnt[a2], cnt[b2]) < ns * 0.012) score *= 0.3;
        if (score < pd) { pd = score; pa = a2; pb = b2; }
      }
      if (pa < 0 || pd > 9) break;
      const wa = cnt[pa], wb = cnt[pb];
      for (let k = 0; k < D; k++) C[pa * D + k] = (C[pa * D + k] * wa + C[pb * D + k] * wb) / Math.max(1, wa + wb);
      cnt[pa] = wa + wb;
      C.splice(pb * D, D); cnt.splice(pb, 1); K--;
      if (K === 1) break;
    }
  }
  // 믿을 만한 픽셀은 가장 가까운 무리, 아주 어두운 픽셀은 가까운 이웃 무리를 이어받음
  let lab = new Int8Array(N).fill(-1);
  const o = new Float64Array(D);
  const queue: number[] = [];
  for (let p = 0; p < N; p++) {
    if (!reliable[p]) continue;
    fe(p, o, 0);
    let m = Infinity, mi = 0;
    for (let c = 0; c < K; c++) { const d = d2(o, 0, C, c * D); if (d < m) { m = d; mi = c; } }
    lab[p] = mi; queue.push(p);
  }
  for (let qi = 0; qi < queue.length; qi++) {
    const q = queue[qi], x = q % W, y = (q / W) | 0;
    for (const r of [x > 0 ? q - 1 : -1, x < W - 1 ? q + 1 : -1, y > 0 ? q - W : -1, y < H - 1 ? q + W : -1]) {
      if (r < 0 || !mask[r] || lab[r] >= 0) continue;
      lab[r] = lab[q]; queue.push(r);
    }
  }
  const relabel = () => {
    // 다수결 (7x7, 두 번)
    const votes = new Int32Array(K);
    for (let pass = 0; pass < 2; pass++) {
      const nl = new Int8Array(lab);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const p = y * W + x;
        if (lab[p] < 0) continue;
        votes.fill(0);
        for (let dy = -3; dy <= 3; dy++) { const yy = y + dy; if (yy < 0 || yy >= H) continue; for (let dx = -3; dx <= 3; dx++) { const xx = x + dx; if (xx < 0 || xx >= W) continue; const l = lab[yy * W + xx]; if (l >= 0) votes[l]++; } }
        let bm = lab[p], bv = votes[bm];
        for (let c = 0; c < K; c++) if (votes[c] > bv) { bv = votes[c]; bm = c; }
        nl[p] = bm;
      }
      lab = nl;
    }
    // 잘게 흩어진 조각(주름 그늘·반사) → 둘레에서 가장 많이 닿은 무리
    const minA = Math.max(30, nOn * 0.012);
    const seen = new Uint8Array(N);
    const stack: number[] = [], comp: number[] = [];
    const nb = new Int32Array(K);
    for (let p0 = 0; p0 < N; p0++) {
      if (seen[p0] || lab[p0] < 0) continue;
      const l0 = lab[p0];
      stack.length = 0; comp.length = 0; nb.fill(0);
      stack.push(p0); seen[p0] = 1;
      while (stack.length) {
        const q = stack.pop()!;
        comp.push(q);
        const x = q % W, y = (q / W) | 0;
        for (const r of [x > 0 ? q - 1 : -1, x < W - 1 ? q + 1 : -1, y > 0 ? q - W : -1, y < H - 1 ? q + W : -1]) {
          if (r < 0 || lab[r] < 0) continue;
          if (lab[r] !== l0) { nb[lab[r]]++; continue; }
          if (!seen[r]) { seen[r] = 1; stack.push(r); }
        }
      }
      if (comp.length >= minA) continue;
      let bm = -1, bv = 0;
      for (let c = 0; c < K; c++) if (nb[c] > bv) { bv = nb[c]; bm = c; }
      if (bm >= 0) for (const q of comp) lab[q] = bm;
    }
  };
  relabel();
  // 그늘 = 밝기 / 무리 고유 밝기 → 크게 흐린 부드러운 조명. 밝게 비친 쪽(75%) 기준으로 무리 대표색
  const Sh = new Float32Array(N);
  let rep: RGB[] = [];
  const computeRep = () => {
    const alb: number[] = [];
    for (let c = 0; c < K; c++) {
      const v: number[] = [];
      for (let p = 0; p < N; p += 2) if (lab[p] === c && reliable[p]) v.push(lumS[p] + 3);
      v.sort((x, y) => x - y);
      alb.push(v.length ? v[Math.floor(v.length * 0.72)] : 50);
    }
    for (let p = 0; p < N; p++) Ms[p] = mask[p] && lab[p] >= 0 ? (lumS[p] + 3) / alb[lab[p]] : 0;
    blurM(Ms, Sh, Math.max(4, Math.round((gy1 - gy0) * 0.03)), 3);
    const sv: number[] = [];
    for (let p = 0; p < N; p += 3) if (mask[p]) sv.push(Sh[p]);
    sv.sort((a2, b2) => a2 - b2);
    const Sref = sv[Math.floor(sv.length * 0.75)] || 1;
    rep = [];
    for (let c = 0; c < K; c++) {
      const rs: number[] = [], gs: number[] = [], bs: number[] = [];
      for (let p = 0; p < N; p += 2) if (lab[p] === c && Sh[p] > 0.05) { const k = Sref / Sh[p]; rs.push(rgbS[0][p] * k); gs.push(rgbS[1][p] * k); bs.push(rgbS[2][p] * k); }
      const md = (a2: number[]) => { a2.sort((x, y) => x - y); return a2.length ? a2[a2.length >> 1] : 128; };
      rep.push([clamp(md(rs), 0, 255), clamp(md(gs), 0, 255), clamp(md(bs), 0, 255)]);
    }
  };
  computeRep();
  // 같은 물감(색상·채도 같음)인데 밝기만 다른 유채색 무리 = 같은 원단의 그늘 → 합침. 아주 작은 무리는 이웃으로
  for (let round = 0; round < 4; round++) {
    const cnt = new Array(K).fill(0);
    for (let p = 0; p < N; p++) if (lab[p] >= 0) cnt[lab[p]]++;
    const hsv = rep.map(([r, g, b]) => {
      const mxc = Math.max(r, g, b), mnc = Math.min(r, g, b), dl = mxc - mnc;
      let h = 0;
      if (dl > 0) h = mxc === r ? ((g - b) / dl) % 6 : mxc === g ? (b - r) / dl + 2 : (r - g) / dl + 4;
      return [h * 60 < 0 ? h * 60 + 360 : h * 60, mxc > 0 ? dl / mxc : 0, mxc];
    });
    let pa = -1, pb = -1;
    for (let a2 = 0; a2 < K && pa < 0; a2++) for (let b2 = a2 + 1; b2 < K; b2++) {
      const tiny = Math.min(cnt[a2], cnt[b2]) < nOn * 0.015;
      const dh = Math.abs(hsv[a2][0] - hsv[b2][0]), dh2 = Math.min(dh, 360 - dh);
      const same = hsv[a2][1] > 0.18 && hsv[b2][1] > 0.18 && dh2 < 14 && Math.abs(hsv[a2][1] - hsv[b2][1]) < 0.09;
      if (same || tiny) { pa = a2; pb = b2; break; }
    }
    if (pa < 0) break;
    // 작은 쪽을 지우고 이웃 무리로 채움
    const small = cnt[pa] < cnt[pb] ? pa : pb, big = small === pa ? pb : pa;
    const tinyOnly = Math.min(cnt[pa], cnt[pb]) < nOn * 0.015;
    const qz: number[] = [];
    for (let p = 0; p < N; p++) {
      if (lab[p] === small) lab[p] = tinyOnly ? -2 : big;
      if (lab[p] >= 0) qz.push(p);
    }
    if (tinyOnly) for (let qi = 0; qi < qz.length; qi++) {
      const q = qz[qi], x = q % W, y = (q / W) | 0;
      for (const r of [x > 0 ? q - 1 : -1, x < W - 1 ? q + 1 : -1, y > 0 ? q - W : -1, y < H - 1 ? q + W : -1]) {
        if (r < 0 || lab[r] !== -2) continue;
        lab[r] = lab[q]; qz.push(r);
      }
    }
    for (let p = 0; p < N; p++) { if (lab[p] === -2) lab[p] = big; if (lab[p] > small) lab[p]--; }
    K--;
    computeRep();
  }
  // 잔결: 같은 무리 안 7x7 평균 대비 (원래 픽셀 기준)
  const tex = new Float32Array(N).fill(1);
  const A = new Float32Array(N), M = new Float32Array(N), As = new Float32Array(N), Ms2 = new Float32Array(N);
  for (let c = 0; c < K; c++) {
    for (let p = 0; p < N; p++) { const on2 = lab[p] === c ? 1 : 0; A[p] = on2 * ((px[p * 4] + px[p * 4 + 1] + px[p * 4 + 2]) / 3 + 3); M[p] = on2; }
    box(A, As, 3); box(M, Ms2, 3);
    for (let p = 0; p < N; p++) if (lab[p] === c && Ms2[p] > 48.5) tex[p] = clamp(((px[p * 4] + px[p * 4 + 1] + px[p * 4 + 2]) / 3 + 3) / (As[p] / Ms2[p]), 0.9, 1.1);
  }
  for (let p = 0; p < N; p++) {
    const l = lab[p];
    if (l < 0) continue;
    const t = tex[p];
    px[p * 4] = clamp(rep[l][0] * t, 0, 255); px[p * 4 + 1] = clamp(rep[l][1] * t, 0, 255); px[p * 4 + 2] = clamp(rep[l][2] * t, 0, 255);
  }
  return { lab, rep, K };
}

// ---------- 옷 사진 분석 ----------
interface GarmentShape {
  W: number; H: number; px: Uint8ClampedArray;
  top: number; hps: number; shoulderRow: number; hem: number;
  shoulderPx: number;
  /** 줄마다 몸통 가운데·반폭(사진 px) */
  cx: Float32Array; hw: Float32Array;
  /** 소매 색 (어깨 → 소맷단), 사진 왼쪽 = 오른팔 */
  sleeveL: RGB[]; sleeveR: RGB[];
  sleeveRows: number;
  collar: RGB[];
  base: RGB;
  /** 원단(색 무리)별 대표색, 바탕 원단 번호, 픽셀마다 원단 번호 */
  rep: RGB[]; baseLab: number; lab: Int8Array | null;
  /** 사진 줄마다 앞판 가로 띠(패널·줄무늬)의 원단 번호(-1 = 바탕), 띠 반폭 비율(1 = 옆선까지) */
  rowLab: Int8Array; bandHalf: Float32Array;
  /** 띠 경계 줄 (사진 px) */
  edgeRows: number[];
  /** 소매에도 줄무늬가 있으면 몸통 띠도 뒤까지 감음 */
  wrap: boolean;
  /** 바탕·띠가 아닌 작은 무늬(로고 등) 원단 */
  isDetail: Uint8Array;
  /** 원단별 실제 결 (사진에서 그 원단만 있는 조각의 밝기 비율) */
  tiles: { w: number; h: number; d: Float32Array }[];
}

export async function analyzeShape(src: string): Promise<GarmentShape> {
  const img = await loadImage(src);
  const W = img.naturalWidth || img.width, H = img.naturalHeight || img.height;
  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(img, 0, 0);
  const px = ctx.getImageData(0, 0, W, H).data;
  const on = (x: number, y: number) => px[(y * W + x) * 4 + 3] > 128;
  // 작은 밝은 점(장식 흔적·반사) 지우기: 주변 중간 밝기보다 훨씬 밝으면 주변 색으로
  {
    const lum = new Float32Array(W * H);
    for (let p2 = 0; p2 < W * H; p2++) lum[p2] = (px[p2 * 4] + px[p2 * 4 + 1] + px[p2 * 4 + 2]) / 3;
    const fix: [number, number][] = [];
    for (let y = 2; y < H - 2; y++) for (let x = 2; x < W - 2; x++) {
      const p2 = y * W + x;
      if (!on(x, y) || lum[p2] < 60) continue;
      const v: number[] = [];
      for (let dy2 = -4; dy2 <= 4; dy2 += 2) for (let dx2 = -4; dx2 <= 4; dx2 += 2) { const xx = x + dx2, yy = y + dy2; if (xx >= 0 && yy >= 0 && xx < W && yy < H && on(xx, yy)) v.push(lum[yy * W + xx]); }
      v.sort((a, b) => a - b);
      const med = v[v.length >> 1];
      if (lum[p2] > med + 45) {
        let best = p2, bd = 1e9;
        for (let dy2 = -4; dy2 <= 4; dy2 += 2) for (let dx2 = -4; dx2 <= 4; dx2 += 2) {
          const xx = x + dx2, yy = y + dy2;
          if (xx < 0 || yy < 0 || xx >= W || yy >= H || !on(xx, yy)) continue;
          const dd = Math.abs(lum[yy * W + xx] - med);
          if (dd < bd) { bd = dd; best = yy * W + xx; }
        }
        fix.push([p2, best]);
      }
    }
    for (const [a, b] of fix) for (let k = 0; k < 3; k++) px[a * 4 + k] = px[b * 4 + k];
  }
  const lum0 = new Float32Array(W * H);
  for (let p2 = 0; p2 < W * H; p2++) lum0[p2] = (px[p2 * 4] + px[p2 * 4 + 1] + px[p2 * 4 + 2]) / 3;
  const fl = flattenShading(px, W, H);
  const ext: [number, number][] = [];
  for (let y = 0; y < H; y++) {
    let a = -1, b = -1;
    for (let x = 0; x < W; x++) if (on(x, y)) { if (a < 0) a = x; b = x; }
    ext.push([a, b]);
  }
  let top = 0, bot = H - 1;
  while (top < H - 1 && ext[top][0] < 0) top++;
  while (bot > top && ext[bot][0] < 0) bot--;
  const gh = Math.max(1, bot - top);
  const width = (y: number) => (ext[y][0] < 0 ? 0 : ext[y][1] - ext[y][0] + 1);
  // 목(깃) 폭 → 폭이 1.6배 넘게 넓어지는 줄 = 목 옆 어깨점(HPS)
  const tw: number[] = [];
  for (let i = 0; i < Math.max(3, Math.round(gh * 0.04)); i++) tw.push(width(Math.min(bot, top + i)));
  tw.sort((a, b) => a - b);
  const collarW = Math.max(4, tw[tw.length >> 1]);
  let hps = top;
  while (hps < bot && width(hps) < collarW * 1.6) hps++;
  if (hps - top > gh * 0.3) hps = top;
  // 어깨 끝 줄: 어깨 경사(폭이 빠르게 넓어짐)가 끝나는 곳
  const step = Math.max(2, Math.round(gh * 0.03));
  let shoulderRow = Math.min(bot, hps + Math.round(gh * 0.15));
  for (let y = hps + step; y < hps + gh * 0.45 && y + step < bot; y++) {
    const slope = (width(y + step) - width(y)) / step;
    if (slope < 0.6 && width(y) > collarW * 2.2) { shoulderRow = y; break; }
  }
  const shoulderPx = Math.max(10, width(shoulderRow));
  const hem = bot;
  // 몸통 띠: 어깨 폭의 86%, 줄마다 가운데 = 바깥 끝의 가운데
  const cx = new Float32Array(H), hw = new Float32Array(H);
  for (let y = 0; y < H; y++) {
    const yy = clamp(y, top, bot);
    const e = ext[yy][0] < 0 ? ext[shoulderRow] : ext[yy];
    cx[y] = (e[0] + e[1]) / 2;
    hw[y] = y < shoulderRow ? Math.min(width(yy) / 2, shoulderPx * 0.43) : shoulderPx * 0.43;
  }
  const colAt = (x: number, y: number): RGB => { const i = (y * W + x) * 4; return [px[i], px[i + 1], px[i + 2]]; };
  const median = (cols: RGB[]): RGB | null => {
    if (!cols.length) return null;
    const m = [0, 1, 2].map((k) => { const v = cols.map((q) => q[k]).sort((a, b) => a - b); return v[v.length >> 1]; });
    return [m[0], m[1], m[2]];
  };
  const cdist = (a: RGB, b: RGB) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2]);
  // 소매: 몸통 띠 바깥 (어깨 줄부터)
  const sleeve = (side: -1 | 1) => {
    const cols: RGB[] = [];
    let last = shoulderRow;
    for (let y = Math.max(hps, shoulderRow - Math.round(gh * 0.05)); y <= bot; y++) {
      const pts: RGB[] = [];
      const lim = side < 0 ? cx[y] - hw[y] * 1.02 : cx[y] + hw[y] * 1.02;
      for (let x = 0; x < W; x++) if (on(x, y) && (side < 0 ? x < lim : x > lim)) pts.push(colAt(x, y));
      const m = pts.length > 2 ? median(pts) : null;
      if (m) { cols.push(m); last = y; }
    }
    return { cols, rows: last - shoulderRow };
  };
  const sL = sleeve(-1), sR = sleeve(1);
  // 소매 줄 중 튀는 색(가장자리 번짐 등)은 소매 전체 중간값으로
  for (const sv of [sL, sR]) {
    const m = median(sv.cols);
    if (m) for (let i = 0; i < sv.cols.length; i++) if (Math.abs(sv.cols[i][0] - m[0]) + Math.abs(sv.cols[i][1] - m[1]) + Math.abs(sv.cols[i][2] - m[2]) > 45) sv.cols[i] = m;
  }
  const collar: RGB[] = [];
  for (let y = top; y < Math.max(hps, top + 1); y++) {
    const pts: RGB[] = [];
    for (let x = Math.max(0, Math.round(cx[y] - collarW / 2)); x <= Math.min(W - 1, Math.round(cx[y] + collarW / 2)); x++) if (on(x, y)) pts.push(colAt(x, y));
    const m = median(pts);
    if (m) collar.push(m);
  }
  // ---- 원단 무리: 가장 넓은 무리 = 바탕 ----
  const lab = fl?.lab ?? null;
  const rep: RGB[] = fl ? fl.rep.map((q) => [q[0], q[1], q[2]] as RGB) : [];
  const K = rep.length;
  let baseLab = 0;
  let base: RGB;
  if (lab && K) {
    const cnt = new Array(K).fill(0);
    for (let y = hps; y <= bot; y++) for (let x = 0; x < W; x++) { const l = lab[y * W + x]; if (l >= 0) cnt[l]++; }
    for (let c2 = 1; c2 < K; c2++) if (cnt[c2] > cnt[baseLab]) baseLab = c2;
    base = rep[baseLab];
  } else {
    const all: RGB[] = [];
    for (let y = hps; y <= bot; y += 3) for (let x = 0; x < W; x += 3) if (on(x, y)) all.push(colAt(x, y));
    base = median(all) ?? [80, 80, 80];
    rep.push(base);
  }
  const nearestLab = (q: RGB) => { let m = Infinity, mi = baseLab; for (let c2 = 0; c2 < rep.length; c2++) { const d = cdist(q, rep[c2]); if (d < m) { m = d; mi = c2; } } return mi; };
  // 소매·깃 색은 가장 가까운 원단 대표색으로 (얼룩 없이 깔끔하게)
  for (const sv of [sL, sR]) for (let i = 0; i < sv.cols.length; i++) sv.cols[i] = rep[nearestLab(sv.cols[i])];
  for (let i = 0; i < collar.length; i++) collar[i] = rep[nearestLab(collar[i])];
  // ---- 가로 띠: 줄마다 몸통 폭의 절반 넘게 덮는 바탕 아닌 원단 → 줄 단위로 곧게 ----
  const rowRaw = new Int8Array(H).fill(-1);
  const halfRaw = new Float32Array(H);
  if (lab) for (let y = hps; y <= bot; y++) {
    const a = Math.max(0, Math.round(cx[y] - hw[y])), b = Math.min(W - 1, Math.round(cx[y] + hw[y]));
    const cnt = new Array(K).fill(0);
    let tot = 0;
    for (let x = a; x <= b; x++) { const l = lab[y * W + x]; if (l >= 0) { cnt[l]++; tot++; } }
    let bl = -1, bv = 0;
    for (let c2 = 0; c2 < K; c2++) if (c2 !== baseLab && cnt[c2] > bv) { bv = cnt[c2]; bl = c2; }
    if (tot > 8 && bv >= 0.45 * tot) {
      rowRaw[y] = bl;
      let xl = b, xr = a;
      for (let x = a; x <= b; x++) if (lab[y * W + x] === bl) { xl = Math.min(xl, x); xr = Math.max(xr, x); }
      halfRaw[y] = (xr - xl) / Math.max(1, b - a) >= 0.8 ? 1 : Math.max(Math.abs(xl - cx[y]), Math.abs(xr - cx[y])) / Math.max(1, hw[y]);
    }
  }
  const rowLab = new Int8Array(H).fill(-1);
  const bandHalf = new Float32Array(H);
  {
    const R3 = Math.max(3, Math.round(gh * 0.012));
    const votes = new Int32Array(K + 1);
    for (let y = hps; y <= bot; y++) {
      votes.fill(0);
      for (let d = -R3; d <= R3; d++) { const yy = clamp(y + d, hps, bot); votes[rowRaw[yy] + 1]++; }
      let bm = 0;
      for (let c2 = 1; c2 <= K; c2++) if (votes[c2] > votes[bm]) bm = c2;
      rowLab[y] = bm - 1;
    }
    // 너무 얇은 띠(1.2% 미만)는 지움
    const minRun = Math.max(3, Math.round(gh * 0.012));
    for (let y = hps; y <= bot;) {
      let e = y;
      while (e + 1 <= bot && rowLab[e + 1] === rowLab[y]) e++;
      if (rowLab[y] >= 0 && e - y + 1 < minRun) for (let k = y; k <= e; k++) rowLab[k] = rowLab[y - 1] ?? -1;
      y = e + 1;
    }
    // 띠 하나마다 폭은 한 값 (중간값)
    for (let y = hps; y <= bot;) {
      let e = y;
      while (e + 1 <= bot && rowLab[e + 1] === rowLab[y]) e++;
      if (rowLab[y] >= 0) {
        const v: number[] = [];
        for (let k = y; k <= e; k++) if (rowRaw[k] === rowLab[y]) v.push(halfRaw[k]);
        v.sort((p2, q2) => p2 - q2);
        const hv = v.length ? v[v.length >> 1] : 1;
        for (let k = y; k <= e; k++) bandHalf[k] = hv;
      }
      y = e + 1;
    }
  }
  const edgeRows: number[] = [];
  for (let y = hps + 1; y <= bot; y++) if (rowLab[y] !== rowLab[y - 1]) edgeRows.push(y - 0.5);
  // 소매 색이 두 가지 이상으로 번갈아 나오면 = 몸 전체를 도는 줄무늬
  let wrap = false;
  {
    const cnt = new Map<RGB, number>();
    for (const q of [...sL.cols, ...sR.cols]) cnt.set(q, (cnt.get(q) ?? 0) + 1);
    const tot = sL.cols.length + sR.cols.length;
    let big = 0;
    for (const v of cnt.values()) if (v > tot * 0.15) big++;
    wrap = big >= 2;
  }
  const isDetail = new Uint8Array(Math.max(1, K));
  for (let c2 = 0; c2 < K; c2++) isDetail[c2] = c2 !== baseLab && !rowLab.includes(c2) ? 1 : 0;
  // ---- 원단별 결: 그 원단만 있고 주름·그늘이 가장 적은(밝기 고른) 조각 → 밝기 비율 ----
  const tiles: { w: number; h: number; d: Float32Array }[] = [];
  const R4 = 4;
  const sizes: [number, number][] = [[80, 48], [64, 64], [88, 32], [48, 48], [64, 24], [36, 36], [48, 18], [28, 28], [32, 14], [20, 20], [14, 14]];
  const W1 = W + 1;
  const II = new Float64Array(W1 * (H + 1)), L1 = new Float64Array(W1 * (H + 1)), L2 = new Float64Array(W1 * (H + 1));
  for (let y = 0; y < H; y++) { let a2 = 0, b2 = 0; for (let x = 0; x < W; x++) { const v = lum0[y * W + x]; a2 += v; b2 += v * v; L1[(y + 1) * W1 + x + 1] = L1[y * W1 + x + 1] + a2; L2[(y + 1) * W1 + x + 1] = L2[y * W1 + x + 1] + b2; } }
  const rect = (A: Float64Array, x0: number, y0: number, w: number, h: number) => A[(y0 + h) * W1 + x0 + w] - A[y0 * W1 + x0 + w] - A[(y0 + h) * W1 + x0] + A[y0 * W1 + x0];
  for (let c2 = 0; c2 < Math.max(1, K); c2++) {
    for (let y = 0; y < H; y++) { let rs = 0; for (let x = 0; x < W; x++) { rs += lab ? (lab[y * W + x] === c2 ? 1 : 0) : on(x, y) ? 1 : 0; II[(y + 1) * W1 + x + 1] = II[y * W1 + x + 1] + rs; } }
    let found: [number, number, number, number] | null = null;
    for (const [sw0, sh0] of sizes) {
      // 가장자리 흐림이 한쪽으로 치우치지 않게 R4 만큼 넓은 창이 통째로 그 원단이어야 함
      const sw = Math.min(sw0, W - 2 * R4 - 1), sh = Math.min(sh0, H - 2 * R4 - 1), ew = sw + 2 * R4, eh = sh + 2 * R4;
      if (sw < 8 || sh < 8) continue;
      let best = Infinity, bx = 0, by = 0;
      for (let y = 0; y + eh < H; y += 2) for (let x = 0; x + ew < W; x += 2) {
        if (rect(II, x, y, ew, eh) < ew * eh * 0.995) continue;
        const n2 = sw * sh, m1 = rect(L1, x + R4, y + R4, sw, sh) / n2;
        const vr = rect(L2, x + R4, y + R4, sw, sh) / n2 - m1 * m1;
        const sc = vr / ((m1 + 15) * (m1 + 15));
        if (sc < best) { best = sc; bx = x + R4; by = y + R4; }
      }
      if (best < Infinity) { found = [bx, by, sw, sh]; break; }
    }
    if (!found) { tiles.push({ w: 1, h: 1, d: new Float32Array([1]) }); continue; }
    const [bx, by, tw2, th2] = found;
    const d = new Float32Array(tw2 * th2);
    for (let y = 0; y < th2; y++) for (let x = 0; x < tw2; x++) {
      const X = bx + x, Y0 = by + y;
      const mloc = rect(L1, X - R4, Y0 - R4, 2 * R4 + 1, 2 * R4 + 1) / ((2 * R4 + 1) * (2 * R4 + 1));
      d[y * tw2 + x] = clamp(1 + ((lum0[Y0 * W + X] + 15) / (mloc + 15) - 1) * 0.6, 0.92, 1.08);
    }
    tiles.push({ w: tw2, h: th2, d });
  }
  return { W, H, px, top, hps, shoulderRow, hem, shoulderPx, cx, hw, sleeveL: sL.cols, sleeveR: sR.cols, sleeveRows: Math.max(sL.rows, sR.rows), collar, base, rep, baseLab, lab, rowLab, bandHalf, edgeRows, wrap, isDetail, tiles };
}

// ---------- 아바타 ----------
/** 관절 정보가 없는 아바타: 키 비율로 대략 */
function guessJoints(F: Float32Array, n: number, S: number, H: number): RealJoints {
  let sx = 0, sz = 0, c = 0;
  for (let i = 0; i < n; i++) { const y = F[i * S + 1]; if (y > 0.6 * H && y < 0.75 * H) { sx += F[i * S]; sz += F[i * S + 2]; c++; } }
  const cx = c ? sx / c : 0, cz = c ? sz / c : 0;
  const shY = 0.78 * H, elY = 0.638 * H, wrY = 0.502 * H, w = 0.1 * H;
  return { shR: [cx - w, shY, cz], shL: [cx + w, shY, cz], elR: [cx - w - 0.03, elY, cz], elL: [cx + w + 0.03, elY, cz], wrR: [cx - w - 0.06, wrY, cz], wrL: [cx + w + 0.06, wrY, cz] };
}

/** 점 → 팔 선 위 위치: s = 어깨에서 거리, d = 축까지 거리 */
function armParam(q: V3, chain: V3[]) {
  let best = { s: 0, d: Infinity }, acc = 0;
  for (let i = 0; i < chain.length - 1; i++) {
    const a = chain[i], ab = sub(chain[i + 1], a), L = len(ab);
    const t = clamp(dot(sub(q, a), ab) / (L * L), i === 0 ? -0.2 : 0, i === chain.length - 2 ? 1.3 : 1);
    const d = len(sub(q, add(a, mul(ab, t))));
    if (d < best.d) best = { s: acc + t * L, d };
    acc += L;
  }
  return best;
}

/** 팔 하나: 몸 좌표(u 옆, y 위, w 앞)의 어깨·팔꿈치·손목, 팔 굵기(링마다) */
interface Arm {
  side: 1 | 2; chainW: V3[];
  p0: V3; p1: V3; t1: V3; t2: V3; L1: number; L2: number; A: number;
  ds: number; NRs: number; NS: number; Rs: Float32Array; R0: number;
  fe1: Float32Array; fe2: Float32Array;
  oldEnd: number; skin: RGB;
}

export interface WearResult { ply: ArrayBuffer; notes: string[]; chestCm: number; /** 새로 만든 옷 점이 시작하는 번호 (그 뒤 전부 옷) */ genStart: number; /** 윗옷 치수: 옷 가슴둘레, 목 아래·밑단 높이(m) */ fit?: { garmentChestCm: number; topY: number; hemY: number } }

export async function dressRealAvatar(av: RealAvatarLike, items: ClothItem[], profile: Profile): Promise<WearResult> {
  const p = parsePly(av.ply);
  const { f32: F, n, stride: S, off } = p;
  const H = av.heightM;
  const X = off.x, Y = off.y, Z = off.z, D0 = off.f_dc_0;
  const J = av.joints ?? guessJoints(F, n, S, H);
  const notes: string[] = [];
  let fit: WearResult['fit'];
  const pos = (i: number): V3 => [F[i * S + X], F[i * S + Y], F[i * S + Z]];

  // 몸 방향: 왼쪽(사람 기준) = 오른어깨→왼어깨, 앞 = 왼쪽 × 위.  (u, y, w) 는 오른손 좌표계
  const lv = norm([J.shL[0] - J.shR[0], 0, J.shL[2] - J.shR[2]]);
  const fv: V3 = [-lv[2], 0, lv[0]];
  const toU = (q: V3) => q[0] * lv[0] + q[2] * lv[2];
  const toW = (q: V3) => q[0] * fv[0] + q[2] * fv[2];
  const world = (u: number, y: number, w: number): V3 => [u * lv[0] + w * fv[0], y, u * lv[2] + w * fv[2]];
  const uyw = (q: V3): V3 => [toU(q), q[1], toW(q)];
  const chainR: V3[] = [J.shR, J.elR, J.wrR], chainL: V3[] = [J.shL, J.elL, J.wrL];
  const shY = (J.shR[1] + J.shL[1]) / 2;
  const midU = (toU(J.shR) + toU(J.shL)) / 2;

  // 부위: 0 몸 · 1 오른팔 · 2 왼팔 · 3 머리 · 4/5 원래 옷 소매
  const kind = new Uint8Array(n);
  const lab = av.labels && av.labels.length === n ? av.labels : null;
  for (let i = 0; i < n; i++) {
    if (lab) { kind[i] = lab[i]; continue; }
    const q = pos(i);
    if (q[1] > shY + 0.1) { kind[i] = 3; continue; }
    const left = toU(q) > midU;
    const a = armParam(q, left ? chainL : chainR);
    const outward = Math.abs(toU(q) - midU) > Math.abs(toU(left ? J.shL : J.shR) - midU) * 0.8;
    if (a.d < 0.065 && a.s > 0.03 && outward) kind[i] = left ? 2 : 1;
  }

  // 몸통 단면 가운데 (1cm 줄마다, 옆(u)·앞(w) 좌표)
  const NB = Math.ceil(H / 0.01) + 2;
  const bmn = new Float32Array(NB * 2).fill(1e9), bmx = new Float32Array(NB * 2).fill(-1e9);
  for (let i = 0; i < n; i++) {
    if (kind[i] !== 0) continue;
    const q = pos(i), b = clamp(Math.round(q[1] / 0.01), 0, NB - 1), u = toU(q), w = toW(q);
    bmn[b * 2] = Math.min(bmn[b * 2], u); bmx[b * 2] = Math.max(bmx[b * 2], u);
    bmn[b * 2 + 1] = Math.min(bmn[b * 2 + 1], w); bmx[b * 2 + 1] = Math.max(bmx[b * 2 + 1], w);
  }
  const cU = new Float32Array(NB), cW = new Float32Array(NB);
  for (let b = 0; b < NB; b++) {
    let su = 0, sw = 0, c = 0;
    for (let k = -4; k <= 4; k++) {
      const bb = b + k;
      if (bb < 0 || bb >= NB || bmn[bb * 2] > 1e8) continue;
      su += (bmn[bb * 2] + bmx[bb * 2]) / 2; sw += (bmn[bb * 2 + 1] + bmx[bb * 2 + 1]) / 2; c++;
    }
    cU[b] = c ? su / c : midU; cW[b] = c ? sw / c : 0;
  }
  const centerAt = (y: number): [number, number] => { const b = clamp(Math.round(y / 0.01), 0, NB - 1); return [cU[b], cW[b]]; };

  // 목 축·목 옆 어깨점 높이
  let nu = 0, nw = 0, nc = 0;
  for (let i = 0; i < n; i++) { if (kind[i] !== 3) continue; const q = pos(i); if (q[1] > shY + 0.085 && q[1] < shY + 0.125) { nu += toU(q); nw += toW(q); nc++; } }
  const neckU = nc ? nu / nc : midU, neckW = nc ? nw / nc : 0;
  const nearNeckY: number[] = [];
  for (let i = 0; i < n; i++) {
    if (kind[i] !== 0) continue;
    const q = pos(i);
    if (q[1] > shY && Math.hypot(toU(q) - neckU, toW(q) - neckW) < 0.11) nearNeckY.push(q[1]);
  }
  nearNeckY.sort((a, b) => a - b);
  const topY = nearNeckY.length > 20 ? nearNeckY[Math.floor(nearNeckY.length * 0.97)] : shY + 0.09;
  const chinY = av.headY - 0.1;

  // ---- 목: 1cm 높이마다 가운데(5~95% 양 끝의 가운데)·둘레 → 앞으로 기운 목도 따라감 ----
  const NNA = 72, nb0 = topY - 0.1;
  const NNB = Math.max(2, Math.ceil((chinY + 0.02 - nb0) / 0.01) + 1);
  const nCu = new Float32Array(NNB), nCw = new Float32Array(NNB), nR = new Float32Array(NNB * NNA);
  {
    const pts: V3[][] = Array.from({ length: NNB }, () => []);
    for (let i = 0; i < n; i++) {
      const k = kind[i];
      if (k !== 3 && k !== 0) continue;
      const y = F[i * S + Y];
      if (y < nb0 - 0.01 || y > chinY + 0.03) continue;
      const q = pos(i);
      if (Math.hypot(toU(q) - neckU, toW(q) - neckW) > 0.16) continue;
      const b = Math.round((y - nb0) / 0.01);
      for (const bb of [b - 1, b, b + 1]) if (bb >= 0 && bb < NNB) pts[bb].push([toU(q), y, toW(q)]);
    }
    const bTop = clamp(Math.round((topY + 0.005 - nb0) / 0.01), 0, NNB - 1);
    let pu = neckU, pw = neckW;
    let prevR: Float32Array | null = null;
    for (let b = bTop; b < NNB; b++) {
      const near = pts[b].filter((q) => Math.hypot(q[0] - pu, q[2] - pw) < 0.1);
      if (near.length > 50) {
        const us = near.map((q) => q[0]).sort((a, c2) => a - c2), ws = near.map((q) => q[2]).sort((a, c2) => a - c2);
        const pc = (a: number[], f: number) => a[Math.floor(a.length * f)];
        pu = (pc(us, 0.05) + pc(us, 0.95)) / 2; pw = (pc(ws, 0.05) + pc(ws, 0.95)) / 2;
      }
      nCu[b] = pu; nCw[b] = pw;
      const ring = near.filter((q) => Math.hypot(q[0] - pu, q[2] - pw) < 0.085).map((q) => [q[0] - pu, q[2] - pw] as [number, number]);
      const r = ring.length > 40 ? hullRadii(ring, NNA) : null;
      if (r) { for (let i = 0; i < NNA; i++) r[i] = clamp(r[i], 0.045, 0.075); prevR = r; }
      nR.set(prevR ?? new Float32Array(NNA).fill(0.06), b * NNA);
    }
    for (let b = 0; b < bTop; b++) { nCu[b] = nCu[bTop]; nCw[b] = nCw[bTop]; nR.copyWithin(b * NNA, bTop * NNA, bTop * NNA + NNA); }
    // 높이 방향 살짝 부드럽게 (가운데·둘레)
    const sm = (a: Float32Array) => { const t = new Float32Array(a); for (let b = 1; b < NNB - 1; b++) a[b] = (t[b - 1] + 2 * t[b] + t[b + 1]) / 4; };
    sm(nCu); sm(nCw);
    nR.set(smoothGrid(nR, NNB, NNA, 1, 3));
  }
  /** 목 높이 y 의 가운데 (선형 보간) */
  const neckCenter = (y: number, out: Float64Array) => {
    let b = (y - nb0) / 0.01; if (b < 0) b = 0; if (b > NNB - 1.001) b = NNB - 1.001;
    const b0 = Math.floor(b), fb = b - b0;
    out[0] = nCu[b0] + (nCu[b0 + 1] - nCu[b0]) * fb; out[1] = nCw[b0] + (nCw[b0 + 1] - nCw[b0]) * fb;
    return b;
  };
  const neckR = (b: number, th: number) => {
    const b0 = Math.floor(b), fb = b - b0;
    let fi = ((th + Math.PI) / (2 * Math.PI)) * NNA - 0.5; if (fi < 0) fi += NNA;
    const i0 = Math.floor(fi) % NNA, i1 = (i0 + 1) % NNA, fa = fi - Math.floor(fi);
    const a0 = nR[b0 * NNA + i0] + (nR[b0 * NNA + i1] - nR[b0 * NNA + i0]) * fa;
    const a1 = nR[(b0 + 1) * NNA + i0] + (nR[(b0 + 1) * NNA + i1] - nR[(b0 + 1) * NNA + i0]) * fa;
    return a0 + (a1 - a0) * fb;
  };

  // 가슴 둘레 실측 (어깨 관절 10cm 아래 단면)
  const chestY = shY - 0.1;
  const [ccu, ccw] = centerAt(chestY);
  const sl: [number, number][] = [];
  for (let i = 0; i < n; i++) if (kind[i] === 0 && Math.abs(F[i * S + Y] - chestY) < 0.006) { const q = pos(i); sl.push([toU(q) - ccu, toW(q) - ccw]); }
  const hr = hullRadii(sl, 180);
  let perim = 0;
  if (hr) for (let i = 0; i < 180; i++) {
    const a = ((i + 0.5) / 180) * 2 * Math.PI, b = ((i + 1.5) / 180) * 2 * Math.PI, r2 = hr[(i + 1) % 180];
    perim += Math.hypot(r2 * Math.sin(b) - hr[i] * Math.sin(a), r2 * Math.cos(b) - hr[i] * Math.cos(a));
  }
  // 원래 입던 옷 두께만큼 빼서 몸 둘레로
  const chestCm = perim ? perim * 100 - 3 : 0;

  // 결과: 숨길 원래 점 표시 + 새로 만든 옷 점
  const hide = new Uint8Array(n);
  const gen: number[] = [];
  const light = norm([0.3, 0.8, 0.55]);
  const lumOf = (i: number) => ((F[i * S + D0] + F[i * S + D0 + 1] + F[i * S + D0 + 2]) / 3) * C0 + 0.5;

  // ---- 원래 영상의 큰 조명(밝은 쪽·그늘)만 새 옷에 옮기기 ----
  // 원래 입던 상의 점들의 밝기를 3cm 칸에 모아 넓게 퍼뜨림 → 옛 옷의 잔주름은 안 옮겨지고 빛 방향만
  const rowLum: number[][] = Array.from({ length: NB }, () => []);
  for (let i = 0; i < n; i += 3) if (kind[i] === 0) { const b = clamp(Math.round(F[i * S + Y] / 0.01), 0, NB - 1); rowLum[b].push(lumOf(i)); }
  const rowMed = rowLum.map((a) => { if (a.length < 8) return NaN; a.sort((x, y) => x - y); return a[a.length >> 1]; });
  const bChest = clamp(Math.round(chestY / 0.01), 0, NB - 1);
  const refL = [...Array(9).keys()].map((k) => rowMed[bChest - 4 + k]).filter((v) => !isNaN(v)).sort((a, b) => a - b);
  const shirtL = refL.length ? refL[refL.length >> 1] : 0.3;
  let oldHem = 0.3 * H;
  for (let b = bChest; b > 0; b--) {
    const v = rowMed[b];
    if (!isNaN(v) && (v > shirtL * 1.4 || v < shirtL / 1.4)) { oldHem = b * 0.01; break; }
  }
  const CELL = 0.03;
  const cellKey = (x: number, y: number, z: number) => ((Math.floor(x / CELL) + 512) * 1024 + (Math.floor(y / CELL) + 512)) * 1024 + (Math.floor(z / CELL) + 512);
  const lcell = new Map<number, [number, number]>();
  for (let i = 0; i < n; i++) {
    const k = kind[i];
    if (k !== 0 && k !== 4 && k !== 5) continue;
    const y = F[i * S + Y];
    if (y < oldHem + 0.015 || y > topY + 0.02) continue;
    const key = cellKey(F[i * S + X], y, F[i * S + Z]);
    const e = lcell.get(key) ?? [0, 0];
    e[0] += lumOf(i); e[1]++;
    lcell.set(key, e);
  }
  const lcache = new Map<number, number>();
  /** 원래 조명 비율 (자료 없으면 NaN) */
  const litAt = (P: V3) => {
    const key = cellKey(P[0], P[1], P[2]);
    const c = lcache.get(key);
    if (c !== undefined) return c;
    const cx = Math.floor(P[0] / CELL), cy = Math.floor(P[1] / CELL), cz = Math.floor(P[2] / CELL);
    let s = 0, w = 0;
    for (let dx = -2; dx <= 2; dx++) for (let dy2 = -2; dy2 <= 2; dy2++) for (let dz = -2; dz <= 2; dz++) {
      const e = lcell.get(((cx + dx + 512) * 1024 + (cy + dy2 + 512)) * 1024 + (cz + dz + 512));
      if (!e) continue;
      const wt = Math.exp(-(dx * dx + dy2 * dy2 + dz * dz) / 2.5) * e[1];
      s += (e[0] / e[1]) * wt; w += wt;
    }
    const v = w > 3 ? clamp(Math.pow((s / w) / shirtL, 0.6), 0.7, 1.12) : NaN;
    lcache.set(key, v);
    return v;
  };
  const lambert = (nrm: V3) => 0.74 + 0.38 * Math.max(0, dot(nrm, light)) - 0.12 * Math.max(0, -nrm[1]);

  const emit = (P: V3, col: RGB, eu: V3, ev: V3, su: number, sv: number) => {
    // eu, ev = 표면 접선, 법선 = eu × ev (얇은 원반 모양 점)
    const a = norm(eu);
    const b = norm(sub(ev, mul(a, dot(ev, a))));
    const nn = cross(a, b);
    const m00 = a[0], m01 = b[0], m02 = nn[0], m10 = a[1], m11 = b[1], m12 = nn[1], m20 = a[2], m21 = b[2], m22 = nn[2];
    const tr = m00 + m11 + m22;
    let qw, qx, qy, qz;
    if (tr > 0) { const s = Math.sqrt(tr + 1) * 2; qw = 0.25 * s; qx = (m21 - m12) / s; qy = (m02 - m20) / s; qz = (m10 - m01) / s; }
    else if (m00 > m11 && m00 > m22) { const s = Math.sqrt(1 + m00 - m11 - m22) * 2; qw = (m21 - m12) / s; qx = 0.25 * s; qy = (m01 + m10) / s; qz = (m02 + m20) / s; }
    else if (m11 > m22) { const s = Math.sqrt(1 + m11 - m00 - m22) * 2; qw = (m02 - m20) / s; qx = (m01 + m10) / s; qy = 0.25 * s; qz = (m12 + m21) / s; }
    else { const s = Math.sqrt(1 + m22 - m00 - m11) * 2; qw = (m10 - m01) / s; qx = (m02 + m20) / s; qy = (m12 + m21) / s; qz = 0.25 * s; }
    gen.push(P[0], P[1], P[2], nn[0], nn[1], nn[2],
      (clamp(col[0] / 255, 0, 1) - 0.5) / C0, (clamp(col[1] / 255, 0, 1) - 0.5) / C0, (clamp(col[2] / 255, 0, 1) - 0.5) / C0,
      6, Math.log(Math.max(0.0012, su)), Math.log(Math.max(0.0012, sv)), Math.log(0.0012), qw, qx, qy, qz);
  };
  /** 격자 점들을 원반 점으로 내보내기 (맨살 채우기용) */
  const emitGrid = (G: V3[], NR: number, NA: number, colorOf: (j: number, i: number, nrm: V3, P: V3) => RGB | null, outward: (j: number, i: number) => V3) => {
    for (let j = 0; j < NR; j++) for (let i = 0; i < NA; i++) {
      const P = G[j * NA + i];
      const eu = mul(sub(G[j * NA + ((i + 1) % NA)], G[j * NA + ((i - 1 + NA) % NA)]), 0.5);
      const ev = mul(sub(G[Math.min(NR - 1, j + 1) * NA + i], G[Math.max(0, j - 1) * NA + i]), j === 0 || j === NR - 1 ? 1 : 0.5);
      let nrm = norm(cross(eu, ev));
      if (dot(nrm, outward(j, i)) < 0) nrm = mul(nrm, -1);
      if (len(eu) < 2e-4 || len(ev) < 2e-4) continue;
      const col = colorOf(j, i, nrm, P);
      if (col) emit(P, col, eu, ev, len(eu) * 0.62, Math.min(0.012, len(ev) * 0.62));
    }
  };

  // ---- 어깨 윗면 높이: 위에서 본 1cm 칸마다 몸통 맨 윗점 (부드럽게, 빈 칸 메움) ----
  const HF = 0.01, HN = 90, hfY0 = shY - 0.15;
  const hTop = new Float32Array(HN * HN).fill(-1);
  const hfU0 = midU - (HN / 2) * HF, hfW0 = -(HN / 2) * HF + (cW[clamp(Math.round(shY / 0.01), 0, NB - 1)] || 0);
  for (let i = 0; i < n; i++) {
    if (kind[i] > 2) continue; // 몸통 + 맨팔(어깨 세모근 윗면 포함), 원래 옷 소매는 뺌
    const q = pos(i);
    if (q[1] < hfY0) continue;
    const a = Math.floor((toU(q) - hfU0) / HF), b = Math.floor((toW(q) - hfW0) / HF);
    if (a < 0 || b < 0 || a >= HN || b >= HN) continue;
    hTop[b * HN + a] = Math.max(hTop[b * HN + a], q[1]);
  }
  {
    const t = new Float32Array(hTop);
    for (let b = 1; b < HN - 1; b++) for (let a = 1; a < HN - 1; a++) {
      if (t[b * HN + a] < 0) continue;
      const v: number[] = [];
      for (let db = -1; db <= 1; db++) for (let da = -1; da <= 1; da++) { const x = t[(b + db) * HN + a + da]; if (x >= 0) v.push(x); }
      v.sort((x, y) => x - y);
      hTop[b * HN + a] = v[v.length >> 1];
    }
    // 빈 칸(목 속 등): 이웃 중 낮은 값으로 4칸까지
    for (let pass = 0; pass < 4; pass++) {
      const s2 = new Float32Array(hTop);
      for (let b = 1; b < HN - 1; b++) for (let a = 1; a < HN - 1; a++) {
        if (s2[b * HN + a] >= 0) continue;
        let m = Infinity, c = 0;
        for (let db = -1; db <= 1; db++) for (let da = -1; da <= 1; da++) { const x = s2[(b + db) * HN + a + da]; if (x >= 0) { m = Math.min(m, x); c++; } }
        if (c >= 3) hTop[b * HN + a] = m;
      }
    }
    // 몸 밖(위에서 본 몸 바깥): 가장 가까운 칸 높이에서 1cm마다 1.5cm씩 올라감 → 거리장이 끊기지 않고, 몸 밖에선 제약이 사라짐
    for (let pass = 0; pass < HN; pass++) {
      const s2 = new Float32Array(hTop);
      let left = 0;
      for (let b = 0; b < HN; b++) for (let a = 0; a < HN; a++) {
        if (s2[b * HN + a] >= 0) continue;
        let m = Infinity;
        for (let db = -1; db <= 1; db++) for (let da = -1; da <= 1; da++) {
          const bb = b + db, aa = a + da;
          if (bb < 0 || aa < 0 || bb >= HN || aa >= HN) continue;
          const x = s2[bb * HN + aa];
          if (x >= 0) m = Math.min(m, x);
        }
        if (m < Infinity) hTop[b * HN + a] = m + 0.015; else left++;
      }
      if (!left) break;
    }
    for (let k = 0; k < HN * HN; k++) if (hTop[k] < 0) hTop[k] = hfY0 + 1;
    for (let pass = 0; pass < 2; pass++) {
      const s2 = new Float32Array(hTop);
      for (let b = 1; b < HN - 1; b++) for (let a = 1; a < HN - 1; a++) {
        let s = 0;
        for (let db = -1; db <= 1; db++) for (let da = -1; da <= 1; da++) s += s2[(b + db) * HN + a + da];
        hTop[b * HN + a] = s / 9;
      }
    }
  }
  const hTopAt = (u: number, w: number) => {
    let a = (u - hfU0) / HF - 0.5, b = (w - hfW0) / HF - 0.5;
    if (a < 0) a = 0; if (b < 0) b = 0; if (a > HN - 1.001) a = HN - 1.001; if (b > HN - 1.001) b = HN - 1.001;
    const a0 = Math.floor(a), b0 = Math.floor(b), fa = a - a0, fb = b - b0;
    const h00 = hTop[b0 * HN + a0], h10 = hTop[b0 * HN + a0 + 1], h01 = hTop[(b0 + 1) * HN + a0], h11 = hTop[(b0 + 1) * HN + a0 + 1];
    return (h00 * (1 - fa) + h10 * fa) * (1 - fb) + (h01 * (1 - fa) + h11 * fa) * fb;
  };

  // ---- 팔: 어깨-팔꿈치-손목 선, 링마다 굵기 (몸 좌표) ----
  const arms: Arm[] = [];
  for (const side of [1, 2] as const) {
    const chainW = side === 1 ? chainR : chainL;
    const P = chainW.map(uyw);
    const v1 = sub(P[1], P[0]), v2 = sub(P[2], P[1]);
    const L1 = len(v1), L2 = len(v2), A = L1 + L2;
    const t1 = norm(v1), t2 = norm(v2);
    const ds = 0.004, NS = 72, NRs = Math.ceil((A + 0.08) / ds) + 1;
    const fe1 = new Float32Array(NRs * 3), fe2 = new Float32Array(NRs * 3);
    for (let j = 0; j < NRs; j++) {
      const s = j * ds, wgt = smooth01(s, L1 - 0.04, L1 + 0.04);
      const T = norm(add(mul(t1, 1 - wgt), mul(t2, wgt)));
      const front: V3 = [0, 0, 1];
      const e1 = norm(sub(front, mul(T, dot(front, T)))), e2 = cross(T, e1);
      fe1.set(e1, j * 3); fe2.set(e2, j * 3);
    }
    const axis = (s: number): V3 => (s < L1 ? add(P[0], mul(t1, s)) : add(P[1], mul(t2, s - L1)));
    let oldEnd = 0;
    for (let i = 0; i < n; i++) if (kind[i] === side + 3) oldEnd = Math.max(oldEnd, armParam(pos(i), chainW).s);
    oldEnd = Math.min(oldEnd, A * 0.6);
    const rp: [number, number][][] = Array.from({ length: NRs }, () => []);
    const skin: RGB[] = [];
    for (let i = 0; i < n; i++) {
      if (kind[i] !== side) continue;
      const q = pos(i);
      const a = armParam(q, chainW);
      if (a.s > oldEnd + 0.03 && a.s < oldEnd + 0.12 && skin.length < 4000) skin.push([F[i * S + D0] * C0 * 255 + 127.5, F[i * S + D0 + 1] * C0 * 255 + 127.5, F[i * S + D0 + 2] * C0 * 255 + 127.5]);
      if (a.s < 0 || a.s > A + 0.08) continue;
      const j = clamp(Math.round(a.s / ds), 0, NRs - 1);
      const d = sub(uyw(q), axis(clamp(a.s, 0, A)));
      const e1: V3 = [fe1[j * 3], fe1[j * 3 + 1], fe1[j * 3 + 2]], e2: V3 = [fe2[j * 3], fe2[j * 3 + 1], fe2[j * 3 + 2]];
      rp[j].push([dot(d, e2), dot(d, e1)]);
    }
    const fallbackR = (s: number) => (s < L1 ? 0.052 + (0.042 - 0.052) * (Math.max(0, s) / L1) : 0.04 + (0.025 - 0.04) * clamp((s - L1) / L2, 0, 1.3)) * 1.05;
    // 링마다: 점이 둘레를 고루 덮을 때만 믿음 (한쪽만 보이는 링은 작게 잡혀 어깨에 혹·턱이 생김)
    let Rs = new Float32Array(NRs * NS);
    const okR = new Uint8Array(NRs);
    for (let j = 0; j < NRs; j++) {
      const all = [...(rp[j - 1] ?? []), ...rp[j], ...(rp[j + 1] ?? [])];
      if (all.length <= 12) continue;
      const bins = new Uint8Array(24);
      for (const [a2, b2] of all) bins[Math.min(23, Math.floor(((Math.atan2(a2, b2) + Math.PI) / (2 * Math.PI)) * 24))] = 1;
      let cov = 0;
      for (const b2 of bins) cov += b2;
      if (cov < 18) continue;
      const r = hullRadii(all, NS);
      if (!r) continue;
      let mn = Infinity, mx = 0;
      for (const v of r) { mn = Math.min(mn, v); mx = Math.max(mx, v); }
      const fb = fallbackR(j * ds);
      if (mn > fb * 0.45 && mx < fb * 2.0) { Rs.set(r, j * NS); okR[j] = 1; }
    }
    // 어깨 관절 바로 옆 링은 한쪽 점만 잡혀 너무 가늘게 나옴 → 위팔 중간 굵기의 85% 미만이면 버림
    {
      const mean = (j: number) => { let m2 = 0; for (let i = 0; i < NS; i++) m2 += Rs[j * NS + i]; return m2 / NS; };
      const ref: number[] = [];
      for (let j = Math.round(0.08 / ds); j < Math.round((L1 - 0.04) / ds) && j < NRs; j++) if (okR[j]) ref.push(mean(j));
      ref.sort((p2, q2) => p2 - q2);
      const rRef = ref.length ? ref[ref.length >> 1] : 0;
      if (rRef > 0) for (let j = 0; j < Math.round(0.12 / ds) && j < NRs; j++) if (okR[j] && mean(j) < rRef * 0.85) okR[j] = 0;
    }
    // 어깨 쪽 첫 믿을 링(뒤로 3개도 믿을 만한 곳)부터 위는 그 링 그대로, 중간 빈 링은 앞뒤 링 사이로
    let jF = -1;
    for (let j = 0; j + 3 < NRs && jF < 0; j++) if (okR[j] && okR[j + 1] && okR[j + 2] && okR[j + 3]) jF = j;
    if (jF < 0) for (let j = 0; j < NRs; j++) for (let i = 0; i < NS; i++) Rs[j * NS + i] = fallbackR(j * ds);
    else {
      for (let j = 0; j < jF; j++) Rs.copyWithin(j * NS, jF * NS, jF * NS + NS);
      for (let j = jF; j < NRs; j++) {
        if (okR[j]) continue;
        let a2 = j - 1; while (a2 > jF && !okR[a2]) a2--;
        let b2 = j + 1; while (b2 < NRs && !okR[b2]) b2++;
        if (b2 >= NRs) { Rs.copyWithin(j * NS, a2 * NS, a2 * NS + NS); continue; }
        const t = (j - a2) / (b2 - a2);
        for (let i = 0; i < NS; i++) Rs[j * NS + i] = Rs[a2 * NS + i] * (1 - t) + Rs[b2 * NS + i] * t;
      }
    }
    Rs = smoothGrid(Rs, NRs, NS, 5, 3);
    let R0 = 0;
    for (let i = 0; i < NS; i++) R0 += Rs[i] / NS;
    const med = (cs: RGB[]): RGB => { const s2 = [0, 1, 2].map((k) => { const v = cs.map((c2) => c2[k]).sort((a, b) => a - b); return v[v.length >> 1]; }); return [s2[0], s2[1], s2[2]]; };
    arms.push({ side, chainW, p0: P[0], p1: P[1], t1, t2, L1, L2, A, ds, NRs, NS, Rs, R0, fe1, fe2, oldEnd, skin: skin.length ? med(skin) : [200, 160, 135] });
  }
  /** 팔 위치 계산 결과 (메모리 할당 없이 재사용): s, 둘레 각도, 축 거리, 팔 반지름 */
  const AP = new Float64Array(4);
  const armProj = (a: Arm, u: number, y: number, w: number) => {
    const x0 = u - a.p0[0], y0 = y - a.p0[1], z0 = w - a.p0[2];
    const tp1 = x0 * a.t1[0] + y0 * a.t1[1] + z0 * a.t1[2];
    const c1 = tp1 < 0 ? 0 : tp1 > a.L1 ? a.L1 : tp1;
    const d1x = x0 - a.t1[0] * c1, d1y = y0 - a.t1[1] * c1, d1z = z0 - a.t1[2] * c1;
    const dd1 = d1x * d1x + d1y * d1y + d1z * d1z;
    const x1 = u - a.p1[0], y1 = y - a.p1[1], z1 = w - a.p1[2];
    const tp2 = x1 * a.t2[0] + y1 * a.t2[1] + z1 * a.t2[2];
    const c2 = tp2 < 0 ? 0 : tp2 > a.L2 + 0.3 ? a.L2 + 0.3 : tp2;
    const d2x = x1 - a.t2[0] * c2, d2y = y1 - a.t2[1] * c2, d2z = z1 - a.t2[2] * c2;
    const dd2 = d2x * d2x + d2y * d2y + d2z * d2z;
    let s: number, rx: number, ry: number, rz: number, dd: number;
    if (dd1 <= dd2) { s = tp1 < 0 ? tp1 : c1; rx = d1x; ry = d1y; rz = d1z; dd = dd1; }
    else { s = a.L1 + c2; rx = d2x; ry = d2y; rz = d2z; dd = dd2; }
    let fj = (s < 0 ? 0 : s) / a.ds; if (fj > a.NRs - 1.001) fj = a.NRs - 1.001;
    const jr = Math.round(fj) * 3;
    const ph = Math.atan2(rx * a.fe2[jr] + ry * a.fe2[jr + 1] + rz * a.fe2[jr + 2], rx * a.fe1[jr] + ry * a.fe1[jr + 1] + rz * a.fe1[jr + 2]);
    let fi = ((ph + Math.PI) / (2 * Math.PI)) * a.NS - 0.5; if (fi < 0) fi += a.NS;
    const i0 = Math.floor(fi) % a.NS, i1 = (i0 + 1) % a.NS, fa = fi - Math.floor(fi);
    const j0 = Math.floor(fj), fr = fj - j0, NS = a.NS, Rs = a.Rs;
    const r0 = Rs[j0 * NS + i0] + (Rs[j0 * NS + i1] - Rs[j0 * NS + i0]) * fa;
    const r1 = Rs[(j0 + 1) * NS + i0] + (Rs[(j0 + 1) * NS + i1] - Rs[(j0 + 1) * NS + i0]) * fa;
    let R = r0 + (r1 - r0) * fr;
    const dist = Math.sqrt(dd);
    if (s < 0) R += (a.R0 - R) * smooth01(-s / Math.max(1e-6, dist), 0.3, 0.9); // 어깨 끝 둥근 덮개
    AP[0] = s; AP[1] = ph; AP[2] = dist; AP[3] = R;
  };

  const tops = items.filter((it) => ['top', 'outer', 'dress', 'set'].includes(it.category));
  tops.sort((a, b) => (a.category === 'outer' ? 1 : 0) - (b.category === 'outer' ? 1 : 0));
  let layer = 0;
  for (const it of tops) {
    const g = await analyzeShape(it.image);
    const dims = garmentDims(it.size as ClothSize | undefined, profile.gender);
    const isDress = it.category === 'dress' || it.category === 'set';
    const isOuter = it.category === 'outer';
    // 사진 1px = 몇 m: 어깨 너비(사이즈표) / 사진 어깨 폭
    const m = (dims.shoulder + (isOuter ? 2 : 0)) / 100 / g.shoulderPx;
    const lenTable = (dims.length + (isDress ? 30 : 0) + (isOuter ? 3 : 0)) / 100;
    const lenPng = (g.hem - g.hps) * m;
    const garmentLen = clamp(0.5 * lenPng + 0.5 * lenTable, 0.9 * lenTable, 1.1 * lenTable);
    const hemY = Math.max(0.3 * H, topY - garmentLen * 0.92); // 몸을 따라 굽는 만큼
    const garmentChest = dims.chest + (isOuter ? 8 : 0);
    // 여유 = 옷 가슴둘레 - 지금 몸 단면(원래 옷 포함) 둘레
    const ease = (garmentChest - (chestCm ? chestCm + 3 : garmentChest - 8)) / 100;
    // 여유는 몸 둘레에 고르게 뜨지 않음: 니트·티는 어깨·가슴·배 앞에 닿고 옆·뒤로만 늘어짐 → 보이는 거리는 절반 정도
    const drape = isOuter ? 0.75 : 0.45;
    const offT = clamp((ease * drape) / (2 * Math.PI), 0.003, 0.04) + 0.003 + layer * 0.008;
    const sk = sleeveOf(it.sub) ?? (g.sleeveRows > (g.hem - g.shoulderRow) * 0.55 ? 'long' : g.sleeveRows > 6 ? 'short' : 'none');
    const sleeveLen = sk === 'long' ? dims.sleeve / 100 - 0.05 : sk === 'short' ? dims.sleeve / 100 * 0.33 : 0;
    const collarH = (g.hps - g.top) * m;
    const turtle = /터틀넥/.test(it.sub ?? '') || collarH > 0.045;
    notes.push(`${it.size ?? 'L'} · 가슴 ${garmentChest}cm(내 몸 ${Math.round(chestCm)}cm) · 총장 ${Math.round(garmentLen * 100)}cm · 소매 ${Math.round(dims.sleeve)}cm`);
    if (!fit) fit = { garmentChestCm: garmentChest, topY, hemY };

    const pngRow = (y: number) => g.hps + ((topY - y) / Math.max(0.05, topY - hemY)) * (g.hem - g.hps);
    /** 원단 결 (거울 반복), 위치는 m 단위 */
    const fabric = (a: number, b: number, lb: number = g.baseLab) => {
      const { w, h, d } = g.tiles[lb] ?? g.tiles[g.baseLab] ?? { w: 1, h: 1, d: new Float32Array([1]) };
      let x = Math.abs(a / m) % (2 * w), y = Math.abs(b / m) % (2 * h);
      if (x >= w) x = 2 * w - 1 - x;
      if (y >= h) y = 2 * h - 1 - y;
      return d[clamp(Math.floor(y), 0, h - 1) * w + clamp(Math.floor(x), 0, w - 1)];
    };
    const finish = (c: RGB, P: V3, nrm: V3, wTransfer: number, fab: number, fabAmt: number): RGB => {
      const lit = litAt(P);
      const lb = lambert(nrm);
      const f = (isNaN(lit) ? lb : wTransfer * (0.6 * lit + 0.4 * lb) + (1 - wTransfer) * lb) * (1 + (fab - 1) * fabAmt);
      return [c[0] * f, c[1] * f, c[2] * f];
    };

    // ===== 몸통 단면: 3mm 줄 × 360 각도 (가슴 아래는 천이 떨어지듯) =====
    const NA = 360, dyT = 0.003;
    const y0T = hemY - 0.05;
    const NRT = Math.max(4, Math.ceil((topY + 0.015 - y0T) / dyT) + 1);
    const rowPts: [number, number][][] = Array.from({ length: NRT }, () => []);
    for (let i = 0; i < n; i++) {
      if (kind[i] !== 0) continue;
      const yq = F[i * S + Y];
      if (yq < y0T - 0.006 || yq > topY + 0.021) continue;
      const q = pos(i);
      // 어깨 높이의 세모근(팔 굵기 안쪽, 어깨 관절 바깥)은 소매가 덮음 → 몸통 단면에서 빼야 어깨가 티셔츠 어깨처럼 부풀지 않음
      if (yq > shY - 0.13) {
        let armPt = false;
        const uq = toU(q);
        for (const a of arms) {
          // 어깨 관절보다 바깥(옆)은 팔·소매 몫 (겨드랑이 위)
          if (yq > shY - 0.11 && Math.abs(uq - midU) > Math.abs(a.p0[0] - midU) - 0.005 && Math.sign(uq - midU) === Math.sign(a.p0[0] - midU)) { armPt = true; break; }
          armProj(a, uq, yq, toW(q)); if (AP[0] > -0.005 && AP[2] < AP[3] * 1.2 + 0.006) { armPt = true; break; }
        }
        if (armPt) continue;
      }
      const [cu, cw] = centerAt(yq);
      const j = clamp(Math.round((yq - y0T) / dyT), 0, NRT - 1);
      const pt: [number, number] = [toU(q) - cu, toW(q) - cw];
      rowPts[j].push(pt);
      if (j > 0) rowPts[j - 1].push(pt);
      if (j < NRT - 1) rowPts[j + 1].push(pt);
    }
    let RT = new Float32Array(NRT * NA);
    const okRow = new Uint8Array(NRT);
    for (let j = 0; j < NRT; j++) {
      const r = rowPts[j].length > 30 ? hullRadii(rowPts[j], NA) : null;
      if (r) { RT.set(r, j * NA); okRow[j] = 1; }
    }
    // 어깨 위로 처음 비는 줄 = 몸통 맨 위 (그 위 줄을 복사해 평평한 선반을 만들지 않음)
    const jSh = clamp(Math.round((shY - y0T) / dyT), 0, NRT - 1);
    let jTop = NRT - 1;
    for (let j = jSh; j < NRT; j++) if (!okRow[j]) { jTop = Math.max(jSh, j - 1); break; }
    for (let j = 0; j <= jTop; j++) if (!okRow[j]) {
      let best = -1;
      for (let d = 1; d < NRT && best < 0; d++) { if (j - d >= 0 && okRow[j - d]) best = j - d; else if (j + d <= jTop && okRow[j + d]) best = j + d; }
      if (best >= 0) RT.copyWithin(j * NA, best * NA, best * NA + NA);
    }
    for (let j = jTop + 1; j < NRT; j++) RT.copyWithin(j * NA, jTop * NA, jTop * NA + NA);
    RT = smoothGrid(RT, NRT, NA, 4, 3);
    const jChest = clamp(Math.round((chestY - y0T) / dyT), 0, NRT - 1);
    for (let j = jChest - 1; j >= 0; j--) for (let i = 0; i < NA; i++) RT[j * NA + i] = Math.max(RT[j * NA + i], RT[(j + 1) * NA + i] - 0.35 * dyT);
    const hwRow = new Float32Array(NRT), circ = new Float32Array(NRT);
    for (let j = 0; j < NRT; j++) for (let i = 0; i < NA; i++) {
      const th = ((i + 0.5) / NA) * 2 * Math.PI - Math.PI;
      hwRow[j] = Math.max(hwRow[j], Math.abs(RT[j * NA + i] * Math.sin(th)));
      circ[j] += RT[j * NA + i] * (2 * Math.PI / NA);
    }
    const rowOf = (y: number) => clamp(Math.round((y - y0T) / dyT), 0, NRT - 1);
    /** 몸통까지 거리 (단면 + 어깨 윗면) */
    const torsoD = (u: number, y: number, w: number) => {
      let b = y / 0.01; if (b < 0) b = 0; if (b > NB - 1.001) b = NB - 1.001;
      const b0 = Math.floor(b), fb = b - b0;
      const cu = cU[b0] + (cU[b0 + 1] - cU[b0]) * fb, cw = cW[b0] + (cW[b0 + 1] - cW[b0]) * fb;
      const du = u - cu, dw = w - cw;
      const r = Math.sqrt(du * du + dw * dw);
      const th = Math.atan2(du, dw);
      let fi = ((th + Math.PI) / (2 * Math.PI)) * NA - 0.5; if (fi < 0) fi += NA;
      const i0 = Math.floor(fi) % NA, i1 = (i0 + 1) % NA, fa = fi - Math.floor(fi);
      let fj = (y - y0T) / dyT, taper = 1;
      if (fj > jTop) { taper = Math.max(0, 1 - ((fj - jTop) * dyT) / 0.012); fj = jTop; }
      if (fj < 0) fj = 0;
      const j0 = Math.min(Math.floor(fj), NRT - 2), fr = fj - j0;
      const a0 = RT[j0 * NA + i0] + (RT[j0 * NA + i1] - RT[j0 * NA + i0]) * fa;
      const a1 = RT[(j0 + 1) * NA + i0] + (RT[(j0 + 1) * NA + i1] - RT[(j0 + 1) * NA + i0]) * fa;
      const dh = r - (a0 + (a1 - a0) * fr) * taper;
      if (y < hfY0) return dh;
      const dt = y - hTopAt(u, w) - Math.max(0, hfY0 + 0.04 - y); // hfY0 근처에선 서서히 → 경계에서 끊김 없음
      return dh > 0 && dt > 0 ? Math.sqrt(dh * dh + dt * dt) : Math.max(dh, dt);
    };
    const offTAt = (y: number) => 0.003 + layer * 0.008 + (offT - 0.003 - layer * 0.008) * (1 - smooth01(y, shY - 0.05, topY)) * (1 - 0.3 * (1 - smooth01(y, hemY, hemY + 0.035)));

    // ===== 소매 =====
    const sOff = clamp(offT * 0.35, 0.004, 0.018) + layer * 0.006;
    const sleeves = sk === 'none' ? [] : arms.map((a) => ({ a, end: sk === 'long' ? Math.min(sleeveLen, a.A + 0.015) : Math.min(sleeveLen, a.A) })).filter((x) => x.end > 0.03);
    const nArm = sleeves.length;
    const excess = sleeves.length ? Math.max(0, sleeveLen - sleeves[0].a.A) : 0;
    const offAAt = (k: number, s: number) => {
      const end = sleeves[k].end;
      const cuff = sk === 'long' ? 1 - smooth01(s, end - 0.03, end) : 1;
      return 0.003 + sOff * (0.3 + 0.7 * cuff);
    };

    // ===== 목 (터틀넥) =====
    const yt = Math.min(topY + Math.max(0.035, collarH), chinY - 0.004);
    const hasNeck = turtle && yt > topY + 0.012;
    const topAt = (th: number) => yt - 0.015 * Math.max(0, Math.cos(th)); // 앞쪽은 턱 밑이라 조금 낮게
    const foldY = topY + 0.004; // 접어 내린 깃의 아래 끝
    const offN = (y: number) => 0.007 + layer * 0.006 + 0.0035 * smooth01(y, foldY - 0.002, foldY + 0.003);
    const NC = new Float64Array(2);
    const neckD = (u: number, y: number, w: number) => {
      const b = neckCenter(y, NC);
      const du = u - NC[0], dw = w - NC[1];
      const th = Math.atan2(du, dw);
      let d = Math.sqrt(du * du + dw * dw) - neckR(b, th) - offN(y);
      d = Math.max(d, topY - 0.09 - y, y - (yt + 0.025));
      return d;
    };

    // ===== 하나로 이어진 거리장 =====
    // PV: [몸통, 팔1, 팔2, 목] 거리(여유 뺀 값), [팔1 s, 팔2 s]
    const PV = new Float64Array(6);
    const field = (u: number, y: number, w: number) => {
      const dT = torsoD(u, y, w) - offTAt(y);
      PV[0] = dT; PV[1] = PV[2] = PV[3] = 1;
      let f = dT;
      for (let k = 0; k < nArm; k++) {
        const a = sleeves[k].a;
        armProj(a, u, y, w);
        const s = AP[0];
        let dA = AP[2] - AP[3] - offAAt(k, s);
        const sMax = sleeves[k].end + 0.03;
        if (s > sMax) dA = Math.max(dA, s - sMax);
        // 소매 머리가 어깨 윗면보다 솟지 않게 (어깨뽕 방지) — 어깨 윗면 자료가 있는 곳만
        if (s < 0.12 && y > hfY0) dA = Math.max(dA, y - (hTopAt(u, w) + offTAt(y) + 0.002) - 1.2 * Math.max(0, s - 0.03) - Math.max(0, hfY0 + 0.06 - y));
        PV[1 + k] = dA; PV[4 + k] = s;
        // 어깨 관절 가까이일수록 크게 이어 붙임 (겨드랑이 아래로는 작게 → 팔과 옆구리가 붙지 않음)
        const jx = u - a.p0[0], jy = y - a.p0[1], jz = w - a.p0[2];
        const dj = Math.sqrt(jx * jx + jy * jy + jz * jz);
        f = smin(f, dA, 0.006 + 0.032 * (1 - smooth01(dj, 0.06, 0.17)));
      }
      // 이어 붙인 어깨(몸통+소매)도 어깨 윗면 위로 부풀지 않게
      if (nArm && y > hfY0) f = Math.max(f, y - (hTopAt(u, w) + offTAt(y) + 0.004) - Math.max(0, hfY0 + 0.06 - y));
      if (hasNeck) {
        const dN = neckD(u, y, w);
        PV[3] = dN;
        f = smin(f, dN, 0.024);
      }
      return f;
    };

    // ---- 영역: 몸통·팔(끝 +3cm)·목 ----
    const lo: [number, number, number] = [Infinity, Infinity, Infinity], hi: [number, number, number] = [-Infinity, -Infinity, -Infinity];
    const grow = (u: number, y: number, w: number, r: number) => {
      lo[0] = Math.min(lo[0], u - r); lo[1] = Math.min(lo[1], y - r); lo[2] = Math.min(lo[2], w - r);
      hi[0] = Math.max(hi[0], u + r); hi[1] = Math.max(hi[1], y + r); hi[2] = Math.max(hi[2], w + r);
    };
    for (let j = 0; j < NRT; j += 4) {
      const y = y0T + j * dyT;
      const [cu, cw] = centerAt(y);
      let mx = 0;
      for (let i = 0; i < NA; i++) mx = Math.max(mx, RT[j * NA + i]);
      grow(cu, y, cw, mx + offT + 0.03);
    }
    for (const { a, end } of sleeves) {
      for (let s = -0.06; s <= end + 0.04; s += 0.02) {
        const P = s < a.L1 ? add(a.p0, mul(a.t1, s)) : add(a.p1, mul(a.t2, s - a.L1));
        grow(P[0], P[1], P[2], 0.1 + sOff);
      }
    }
    if (hasNeck) { const b = neckCenter(yt, NC); void b; grow(NC[0], yt + 0.03, NC[1], 0.11); }
    lo[1] = Math.max(lo[1], y0T + 0.01);

    const mesh = extractSurface(field, lo, hi, 0.006, 3, 2.2);
    const V = mesh.verts, Q = mesh.quads, nv = V.length / 3;

    // ---- 꼭짓점: 표면 위로 정확히 + 법선 + 부위 정보 + 오목한 곳 그늘 ----
    const VN = new Float32Array(nv * 3), VA = new Float32Array(nv * 7);
    const eps = 0.0015;
    for (let v = 0; v < nv; v++) {
      let x = V[v * 3], y = V[v * 3 + 1], z = V[v * 3 + 2];
      let gx = 0, gy = 1, gz = 0;
      for (let itn = 0; itn < 2; itn++) {
        const f0 = field(x, y, z);
        gx = (field(x + eps, y, z) - field(x - eps, y, z)) / (2 * eps);
        gy = (field(x, y + eps, z) - field(x, y - eps, z)) / (2 * eps);
        gz = (field(x, y, z + eps) - field(x, y, z - eps)) / (2 * eps);
        const g2 = gx * gx + gy * gy + gz * gz;
        if (g2 < 1e-8) break;
        let st = f0 / g2;
        const sl2 = Math.abs(st) * Math.sqrt(g2);
        if (sl2 > 0.004) st *= 0.004 / sl2;
        x -= st * gx; y -= st * gy; z -= st * gz;
      }
      const gl = Math.hypot(gx, gy, gz) || 1;
      const nx = gx / gl, ny = gy / gl, nz = gz / gl;
      V[v * 3] = x; V[v * 3 + 1] = y; V[v * 3 + 2] = z;
      VN[v * 3] = nx; VN[v * 3 + 1] = ny; VN[v * 3 + 2] = nz;
      field(x, y, z);
      VA[v * 7] = PV[0]; VA[v * 7 + 1] = PV[1]; VA[v * 7 + 2] = PV[2]; VA[v * 7 + 3] = PV[3]; VA[v * 7 + 4] = PV[4]; VA[v * 7 + 5] = PV[5];
      const a1 = field(x + nx * 0.01, y + ny * 0.01, z + nz * 0.01);
      const a2 = field(x + nx * 0.028, y + ny * 0.028, z + nz * 0.028);
      const occ = 0.55 * Math.max(0, 0.01 - a1) / 0.01 + 0.45 * Math.max(0, 0.028 - a2) / 0.028;
      VA[v * 7 + 6] = 1 - 0.42 * clamp(occ, 0, 1);
    }

    // ---- 접는 주름·단 처리 (표면에서 법선 방향으로 조금 밀거나 당김) ----
    const foldAmp = 0.004 * (0.5 + 0.5 * clamp(offT / 0.03, 0, 1));
    const dispTorso = (u: number, y: number, w: number) => {
      const [cu, cw] = centerAt(y);
      const th = Math.atan2(u - cu, w - cw), arc = Math.abs(th) * 0.17;
      const A = foldAmp * smooth01(chestY - y, 0.02, 0.3);
      let d = A * (0.7 * vnoise(arc / 0.045, y / 0.2) + 0.3 * vnoise(arc / 0.018 + 9.1, y / 0.09));
      d -= 0.0025 * (1 - smooth01(y - hemY, 0, 0.012)); // 밑단은 안으로 말림
      return d;
    };
    const dispArm = (k: number, u: number, y: number, w: number) => {
      const a = sleeves[k].a, end = sleeves[k].end;
      armProj(a, u, y, w);
      const s = AP[0], ph = AP[1];
      const bunch = sk === 'long' ? (0.002 + Math.min(0.0035, excess * 0.06)) * smooth01(s, end - 0.14, end - 0.04) * (1 - smooth01(s, end - 0.012, end)) : 0;
      let d = bunch * Math.sin((2 * Math.PI * s) / 0.026 + 1.2 * Math.sin(ph) + 0.8 * vnoise(ph * 1.5, s / 0.05));
      d += 0.0028 * Math.sin((2 * Math.PI * s) / 0.018 + 0.5) * Math.exp(-(((s - a.L1) / 0.035) ** 2)) * Math.max(0, Math.cos(ph));
      d += 0.0012 * vnoise(s / 0.035 + k * 5, ph * 1.3) * smooth01(s, 0.05, 0.15);
      d -= 0.002 * (1 - smooth01(end - s, 0, 0.01)); // 소맷단
      return d;
    };
    const dispNeck = (u: number, y: number, w: number) => {
      neckCenter(y, NC);
      const th = Math.atan2(u - NC[0], w - NC[1]);
      return -0.0018 * (1 - smooth01(topAt(th) - y, 0, 0.008)); // 깃 윗단 둥글게
    };
    const WT = new Float64Array(4);
    const dispAt = (u: number, y: number, w: number) => {
      let d = WT[0] > 0.01 ? WT[0] * dispTorso(u, y, w) : 0;
      for (let k = 0; k < nArm; k++) if (WT[1 + k] > 0.01) d += WT[1 + k] * dispArm(k, u, y, w);
      if (WT[3] > 0.01) d += WT[3] * dispNeck(u, y, w);
      return d;
    };

    // ---- 색 ----
    const baseLum = (g.base[0] + g.base[1] + g.base[2]) / 3;
    // 앞판 띠는 옆선(약 86°)까지, 경계는 곧고 또렷하게. 작은 무늬(로고)만 사진 그 자리에서
    const SIDE = 1.5;
    const mPerRow = (topY - hemY) / Math.max(1, g.hem - g.hps);
    const torsoLab = (u: number, y: number, w: number): number => {
      const [cu, cw] = centerAt(y);
      const th = Math.atan2(u - cu, w - cw);
      const row = pngRow(y), rr = clamp(Math.round(row), 0, g.H - 1);
      const j = rowOf(y);
      const xn = (u - cu) / Math.max(0.05, hwRow[j] + offTAt(y));
      let lb = g.baseLab;
      const L = g.rowLab[rr];
      if (L >= 0) {
        const hv = g.bandHalf[rr];
        const inside = hv >= 0.99 ? g.wrap || Math.abs(th) < SIDE : Math.abs(xn) <= hv && Math.abs(th) < SIDE;
        if (inside) lb = L;
      }
      if (g.lab && Math.abs(th) < 1.0 && Math.abs(xn) < 0.95) {
        const x = Math.round(g.cx[rr] + clamp(xn, -1, 1) * g.hw[rr] * 0.97), yy = clamp(Math.round(row), 0, g.H - 1);
        if (x >= 0 && x < g.W) { const pl = g.lab[yy * g.W + x]; if (pl >= 0 && g.isDetail[pl]) lb = pl; }
      }
      return lb;
    };
    const sleeveColor = (k: number, s: number): RGB => {
      const strip = sleeves[k].a.side === 1 ? g.sleeveL : g.sleeveR;
      const t = clamp(s / Math.max(0.05, sleeves[k].end), 0, 1);
      const sc = strip.length ? strip[clamp(Math.round(t * (strip.length - 1)), 0, strip.length - 1)] : g.base;
      const kk = Math.pow((baseLum + 3) / ((sc[0] + sc[1] + sc[2]) / 3 + 3), 0.5);
      return [sc[0] * kk, sc[1] * kk, sc[2] * kk];
    };
    const collarColor = (y: number): RGB => {
      const t = clamp((y - topY) / Math.max(0.01, yt - topY), 0, 1);
      return g.collar.length ? g.collar[clamp(Math.round((1 - t) * (g.collar.length - 1)), 0, g.collar.length - 1)] : g.base;
    };
    const worldDir = (a: V3): V3 => [a[0] * lv[0] + a[2] * fv[0], a[1], a[0] * lv[2] + a[2] * fv[2]];

    // ---- 사각형마다 2x2 점 ----
    const ab = [0.25, 0.75];
    const at = new Float64Array(7);
    for (let qi = 0; qi < Q.length; qi += 4) {
      const v0 = Q[qi], v1 = Q[qi + 1], v2 = Q[qi + 2], v3 = Q[qi + 3];
      for (const bb of ab) for (const aa of ab) {
        const w0 = (1 - aa) * (1 - bb), w1 = aa * (1 - bb), w2 = aa * bb, w3 = (1 - aa) * bb;
        const P: V3 = [0, 0, 0];
        let N0: V3 = [0, 0, 0];
        for (let c = 0; c < 3; c++) {
          P[c] = V[v0 * 3 + c] * w0 + V[v1 * 3 + c] * w1 + V[v2 * 3 + c] * w2 + V[v3 * 3 + c] * w3;
          N0[c] = VN[v0 * 3 + c] * w0 + VN[v1 * 3 + c] * w1 + VN[v2 * 3 + c] * w2 + VN[v3 * 3 + c] * w3;
        }
        for (let c = 0; c < 7; c++) at[c] = VA[v0 * 7 + c] * w0 + VA[v1 * 7 + c] * w1 + VA[v2 * 7 + c] * w2 + VA[v3 * 7 + c] * w3;
        N0 = norm(N0);
        const [u, y, w] = P;
        // 가장 가까운 부위 = 이 점이 속한 천
        let dom = 0, dmin = at[0];
        for (let k = 1; k <= 3; k++) if (at[k] < dmin) { dmin = at[k]; dom = k; }
        if (dom === 0 && y < hemY) continue;
        if ((dom === 1 || dom === 2) && at[3 + dom] > sleeves[dom - 1].end) continue;
        if (dom === 3) { neckCenter(y, NC); if (y > topAt(Math.atan2(u - NC[0], w - NC[1]))) continue; }
        if (dom === 0 && !hasNeck) {
          // 목둘레(라운드넥) 구멍
          const b = neckCenter(y, NC);
          const th = Math.atan2(u - NC[0], w - NC[1]);
          const rr = neckR(clamp((topY - nb0) / 0.01, 0, NNB - 1.001), th) + 0.018;
          const lineY = topY - 0.015 - 0.055 * Math.max(0, Math.cos(th)) ** 2;
          void b;
          if (Math.hypot(u - NC[0], w - NC[1]) < rr && y > lineY) continue;
        }
        let ws = 0;
        for (let k = 0; k < 4; k++) { WT[k] = Math.exp(-(at[k] - dmin) / 0.003); ws += WT[k]; }
        for (let k = 0; k < 4; k++) WT[k] /= ws;
        // 접선 (사각형 방향)
        const dPa: V3 = [0, 0, 0], dPb: V3 = [0, 0, 0];
        for (let c = 0; c < 3; c++) {
          dPa[c] = (1 - bb) * (V[v1 * 3 + c] - V[v0 * 3 + c]) + bb * (V[v2 * 3 + c] - V[v3 * 3 + c]);
          dPb[c] = (1 - aa) * (V[v3 * 3 + c] - V[v0 * 3 + c]) + aa * (V[v2 * 3 + c] - V[v1 * 3 + c]);
        }
        let ta = sub(dPa, mul(N0, dot(dPa, N0)));
        if (len(ta) < 1e-6) continue;
        ta = norm(ta);
        const tb = cross(N0, ta);
        // 주름 → 위치·법선
        const e2 = 0.002;
        const d0 = dispAt(u, y, w);
        const da = (dispAt(u + ta[0] * e2, y + ta[1] * e2, w + ta[2] * e2) - d0) / e2;
        const db = (dispAt(u + tb[0] * e2, y + tb[1] * e2, w + tb[2] * e2) - d0) / e2;
        const Nn = norm(sub(N0, add(mul(ta, da), mul(tb, db))));
        const Pd = add(P, mul(N0, d0));
        // 색
        let col: RGB = [0, 0, 0];
        let fabAmt = 0, wTr = 0, fab = 1;
        let tLab = -1;
        if (WT[0] > 0.01) {
          tLab = torsoLab(u, y, w);
          const c = g.rep[tLab] ?? g.base;
          const [cu, cw] = centerAt(y);
          const th = Math.atan2(u - cu, w - cw);
          const j = rowOf(y);
          for (let c2 = 0; c2 < 3; c2++) col[c2] += c[c2] * WT[0];
          fabAmt += WT[0];
          wTr += smooth01(y, oldHem + 0.015, oldHem + 0.06) * WT[0];
          if (dom === 0) fab = fabric((th / (2 * Math.PI)) * circ[j], topY - y, tLab);
        }
        for (let k = 0; k < nArm; k++) if (WT[1 + k] > 0.01) {
          const s = at[4 + k];
          const c = sleeveColor(k, s);
          for (let c2 = 0; c2 < 3; c2++) col[c2] += c[c2] * WT[1 + k];
          fabAmt += WT[1 + k];
          wTr += 0.6 * (1 - smooth01(s, sleeves[k].a.oldEnd - 0.02, sleeves[k].a.oldEnd + 0.01)) * WT[1 + k];
          if (dom === 1 + k) { armProj(sleeves[k].a, u, y, w); fab = fabric(AP[1] * 0.06, s); }
        }
        if (WT[3] > 0.01) {
          const c = collarColor(y);
          for (let c2 = 0; c2 < 3; c2++) col[c2] += c[c2] * WT[3];
          fabAmt += WT[3]; wTr += 0.5 * WT[3];
          if (dom === 3) { neckCenter(y, NC); fab = fabric(Math.atan2(u - NC[0], w - NC[1]) * 0.07, y); }
        }
        // 바느질 선: 진동(소매 이음)·목 이음·밑단·소맷단 — 아주 옅게
        let shade = 1;
        for (let k = 0; k < nArm; k++) shade *= 1 - 0.1 * Math.exp(-(((at[0] - at[1 + k]) / 0.0014) ** 2));
        if (hasNeck) shade *= 1 - 0.12 * Math.exp(-(((Math.min(at[0], at[1], at[2]) - at[3]) / 0.0014) ** 2));
        // 띠 이음선 (가로 경계·옆선 쪽 끝) — 얇은 박음질 그늘
        if (dom === 0 && g.edgeRows.length) {
          const row = pngRow(y);
          const [cu, cw] = centerAt(y);
          const th = Math.abs(Math.atan2(u - cu, w - cw));
          if (g.wrap || th < SIDE + 0.02) for (const e of g.edgeRows) { const dm = (row - e) * mPerRow; if (Math.abs(dm) < 0.004) shade *= 1 - 0.13 * Math.exp(-((dm / 0.0011) ** 2)); }
          if (!g.wrap && g.rowLab[clamp(Math.round(row), 0, g.H - 1)] >= 0) { const ds2 = (th - SIDE) * 0.16; shade *= 1 - 0.1 * Math.exp(-((ds2 / 0.0012) ** 2)); }
        }
        if (dom === 0) { const e = y - hemY; shade *= (1 - 0.14 * (1 - smooth01(e, 0, 0.0025))) * (1 - 0.07 * Math.exp(-(((e - 0.018) / 0.0012) ** 2))); }
        if (dom === 1 || dom === 2) { const e = sleeves[dom - 1].end - at[3 + dom]; shade *= (1 - 0.14 * (1 - smooth01(e, 0, 0.0025))) * (1 - 0.07 * Math.exp(-(((e - 0.016) / 0.0012) ** 2))); }
        if (hasNeck && dom === 3) { const fd = y - foldY; shade *= 1 - 0.22 * Math.exp(-(((fd + 0.002) / 0.003) ** 2)) * (fd < 0 ? 1 : 0.4); }
        const PW = world(Pd[0], Pd[1], Pd[2]);
        const NW = worldDir(Nn);
        const cf = finish(col, PW, NW, wTr, fab, fabAmt);
        const ao = at[6] * shade;
        const su = clamp(len(dPa) * 0.5 * 0.72, 0.0012, 0.006), sv = clamp(len(dPb) * 0.5 * 0.72, 0.0012, 0.006);
        emit(PW, [cf[0] * ao, cf[1] * ao, cf[2] * ao], worldDir(sub(ta, mul(Nn, dot(ta, Nn)))), worldDir(cross(Nn, ta)), su, sv);
      }
    }

    // ===== 원래 점 숨기기 =====
    const nlR = (th: number) => neckR(clamp((topY - nb0) / 0.01, 0, NNB - 1.001), th) + 0.018;
    for (let i = 0; i < n; i++) {
      const k = kind[i];
      const yq = F[i * S + Y];
      if (k === 0) {
        if (yq < hemY - 0.004) continue;
        if (!hasNeck && yq > topY - 0.07) {
          // 라운드넥 구멍 안쪽 맨살/옷은 그대로 둠
          const q = pos(i);
          neckCenter(yq, NC);
          const th = Math.atan2(toU(q) - NC[0], toW(q) - NC[1]);
          const lineY = topY - 0.015 - 0.055 * Math.max(0, Math.cos(th)) ** 2;
          if (Math.hypot(toU(q) - NC[0], toW(q) - NC[1]) < nlR(th) - 0.004 && yq > lineY + 0.004) continue;
        }
        hide[i] = 1;
      } else if (k === 4 || k === 5) hide[i] = 1;
      else if (k === 1 || k === 2) {
        const sv2 = sleeves.find((x) => x.a.side === k);
        if (sv2 && armParam(pos(i), sv2.a.chainW).s <= sv2.end) hide[i] = 1;
      } else if (k === 3 && hasNeck && yq < yt + 0.005) {
        const q = pos(i);
        const b = neckCenter(yq, NC);
        const du = toU(q) - NC[0], dw = toW(q) - NC[1];
        const th = Math.atan2(du, dw);
        if (yq <= topAt(th) && Math.hypot(du, dw) < neckR(b, th) + offN(yq) + 0.012) hide[i] = 1;
      }
    }

    // ===== 새 소매가 원래 옷 소매보다 짧으면 그 사이는 맨살로 =====
    for (const a of arms) {
      const sv2 = sleeves.find((x) => x.a === a);
      const end = sv2 ? sv2.end : 0;
      if (a.oldEnd <= end + 0.01) continue;
      const s0 = Math.max(0, end - 0.004), s1 = a.oldEnd + 0.012;
      const NRk = Math.max(2, Math.ceil((s1 - s0) / 0.004) + 1), NS = a.NS;
      const G: V3[] = new Array(NRk * NS), CW: V3[] = new Array(NRk);
      for (let j = 0; j < NRk; j++) {
        const s = s0 + ((s1 - s0) * j) / (NRk - 1);
        const fj = clamp(Math.round(s / a.ds), 0, a.NRs - 1);
        const e1: V3 = [a.fe1[fj * 3], a.fe1[fj * 3 + 1], a.fe1[fj * 3 + 2]], e2: V3 = [a.fe2[fj * 3], a.fe2[fj * 3 + 1], a.fe2[fj * 3 + 2]];
        const c = s < a.L1 ? add(a.p0, mul(a.t1, s)) : add(a.p1, mul(a.t2, s - a.L1));
        CW[j] = world(c[0], c[1], c[2]);
        for (let i = 0; i < NS; i++) {
          const ph = ((i + 0.5) / NS) * 2 * Math.PI - Math.PI;
          const r = a.Rs[fj * NS + i] + 0.0005;
          const P = add(c, add(mul(e2, r * Math.sin(ph)), mul(e1, r * Math.cos(ph))));
          G[j * NS + i] = world(P[0], P[1], P[2]);
        }
      }
      const torsoDirW = norm(sub(world(midU, shY, cW[clamp(Math.round(shY / 0.01), 0, NB - 1)]), a.chainW[0]));
      emitGrid(G, NRk, NS, (_j, _i, nrm) => {
        const lb = lambert(nrm) * (1 - 0.22 * Math.max(0, dot(nrm, torsoDirW)));
        return [a.skin[0] * lb, a.skin[1] * lb, a.skin[2] * lb];
      }, (j, i) => sub(G[j * NS + i], CW[j]));
    }
    layer++;
  }

  // ---- 새 PLY: 남은 원래 점 + 옷 점 ----
  let keep = 0;
  for (let i = 0; i < n; i++) if (!hide[i]) keep++;
  const ng = gen.length / 17;
  const total = keep + ng;
  const out = new Float32Array(total * S);
  let o = 0;
  for (let i = 0; i < n; i++) if (!hide[i]) { out.set(F.subarray(i * S, i * S + S), o * S); o++; }
  const names = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'];
  const map = names.map((nm) => off[nm]);
  for (let k = 0; k < ng; k++, o++) for (let c = 0; c < 17; c++) if (map[c] !== undefined) out[o * S + map[c]] = gen[k * 17 + c];
  const hb = new TextEncoder().encode(p.header.replace(/element vertex \d+/, `element vertex ${total}`));
  const res = new Uint8Array(hb.length + out.byteLength);
  res.set(hb, 0);
  res.set(new Uint8Array(out.buffer), hb.length);
  return { ply: res.buffer, notes, chestCm, genStart: keep, fit };
}
