/**
 * 360° 실사 아바타(스플랫)에 2D 옷 사진 입히기 — 서버 없이 휴대폰에서
 *
 * 원래 입고 있던 옷은 지우고(몸통·소매·목 부분의 점을 숨김), 몸 둘레를 재서
 * 그 위에 새 옷 표면을 따로 만들어 입힘:
 *  - 몸통: 높이마다 몸 단면(볼록 껍질) + 사이즈 여유만큼 띄운 천. 아래로는 자연스럽게 떨어짐
 *  - 소매: 팔(어깨-팔꿈치-손목)을 따라 감싼 관, 사이즈표 소매 길이만큼
 *  - 목: 터틀넥이면 목을 감싸는 깃
 * 앞면 = 옷 사진(무늬 그대로), 옆·뒤 = 사진 양옆 원단 색, 입체감은 부드러운 조명으로.
 */
import type { ClothItem, ClothSize, Profile } from './types';
import { sleeveOf } from './types';
import { garmentDims } from './sizing';
import { loadImage } from './image';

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

// ---------- 옷 사진 분석 ----------
interface GarmentShape {
  W: number; H: number; px: Uint8ClampedArray;
  top: number; hps: number; shoulderRow: number; hem: number;
  shoulderPx: number;
  /** 줄마다 몸통 가운데·반폭(사진 px) */
  cx: Float32Array; hw: Float32Array;
  /** 줄마다 옆선 원단 색 (사진 왼쪽 = 사람 오른쪽) */
  sideL: (RGB | null)[]; sideR: (RGB | null)[];
  /** 소매 색 (어깨 → 소맷단), 사진 왼쪽 = 오른팔 */
  sleeveL: RGB[]; sleeveR: RGB[];
  sleeveRows: number;
  collar: RGB[];
  base: RGB;
  /** 줄마다 몸통 대표색 (뒤판용, 위아래로 부드럽게) */
  rowCol: (RGB | null)[];
  /** 원단 결 (밝기 비율), 무늬 없는 아랫부분에서 떼어 옴 */
  detail: { w: number; h: number; d: Float32Array };
}

async function analyzeShape(src: string): Promise<GarmentShape> {
  const img = await loadImage(src);
  const W = img.naturalWidth || img.width, H = img.naturalHeight || img.height;
  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(img, 0, 0);
  const px = ctx.getImageData(0, 0, W, H).data;
  const on = (x: number, y: number) => px[(y * W + x) * 4 + 3] > 128;
  // 작은 밝은 점(장식 흔적·반사) 지우기: 주변 5x5 중간 밝기보다 훨씬 밝으면 주변 색으로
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
  // 옆선 색: 몸통 띠 양쪽 안쪽 15%
  const sideL: (RGB | null)[] = new Array(H).fill(null), sideR: (RGB | null)[] = new Array(H).fill(null);
  for (let y = hps; y <= bot; y++) {
    const a = Math.round(cx[y] - hw[y]), b = Math.round(cx[y] + hw[y]), e = Math.max(2, Math.round(hw[y] * 0.3));
    const L: RGB[] = [], R: RGB[] = [];
    for (let x = Math.max(0, a); x < Math.min(W, a + e); x++) if (on(x, y)) L.push(colAt(x, y));
    for (let x = Math.max(0, b - e); x <= Math.min(W - 1, b); x++) if (on(x, y)) R.push(colAt(x, y));
    sideL[y] = median(L); sideR[y] = median(R);
  }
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
  const collar: RGB[] = [];
  for (let y = top; y < Math.max(hps, top + 1); y++) {
    const pts: RGB[] = [];
    for (let x = Math.max(0, Math.round(cx[y] - collarW / 2)); x <= Math.min(W - 1, Math.round(cx[y] + collarW / 2)); x++) if (on(x, y)) pts.push(colAt(x, y));
    const m = median(pts);
    if (m) collar.push(m);
  }
  const all: RGB[] = [];
  for (let y = hps; y <= bot; y += 3) for (let x = 0; x < W; x += 3) if (on(x, y)) all.push(colAt(x, y));
  const base = median(all) ?? [80, 80, 80];
  // 뒤판 색: 줄마다 몸통 띠 안쪽 70%의 중간값 → 위아래 ±5줄 평균
  const rawRow: (RGB | null)[] = new Array(H).fill(null);
  for (let y = hps; y <= bot; y++) {
    const pts: RGB[] = [];
    for (let x = Math.max(0, Math.round(cx[y] - hw[y] * 0.7)); x <= Math.min(W - 1, Math.round(cx[y] + hw[y] * 0.7)); x += 2) if (on(x, y)) pts.push(colAt(x, y));
    rawRow[y] = median(pts);
  }
  // 위아래 중간값(±약 2.5% 높이) → 사진 속 가는 주름 그늘 줄은 없애고 색 띠 경계는 살림 → 살짝 평균
  const MW = Math.max(6, Math.round(gh * 0.025));
  const medRow: (RGB | null)[] = new Array(H).fill(null);
  for (let y = 0; y < H; y++) {
    const win: RGB[] = [];
    for (let d = -MW; d <= MW; d++) { const q = rawRow[y + d]; if (q) win.push(q); }
    medRow[y] = median(win);
  }
  const rowCol: (RGB | null)[] = new Array(H).fill(null);
  for (let y = 0; y < H; y++) {
    const acc = [0, 0, 0]; let c2 = 0;
    for (let d = -3; d <= 3; d++) { const q = medRow[y + d]; if (q) { acc[0] += q[0]; acc[1] += q[1]; acc[2] += q[2]; c2++; } }
    rowCol[y] = c2 ? [acc[0] / c2, acc[1] / c2, acc[2] / c2] : null;
  }
  // 원단 결: 밑단 위쪽 가운데 조각의 밝기 / 흐린 밝기
  const pw = Math.max(16, Math.round(hw[bot] * 0.9)), ph = Math.max(16, Math.round(gh * 0.18));
  const px0 = Math.round(cx[bot] - pw / 2), py0 = Math.max(top, Math.round(bot - gh * 0.06 - ph));
  const baseL = (base[0] + base[1] + base[2]) / 3 + 4;
  const lumP = new Float32Array(pw * ph);
  for (let y = 0; y < ph; y++) for (let x = 0; x < pw; x++) {
    const X0 = clamp(px0 + x, 0, W - 1), Y0 = clamp(py0 + y, 0, H - 1);
    const q = colAt(X0, Y0);
    lumP[y * pw + x] = on(X0, Y0) ? (q[0] + q[1] + q[2]) / 3 + 4 : baseL;
  }
  const d = new Float32Array(pw * ph), R2 = 5;
  for (let y = 0; y < ph; y++) for (let x = 0; x < pw; x++) {
    let sm = 0, c2 = 0;
    for (let yy = Math.max(0, y - R2); yy <= Math.min(ph - 1, y + R2); yy++) for (let xx = Math.max(0, x - R2); xx <= Math.min(pw - 1, x + R2); xx++) { sm += lumP[yy * pw + xx]; c2++; }
    d[y * pw + x] = clamp(lumP[y * pw + x] / (sm / c2), 0.7, 1.35);
  }
  return { W, H, px, top, hps, shoulderRow, hem, shoulderPx, cx, hw, sideL, sideR, sleeveL: sL.cols, sleeveR: sR.cols, sleeveRows: Math.max(sL.rows, sR.rows), collar, base, rowCol, detail: { w: pw, h: ph, d } };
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

export interface WearResult { ply: ArrayBuffer; notes: string[]; chestCm: number; /** 새로 만든 옷 점이 시작하는 번호 (그 뒤 전부 옷) */ genStart: number }

export async function dressRealAvatar(av: RealAvatarLike, items: ClothItem[], profile: Profile): Promise<WearResult> {
  const p = parsePly(av.ply);
  const { f32: F, n, stride: S, off } = p;
  const H = av.heightM;
  const X = off.x, Y = off.y, Z = off.z, D0 = off.f_dc_0;
  const J = av.joints ?? guessJoints(F, n, S, H);
  const notes: string[] = [];
  const pos = (i: number): V3 => [F[i * S + X], F[i * S + Y], F[i * S + Z]];

  // 몸 방향: 왼쪽(사람 기준) = 오른어깨→왼어깨, 앞 = 왼쪽 × 위
  const lv = norm([J.shL[0] - J.shR[0], 0, J.shL[2] - J.shR[2]]);
  const fv: V3 = [-lv[2], 0, lv[0]];
  const toU = (q: V3) => q[0] * lv[0] + q[2] * lv[2];
  const toW = (q: V3) => q[0] * fv[0] + q[2] * fv[2];
  const world = (u: number, y: number, w: number): V3 => [u * lv[0] + w * fv[0], y, u * lv[2] + w * fv[2]];
  const radialDir = (th: number): V3 => world(Math.sin(th), 0, Math.cos(th));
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
  let neckU = nc ? nu / nc : midU, neckW = nc ? nw / nc : 0;
  const nearNeckY: number[] = [];
  for (let i = 0; i < n; i++) {
    if (kind[i] !== 0) continue;
    const q = pos(i);
    if (q[1] > shY && Math.hypot(toU(q) - neckU, toW(q) - neckW) < 0.11) nearNeckY.push(q[1]);
  }
  nearNeckY.sort((a, b) => a - b);
  const topY = nearNeckY.length > 20 ? nearNeckY[Math.floor(nearNeckY.length * 0.97)] : shY + 0.09;
  // 목 중심 다시: 목 높이 단면의 양 끝(5%~95%) 가운데 (턱·머리카락 쪽으로 쏠린 평균 대신)
  {
    const us: number[] = [], ws: number[] = [];
    for (let i = 0; i < n; i++) {
      if (kind[i] !== 3) continue;
      const q = pos(i);
      if (q[1] < topY - 0.01 || q[1] > topY + 0.02) continue;
      if (Math.hypot(toU(q) - neckU, toW(q) - neckW) > 0.13) continue;
      us.push(toU(q)); ws.push(toW(q));
    }
    if (us.length > 50) {
      us.sort((a, b) => a - b); ws.sort((a, b) => a - b);
      const pc = (a: number[], f: number) => a[Math.floor(a.length * f)];
      neckU = (pc(us, 0.05) + pc(us, 0.95)) / 2; neckW = (pc(ws, 0.05) + pc(ws, 0.95)) / 2;
    }
  }
  const chinY = av.headY - 0.1;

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

  // ---- 원래 영상의 조명(밝은 쪽·그늘·큰 주름)을 새 옷에 옮기기 ----
  // 원래 입던 상의(몸통+소매) 점들의 밝기를 2cm 칸에 모아, 부드럽게 퍼뜨린 값 / 중간 밝기 = 조명 비율
  // 원래 상의 밑단 아래(바지)는 재질이 달라 쓰지 않음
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
  const CELL = 0.02;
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
    const v = w > 3 ? clamp(Math.pow((s / w) / shirtL, 0.75), 0.6, 1.15) : NaN;
    lcache.set(key, v);
    return v;
  };
  const lambert = (nrm: V3) => 0.78 + 0.34 * Math.max(0, dot(nrm, light)) - 0.12 * Math.max(0, -nrm[1]);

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
  /** 격자 점들을 원반 점으로 내보내기 */
  const emitGrid = (G: V3[], NR: number, NA: number, colorOf: (j: number, i: number, nrm: V3, P: V3) => RGB | null, outward: (j: number, i: number) => V3) => {
    for (let j = 0; j < NR; j++) for (let i = 0; i < NA; i++) {
      const P = G[j * NA + i];
      const eu = mul(sub(G[j * NA + ((i + 1) % NA)], G[j * NA + ((i - 1 + NA) % NA)]), 0.5);
      const ev = mul(sub(G[Math.min(NR - 1, j + 1) * NA + i], G[Math.max(0, j - 1) * NA + i]), j === 0 || j === NR - 1 ? 1 : 0.5);
      let nrm = norm(cross(eu, ev));
      if (dot(nrm, outward(j, i)) < 0) nrm = mul(nrm, -1);
      if (len(eu) < 2e-4 || len(ev) < 2e-4) continue; // 꼭짓점(덮개 끝)처럼 방향이 안 정해지는 곳
      const col = colorOf(j, i, nrm, P);
      if (col) emit(P, col, eu, ev, len(eu) * 0.62, Math.min(0.012, len(ev) * 0.62));
    }
  };

  // ---- 어깨 경사: 위에서 본 칸(1cm)마다 몸통 윗면 높이 ----
  const HF = 0.01, HN = 80;
  const hTop = new Float32Array(HN * HN).fill(-1);
  const hfU0 = midU - (HN / 2) * HF, hfW0 = -(HN / 2) * HF + (cW[clamp(Math.round(shY / 0.01), 0, NB - 1)] || 0);
  for (let i = 0; i < n; i++) {
    if (kind[i] !== 0) continue;
    const q = pos(i);
    if (q[1] < shY - 0.15) continue;
    const uq = toU(q);
    if (uq < toU(J.shR) - 0.015 || uq > toU(J.shL) + 0.015) continue;
    const a = Math.floor((uq - hfU0) / HF), b = Math.floor((toW(q) - hfW0) / HF);
    if (a < 0 || b < 0 || a >= HN || b >= HN) continue;
    hTop[b * HN + a] = Math.max(hTop[b * HN + a], q[1]);
  }
  {
    // 튀는 점 제거: 3x3 중간값
    const t = new Float32Array(hTop);
    for (let b = 1; b < HN - 1; b++) for (let a = 1; a < HN - 1; a++) {
      if (t[b * HN + a] < 0) continue;
      const v: number[] = [];
      for (let db = -1; db <= 1; db++) for (let da = -1; da <= 1; da++) { const x = t[(b + db) * HN + a + da]; if (x >= 0) v.push(x); }
      v.sort((x, y) => x - y);
      hTop[b * HN + a] = v[v.length >> 1];
    }
  }
  /** 높이 y 에서 가운데로부터 θ 방향으로 몸통 윗면이 이어지는 거리 */
  const shoulderLimit = (y: number, cu: number, cw: number, th: number) => {
    if (y < shY - 0.1) return Infinity;
    let inside = false;
    for (let r = 0.02; r < 0.4; r += 0.005) {
      const a = Math.floor((cu + r * Math.sin(th) - hfU0) / HF), b = Math.floor((cw + r * Math.cos(th) - hfW0) / HF);
      const h = a >= 0 && b >= 0 && a < HN && b < HN ? hTop[b * HN + a] : -1;
      if (h >= 0) { if (h < y - 0.004) return r; inside = true; }
      else if (inside) return r;
    }
    return inside ? 0.4 : 0.06;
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
    const offT = clamp(ease / (2 * Math.PI), 0.003, 0.05) + 0.003 + layer * 0.008;
    const sk = sleeveOf(it.sub) ?? (g.sleeveRows > (g.hem - g.shoulderRow) * 0.55 ? 'long' : g.sleeveRows > 6 ? 'short' : 'none');
    const sleeveLen = sk === 'long' ? dims.sleeve / 100 - 0.05 : sk === 'short' ? dims.sleeve / 100 * 0.33 : 0;
    const collarH = (g.hps - g.top) * m;
    const turtle = /터틀넥/.test(it.sub ?? '') || collarH > 0.045;
    notes.push(`${it.size ?? 'L'} · 가슴 ${garmentChest}cm(내 몸 ${Math.round(chestCm)}cm) · 총장 ${Math.round(garmentLen * 100)}cm · 소매 ${Math.round(dims.sleeve)}cm`);

    const pngRow = (y: number) => g.hps + ((topY - y) / Math.max(0.05, topY - hemY)) * (g.hem - g.hps);
    const sample = (u: number, v: number): RGB | null => {
      const x = Math.round(u), y = Math.round(v);
      if (x < 0 || y < 0 || x >= g.W || y >= g.H) return null;
      const i = (y * g.W + x) * 4;
      if (g.px[i + 3] < 128) return null;
      return [g.px[i], g.px[i + 1], g.px[i + 2]];
    };
    const near = (arr: (RGB | null)[], r: number): RGB => {
      const rr = clamp(Math.round(r), 0, g.H - 1);
      for (let d = 0; d < 80; d++) { if (arr[rr - d]) return arr[rr - d]!; if (arr[rr + d]) return arr[rr + d]!; }
      return g.base;
    };
    /** 원단 결 (거울 반복), 위치는 m 단위 */
    const fabric = (a: number, b: number) => {
      const { w, h, d } = g.detail;
      let x = Math.abs(a / m) % (2 * w), y = Math.abs(b / m) % (2 * h);
      if (x >= w) x = 2 * w - 1 - x;
      if (y >= h) y = 2 * h - 1 - y;
      return d[clamp(Math.floor(y), 0, h - 1) * w + clamp(Math.floor(x), 0, w - 1)];
    };
    const finish = (c: RGB, P: V3, nrm: V3, wTransfer: number, fab: number, fabAmt: number): RGB => {
      const lit = litAt(P);
      const lb = lambert(nrm);
      const f = (isNaN(lit) ? lb : wTransfer * (0.75 * lit + 0.25 * lb) + (1 - wTransfer) * lb) * (1 + (fab - 1) * fabAmt);
      return [c[0] * f, c[1] * f, c[2] * f];
    };

    // ===== 몸통 =====
    const NA = 360, dy = 0.003;
    const y0 = hemY, NR = Math.max(4, Math.ceil((topY - y0) / dy) + 1);
    const rowPts: [number, number][][] = Array.from({ length: NR }, () => []);
    for (let i = 0; i < n; i++) {
      if (kind[i] !== 0) continue;
      const q = pos(i);
      if (q[1] < y0 - 0.006 || q[1] > topY + 0.006) continue;
      const [cu, cw] = centerAt(q[1]);
      const j = clamp(Math.round((q[1] - y0) / dy), 0, NR - 1);
      const pt: [number, number] = [toU(q) - cu, toW(q) - cw];
      rowPts[j].push(pt);
      if (j > 0) rowPts[j - 1].push(pt);
      if (j < NR - 1) rowPts[j + 1].push(pt);
    }
    let R = new Float32Array(NR * NA);
    const okRow = new Uint8Array(NR);
    for (let j = 0; j < NR; j++) {
      const r = rowPts[j].length > 30 ? hullRadii(rowPts[j], NA) : null;
      if (r) { R.set(r, j * NA); okRow[j] = 1; }
    }
    for (let j = 0; j < NR; j++) if (!okRow[j]) {
      let best = -1;
      for (let d = 1; d < NR && best < 0; d++) { if (j - d >= 0 && okRow[j - d]) best = j - d; else if (j + d < NR && okRow[j + d]) best = j + d; }
      if (best >= 0) R.copyWithin(j * NA, best * NA, best * NA + NA);
    }
    // 어깨 위쪽 줄은 실제 어깨 경사까지만, 옆으로는 어깨 관절까지만 (어깨뽕·뿔 방지 — 어깨 끝은 소매가 덮음)
    const uR = toU(J.shR), uL = toU(J.shL);
    for (let j = 0; j < NR; j++) {
      const y = y0 + j * dy;
      if (y < shY - 0.16) continue;
      const [cu, cw] = centerAt(y);
      const lat = smooth01(y, shY - 0.16, shY - 0.08);
      for (let i = 0; i < NA; i++) {
        const th = ((i + 0.5) / NA) * 2 * Math.PI - Math.PI;
        let r = R[j * NA + i];
        if (y >= shY - 0.1) r = Math.min(r, shoulderLimit(y, cu, cw, th));
        const st = Math.sin(th);
        const lim = st > 0.05 ? (uL + 0.012 - cu) / st : st < -0.05 ? (uR - 0.012 - cu) / st : Infinity;
        if (lim > 0 && r > lim) r = r + (lim - r) * lat;
        R[j * NA + i] = Math.max(0.05, r);
      }
    }
    R = smoothGrid(R, NR, NA, 4, 3);
    // 천이 아래로 떨어짐: 가슴 아래로는 급하게 좁아지지 않게
    const jChest = clamp(Math.round((chestY - y0) / dy), 0, NR - 1);
    for (let j = jChest - 1; j >= 0; j--) for (let i = 0; i < NA; i++) R[j * NA + i] = Math.max(R[j * NA + i], R[(j + 1) * NA + i] - 0.35 * dy);
    // 여유: 어깨에서는 붙고, 가슴부터 사이즈 여유만큼 + 아래로 갈수록 세로 주름, 밑단 시보리는 살짝 조임
    const G: V3[] = new Array(NR * NA);
    const foldAmp = 0.0045 * (0.5 + 0.5 * clamp(offT / 0.03, 0, 1));
    for (let j = 0; j < NR; j++) {
      const y = y0 + j * dy;
      const [cu, cw] = centerAt(y);
      const o = 0.003 + layer * 0.008 + (offT - 0.003) * (1 - smooth01(y, shY - 0.05, topY)) * (1 - 0.3 * (1 - smooth01(y, hemY, hemY + 0.035)));
      const A = foldAmp * smooth01(chestY - y, 0.02, 0.3);
      for (let i = 0; i < NA; i++) {
        const th = ((i + 0.5) / NA) * 2 * Math.PI - Math.PI;
        const fold = A * (0.6 * Math.sin(9 * th + 1.3 + 3 * y) + 0.4 * Math.sin(15 * th + 4.1 - 5 * y));
        const r = R[j * NA + i] + o + fold;
        G[j * NA + i] = world(cu + r * Math.sin(th), y, cw + r * Math.cos(th));
      }
    }
    const hwRow = new Float32Array(NR), circ = new Float32Array(NR);
    for (let j = 0; j < NR; j++) for (let i = 0; i < NA; i++) {
      const th = ((i + 0.5) / NA) * 2 * Math.PI - Math.PI;
      hwRow[j] = Math.max(hwRow[j], Math.abs(R[j * NA + i] * Math.sin(th)));
      circ[j] += R[j * NA + i] * (2 * Math.PI / NA);
    }
    emitGrid(G, NR, NA, (j, i, nrm, P) => {
      const y = y0 + j * dy;
      const th = ((i + 0.5) / NA) * 2 * Math.PI - Math.PI;
      const row = pngRow(y), rr = clamp(Math.round(row), 0, g.H - 1);
      const wf = 1 - smooth01(Math.abs(th), 0.95, 1.6);
      const back = near(g.rowCol, rr);
      let col: RGB = back;
      if (wf > 0) {
        const xn = clamp((R[j * NA + i] * Math.sin(th)) / Math.max(0.05, hwRow[j]), -1, 1);
        let f = sample(g.cx[rr] + xn * g.hw[rr] * 0.97, row) ?? back;
        if (Math.abs(xn) > 0.7 && (f[0] + f[1] + f[2]) / 3 > ((back[0] + back[1] + back[2]) / 3) * 1.45 + 15) f = back; // 가장자리 배경 번짐
        col = [f[0] * wf + back[0] * (1 - wf), f[1] * wf + back[1] * (1 - wf), f[2] * wf + back[2] * (1 - wf)];
      }
      const wT = smooth01(y, oldHem + 0.015, oldHem + 0.06);
      return finish(col, P, nrm, wT, fabric((Math.abs(th) / (2 * Math.PI)) * circ[j], topY - y), 0.85 * (1 - wf));
    }, (_j, i) => radialDir(((i + 0.5) / NA) * 2 * Math.PI - Math.PI));
    for (let i = 0; i < n; i++) if (kind[i] === 0 && F[i * S + Y] >= hemY - 0.004) hide[i] = 1;

    // ===== 소매 =====
    for (const side of [1, 2] as const) {
      const chain = side === 1 ? chainR : chainL;
      const L1 = len(sub(chain[1], chain[0])), L2 = len(sub(chain[2], chain[1])), A = L1 + L2;
      const strip = side === 1 ? g.sleeveL : g.sleeveR;
      // 원래 옷 소매는 지우고, 새 소매가 더 짧으면 그 아래는 맨살로 채움
      let oldEnd = 0;
      for (let i = 0; i < n; i++) if (kind[i] === side + 3) { oldEnd = Math.max(oldEnd, armParam(pos(i), chain).s); hide[i] = 1; }
      oldEnd = Math.min(oldEnd, A * 0.6);
      const end = sk === 'long' ? Math.min(sleeveLen, A + 0.015) : Math.min(sleeveLen, A);
      const excess = Math.max(0, sleeveLen - A);
      const tubeEnd = Math.max(end, oldEnd + 0.01);
      if (tubeEnd <= 0.02) continue;
      const t1 = norm(sub(chain[1], chain[0])), t2 = norm(sub(chain[2], chain[1]));
      const axis = (s: number): V3 => (s < L1 ? add(chain[0], mul(t1, s)) : add(chain[1], mul(t2, s - L1)));
      const frame = (s: number): [V3, V3] => {
        const w = smooth01(s, L1 - 0.04, L1 + 0.04);
        const T = norm(add(mul(t1, 1 - w), mul(t2, w)));
        const e1 = norm(sub(fv, mul(T, dot(fv, T))));
        return [e1, cross(T, e1)];
      };
      const NS = 72, ds = 0.004, sCap = -0.052;
      const j0 = Math.round(-sCap / ds); // s = 0 인 줄
      const NRs = j0 + Math.max(2, Math.ceil(tubeEnd / ds) + 1);
      const sOf = (j: number) => (j - j0) * ds;
      const rp: [number, number][][] = Array.from({ length: NRs }, () => []);
      const skin: RGB[] = [];
      for (let i = 0; i < n; i++) {
        if (kind[i] !== side) continue;
        const q = pos(i);
        const a = armParam(q, chain);
        if (a.s > oldEnd + 0.03 && a.s < oldEnd + 0.12 && skin.length < 4000) skin.push([F[i * S + D0] * C0 * 255 + 127.5, F[i * S + D0 + 1] * C0 * 255 + 127.5, F[i * S + D0 + 2] * C0 * 255 + 127.5]);
        if (a.s > tubeEnd + 0.01) continue;
        if (a.s <= end) hide[i] = 1;
        if (a.s < 0) continue;
        const j = clamp(Math.round(a.s / ds) + j0, j0, NRs - 1);
        const [e1, e2] = frame(a.s);
        const d = sub(q, axis(clamp(a.s, 0, A)));
        rp[j].push([dot(d, e2), dot(d, e1)]);
      }
      const fallbackR = (s: number) => (s < L1 ? 0.052 + (0.042 - 0.052) * (Math.max(0, s) / L1) : 0.04 + (0.025 - 0.04) * ((s - L1) / L2)) * 1.05;
      let Rs = new Float32Array(NRs * NS);
      for (let j = j0; j < NRs; j++) {
        const all = [...(rp[j - 1] ?? []), ...rp[j], ...(rp[j + 1] ?? [])];
        const r = all.length > 12 ? hullRadii(all, NS) : null;
        let ok = false;
        if (r) {
          let mn = Infinity, mx = 0;
          for (const v of r) { mn = Math.min(mn, v); mx = Math.max(mx, v); }
          const fb = fallbackR(sOf(j));
          if (mn > fb * 0.4 && mx < fb * 2.0) { Rs.set(r, j * NS); ok = true; }
        }
        if (!ok) for (let i = 0; i < NS; i++) Rs[j * NS + i] = fallbackR(sOf(j));
      }
      for (let j = 0; j < j0; j++) Rs.copyWithin(j * NS, j0 * NS, j0 * NS + NS);
      Rs = smoothGrid(Rs, NRs, NS, 5, 3);
      const sOff = clamp(offT * 0.4, 0.005, 0.024) + layer * 0.006;
      const med = (cs: RGB[]): RGB => { const s2 = [0, 1, 2].map((k) => { const v = cs.map((c2) => c2[k]).sort((a, b) => a - b); return v[v.length >> 1]; }); return [s2[0], s2[1], s2[2]]; };
      const skinCol: RGB = skin.length ? med(skin) : [200, 160, 135];
      const TP: V3[] = new Array(NRs * NS);
      const torsoDir = norm(sub(world(midU, shY, cW[clamp(Math.round(shY / 0.01), 0, NB - 1)]), chain[0]));
      for (let j = 0; j < NRs; j++) {
        const s = sOf(j);
        const [e1, e2] = frame(Math.max(0, s));
        const cloth = s <= end;
        const cuff = sk === 'long' ? 1 - smooth01(s, end - 0.03, end) : 1;
        const o = cloth ? 0.003 + sOff * (0.3 + 0.7 * cuff) + Math.max(0, 0.05 - s) * 0.15 : 0.0005;
        const cap = s < 0 ? Math.sqrt(Math.max(0, 1 - (s / sCap) ** 2)) : 1; // 어깨 끝 둥근 덮개
        const c = s < 0 ? add(chain[0], mul(t1, s)) : axis(s);
        // 소맷단 쪽 남는 길이 → 잔주름, 팔꿈치 안쪽 주름
        const bunch = sk === 'long' ? (0.0022 + Math.min(0.004, excess * 0.06)) * smooth01(s, end - 0.14, end - 0.04) * (1 - smooth01(s, end - 0.012, end)) : 0;
        for (let i = 0; i < NS; i++) {
          const ph = ((i + 0.5) / NS) * 2 * Math.PI - Math.PI;
          let fold = bunch * Math.sin((2 * Math.PI * s) / 0.024 + 1.2 * Math.sin(ph));
          fold += 0.003 * Math.sin((2 * Math.PI * s) / 0.018 + 0.5) * Math.exp(-(((s - L1) / 0.035) ** 2)) * Math.max(0, Math.cos(ph));
          const r = (Rs[j * NS + i] + o + (cloth ? fold : 0)) * cap;
          TP[j * NS + i] = add(c, add(mul(e2, r * Math.sin(ph)), mul(e1, r * Math.cos(ph))));
        }
      }
      emitGrid(TP, NRs, NS, (j, i, nrm, P) => {
        const s = sOf(j);
        const ao = 1 - 0.22 * Math.max(0, dot(nrm, torsoDir)); // 몸통 쪽(겨드랑이 안쪽) 그늘
        if (s <= end) {
          const t = clamp(s / Math.max(0.05, end), 0, 1);
          const sc = strip.length ? strip[clamp(Math.round(t * (strip.length - 1)), 0, strip.length - 1)] : g.base;
          const k = Math.pow(((g.base[0] + g.base[1] + g.base[2]) / 3 + 3) / ((sc[0] + sc[1] + sc[2]) / 3 + 3), 0.6);
          const base: RGB = [sc[0] * k, sc[1] * k, sc[2] * k];
          const ph = ((i + 0.5) / NS) * 2 * Math.PI - Math.PI;
          const c = finish(base, P, nrm, s < oldEnd ? 0.6 : 0, fabric(ph * 0.06, s), 0.85);
          return [c[0] * ao, c[1] * ao, c[2] * ao];
        }
        if (s > oldEnd + 0.01) return null;
        const lb = lambert(nrm) * ao;
        return [skinCol[0] * lb, skinCol[1] * lb, skinCol[2] * lb];
      }, (j, i) => sub(TP[j * NS + i], j < j0 ? add(chain[0], mul(t1, sOf(j))) : axis(sOf(j))));
    }

    // ===== 목 (터틀넥) =====
    if (turtle) {
      const yb = topY - 0.045;
      const yt = Math.min(topY + Math.max(0.035, collarH), chinY - 0.004);
      if (yt > yb + 0.01) {
        const pts2: [number, number][] = [];
        for (let i = 0; i < n; i++) {
          const k = kind[i];
          if (k !== 3 && k !== 0) continue;
          const q = pos(i);
          if (q[1] < topY - 0.01 || q[1] > yt) continue;
          const du = toU(q) - neckU, dw = toW(q) - neckW;
          if (Math.hypot(du, dw) < 0.085) pts2.push([du, dw]);
        }
        const NN = 120, dyc = 0.003;
        const rc = hullRadii(pts2, NN) ?? new Float32Array(NN).fill(0.06);
        for (let i = 0; i < NN; i++) rc[i] = clamp(rc[i], 0.045, 0.075) + 0.008 + layer * 0.006;
        const rcs = smoothGrid(rc, 1, NN, 0, 5);
        const NRc = Math.ceil((yt - yb) / dyc) + 1;
        const topAt = (th: number) => yt - 0.015 * Math.max(0, Math.cos(th)); // 앞쪽은 턱 밑이라 조금 낮게
        const radAt = (i: number, t: number, y: number) => rcs[i] + 0.016 * clamp((topY - y) / 0.045, 0, 1) ** 1.6 + 0.003 * smooth01(t, 0.8, 1);
        const CP: V3[] = new Array(NRc * NN);
        for (let j = 0; j < NRc; j++) for (let i = 0; i < NN; i++) {
          const th = ((i + 0.5) / NN) * 2 * Math.PI - Math.PI;
          const t = j / (NRc - 1);
          const y = yb + (topAt(th) - yb) * t;
          const r = radAt(i, t, y);
          CP[j * NN + i] = world(neckU + r * Math.sin(th), y, neckW + r * Math.cos(th));
        }
        emitGrid(CP, NRc, NN, (j, i, nrm, P) => {
          const t = j / (NRc - 1);
          const base = g.collar.length ? g.collar[clamp(Math.round((1 - t) * (g.collar.length - 1)), 0, g.collar.length - 1)] : g.base;
          const fold = t > 0.72 && t < 0.8 ? 0.8 : 1; // 접힌 깃 아래 그늘
          const c = finish(base, P, nrm, 0.5, fabric((i / NN) * 0.45, t * 0.05), 0.85);
          return [c[0] * fold, c[1] * fold, c[2] * fold];
        }, (_j, i) => radialDir(((i + 0.5) / NN) * 2 * Math.PI - Math.PI));
        // 깃 안쪽 목 점 숨기기
        for (let i = 0; i < n; i++) {
          const k = kind[i];
          if (k !== 3 && k !== 0) continue;
          const q = pos(i);
          if (q[1] < yb - 0.005 || q[1] > yt) continue;
          const du = toU(q) - neckU, dw = toW(q) - neckW;
          const th = Math.atan2(du, dw);
          const ii = clamp(Math.floor(((th + Math.PI) / (2 * Math.PI)) * NN), 0, NN - 1);
          if (q[1] <= topAt(th) && Math.hypot(du, dw) < radAt(ii, 0.5, q[1]) + 0.004) hide[i] = 1;
        }
      }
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
  return { ply: res.buffer, notes, chestCm, genStart: keep };
}
