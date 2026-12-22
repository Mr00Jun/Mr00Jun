/**
 * 옷 사진 1장 → 고른 종류(상의/하의/원피스…)의 옷만 잘라내기
 *
 * - 사람이 입은 사진: 옷 분리 AI(MediaPipe)로 '옷' 픽셀
 * - 마네킹·상품 사진(얼굴 없음): 배경색(테두리에서 가장 많은 색)을 지우고, 마네킹·손(살색)을 지움
 * - 휴대폰 캡처 화면: 위아래 검은 여백·작은 썸네일·글자는 버리고 가장 큰 덩어리만
 * - 상의를 고르면 아래에 보이는 바지를 잘라냄 (색이 바뀌는 줄 = 밑단)
 * - 목걸이처럼 옷 위의 가늘고 밝은 선은 주변 옷 색으로 지움
 */
import { getSegmenter } from './garment';
import { loadImage } from './image';

export type CutWant = 'top' | 'bottom' | 'full';

export interface GarmentCut {
  image: string; // 옷만 남긴 PNG
  w: number;
  h: number;
  /** 원본(분석용 축소본) 안에서의 위치 [왼쪽, 위, 원본 폭, 원본 높이] */
  box: [number, number, number, number];
  mode: 'person' | 'product';
  message: string;
}

const canvas = (w: number, h: number) => {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return { c, ctx: c.getContext('2d', { willReadFrequently: true })! };
};

/** 연결 성분: 가장 큰 덩어리만 남김 */
function largest(m: Uint8Array, W: number, H: number): Uint8Array {
  const lab = new Int32Array(W * H).fill(-1);
  const stack = new Int32Array(W * H);
  let best = -1, bestN = 0, id = 0;
  const sizes: number[] = [];
  for (let p = 0; p < W * H; p++) {
    if (!m[p] || lab[p] >= 0) continue;
    let sp = 0, n = 0;
    stack[sp++] = p; lab[p] = id;
    while (sp) {
      const q = stack[--sp]; n++;
      const x = q % W, y = (q / W) | 0;
      if (x > 0 && m[q - 1] && lab[q - 1] < 0) { lab[q - 1] = id; stack[sp++] = q - 1; }
      if (x < W - 1 && m[q + 1] && lab[q + 1] < 0) { lab[q + 1] = id; stack[sp++] = q + 1; }
      if (y > 0 && m[q - W] && lab[q - W] < 0) { lab[q - W] = id; stack[sp++] = q - W; }
      if (y < H - 1 && m[q + W] && lab[q + W] < 0) { lab[q + W] = id; stack[sp++] = q + W; }
    }
    sizes.push(n);
    if (n > bestN) { bestN = n; best = id; }
    id++;
  }
  const out = new Uint8Array(W * H);
  for (let p = 0; p < W * H; p++) out[p] = lab[p] === best ? 1 : 0;
  return out;
}

/** 3x3 침식/팽창 (k번) */
function morph(m: Uint8Array, W: number, H: number, k: number, dilate: boolean): Uint8Array {
  let a = m;
  for (let it = 0; it < k; it++) {
    const t = new Uint8Array(W * H), o = new Uint8Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const p = y * W + x;
      const l = x > 0 ? a[p - 1] : (dilate ? 0 : 1), r = x < W - 1 ? a[p + 1] : (dilate ? 0 : 1);
      t[p] = dilate ? (a[p] | l | r) : (a[p] & l & r);
    }
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const p = y * W + x;
      const u = y > 0 ? t[p - W] : (dilate ? 0 : 1), d = y < H - 1 ? t[p + W] : (dilate ? 0 : 1);
      o[p] = dilate ? (t[p] | u | d) : (t[p] & u & d);
    }
    a = o;
  }
  return a;
}
const opening = (m: Uint8Array, W: number, H: number, k: number) => morph(morph(m, W, H, k, false), W, H, k, true);

/** 테두리에서 이어진 배경색 영역 */
function background(px: Uint8ClampedArray, W: number, H: number): { out: Uint8Array; col: [number, number, number]; share: number } {
  // 배경색 = 테두리 픽셀 중 가장 흔한 색(24단계로 묶음)
  const cnt = new Map<number, [number, number, number, number]>();
  const add = (p: number) => {
    const r = px[p * 4], g = px[p * 4 + 1], b = px[p * 4 + 2];
    const k = ((r / 24) | 0) * 10000 + ((g / 24) | 0) * 100 + ((b / 24) | 0);
    const e = cnt.get(k) ?? [0, 0, 0, 0];
    e[0]++; e[1] += r; e[2] += g; e[3] += b; cnt.set(k, e);
  };
  for (let x = 0; x < W; x++) { add(x); add((H - 1) * W + x); }
  for (let y = 0; y < H; y++) { add(y * W); add(y * W + W - 1); }
  let top: [number, number, number, number] = [0, 255, 255, 255];
  for (const e of cnt.values()) if (e[0] > top[0]) top = e;
  const br = top[1] / top[0], bg = top[2] / top[0], bb = top[3] / top[0];
  const T = 32 * 32 * 3;
  const close = new Uint8Array(W * H);
  for (let p = 0; p < W * H; p++) {
    const dr = px[p * 4] - br, dg = px[p * 4 + 1] - bg, db = px[p * 4 + 2] - bb;
    close[p] = dr * dr + dg * dg + db * db < T ? 1 : 0;
  }
  // 테두리에 닿은 것만 배경 (옷 안의 비슷한 색은 남김)
  const out = new Uint8Array(W * H);
  const stack: number[] = [];
  const seed = (p: number) => { if (close[p] && !out[p]) { out[p] = 1; stack.push(p); } };
  for (let x = 0; x < W; x++) { seed(x); seed((H - 1) * W + x); }
  for (let y = 0; y < H; y++) { seed(y * W); seed(y * W + W - 1); }
  while (stack.length) {
    const q = stack.pop()!;
    const x = q % W, y = (q / W) | 0;
    if (x > 0) seed(q - 1);
    if (x < W - 1) seed(q + 1);
    if (y > 0) seed(q - W);
    if (y < H - 1) seed(q + W);
  }
  return { out, col: [br, bg, bb] as [number, number, number], share: top[0] / (2 * (W + H)) };
}

/** 옷 안에 갇힌 배경(팔과 몸 사이 틈)과 가장자리 배경색 테두리 지우기 */
function removeEnclosedBg(px: Uint8ClampedArray, m: Uint8Array, W: number, H: number, col: [number, number, number], keep: Uint8Array | null = null) {
  const d2 = (p: number) => { const dr = px[p * 4] - col[0], dg = px[p * 4 + 1] - col[1], db = px[p * 4 + 2] - col[2]; return dr * dr + dg * dg + db * db; };
  let area = 0;
  for (let p = 0; p < W * H; p++) area += m[p];
  // 아주 비슷한 배경색 덩어리 (흰 옷 전체가 지워지지 않게, 옷 넓이의 8% 이하만)
  const T = 14 * 14 * 3;
  const seen = new Uint8Array(W * H);
  const stack = new Int32Array(W * H);
  const comp: number[] = [];
  for (let p0 = 0; p0 < W * H; p0++) {
    if (!m[p0] || seen[p0] || d2(p0) >= T) continue;
    let sp = 0; comp.length = 0;
    stack[sp++] = p0; seen[p0] = 1;
    while (sp) {
      const q = stack[--sp]; comp.push(q);
      const x = q % W, y = (q / W) | 0;
      for (const r of [x > 0 ? q - 1 : -1, x < W - 1 ? q + 1 : -1, y > 0 ? q - W : -1, y < H - 1 ? q + W : -1]) {
        if (r >= 0 && m[r] && !seen[r] && d2(r) < T) { seen[r] = 1; stack[sp++] = r; }
      }
    }
    // AI가 옷으로 본 덩어리(열린 셔츠 사이 흰 티 등)는 배경색과 같아도 남김
    let kept = 0;
    if (keep) for (const q of comp) kept += keep[q];
    if (kept > comp.length * 0.5) continue;
    if (comp.length > area * 0.0008 && comp.length < area * 0.08) for (const q of comp) m[q] = 0;
  }
  // 가장자리 띠(3px): 옷 안쪽 색보다 배경색에 더 가까운 픽셀 = 배경이 번진 테두리 → 지움
  for (let it = 0; it < 2; it++) {
    const inner = morph(m, W, H, 3, false);
    const kill: number[] = [];
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const p = y * W + x;
      if (!m[p] || inner[p]) continue;
      let r = 0, g = 0, b = 0, c = 0;
      for (let dy = -6; dy <= 6; dy += 2) for (let dx = -6; dx <= 6; dx += 2) {
        const xx = x + dx, yy = y + dy;
        if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
        const q = yy * W + xx;
        if (!inner[q]) continue;
        r += px[q * 4]; g += px[q * 4 + 1]; b += px[q * 4 + 2]; c++;
      }
      if (!c) { if (d2(p) < 48 * 48 * 3) kill.push(p); continue; }
      const dr = px[p * 4] - r / c, dg = px[p * 4 + 1] - g / c, db = px[p * 4 + 2] - b / c;
      if (d2(p) < dr * dr + dg * dg + db * db) kill.push(p);
    }
    for (const p of kill) m[p] = 0;
  }
  return m;
}

/** AI 마스크(저해상도)의 계단·번짐 윤곽을 사진의 실제 경계에 붙임: 경계 띠의 픽셀을 안쪽 옷 색·바깥 색 중 가까운 쪽으로 */
function refineEdges(px: Uint8ClampedArray, m: Uint8Array, W: number, H: number, band: number) {
  for (let it = 0; it < 2; it++) {
    const inner = morph(m, W, H, band, false), outer = morph(m, W, H, band, true);
    const set: number[] = [], clr: number[] = [];
    const R = band * 2 + 2;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const p = y * W + x;
      if (inner[p] || !outer[p]) continue;
      let ri = 0, gi = 0, bi = 0, ci = 0, ro = 0, go = 0, bo = 0, co = 0;
      for (let dy = -R; dy <= R; dy += 2) for (let dx = -R; dx <= R; dx += 2) {
        const xx = x + dx, yy = y + dy;
        if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
        const q = yy * W + xx;
        if (inner[q]) { ri += px[q * 4]; gi += px[q * 4 + 1]; bi += px[q * 4 + 2]; ci++; }
        else if (!outer[q]) { ro += px[q * 4]; go += px[q * 4 + 1]; bo += px[q * 4 + 2]; co++; }
      }
      if (!ci || !co) continue;
      const r = px[p * 4], g = px[p * 4 + 1], b = px[p * 4 + 2];
      const di = (r - ri / ci) ** 2 + (g - gi / ci) ** 2 + (b - bi / ci) ** 2;
      const dO = (r - ro / co) ** 2 + (g - go / co) ** 2 + (b - bo / co) ** 2;
      // 안·밖 색이 비슷하면(구분 불가) AI 판단 유지
      const sep = (ri / ci - ro / co) ** 2 + (gi / ci - go / co) ** 2 + (bi / ci - bo / co) ** 2;
      if (sep < 20 * 20 * 3) continue;
      if (di < dO * 0.8) set.push(p); else if (dO < di * 0.8) clr.push(p);
    }
    for (const p of set) m[p] = 1;
    for (const p of clr) m[p] = 0;
  }
  return opening(m, W, H, 1);
}

/** 휴대폰 캡처의 검은 여백을 뺀 실제 사진 영역 [x0,y0,x1,y1] */
function contentRect(px: Uint8ClampedArray, W: number, H: number): [number, number, number, number] {
  const lit = (p: number) => (px[p * 4] + px[p * 4 + 1] + px[p * 4 + 2]) / 3 > 24;
  // 캡처 여백 = 거의 전부 검은 줄 (글자 정도만 밝음). 검은 옷이 넓게 찍힌 줄을 여백으로 착각하지 않게 기준을 낮게
  const rowOn = (y: number) => { let n = 0; for (let x = 0; x < W; x++) n += lit(y * W + x) ? 1 : 0; return n / W > 0.12; };
  let best: [number, number] = [0, H], bestLen = 0, s = -1;
  for (let y = 0; y <= H; y++) {
    const on = y < H && rowOn(y);
    if (on && s < 0) s = y;
    if (!on && s >= 0) { if (y - s > bestLen) { bestLen = y - s; best = [s, y]; } s = -1; }
  }
  if (bestLen < H * 0.2) return [0, 0, W, H];
  let x0 = W, x1 = 0;
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = best[0]; y < best[1]; y++) n += lit(y * W + x) ? 1 : 0;
    if (n / (best[1] - best[0]) > 0.12) { x0 = Math.min(x0, x); x1 = Math.max(x1, x + 1); }
  }
  if (x1 - x0 < W * 0.3) { x0 = 0; x1 = W; }
  return [x0, best[0], x1, best[1]];
}

/** 아래쪽에서 색이 바뀌는 줄(상의 밑단 ↔ 바지) — 몸 가운데 띠의 줄별 색(밝기 무관 색감)으로 판단 */
function findHem(px: Uint8ClampedArray, m: Uint8Array, W: number, H: number): number | null {
  let y0 = H, y1 = -1;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (m[y * W + x]) { if (y < y0) y0 = y; y1 = y; break; }
  if (y1 < 0) return null;
  const gh = y1 - y0;
  // 몸 가운데 띠
  let sx = 0, sn = 0;
  for (let y = Math.round(y0 + gh * 0.4); y < y0 + gh * 0.8; y++) for (let x = 0; x < W; x++) if (m[y * W + x]) { sx += x; sn++; }
  if (!sn) return null;
  const cx = sx / sn;
  const midRow = Math.round(y0 + gh * 0.5);
  let a = -1, b = -1;
  for (let x = 0; x < W; x++) if (m[midRow * W + x]) { if (a < 0) a = x; b = x; }
  const half = (b - a) * 0.18;
  const c0 = Math.max(0, Math.round(cx - half)), c1 = Math.min(W, Math.round(cx + half));
  const rows: number[] = [], F: (number[] | null)[] = [];
  for (let y = Math.round(y0 + gh * 0.5); y <= y1; y++) {
    const rn: number[] = [], bn: number[] = [], lu: number[] = [];
    for (let x = c0; x < c1; x++) {
      const p = y * W + x;
      if (!m[p]) continue;
      const r = px[p * 4], g = px[p * 4 + 1], bl = px[p * 4 + 2], s = r + g + bl + 30;
      rn.push(r / s); bn.push(bl / s); lu.push((r + g + bl) / 3);
    }
    rows.push(y);
    if (rn.length < (c1 - c0) * 0.3) { F.push(null); continue; }
    const med = (v: number[]) => { v.sort((p, q) => p - q); return v[v.length >> 1]; };
    F.push([med(rn), med(bn), (med(lu) / 255) * 0.15]);
  }
  const mn = Math.max(3, Math.round(gh * 0.04)), L = Math.max(mn, Math.round(gh * 0.12));
  let best = { t: 0, y: -1, d: 0 };
  const stats = (arr: (number[] | null)[]) => {
    const v = arr.filter((q): q is number[] => !!q);
    if (v.length < mn) return null;
    const mean = [0, 1, 2].map((k) => v.reduce((s, q) => s + q[k], 0) / v.length);
    const vr = [0, 1, 2].map((k) => v.reduce((s, q) => s + (q[k] - mean[k]) ** 2, 0) / v.length).reduce((s, q) => s + q, 0);
    return { mean, vr, n: v.length };
  };
  for (let k = mn; k < rows.length - mn; k++) {
    if (rows[k] < y0 + gh * 0.6) continue;
    const A = stats(F.slice(Math.max(0, k - L), k)), B = stats(F.slice(k));
    if (!A || !B) continue;
    const d = Math.hypot(A.mean[0] - B.mean[0], A.mean[1] - B.mean[1], A.mean[2] - B.mean[2]);
    const sd = Math.sqrt((A.vr * A.n + B.vr * B.n) / (A.n + B.n)) + 1e-4;
    if (d / sd > best.t) best = { t: d / sd, y: rows[k], d };
  }
  // 바지가 사진 아래로 잘려 나가 있고(바닥에 닿음) 색 차이가 뚜렷할 때만
  const touches = y1 >= H - 3;
  if (best.y > 0 && best.d > 0.035 && best.t > 0.9 && (touches || best.t > 1.6)) return best.y;
  return null;
}

/** 옷 위의 가늘고 밝은 선(목걸이 등)과 그 테두리를 주변 옷 색으로 */
function removeThinBright(px: Uint8ClampedArray, m: Uint8Array, W: number, H: number) {
  const R = 4;
  const lum = new Float32Array(W * H);
  for (let p = 0; p < W * H; p++) lum[p] = (px[p * 4] + px[p * 4 + 1] + px[p * 4 + 2]) / 3;
  // 옷 픽셀만의 주변 평균 (적분 영상)
  const boxMean = (vals: Float32Array, w8: Uint8Array) => {
    const I = new Float64Array((W + 1) * (H + 1)), C = new Float64Array((W + 1) * (H + 1));
    for (let y = 0; y < H; y++) {
      let rs = 0, rc = 0;
      for (let x = 0; x < W; x++) {
        const p = y * W + x;
        if (w8[p]) { rs += vals[p]; rc++; }
        I[(y + 1) * (W + 1) + x + 1] = I[y * (W + 1) + x + 1] + rs;
        C[(y + 1) * (W + 1) + x + 1] = C[y * (W + 1) + x + 1] + rc;
      }
    }
    const out = new Float32Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const xa = Math.max(0, x - R), xb = Math.min(W, x + R + 1), ya = Math.max(0, y - R), yb = Math.min(H, y + R + 1);
      const s = I[yb * (W + 1) + xb] - I[ya * (W + 1) + xb] - I[yb * (W + 1) + xa] + I[ya * (W + 1) + xa];
      const c = C[yb * (W + 1) + xb] - C[ya * (W + 1) + xb] - C[yb * (W + 1) + xa] + C[ya * (W + 1) + xa];
      out[y * W + x] = c > 0 ? s / c : vals[y * W + x];
    }
    return out;
  };
  const mean = boxMean(lum, m);
  const bright = new Uint8Array(W * H);
  for (let p = 0; p < W * H; p++) bright[p] = m[p] && lum[p] > mean[p] + 22 ? 1 : 0;
  const wide = opening(bright, W, H, 2);
  let thin: Uint8Array = new Uint8Array(W * H);
  for (let p = 0; p < W * H; p++) thin[p] = bright[p] && !wide[p] ? 1 : 0;
  // 선 바로 옆의 어두운 테두리(그림자)도 같이
  const near = morph(thin, W, H, 2, true);
  for (let p = 0; p < W * H; p++) if (near[p] && m[p] && lum[p] < mean[p] - 12) thin[p] = 1;
  thin = morph(thin, W, H, 1, true);
  let n = 0;
  const keep = new Uint8Array(W * H);
  for (let p = 0; p < W * H; p++) keep[p] = m[p] && !thin[p] ? 1 : 0;
  const ch = [0, 1, 2].map((k) => {
    const v = new Float32Array(W * H);
    for (let p = 0; p < W * H; p++) v[p] = px[p * 4 + k];
    return boxMean(v, keep);
  });
  for (let p = 0; p < W * H; p++) if (thin[p] && m[p]) { px[p * 4] = ch[0][p]; px[p * 4 + 1] = ch[1][p]; px[p * 4 + 2] = ch[2][p]; n++; }
  return n;
}

/** 사진 아래로 이어진 바지 색(맨 아래 줄 가운데)을 찾아, 아래쪽 25% 에서 옷 색보다 바지 색에 가까운 픽셀을 지움 */
function removePantsByColor(px: Uint8ClampedArray, m: Uint8Array, W: number, H: number): number {
  let y0 = H, y1 = -1;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (m[y * W + x]) { if (y < y0) y0 = y; y1 = y; break; }
  if (y1 < 0 || y1 < H - 4) return 0;                    // 바지가 사진 아래로 잘려 나간 경우만
  const gh = y1 - y0;
  const med = (v: number[]) => { v.sort((a, b) => a - b); return v[v.length >> 1]; };
  const colOf = (ya: number, yb: number) => {
    const r: number[] = [], g: number[] = [], b: number[] = [];
    for (let y = Math.max(0, ya); y < Math.min(H, yb); y++) for (let x = 0; x < W; x++) {
      const p = y * W + x; if (!m[p]) continue;
      r.push(px[p * 4]); g.push(px[p * 4 + 1]); b.push(px[p * 4 + 2]);
    }
    return r.length > 20 ? [med(r), med(g), med(b)] : null;
  };
  const pants = colOf(y1 - Math.max(2, Math.round(gh * 0.02)), y1 + 1);
  const garm = colOf(Math.round(y0 + gh * 0.3), Math.round(y0 + gh * 0.6));
  if (!pants || !garm) return 0;
  const d = (p: number, c: number[]) => Math.hypot(px[p * 4] - c[0], px[p * 4 + 1] - c[1], px[p * 4 + 2] - c[2]);
  if (Math.hypot(pants[0] - garm[0], pants[1] - garm[1], pants[2] - garm[2]) < 45) return 0;   // 옷과 바지 색이 비슷하면 하지 않음
  const yz = Math.round(y0 + gh * 0.75);
  const kill = new Uint8Array(W * H);
  for (let y = yz; y < H; y++) for (let x = 0; x < W; x++) {
    const p = y * W + x;
    if (m[p] && d(p, pants) < 0.6 * d(p, garm) && d(p, pants) < 40) kill[p] = 1;
  }
  // 맨 아래와 이어진 덩어리만 (옷 위 어두운 그림자 점은 남김)
  const lab = new Uint8Array(W * H), st: number[] = [];
  for (let x = 0; x < W; x++) for (let y = H - 1; y >= Math.max(yz, y1 - 3); y--) { const p = y * W + x; if (kill[p] && !lab[p]) { lab[p] = 1; st.push(p); } }
  while (st.length) {
    const q = st.pop()!, x = q % W, y = (q / W) | 0;
    for (const r of [x > 0 ? q - 1 : -1, x < W - 1 ? q + 1 : -1, y > yz ? q - W : -1, y < H - 1 ? q + W : -1]) if (r >= 0 && kill[r] && !lab[r]) { lab[r] = 1; st.push(r); }
  }
  const grown = morph(lab, W, H, 1, true);
  let n = 0;
  for (let p = 0; p < W * H; p++) if (grown[p] && m[p] && (lab[p] || d(p, pants) < 0.8 * d(p, garm))) { m[p] = 0; n++; }
  return n;
}

export async function cutGarment(src: string, want: CutWant): Promise<GarmentCut> {
  const img = await loadImage(src);
  // 캡처 화면은 세로로 길어 옷 부분이 작음 → 넉넉한 해상도로 분석
  const s = Math.min(1, 1600 / Math.max(img.width, img.height));
  const W0 = Math.round(img.width * s), H0 = Math.round(img.height * s);
  const full = canvas(W0, H0);
  full.ctx.drawImage(img, 0, 0, W0, H0);
  const all = full.ctx.getImageData(0, 0, W0, H0).data;
  const [cx0, cy0, cx1, cy1] = contentRect(all, W0, H0);
  const W = cx1 - cx0, H = cy1 - cy0;
  const work = canvas(W, H);
  work.ctx.drawImage(full.c, cx0, cy0, W, H, 0, 0, W, H);
  const id = work.ctx.getImageData(0, 0, W, H);
  const px = id.data;

  // 배경: 테두리에서 가장 흔한 색 (share = 그 색이 테두리에서 차지하는 비율 → 단색 배경인지)
  const BG = background(px, W, H);
  const skinCol = (p: number) => { const r = px[p * 4], g = px[p * 4 + 1], b = px[p * 4 + 2]; return r - b > 14 && r >= g && g >= b - 6 && r > 60; };

  // 사람 사진인지(얼굴·피부가 보이는지) 확인 + 옷 분리 AI 결과
  let mode: GarmentCut['mode'] = 'product';
  let mask: Uint8Array = new Uint8Array(W * H);
  let aiCloth: Uint8Array | null = null;   // AI가 본 옷 (안에 받쳐 입은 흰 티 포함)
  let aiSkin: Uint8Array | null = null;    // AI가 본 얼굴·피부·머리
  try {
    const seg = await getSegmenter();
    const res = seg.segment(work.c);
    const cat = res.categoryMask?.getAsUint8Array();
    const conf = res.confidenceMasks?.[4];
    if (cat && conf) {
      const mw = res.categoryMask!.width, mh = res.categoryMask!.height;
      let face = 0, skin = 0, cl = 0;
      for (let i = 0; i < cat.length; i++) { if (cat[i] === 3) face++; if (cat[i] === 2) skin++; if (cat[i] === 4) cl++; }
      const n = cat.length;
      const cd = conf.getAsFloat32Array();
      aiCloth = new Uint8Array(W * H); aiSkin = new Uint8Array(W * H);
      // 256칸 확률을 부드럽게(쌍선형) 키워서 계단 없는 윤곽
      for (let y = 0; y < H; y++) {
        const fy = Math.min(mh - 1.001, Math.max(0, (y + 0.5) / H * mh - 0.5));
        const y0 = Math.floor(fy), ty = fy - y0;
        for (let x = 0; x < W; x++) {
          const fx = Math.min(mw - 1.001, Math.max(0, (x + 0.5) / W * mw - 0.5));
          const x0 = Math.floor(fx), tx = fx - x0, i = y0 * mw + x0;
          const v = (cd[i] * (1 - tx) + cd[i + 1] * tx) * (1 - ty) + (cd[i + mw] * (1 - tx) + cd[i + mw + 1] * tx) * ty;
          const p = y * W + x;
          const c = cat[Math.min(mh - 1, Math.round(fy)) * mw + Math.min(mw - 1, Math.round(fx))];
          // 열린 셔츠 안의 흰 티처럼 '피부'로 잘못 분류된 옷: 피부 분류인데 색이 살색이 아니면 옷
          const isCloth = v > 0.5 || ((c === 2 || c === 3) && !skinCol(p));
          aiCloth[p] = isCloth ? 1 : 0;
          aiSkin[p] = !isCloth && (c === 1 || c === 2 || c === 3) ? 1 : 0;
        }
      }
      // 사람이 입은 사진 방식: 얼굴이 보이거나, 얼굴이 잘린 모델 사진(손·목 피부 보임)인데 배경이 단색이 아닐 때
      const worn = cl / n > 0.05 && (face / n > 0.003 || (skin / n > 0.01 && BG.share < 0.45));
      if (worn) {
        mode = 'person';
        mask = refineEdges(px, aiCloth.slice(), W, H, Math.max(2, Math.round(Math.max(W, H) / mw * 0.6)));
        // 옷 안쪽 경계의 살색(목·손목)은 지움
        for (let p = 0; p < W * H; p++) if (mask[p] && skinCol(p) && px[p * 4] - px[p * 4 + 2] > 22) {
          const y = (p / W) | 0, x = p % W;
          const i = Math.min(mh - 1, Math.floor((y / H) * mh)) * mw + Math.min(mw - 1, Math.floor((x / W) * mw));
          if (cd[i] < 0.75) mask[p] = 0;
        }
      }
    }
    res.close?.();
  } catch { /* 상품 사진 방식으로 */ }

  if (mode === 'product') {
    for (let p = 0; p < W * H; p++) mask[p] = BG.out[p] ? 0 : 1;
    mask = removeEnclosedBg(px, mask, W, H, BG.col, aiCloth);
    mask = largest(opening(mask, W, H, 1), W, H);
    // 마네킹·손·목(살색) 지우기 (AI가 피부로 본 곳은 색이 옅어도 지움)
    for (let p = 0; p < W * H; p++) {
      const r = px[p * 4], g = px[p * 4 + 1], b = px[p * 4 + 2];
      if (r - b > 22 && r > 80 && r >= g - 3 && g >= b - 8) mask[p] = 0;
      else if (aiSkin && aiSkin[p] && skinCol(p)) mask[p] = 0;
    }
    mask = opening(mask, W, H, 2);
  }
  mask = largest(mask, W, H);
  let msg = mode === 'person' ? '입은 사진에서 옷을 찾았어요' : '상품 사진에서 옷을 찾았어요';

  // 상의만: 셔츠 자락 사이·밑단 아래로 보이는 바지(사진 아래로 이어진 다른 색 덩어리)를 색으로 먼저 지움
  let pantsGone = false;
  if (want === 'top') {
    const n0 = removePantsByColor(px, mask, W, H);
    if (n0 > W * H * 0.002) { mask = largest(mask, W, H); pantsGone = true; }
  }
  // 상의만: 아래 보이는 바지 잘라내기 / 하의만: 위 상의 잘라내기
  if (want !== 'full') {
    const hem = findHem(px, mask, W, H);
    if (hem !== null) {
      let bx0 = W, bx1 = -1, yb = -1;
      for (let y = H - 1; y >= 0 && yb < 0; y--) for (let x = 0; x < W; x++) if (mask[y * W + x]) { yb = y; break; }
      for (let x = 0; x < W; x++) if (mask[yb * W + x]) { bx0 = Math.min(bx0, x); bx1 = Math.max(bx1, x); }
      const pad = Math.round(W * 0.01);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const inPants = y >= hem && x >= bx0 - pad && x <= bx1 + pad;
        if (want === 'top' ? inPants : y < hem) mask[y * W + x] = 0;
      }
      mask = largest(mask, W, H);
      msg += want === 'top' ? ' · 아래 보이던 바지는 지웠어요' : ' · 위에 보이던 상의는 지웠어요';
    }
  }
  if (pantsGone && !msg.includes('바지')) msg += ' · 아래 보이던 바지는 지웠어요';
  const nThin = removeThinBright(px, mask, W, H);
  if (nThin > W * H * 0.0005) msg += ' · 목걸이 같은 장식은 지웠어요';

  // 결과 PNG (가장자리 부드럽게)
  let x0 = W, x1 = -1, y0 = H, y1 = -1;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (mask[y * W + x]) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  if (x1 < 0) throw new Error('사진에서 옷을 찾지 못했어요. 옷이 크게 보이는 사진을 올려 주세요.');
  const pw = x1 - x0 + 5, ph = y1 - y0 + 5;
  const o = canvas(pw, ph);
  const od = o.ctx.createImageData(pw, ph);
  for (let y = y0 - 2; y <= y1 + 2; y++) for (let x = x0 - 2; x <= x1 + 2; x++) {
    if (x < 0 || y < 0 || x >= W || y >= H) continue;
    // 3x3 평균 알파
    let a = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const xx = x + dx, yy = y + dy;
      if (xx >= 0 && yy >= 0 && xx < W && yy < H) a += mask[yy * W + xx];
    }
    if (!a) continue;
    const p = y * W + x, q = ((y - y0 + 2) * pw + (x - x0 + 2)) * 4;
    od.data[q] = px[p * 4]; od.data[q + 1] = px[p * 4 + 1]; od.data[q + 2] = px[p * 4 + 2];
    od.data[q + 3] = Math.round((a / 9) * 255);
  }
  o.ctx.putImageData(od, 0, 0);
  return { image: o.c.toDataURL('image/png'), w: pw, h: ph, box: [cx0 + x0 - 2, cy0 + y0 - 2, W0, H0], mode, message: msg };
}
