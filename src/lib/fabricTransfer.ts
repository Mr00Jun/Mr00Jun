/**
 * 원단 질감 옮기기 — AI가 그린 옷은 매끈한 '그림 같은' 천이 되기 쉬움.
 * 상품 사진(옷만 자른 PNG)에서 원단의 잔결(기모·골·헤더 같은 밝기 미세 변화)을 작은 조각으로 떼어
 * AI 결과의 같은 옷 자리 위에 같은 크기로 겹쳐 깔아 실제 원단처럼 보이게 함.
 *  - 옷 자리 = 상품 옷의 대표 색과 가까운 픽셀 (안에 받친 티·피부·배경은 제외)
 *  - 크기 = 두 사진의 옷 높이 비율로 맞춤
 *  - 세로 결은 살리고 사진 압축 얼룩은 줄임
 */

const loadImg = (src: string) => new Promise<HTMLImageElement>((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });
const ctx2d = (w: number, h: number) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return { c, x: c.getContext('2d', { willReadFrequently: true })! }; };
const luma = (d: Uint8ClampedArray, i: number) => 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];

/** 분리형 가우시안 (sx, sy 따로) — 경계는 가장자리 값 반복 */
function blur(src: Float32Array, W: number, H: number, sx: number, sy: number): Float32Array {
  const kern = (s: number) => {
    const r = Math.max(1, Math.ceil(s * 3)), k = new Float32Array(2 * r + 1);
    let t = 0;
    for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-(i * i) / (2 * s * s)); t += k[i + r]; }
    for (let i = 0; i < k.length; i++) k[i] /= t;
    return { k, r };
  };
  const tmp = new Float32Array(W * H), out = new Float32Array(W * H);
  if (sx > 0.05) {
    const { k, r } = kern(sx);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      let s = 0;
      for (let i = -r; i <= r; i++) s += k[i + r] * src[y * W + Math.min(W - 1, Math.max(0, x + i))];
      tmp[y * W + x] = s;
    }
  } else tmp.set(src);
  if (sy > 0.05) {
    const { k, r } = kern(sy);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      let s = 0;
      for (let i = -r; i <= r; i++) s += k[i + r] * tmp[Math.min(H - 1, Math.max(0, y + i)) * W + x];
      out[y * W + x] = s;
    }
  } else out.set(tmp);
  return out;
}

const median = (v: number[]) => { if (!v.length) return 0; const a = v.slice().sort((p, q) => p - q); return a[a.length >> 1]; };

/** 상품 옷 대표 색 (알파 있는 픽셀 중 가장 많은 색 묶음의 중앙값) */
function mainColor(d: Uint8ClampedArray, n: number): [number, number, number] | null {
  const bins = new Map<number, number[]>();
  for (let i = 0; i < n; i++) {
    if (d[i * 4 + 3] < 200) continue;
    const k = ((d[i * 4] >> 5) << 6) | ((d[i * 4 + 1] >> 5) << 3) | (d[i * 4 + 2] >> 5);
    let b = bins.get(k); if (!b) { b = []; bins.set(k, b); } b.push(i);
  }
  let best: number[] = [];
  for (const b of bins.values()) if (b.length > best.length) best = b;
  if (best.length < 200) return null;
  return [median(best.map((i) => d[i * 4])), median(best.map((i) => d[i * 4 + 1])), median(best.map((i) => d[i * 4 + 2]))];
}

const near = (d: Uint8ClampedArray, i: number, c: [number, number, number], t: number) => {
  const dr = d[i * 4] - c[0], dg = d[i * 4 + 1] - c[1], db = d[i * 4 + 2] - c[2];
  return dr * dr + dg * dg + db * db < t * t;
};

/** 그늘진 옷도 포함: 색 비율(밝기 무관)이 같고 밝기가 대표색의 45%~150% */
const sameCloth = (d: Uint8ClampedArray, i: number, c: [number, number, number]) => {
  const r = d[i * 4], g = d[i * 4 + 1], b = d[i * 4 + 2], s = r + g + b + 30, cs = c[0] + c[1] + c[2] + 30;
  const dr = r / s - c[0] / cs, dg = g / s - c[1] / cs, db = b / s - c[2] / cs;
  const l = r + g + b, lc = c[0] + c[1] + c[2] + 1;
  return dr * dr + dg * dg + db * db < 0.03 * 0.03 && l > lc * 0.45 && l < lc * 1.5;
};

function bbox(m: Uint8Array, W: number, H: number) {
  let x0 = W, x1 = -1, y0 = H, y1 = -1;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (m[y * W + x]) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; y1 = y; }
  return x1 < 0 ? null : { x0, x1, y0, y1 };
}

/** 3x3 침식 k번 */
function erode(m: Uint8Array, W: number, H: number, k: number) {
  let a = m;
  for (let it = 0; it < k; it++) {
    const o = new Uint8Array(W * H);
    for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
      const p = y * W + x;
      o[p] = a[p] & a[p - 1] & a[p + 1] & a[p - W] & a[p + W];
    }
    a = o;
  }
  return a;
}

/**
 * @param aiImage AI 입힌 결과 (dataURL)
 * @param garmentCut 옷만 자른 PNG (dataURL, 알파)
 * @returns 원단 결을 입힌 결과 (실패하면 원본 그대로)
 */
export async function transferFabric(aiImage: string, garmentCut: string, gain = 0.45): Promise<string> {
  try {
    const [ai, gm] = await Promise.all([loadImg(aiImage), loadImg(garmentCut)]);
    // ---- 상품 옷 ----
    const g0 = ctx2d(gm.width, gm.height); g0.x.drawImage(gm, 0, 0);
    const gd0 = g0.x.getImageData(0, 0, gm.width, gm.height).data;
    const col = mainColor(gd0, gm.width * gm.height);
    if (!col) return aiImage;
    const gm0 = new Uint8Array(gm.width * gm.height);
    for (let i = 0; i < gm0.length; i++) gm0[i] = gd0[i * 4 + 3] > 200 && near(gd0, i, col, 48) ? 1 : 0;
    const gb = bbox(gm0, gm.width, gm.height);
    // ---- AI 결과 ----
    const W = ai.width, H = ai.height;
    const a = ctx2d(W, H); a.x.drawImage(ai, 0, 0);
    const id = a.x.getImageData(0, 0, W, H), ad = id.data;
    const am = new Uint8Array(W * H);
    for (let i = 0; i < W * H; i++) am[i] = sameCloth(ad, i, col) ? 1 : 0;
    const ab = bbox(am, W, H);
    if (!gb || !ab) return aiImage;
    let nA = 0; for (let i = 0; i < W * H; i++) nA += am[i];
    if (nA < W * H * 0.03) return aiImage;
    // 옷 높이 비율로 상품 사진 크기 맞춤
    const s = Math.min(3, Math.max(0.4, (ab.y1 - ab.y0) / Math.max(1, gb.y1 - gb.y0)));
    const GW = Math.round(gm.width * s), GH = Math.round(gm.height * s);
    const g = ctx2d(GW, GH); g.x.imageSmoothingQuality = 'high'; g.x.drawImage(gm, 0, 0, GW, GH);
    const gd = g.x.getImageData(0, 0, GW, GH).data;
    const pm = new Uint8Array(GW * GH);
    const Lg = new Float32Array(GW * GH);
    for (let i = 0; i < GW * GH; i++) { pm[i] = gd[i * 4 + 3] > 200 && near(gd, i, col, 48) ? 1 : 0; Lg[i] = luma(gd, i); }
    // 잔결 = 밝기 - 부드러운 밝기 (음영 제외), 밝기에 비례하는 결이라 기준 밝기로 나눔
    const SIG = 5 * s;
    const lowG = blur(Lg, GW, GH, SIG, SIG);
    const pv: number[] = []; for (let i = 0; i < GW * GH; i += 3) if (pm[i]) pv.push(lowG[i]);
    const refL = median(pv) || 128;
    const D = new Float32Array(GW * GH);
    for (let i = 0; i < GW * GH; i++) D[i] = (Lg[i] - lowG[i]) / (lowG[i] / refL + 1e-3);
    // 원단만 (단추·로고·가장자리 빼고): 안쪽 + 결이 너무 튀지 않는 곳
    const inner = erode(pm, GW, GH, Math.round(4 * s));
    let sd = 0, sn = 0;
    for (let i = 0; i < GW * GH; i++) if (inner[i]) { sd += D[i] * D[i]; sn++; }
    if (sn < 500) return aiImage;
    const dstd = Math.sqrt(sd / sn);
    const flat = new Uint8Array(GW * GH);
    for (let i = 0; i < GW * GH; i++) flat[i] = inner[i] && Math.abs(D[i]) < 4 * dstd ? 1 : 0;
    let rs = 0, rn = 0;
    for (let i = 0; i < GW * GH; i++) if (flat[i]) { rs += D[i] * D[i]; rn++; }
    const refStd = Math.sqrt(rs / Math.max(1, rn));
    // 조각 중심: 조각 전체가 원단 안 (적분 영상으로 확인)
    const PS = (Math.round(36 * s) | 1), h = PS >> 1;
    const I = new Int32Array((GW + 1) * (GH + 1));
    for (let y = 0; y < GH; y++) { let r = 0; for (let x = 0; x < GW; x++) { r += flat[y * GW + x]; I[(y + 1) * (GW + 1) + x + 1] = I[y * (GW + 1) + x + 1] + r; } }
    const cs: number[] = [];
    for (let y = h; y < GH - h; y += 2) for (let x = h; x < GW - h; x += 2) {
      const n = I[(y + h + 1) * (GW + 1) + x + h + 1] - I[(y - h) * (GW + 1) + x + h + 1] - I[(y + h + 1) * (GW + 1) + x - h] + I[(y - h) * (GW + 1) + x - h];
      if (n >= PS * PS * 0.95) cs.push(y * GW + x);
    }
    if (cs.length < 10) return aiImage;
    // ---- 조각 겹쳐 깔기 ----
    const win = new Float32Array(PS * PS);
    for (let y = 0; y < PS; y++) for (let x = 0; x < PS; x++) win[y * PS + x] = Math.sin((Math.PI * (y + 0.5)) / PS) ** 2 * Math.sin((Math.PI * (x + 0.5)) / PS) ** 2 + 1e-3;
    const acc = new Float32Array(W * H), ws = new Float32Array(W * H);
    let seed = 12345;
    const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
    const step = Math.max(2, Math.round(PS / 3));
    for (let yy = ab.y0 - h; yy <= ab.y1 + h; yy += step) for (let xx = ab.x0 - h; xx <= ab.x1 + h; xx += step) {
      const c = cs[Math.floor(rnd() * cs.length)], cy = Math.floor(c / GW), cx = c % GW;
      for (let dy = 0; dy < PS; dy++) {
        const y = yy + dy - h; if (y < 0 || y >= H) continue;
        for (let dx = 0; dx < PS; dx++) {
          const x = xx + dx - h; if (x < 0 || x >= W) continue;
          const w = win[dy * PS + dx];
          acc[y * W + x] += D[(cy + dy - h) * GW + cx + dx - h] * w; ws[y * W + x] += w;
        }
      }
    }
    let T: Float32Array = new Float32Array(W * H);
    for (let i = 0; i < W * H; i++) T[i] = ws[i] > 1e-6 ? acc[i] / ws[i] : 0;
    // 세로 결은 살리고 얼룩은 줄임
    T = blur(T, W, H, 0.3 * s, 3 * s);
    let tm = 0, tn = 0; for (let i = 0; i < W * H; i++) if (am[i]) { tm += T[i]; tn++; }
    tm /= Math.max(1, tn);
    let tv = 0; for (let i = 0; i < W * H; i++) if (am[i]) tv += (T[i] - tm) ** 2;
    const k = (refStd / (Math.sqrt(tv / Math.max(1, tn)) + 1e-4)) * gain;
    // ---- 결과에 입힘: 밝기에 비례, 가장자리는 부드럽게 ----
    const amE = erode(am, W, H, 1);
    const wgt = blur(Float32Array.from(amE), W, H, 1.2, 1.2);
    const La = new Float32Array(W * H); for (let i = 0; i < W * H; i++) La[i] = luma(ad, i);
    const lowA = blur(La, W, H, SIG, SIG);
    const av: number[] = []; for (let i = 0; i < W * H; i += 3) if (am[i]) av.push(lowA[i]);
    const refA = median(av) || 128;
    for (let i = 0; i < W * H; i++) {
      if (wgt[i] < 0.01) continue;
      const dl = (T[i] - tm) * k * (lowA[i] / refA) * wgt[i];
      ad[i * 4] = ad[i * 4] + dl; ad[i * 4 + 1] = ad[i * 4 + 1] + dl; ad[i * 4 + 2] = ad[i * 4 + 2] + dl;
    }
    a.x.putImageData(id, 0, 0);
    return a.c.toDataURL('image/jpeg', 0.93);
  } catch {
    return aiImage;
  }
}
