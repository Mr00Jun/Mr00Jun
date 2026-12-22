/**
 * AI로 자연스럽게 입히기 (360° 실사 아바타)
 *
 * 1) realWear 로 사이즈(총장·소매·여유)에 맞는 3D 옷 형태를 먼저 입힘
 * 2) 원래 아바타(실제 체형)를 앞·비스듬히에서 사진처럼 찍음
 * 3) 사진마다 무료 AI 가상 피팅(FASHN 등, Hugging Face)이 체형은 그대로 두고 옷만 실제처럼 입힘
 * 4) 고른 사이즈만큼 옷을 자연스럽게 키우거나 줄임: 큰 사이즈는 몸통·소매가 넉넉하고 밑단이 길게, 작은 사이즈는 밑단이 짧게 (몸은 줄이지 않음)
 * 3D 회전 보기는 계산으로 만든 옷(실제 체형 + 사이즈 여유)을 그대로 씀
 */
import * as THREE from 'three';
import type { ClothItem, Profile } from './types';
import { dressRealAvatar, type RealAvatarLike } from './realWear';
import { garmentDims, recommendSize } from './sizing';

export interface AiView { name: string; angle: number }
export interface AiWearResult { ply: ArrayBuffer; views: { name: string; person: string; ai: string }[]; notes: string[] }

interface Cam { cam: THREE.PerspectiveCamera; pos: THREE.Vector3 }

const W = 768, H = 1024;

/** 몸 가운데·앞 방향에 맞춘 카메라 (머리부터 무릎 아래까지, 3:4) */
function makeCam(av: RealAvatarLike, angle: number): Cam {
  const Hm = av.heightM;
  const j = av.joints;
  const cx = j ? (j.shR[0] + j.shL[0]) / 2 : 0, cz = j ? (j.shR[2] + j.shL[2]) / 2 : 0;
  // 앞 방향 = 왼어깨-오른어깨 × 위
  let fx = 0, fz = 1;
  if (j) { const lx = j.shL[0] - j.shR[0], lz = j.shL[2] - j.shR[2], l = Math.hypot(lx, lz) || 1; fx = -lz / l; fz = lx / l; }
  const ca = Math.cos(angle), sa = Math.sin(angle);
  const dx = fx * ca + fz * sa, dz = -fx * sa + fz * ca; // y축 회전
  const y0 = 0.26 * Hm, y1 = 1.03 * Hm, fov = 28;
  const d = ((y1 - y0) / 2) / Math.tan((fov / 2) * Math.PI / 180);
  const cam = new THREE.PerspectiveCamera(fov, W / H, 0.05, 20);
  const target = new THREE.Vector3(cx, (y0 + y1) / 2, cz);
  const pos = new THREE.Vector3(cx + dx * d, (y0 + y1) / 2, cz + dz * d);
  cam.position.copy(pos);
  cam.lookAt(target);
  cam.updateMatrixWorld(true);
  cam.updateProjectionMatrix();
  return { cam, pos };
}

/** 아바타를 사진처럼 찍기 (흰 배경) */
async function renderViews(ply: ArrayBuffer, cams: Cam[]): Promise<string[]> {
  const { SparkRenderer, SplatMesh, SplatFileType } = await import('@sparkjsdev/spark');
  // 2배 크기로 찍고 줄여서 → 점 가장자리가 매끈하고 또렷한 사진 (AI가 원본 화질을 그대로 이어받음)
  const SS = 2;
  const canvas = document.createElement('canvas');
  canvas.width = W * SS; canvas.height = H * SS;
  canvas.style.cssText = 'position:fixed;left:-99999px;top:0;width:768px;height:1024px;pointer-events:none';
  document.body.appendChild(canvas);
  const small = document.createElement('canvas');
  small.width = W; small.height = H;
  const sctx = small.getContext('2d')!;
  sctx.imageSmoothingEnabled = true; sctx.imageSmoothingQuality = 'high';
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1);
  renderer.setSize(W * SS, H * SS, false);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xffffff);
  const spark = new SparkRenderer({ renderer });
  scene.add(spark);
  const mesh = new SplatMesh({ fileBytes: ply.slice(0), fileType: SplatFileType.PLY });
  await mesh.initialized;
  scene.add(mesh);
  const out: string[] = [];
  try {
    for (const c of cams) {
      for (let k = 0; k < 12; k++) { renderer.render(scene, c.cam); await new Promise((r) => setTimeout(r, 100)); }
      sctx.fillStyle = '#fff'; sctx.fillRect(0, 0, W, H);
      sctx.drawImage(canvas, 0, 0, W, H);
      out.push(small.toDataURL('image/jpeg', 0.94));
    }
  } finally {
    mesh.dispose?.();
    renderer.dispose();
    canvas.remove();
  }
  return out;
}

/** 사이즈별 모양 값: 몸통 폭 배율(wf, 1 이상)과 밑단 길이 차이(dlM, m. +면 길게, -면 짧게) */
export function sizeShape(item: ClothItem, profile: Profile, chestCm: number, garmentChestCm: number): { wf: number; dlM: number } {
  // AI 옷은 이미 몸 + 6cm 정도 여유로 그려짐 → 그보다 큰 만큼만 넓힘 (몸보다 작은 사이즈여도 몸을 줄이진 않음)
  const extra = garmentChestCm - (chestCm + 3) - 6;
  // 사진을 옆으로 많이 늘리면 팔이 벌어지고 몸에 붙은 주름까지 늘어나 어색함 → 팔이 거의 안 움직이는 5%까지만
  const wf = 1 + Math.min(0.05, (Math.max(0, extra) / chestCm) * 0.5);
  // 총장: AI 옷 길이 = 내 몸에 맞는 사이즈의 길이로 보고, 고른 사이즈와의 차이만큼 밑단을 내리거나 올림
  let dlM = 0;
  if (item.category === 'top' || item.category === 'outer') {
    const ref = recommendSize(profile, 'top', { chest: chestCm });
    dlM = (garmentDims(item.size, profile.gender).length - garmentDims(ref, profile.gender).length) / 100;
  }
  return { wf, dlM };
}

/**
 * 사이즈만큼 옷을 자연스럽게 키우거나 줄이기 (AI는 어떤 사이즈든 옷을 몸에 딱 맞게 그림)
 *  1) 어깨~밑단 줄을 몸 중심선에서 같은 비율로 가로로 넓힘 → 몸통·소매가 고르게 넉넉해짐 (몸은 줄이지 않음)
 *  2) 밑단: 큰 사이즈는 옷 아래쪽을 늘려 내리고(바지를 가림), 작은 사이즈는 올림(바지 윗부분이 드러남)
 *  팔·손은 맨 위에 그대로. 옷과 바지 색이 비슷해 밑단을 못 찾으면 넓히기만
 */
async function sizeFit(src: string, c: Cam, av: RealAvatarLike, wf: number, dlM: number, hemGuessY: number, rawSrc?: string): Promise<string> {
  const j = av.joints;
  if (!j || (wf < 1.005 && Math.abs(dlM) < 0.005)) return src;
  const img = await loadImg(src);
  const w = img.width, h = img.height;
  const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
  const ctx = cv.getContext('2d', { willReadFrequently: true })!;
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, w, h); ctx.drawImage(img, 0, 0);
  const A = ctx.getImageData(0, 0, w, h).data;
  const m = new THREE.Matrix4().multiplyMatrices(c.cam.projectionMatrix, c.cam.matrixWorldInverse);
  const P = (p: number[]): [number, number] => { const v = new THREE.Vector3(p[0], p[1], p[2]).applyMatrix4(m); return [((v.x + 1) / 2) * w, ((1 - v.y) / 2) * h]; };
  const mid = (a: number[], b: number[]) => a.map((x, i) => (x + b[i]) / 2);
  const sh3 = mid(j.shR, j.shL);
  const hip3 = j.hipR && j.hipL ? mid(j.hipR, j.hipL) : [sh3[0], sh3[1] - 0.27 * av.heightM, sh3[2]];
  const neck = P(sh3), hip = P(hip3);
  const span = Math.max(20, hip[1] - neck[1]), spanM = Math.max(0.2, sh3[1] - hip3[1]);
  const cxAt = (y: number) => neck[0] + (hip[0] - neck[0]) * Math.min(1.6, Math.max(0, (y - neck[1]) / span));
  const sm = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  const isBg = (D: Uint8ClampedArray, i: number) => { const r = D[i], g = D[i + 1], b = D[i + 2]; return Math.min(r, g, b) > 236 && Math.max(r, g, b) - Math.min(r, g, b) < 14; };
  // 팔(소매+손) 뼈대: 어깨→팔꿈치→손목→손끝
  const chains = ([[j.shR, j.elR, j.wrR], [j.shL, j.elL, j.wrL]] as number[][][]).map((ch) => {
    const tip = ch[2].map((x, i) => x + 0.45 * (x - ch[1][i]));
    const pts = [...ch, tip].map(P);
    pts[0] = [pts[0][0] + (pts[1][0] - pts[0][0]) * 0.18, pts[0][1] + (pts[1][1] - pts[0][1]) * 0.18];
    return { pts, r: 0.21 * Math.hypot(pts[1][0] - P(ch[0])[0], pts[1][1] - P(ch[0])[1]) };
  });
  const segD = (x: number, y: number, a: [number, number], b: [number, number]) => {
    const abx = b[0] - a[0], aby = b[1] - a[1];
    const t = Math.min(1, Math.max(0, ((x - a[0]) * abx + (y - a[1]) * aby) / (abx * abx + aby * aby + 1e-6)));
    return Math.hypot(x - a[0] - t * abx, y - a[1] - t * aby);
  };
  const armMask = (D: Uint8ClampedArray, move: (p: [number, number]) => [number, number], rs: number) => {
    const M = new Uint8Array(w * h);
    for (const ch of chains) {
      const pts = ch.pts.map(move), r = ch.r * rs;
      const x0 = Math.max(0, Math.floor(Math.min(...pts.map((p) => p[0])) - r * 1.2)), x1 = Math.min(w - 1, Math.ceil(Math.max(...pts.map((p) => p[0])) + r * 1.2));
      const y0 = Math.max(0, Math.floor(Math.min(...pts.map((p) => p[1])) - r * 1.2)), y1 = Math.min(h - 1, Math.ceil(Math.max(...pts.map((p) => p[1])) + r * 1.2));
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        const k = y * w + x;
        if (M[k] || isBg(D, k * 4)) continue;
        const d = Math.min(segD(x, y, pts[0], pts[1]), segD(x, y, pts[1], pts[2]), segD(x, y, pts[2], pts[3]) / 1.15);
        if (d < r) M[k] = 1;
      }
    }
    return M;
  };
  const armS = armMask(A, (p) => p, 1);

  // --- 밑단 찾기: 배 쪽 옷 색 vs 허벅지 쪽 바지 색으로 열마다 경계 ---
  const median = (xs: number[]) => { const s = xs.slice().sort((a, b) => a - b); return s.length ? s[s.length >> 1] : 0; };
  const seed = (ya: number, yb: number, hw: number) => {
    const rr: number[] = [], gg: number[] = [], bb: number[] = [];
    for (let y = Math.max(0, Math.round(ya)); y < Math.min(h, Math.round(yb)); y += 2) {
      const cx = cxAt(y);
      for (let x = Math.max(0, Math.round(cx - hw)); x < Math.min(w, Math.round(cx + hw)); x += 2) {
        const k = y * w + x; if (armS[k] || isBg(A, k * 4)) continue;
        rr.push(A[k * 4]); gg.push(A[k * 4 + 1]); bb.push(A[k * 4 + 2]);
      }
    }
    return rr.length > 30 ? [median(rr), median(gg), median(bb)] : null;
  };
  const gC = seed(neck[1] + 0.68 * span, neck[1] + 0.86 * span, 0.12 * span);
  const pC = seed(hip[1] + 0.3 * span, hip[1] + 0.45 * span, 0.25 * span);
  const cd = (k: number, s: number[]) => Math.abs(A[k * 4] - s[0]) + Math.abs(A[k * 4 + 1] - s[1]) + Math.abs(A[k * 4 + 2] - s[2]);
  let hemS: Float32Array | null = null; let hx0 = 0, hx1 = 0;
  if (gC && pC && Math.abs(gC[0] - pC[0]) + Math.abs(gC[1] - pC[1]) + Math.abs(gC[2] - pC[2]) > 45) {
    const ya = Math.round(neck[1] + 0.55 * span), yb = Math.min(h - 1, Math.round(hip[1] + 0.4 * span));
    const xc = cxAt(hip[1]), xa = Math.max(0, Math.round(xc - 0.85 * span)), xb = Math.min(w - 1, Math.round(xc + 0.85 * span));
    const raw = new Float32Array(w).fill(NaN);
    for (let x = xa; x <= xb; x++) {
      const cls = new Int8Array(yb - ya + 1);
      for (let y = ya; y <= yb; y++) {
        const k = y * w + x;
        cls[y - ya] = armS[k] || isBg(A, k * 4) ? 0 : cd(k, gC) + 12 < cd(k, pC) ? 1 : cd(k, pC) + 12 < cd(k, gC) ? 2 : 0;
      }
      for (let i = 8; i < cls.length - 8; i++) {
        if (cls[i] !== 1) continue;
        let up = 0, dn = 0;
        for (let q = 1; q <= 8; q++) { if (cls[i - q] === 1) up++; if (cls[i + q] === 2) dn++; }
        if (up >= 5 && dn >= 5) { raw[x] = ya + i; break; }
      }
    }
    const xs: number[] = []; for (let x = 0; x < w; x++) if (!isNaN(raw[x])) xs.push(x);
    if (xs.length > 0.25 * (xb - xa)) {
      hx0 = xs[0]; hx1 = xs[xs.length - 1];
      // 튀는 값 거르고(중간값) 매끄럽게
      const med = new Float32Array(w).fill(NaN);
      for (const x of xs) { const nb: number[] = []; for (let q = -6; q <= 6; q++) { const v = raw[x + q]; if (!isNaN(v)) nb.push(v); } med[x] = median(nb); }
      // 밑단은 거의 가로선: 가운데 열들로 직선을 맞추고, 크게 벗어난 열(옆구리 밝은 곳 등)은 그 선 근처로
      const mid0 = hx0 + 0.2 * (hx1 - hx0), mid1 = hx1 - 0.2 * (hx1 - hx0);
      const cen = xs.filter((x) => x >= mid0 && x <= mid1);
      const m0 = median(cen.map((x) => med[x]));
      const fitXs = cen.filter((x) => Math.abs(med[x] - m0) < 0.08 * span);
      let la = m0, lb = 0;
      if (fitXs.length > 8) {
        const mx = fitXs.reduce((s, x) => s + x, 0) / fitXs.length, my = fitXs.reduce((s, x) => s + med[x], 0) / fitXs.length;
        let sxy = 0, sxx = 0; for (const x of fitXs) { sxy += (x - mx) * (med[x] - my); sxx += (x - mx) ** 2; }
        lb = sxx > 0 ? sxy / sxx : 0; la = my - lb * mx;
      }
      const tol = 0.05 * span;
      for (const x of xs) { const ln = la + lb * x; med[x] = Math.min(ln + tol, Math.max(ln - tol, med[x])); }
      const full = new Float32Array(w);
      let pi = -1;
      for (let x = 0; x < w; x++) {
        if (!isNaN(med[x])) { pi = x; full[x] = med[x]; continue; }
        let ni = x + 1; while (ni < w && isNaN(med[ni])) ni++;
        full[x] = pi < 0 ? med[xs[0]] : ni >= w ? med[pi] : med[pi] + (med[ni] - med[pi]) * (x - pi) / (ni - pi);
      }
      hemS = new Float32Array(w);
      const sg = 10, R = 30;
      for (let x = 0; x < w; x++) { let s = 0, ws = 0; for (let q = -R; q <= R; q++) { const xx = Math.min(w - 1, Math.max(0, x + q)), g = Math.exp(-(q * q) / (2 * sg * sg)); s += full[xx] * g; ws += g; } hemS[x] = s / ws; }
    }
  }
  const hem0 = hemS ? median(Array.from(hemS.subarray(hx0, hx1 + 1))) : P([sh3[0], hemGuessY, sh3[2]])[1];

  // --- 1) 가로 넓히기 (줄마다) ---
  const srow = new Float32Array(h);
  // 어깨부터 밑단까지 같은 비율 (가슴만 타이트하고 아래만 헐렁해지지 않게 옷 전체를 고르게)
  for (let y = 0; y < h; y++) srow[y] = 1 + (wf - 1) * sm(neck[1] - 0.12 * span, neck[1] + 0.05 * span, y) * (1 - sm(hem0, hem0 + 0.15 * span, y));
  const out = document.createElement('canvas'); out.width = w; out.height = h;
  const octx = out.getContext('2d', { willReadFrequently: true })!;
  octx.fillStyle = '#fff'; octx.fillRect(0, 0, w, h);
  octx.drawImage(cv, 0, 0);
  if (wf > 1.005) for (let y = 0; y < h; y++) {
    const s = srow[y]; if (s < 1.001) continue;
    const cx = cxAt(y);
    octx.fillStyle = '#fff'; octx.fillRect(0, y, w, 1);
    octx.drawImage(cv, cx - cx / s, y, w / s, 1, 0, y, w, 1);
  }
  const L = hemS ? (dlM / spanM) * span : 0;
  if (Math.abs(L) < 1.5) return out.toDataURL('image/jpeg', 0.93);

  // --- 2) 밑단 내리기/올리기 (열마다 세로로) ---
  const Jd = octx.getImageData(0, 0, w, h); const J = Jd.data;
  const mv = (p: [number, number]): [number, number] => { const y = Math.min(h - 1, Math.max(0, Math.round(p[1]))), c0 = cxAt(p[1]); return [c0 + (p[0] - c0) * srow[y], p[1]]; };
  const arm = armMask(J, mv, wf);
  // 뼈대 둘레는 넉넉해서 몸통까지 덮음 → 원래 아바타 사진에서 맨살(아래팔·손)이 보이는 곳 근처만 팔로
  //  (몸통이 팔로 잘못 잡히면 그 부분만 안 움직여 세로 이음선·흰 점이 생김)
  if (rawSrc) {
    const rimg = await loadImg(rawSrc);
    const rc = document.createElement('canvas'); rc.width = w; rc.height = h;
    const rctx = rc.getContext('2d', { willReadFrequently: true })!;
    rctx.fillStyle = '#fff'; rctx.fillRect(0, 0, w, h); rctx.drawImage(rimg, 0, 0, w, h);
    const Rd = rctx.getImageData(0, 0, w, h).data;
    const skin = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      const cx = cxAt(y), sc = srow[y];
      for (let x = 0; x < w; x++) {
        const xs = Math.round(cx + (x - cx) / sc); if (xs < 0 || xs >= w) continue;
        const q = (y * w + xs) * 4, r = Rd[q], g = Rd[q + 1], b = Rd[q + 2];
        if (isBg(Rd, q)) continue;
        if (r > 95 && g > 40 && b > 20 && r > g && r > b && r - b > 15 && Math.max(r, g, b) - Math.min(r, g, b) > 15) skin[y * w + x] = 1;
      }
    }
    // 옷 두께만큼 넓힘
    const d = Math.max(2, Math.round(0.03 * span));
    const tmp = new Uint8Array(w * h), near = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let v = 0; for (let q = -d; q <= d && !v; q++) { const xx = x + q; if (xx >= 0 && xx < w && skin[y * w + xx]) v = 1; } tmp[y * w + x] = v; }
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let v = 0; for (let q = -d; q <= d && !v; q++) { const yy = y + q; if (yy >= 0 && yy < h && tmp[yy * w + x]) v = 1; } near[y * w + x] = v; }
    let n0 = 0, n1 = 0;
    for (let k = 0; k < w * h; k++) if (arm[k]) { n0++; if (near[k]) n1++; }
    // 맨살이 거의 안 보이면(긴소매 원래 옷 등) 뼈대 그대로
    if (n1 > 0.15 * n0) for (let k = 0; k < w * h; k++) if (arm[k] && !near[k]) arm[k] = 0;
  }
  // 팔 자리는 같은 줄의 가장 가까운 팔 아닌 픽셀로 채운 판 (옮길 때 팔 잔상이 안 생기게)
  const Jn = new Uint8ClampedArray(J);
  for (let y = 0; y < h; y++) {
    let x = 0;
    while (x < w) {
      if (!arm[y * w + x]) { x++; continue; }
      let e = x; while (e < w && arm[y * w + e]) e++;
      for (let q = x; q < e; q++) {
        const src2 = x > 0 && (e >= w || q - x < e - q) ? x - 1 : e < w ? e : x - 1;
        if (src2 < 0) continue;
        const a = (y * w + q) * 4, b = (y * w + src2) * 4;
        Jn[a] = J[b]; Jn[a + 1] = J[b + 1]; Jn[a + 2] = J[b + 2];
      }
      x = e;
    }
  }
  // 넓힌 사진 좌표의 밑단 높이
  const hemJ = new Float32Array(w);
  const yH = Math.min(h - 1, Math.max(0, Math.round(hem0)));
  const cH = cxAt(hem0), sH = srow[yH];
  for (let x = 0; x < w; x++) { const xs = Math.min(w - 1, Math.max(0, Math.round(cH + (x - cH) / sH))); hemJ[x] = hemS![xs]; }
  const X0 = cH + (hx0 - cH) * sH, X1 = cH + (hx1 - cH) * sH;
  // 열마다: 옷 위쪽은 늘리거나 줄이고, 밑단 가장자리(찾은 밑단 ±e)는 모양 그대로 옮기고, 그 아래 바지는 부드럽게 이어 붙임
  const B = 0.5 * span, e = 0.04 * span, K = 0.3 * span;
  const res = new Uint8ClampedArray(J);
  for (let x = Math.max(0, Math.floor(X0 - 30)); x <= Math.min(w - 1, Math.ceil(X1 + 30)); x++) {
    const Lx = L * sm(X0 - 30, X0 + 5, x) * (1 - sm(X1 - 5, X1 + 30, x));
    if (Math.abs(Lx) < 0.3) continue;
    const hs = hemJ[x], ya = hs - B, t0 = hs - e + Lx, t1 = hs + e + Lx, pe = t1 + K;
    for (let y = Math.max(0, Math.floor(ya)); y <= Math.min(h - 1, Math.ceil(pe)); y++) {
      const sy = y < t0 ? ya + (y - ya) * (hs - e - ya) / (t0 - ya)
        : y < t1 ? y - Lx
        : (hs + e) + (y - t1) * (K + Lx) / K;
      const y0 = Math.min(h - 1, Math.max(0, Math.floor(sy))), y1 = Math.min(h - 1, y0 + 1), f = sy - Math.floor(sy);
      const a = (y * w + x) * 4, p0 = (y0 * w + x) * 4, p1 = (y1 * w + x) * 4;
      for (let ch = 0; ch < 3; ch++) res[a + ch] = Jn[p0 + ch] * (1 - f) + Jn[p1 + ch] * f;
    }
  }
  // 팔·손은 맨 위 (넓힌 사진 그대로)
  for (let k = 0; k < w * h; k++) if (arm[k]) { const a = k * 4; res[a] = J[a]; res[a + 1] = J[a + 1]; res[a + 2] = J[a + 2]; }
  octx.putImageData(new ImageData(res, w, h), 0, 0);
  return out.toDataURL('image/jpeg', 0.93);
}

export async function aiDressRealAvatar(
  av: RealAvatarLike, item: ClothItem, profile: Profile,
  opts: {
    /** AI 피팅 (사람 사진 dataURL → 결과 dataURL). 기본: Hugging Face 무료 서버 */
    tryOnFn: (person: string, view: string) => Promise<string>;
    views?: AiView[];
    onStatus?: (s: string) => void;
    /** 사진 한 장이 끝날 때마다 바로 보여 주기 (자라처럼 실사 사진부터) */
    onView?: (name: string, ai: string, person: string) => void;
  },
): Promise<AiWearResult> {
  const say = opts.onStatus ?? (() => {});
  say('사이즈에 맞게 옷 모양 만드는 중');
  const base = await dressRealAvatar(av, [item], profile);
  const views = opts.views ?? [{ name: '앞', angle: 0 }, { name: '뒤', angle: Math.PI }];
  const cams = views.map((v) => makeCam(av, v.angle));
  say('아바타 사진 찍는 중');
  // AI 에는 옷 입히기 전 원래 아바타(실제 체형이 드러나는 모습)를 보냄
  //  → 3D 옷 껍데기를 입힌 사진을 주면 AI가 그 안의 몸을 짐작하느라 체형·팔 위치가 바뀜
  const people = await renderViews(av.ply, cams);
  const shape = base.fit && base.chestCm ? sizeShape(item, profile, base.chestCm, base.fit.garmentChestCm) : { wf: 1, dlM: 0 };
  const ai: string[] = [];
  for (let k = 0; k < views.length; k++) {
    say(`AI가 옷 입히는 중 (${views[k].name} ${k + 1}/${views.length})`);
    const raw = await opts.tryOnFn(people[k], views[k].name);
    const one = await sizeFit(raw, cams[k], av, shape.wf, shape.dlM, base.fit?.hemY ?? 0, people[k]).catch(() => raw);
    ai.push(one);
    opts.onView?.(views[k].name, one, people[k]);
  }
  // AI 실사 결과는 사진으로 보여 줌. 방향마다 AI 옷 길이·띠 위치가 조금씩 달라 3D 점에 칠하면 얼룩지므로,
  // 3D 회전 보기는 계산으로 만든 옷(실제 체형 + 사이즈 여유)을 그대로 씀
  return { ply: base.ply, views: views.map((vw, k) => ({ name: vw.name, person: people[k], ai: ai[k] })), notes: [...base.notes, `AI 실사 사진 ${ai.length}장`] };
}

async function loadImg(src: string) {
  return new Promise<HTMLImageElement>((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });
}
/** 배경 지운 옷 PNG → 흰 바탕 JPEG (투명 부분을 검게 읽는 서버가 있음) */
async function onWhite(src: string): Promise<Blob> {
  const img = await loadImg(src);
  const pad = Math.round(Math.max(img.width, img.height) * 0.06);
  const c = document.createElement('canvas');
  c.width = img.width + pad * 2; c.height = img.height + pad * 2;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, c.width, c.height);
  ctx.drawImage(img, pad, pad);
  return new Promise((res) => c.toBlob((b) => res(b!), 'image/jpeg', 0.95));
}
/** 원본 쇼핑몰 사진에서 옷 부분만 넉넉히 잘라냄 (캡처 화면의 글자·버튼 제외) → '모델 착용 사진'으로 */
async function sourceCrop(item: ClothItem): Promise<Blob | undefined> {
  if (!item.source || !item.box) return undefined;
  const img = await loadImg(item.source);
  const [l, t, bw, bh] = item.box;
  // box: 분석용 축소본 안에서 옷 PNG 의 왼쪽·위 + 축소본 폭·높이 → 원본 배율로
  const sx = img.width / bw, sy = img.height / bh;
  const cut = await loadImg(item.image);
  const x0 = l * sx, y0 = t * sy, w0 = cut.width * sx, h0 = cut.height * sy;
  const m = 0.1;
  const X0 = Math.max(0, x0 - w0 * m), Y0 = Math.max(0, y0 - h0 * m);
  const X1 = Math.min(img.width, x0 + w0 * (1 + m)), Y1 = Math.min(img.height, y0 + h0 * (1 + 2 * m));
  if (X1 - X0 < 64 || Y1 - Y0 < 64) return undefined;
  const c = document.createElement('canvas');
  c.width = Math.round(X1 - X0); c.height = Math.round(Y1 - Y0);
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, c.width, c.height);
  ctx.drawImage(img, X0, Y0, X1 - X0, Y1 - Y0, 0, 0, c.width, c.height);
  return new Promise((res) => c.toBlob((b) => res(b ?? undefined), 'image/jpeg', 0.95));
}

/** Hugging Face 무료 AI 피팅으로 한 장 (설정의 토큰 사용) */
export async function hfTryOnView(person: string, garment: ClothItem, hfToken: string | undefined, onStatus?: (s: string) => void): Promise<string> {
  const { tryOnHF } = await import('./tryonHF');
  const toBlob = async (d: string) => (await fetch(d)).blob();
  const model = await sourceCrop(garment).catch(() => undefined);
  const out = await tryOnHF(await toBlob(person), { cut: await onWhite(garment.image), model }, 'tops', { token: hfToken, onStatus, masked: true });
  // AI 천은 매끈해지기 쉬움 → 상품 사진의 원단 결을 같은 크기로 입힘
  onStatus?.('원단 질감 입히는 중');
  const { transferFabric } = await import('./fabricTransfer');
  return transferFabric(out, garment.image);
}
