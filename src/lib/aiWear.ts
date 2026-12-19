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

/** 체형 유지: AI는 헐렁한 원래 옷 속 몸을 날씬하게 짐작해 허리·배를 좁게 그림 → 몸통과 팔 사이에 흰 틈이 생김.
 *  원래 아바타 사진에서 그 자리가 몸이었으면 몸통 옆선을 원래 몸 윤곽(팔에 가려졌으면 팔)까지 넓힘.
 *  가운데 무늬는 그대로, 옆쪽만 늘리고 팔·바지는 건드리지 않음. 바뀐 게 없으면 null */
function keepBody(A: Uint8ClampedArray, Rd: Uint8ClampedArray, w: number, h: number, neck: [number, number], span: number,
  cxAt: (y: number) => number, hemAt: (x: number) => number, hemMax: number): { img: Uint8ClampedArray<ArrayBuffer>; torso: Uint8Array } | null {
  const fgOf = (D: Uint8ClampedArray) => {
    const f = new Uint8Array(w * h);
    for (let k = 0; k < w * h; k++) { const r = D[k * 4], g = D[k * 4 + 1], b = D[k * 4 + 2]; f[k] = Math.min(r, g, b) > 236 && Math.max(r, g, b) - Math.min(r, g, b) < 14 ? 0 : 1; }
    // 2x2 열기 (점 잡티 제거)
    const e = new Uint8Array(w * h);
    for (let y = 0; y < h - 1; y++) for (let x = 0; x < w - 1; x++) { const k = y * w + x; e[k] = f[k] & f[k + 1] & f[k + w] & f[k + w + 1]; }
    const o = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const k = y * w + x; o[k] = e[k] | (x > 0 ? e[k - 1] : 0) | (y > 0 ? e[k - w] : 0) | (x > 0 && y > 0 ? e[k - w - 1] : 0); }
    return o;
  };
  const fA = fgOf(A), fR = fgOf(Rd);
  const crun = (f: Uint8Array, y: number, c0: number): [number, number] | null => {
    const c = Math.round(c0); if (c < 0 || c >= w || !f[y * w + c]) return null;
    let l = c, r = c; while (l > 0 && f[y * w + l - 1]) l--; while (r < w - 1 && f[y * w + r + 1]) r++;
    return [l, r];
  };
  const yA = Math.max(1, Math.round(neck[1] + 0.15 * span)), yB = Math.min(h - 2, Math.round(hemMax + 0.1 * span));
  const maxg = 0.35 * span;
  const need = [new Float32Array(h), new Float32Array(h)], edge = [new Float32Array(h).fill(NaN), new Float32Array(h).fill(NaN)];
  for (let y = yA; y <= yB; y++) {
    const ra = crun(fA, y, cxAt(y)), rr = crun(fR, y, cxAt(y));
    if (!ra || !rr) continue;
    for (let s = 0; s < 2; s++) {
      const e0 = ra[s], st = s === 0 ? -1 : 1;
      let g = e0 + st;
      while (g > 0 && g < w - 1 && !fA[y * w + g] && Math.abs(g - e0) <= maxg) g += st;
      // 틈 너머에 팔이 보이는 줄만 (어깨 쪽 원래 옷 소매 등은 무시)
      if (!(fA[y * w + g] && Math.abs(g - e0) <= maxg)) continue;
      let tgt = rr[s];                               // 원래 아바타 몸통 가장자리
      if ((tgt - g) * st >= 0) tgt = g;              // 원래 몸이 팔에 가려졌으면 팔까지만
      const n = (e0 - tgt) * (s === 0 ? 1 : -1);
      if (n < 2) continue;
      const lo = Math.min(e0, tgt), hi = Math.max(e0, tgt);
      let hm = -Infinity; for (let x = lo; x <= hi; x++) hm = Math.max(hm, hemAt(x));
      if (y >= hm) continue;
      need[s][y] = Math.min(n, maxg); edge[s][y] = e0;
    }
  }
  const gauss = (v: Float32Array, sg: number) => {
    const R = Math.ceil(sg * 3), o = new Float32Array(v.length);
    for (let i = 0; i < v.length; i++) { let a = 0, ws = 0; for (let q = -R; q <= R; q++) { const g = Math.exp(-(q * q) / (2 * sg * sg)); a += v[Math.min(v.length - 1, Math.max(0, i + q))] * g; ws += g; } o[i] = a / ws; }
    return o;
  };
  const win = (v: Float32Array, r: number, mx: boolean) => {
    const o = new Float32Array(v.length);
    for (let i = 0; i < v.length; i++) { let a = mx ? -Infinity : Infinity; for (let q = -r; q <= r; q++) { const u = v[Math.min(v.length - 1, Math.max(0, i + q))]; a = mx ? Math.max(a, u) : Math.min(a, u); } o[i] = a; }
    return o;
  };
  const mx = new Float32Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) mx[y * w + x] = x;
  const zone = new Uint8Array(w * h);
  const torso = new Uint8Array(w * h);   // 몸통으로 확정한 곳 (밑단 옮길 때 팔로 오인하지 않게)
  let any = false;
  for (let s = 0; s < 2; s++) {
    const rows: number[] = []; for (let y = 0; y < h; y++) if (need[s][y] > 0) rows.push(y);
    if (rows.length < 6) continue;
    // 옆선 위치: 잰 줄 사이는 이어서 매끄럽게
    const ei = new Float32Array(h); let pi = -1;
    for (let y = 0; y < h; y++) {
      if (!isNaN(edge[s][y])) { pi = y; ei[y] = edge[s][y]; continue; }
      let ni = y + 1; while (ni < h && isNaN(edge[s][ni])) ni++;
      ei[y] = pi < 0 ? edge[s][rows[0]] : ni >= h ? edge[s][pi] : edge[s][pi] + (edge[s][ni] - edge[s][pi]) * (y - pi) / (ni - pi);
    }
    const es = gauss(ei, 3);
    const v = gauss(win(win(need[s], 7, true), 7, false), 5);
    const r0 = rows[0], r1 = rows[rows.length - 1], ramp = Math.max(1, Math.round(0.12 * span)), tail = Math.round(hemMax + 2), fade = Math.max(1, 0.06 * span);
    for (let y = 0; y < h; y++) {
      const t = y < r0 - ramp ? 0 : y < r0 ? (y - (r0 - ramp)) / ramp : y <= r1 ? 1 : y < tail ? Math.max(0, 1 - (y - r1) / fade) : 0;
      const vy = (v[y] + 3) * t;                     // 팔 밑으로 3px 더
      if (vy < 0.5) continue;
      any = true;
      const e = es[y], wz = Math.abs(cxAt(y) - e) * 2 * 0.45;   // 가운데 쪽 무늬는 그대로
      const cut = isNaN(edge[s][y]) ? e : edge[s][y];
      if (s === 0) {
        const k = e + wz, ne = e - vy;
        for (let x = Math.max(0, Math.ceil(ne)); x < Math.min(w, k); x++) {
          const i = y * w + x;
          mx[i] = (e + 2) + (x - ne) * (k - e - 2) / (k - ne);   // 옆선의 흐린 테두리 픽셀은 건너뜀
          if (x >= Math.min(cut, e) || !fA[i]) zone[i] = 1;
        }
        for (let x = Math.max(0, Math.ceil(Math.min(cut, e))); x <= Math.min(w - 1, cxAt(y)); x++) torso[y * w + x] = 1;
      } else {
        const k = e - wz, ne = e + vy;
        for (let x = Math.max(0, Math.floor(k) + 1); x <= Math.min(w - 1, ne); x++) {
          const i = y * w + x;
          mx[i] = k + (x - k) * (e - 2 - k) / (ne - k);
          if (x <= Math.max(cut, e) || !fA[i]) zone[i] = 1;
        }
        for (let x = Math.max(0, Math.ceil(cxAt(y))); x <= Math.min(w - 1, Math.max(cut, e)); x++) torso[y * w + x] = 1;
      }
    }
  }
  if (!any) return null;
  // 늘린 판 (가로로만)
  const Iw = new Uint8ClampedArray(A);
  for (let k = 0; k < w * h; k++) {
    const x = k % w; if (mx[k] === x) continue;
    const y = (k - x) / w, sx = Math.min(w - 1, Math.max(0, mx[k])), x0 = Math.floor(sx), x1 = Math.min(w - 1, x0 + 1), f = sx - x0;
    for (let ch = 0; ch < 3; ch++) Iw[k * 4 + ch] = A[(y * w + x0) * 4 + ch] * (1 - f) + A[(y * w + x1) * 4 + ch] * f;
  }
  // 채울 곳: 옆쪽 구역 중 옷(밑단 위) 부분 — 원래 흰 틈이었거나 원래도 옷이던 곳. 팔·바지는 그대로
  const fill = new Uint8Array(w * h);
  for (let k = 0; k < w * h; k++) {
    if (!zone[k]) continue;
    const x = k % w, y = (k - x) / w;
    if (y < hemAt(mx[k]) && (y < hemAt(x) || !fA[k])) fill[k] = 1;
  }
  // 팔 안쪽 가장자리의 밝은 테두리(흰 배경과 섞인 픽셀)도 몸통으로
  const M = new Float32Array(w * h);
  for (let k = 0; k < w * h; k++) {
    if (fill[k]) { M[k] = 1; torso[k] = 1; continue; }
    if (!fA[k] || mx[k] === k % w) continue;
    const x = k % w, y = (k - x) / w;
    if (y >= hemAt(mx[k])) continue;
    let near = false;
    for (let dy = -2; dy <= 2 && !near; dy++) for (let dx = -2; dx <= 2; dx++) {
      const xx = x + dx, yy = y + dy; if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
      const q = yy * w + xx; if (fill[q] && !fA[q]) { near = true; break; }
    }
    if (near && (A[k * 4] + A[k * 4 + 1] + A[k * 4 + 2]) / 3 > (Iw[k * 4] + Iw[k * 4 + 1] + Iw[k * 4 + 2]) / 3 + 12) M[k] = 1;
  }
  // 경계 살짝 부드럽게 (3x3)
  const out = new Uint8ClampedArray(A);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const k = y * w + x;
    const a = (4 * M[k] + 2 * (M[k - 1] + M[k + 1] + M[k - w] + M[k + w]) + M[k - w - 1] + M[k - w + 1] + M[k + w - 1] + M[k + w + 1]) / 16;
    if (a <= 0) continue;
    torso[k] = 1;                                    // 섞인 테두리 픽셀도 몸통 (밑단 옮길 때 흰 선이 남지 않게)
    for (let ch = 0; ch < 3; ch++) out[k * 4 + ch] = Iw[k * 4 + ch] * a + A[k * 4 + ch] * (1 - a);
  }
  // 밑단 아래(바지·손)는 몸통 표시 안 함
  for (let k = 0; k < w * h; k++) if (torso[k]) { const x = k % w, y = (k - x) / w; if (y > Math.max(hemAt(x), hemAt(mx[k])) + 0.04 * span) torso[k] = 0; }
  return { img: out, torso };
}

/**
 * 사이즈만큼 옷을 자연스럽게 키우거나 줄이기 (AI는 어떤 사이즈든 옷을 몸에 딱 맞게 그림)
 *  0) 체형 유지: AI가 좁힌 허리·배를 원래 아바타(rawSrc) 몸 윤곽만큼 되돌림 (keepBody)
 *  1) 옷 높이(가슴~밑단) 줄을 몸 중심선에서 가로로 넓힘 → 몸통·소매가 같이 넉넉해짐 (몸은 줄이지 않음)
 *  2) 밑단: 큰 사이즈는 옷 아래쪽을 늘려 내리고(바지를 가림), 작은 사이즈는 올림(바지 윗부분이 드러남)
 *  팔·손은 맨 위에 그대로. 옷과 바지 색이 비슷해 밑단을 못 찾으면 넓히기만
 */
async function sizeFit(src: string, c: Cam, av: RealAvatarLike, wf: number, dlM: number, hemGuessY: number, rawSrc?: string): Promise<string> {
  const j = av.joints;
  if (!j || (!rawSrc && wf < 1.005 && Math.abs(dlM) < 0.005)) return src;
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

  // --- 0) 체형 유지: AI가 좁힌 허리·배를 원래 아바타 몸 윤곽만큼 되돌림 ---
  let kept = false, torsoM: Uint8Array | null = null;
  if (rawSrc) {
    const rimg = await loadImg(rawSrc);
    const rc = document.createElement('canvas'); rc.width = w; rc.height = h;
    const rctx = rc.getContext('2d', { willReadFrequently: true })!;
    rctx.fillStyle = '#fff'; rctx.fillRect(0, 0, w, h); rctx.drawImage(rimg, 0, 0, w, h);
    const Rd = rctx.getImageData(0, 0, w, h).data;
    const hemFlat = Math.min(hem0, hip[1] + 0.1 * span);
    const hemAt = hemS ? (x: number) => hemS![Math.min(w - 1, Math.max(0, Math.round(x)))] : () => hemFlat;
    let hemMax = hemFlat; if (hemS) { hemMax = -Infinity; for (let x = hx0; x <= hx1; x++) hemMax = Math.max(hemMax, hemS[x]); }
    const kb = keepBody(A, Rd, w, h, neck, span, cxAt, hemAt, hemMax);
    if (kb) { ctx.putImageData(new ImageData(kb.img, w, h), 0, 0); kept = true; torsoM = kb.torso; }
  }
  if (!kept && wf < 1.005 && Math.abs(dlM) < 0.005) return src;

  // --- 1) 가로 넓히기 (줄마다) ---
  const srow = new Float32Array(h);
  for (let y = 0; y < h; y++) srow[y] = 1 + (wf - 1) * sm(neck[1] + 0.12 * span, neck[1] + 0.45 * span, y) * (1 - sm(hem0, hem0 + 0.15 * span, y));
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
  // 체형 유지로 넓힌 몸통은 팔 뼈대 근처라도 몸통 (같이 옮겨야 밑단·주름이 끊기지 않음)
  if (torsoM) for (let y = 0; y < h; y++) {
    const cx = cxAt(y), s = srow[y];
    for (let x = 0; x < w; x++) {
      const k = y * w + x; if (!arm[k]) continue;
      const xs = Math.round(cx + (x - cx) / s);
      if (xs >= 0 && xs < w && torsoM[y * w + xs]) arm[k] = 0;
    }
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
  return tryOnHF(await toBlob(person), { cut: await onWhite(garment.image), model }, 'tops', { token: hfToken, onStatus });
}
