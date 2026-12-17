/**
 * 전신 스캔 처리: 한 바퀴 프레임 → 사람 마스크 + 360° 카메라 위치 + 실제 크기 → 실사 학습 데이터(zip)
 *
 * 카메라 위치: 프레임마다 몸 관절 33개 2D 위치를 모아 다시점 최소제곱(얼굴과 같은 방법)으로
 *             관절 3D 위치와 프레임별 카메라를 동시에 구함. 가려진 관절은 visibility 로 가중치 낮춤.
 * 실제 크기: 코~발뒤꿈치 높이 ≈ 키의 90% 로 맞춤 (키는 사용자가 입력한 값)
 */
import { strToU8, zipSync } from 'fflate';
import { loadImage } from './image';
import { rgbaPng } from './rgbaPng';
import type { BodyFrame } from '../components/BodyScan';
import { getPoseLandmarker, RIGID_JOINTS } from './pose';
import { reconstruct } from './reconstruct';

export interface BodyScanData {
  frames: { image: string; mask?: string; w: number; h: number; A: number[]; t: number[]; yaw: number }[];
  X: number[]; // 33*3 관절 (몸 좌표: x 오른쪽, y 아래, z 카메라 반대, 단위 = 기준 프레임 가로폭)
  metersPerUnit: number;
  /** 몸 좌표에서 바닥(발뒤꿈치) 높이, 몸 중심, 목 자를 높이 */
  floorY: number; center: [number, number]; neckY: number; topY: number; radius: number;
  createdAt: number;
}

const cross = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: number[]) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

/**
 * 사람 영역 마스크 (Brush: 흰색 = 사용, 검정 = 무시).
 * pts(이 프레임의 관절)가 있으면 그 관절이 있는 덩어리만 남김 → 뒤에 있는 다른 사람·가구 조각이 섞이지 않음.
 * 관절 대부분이 마스크 밖이면(엉뚱한 사람을 잡음) undefined → 이 프레임은 학습에서 뺌.
 */
export async function maskOf(canvas: HTMLCanvasElement, pts?: number[]): Promise<string | undefined> {
  try {
    const { getSegmenter } = await import('./garment');
    const seg = await getSegmenter();
    const res = seg.segment(canvas);
    const ms = res.confidenceMasks;
    if (!ms?.[0]) return undefined;
    const mw = ms[0].width, mh = ms[0].height;
    // 머리카락 + 피부 + 얼굴 + 옷 만 (발밑 매트·소품 같은 '기타'는 뺌)
    const parts = [1, 2, 3, 4].map((k) => ms[k]?.getAsFloat32Array()).filter(Boolean) as Float32Array[];
    const bgd = ms[0].getAsFloat32Array();
    res.close?.();
    const on = new Uint8Array(mw * mh);
    for (let i = 0; i < bgd.length; i++) {
      let pv = 0;
      for (const a of parts) pv += a[i];
      on[i] = (parts.length ? pv > 0.5 : bgd[i] < 0.5) ? 1 : 0;
    }
    let keep = on;
    if (pts) {
      // 몸통·다리 관절에서 출발해 이어진 영역만
      const seeds = [11, 12, 23, 24, 25, 26, 27, 28].filter((j) => pts[j * 3 + 2] > 0.5 && pts[j * 3] > 0 && pts[j * 3] < 1 && pts[j * 3 + 1] > 0 && pts[j * 3 + 1] < 1);
      if (seeds.length < 4) return undefined;
      keep = new Uint8Array(mw * mh);
      const stack: number[] = [];
      let hit = 0;
      for (const j of seeds) {
        const x = Math.min(mw - 1, Math.floor(pts[j * 3] * mw)), y = Math.min(mh - 1, Math.floor(pts[j * 3 + 1] * mh));
        // 관절 바로 옆(작은 반경) 안에 사람 픽셀이 있으면 거기서 시작
        let found = -1;
        for (let r = 0; r <= 3 && found < 0; r++) for (let dy = -r; dy <= r && found < 0; dy++) for (let dx = -r; dx <= r; dx++) {
          const xx = x + dx, yy = y + dy;
          if (xx >= 0 && yy >= 0 && xx < mw && yy < mh && on[yy * mw + xx]) { found = yy * mw + xx; break; }
        }
        if (found >= 0) { hit++; if (!keep[found]) { keep[found] = 1; stack.push(found); } }
      }
      if (hit < seeds.length * 0.75) return undefined;
      // 무릎 아래는 다리(무릎·발목·발) 폭 안쪽만 → 발밑 매트·바닥 조각 제거
      const legs = [25, 26, 27, 28, 29, 30, 31, 32].filter((j) => pts[j * 3 + 2] > 0.3);
      if (legs.length >= 4) {
        const kneeY = Math.min(pts[25 * 3 + 1], pts[26 * 3 + 1]);
        const xs = legs.map((j) => pts[j * 3]);
        const footY = Math.max(...[29, 30, 31, 32].map((j) => pts[j * 3 + 1]));
        const x0 = (Math.min(...xs) - 0.05) * mw, x1 = (Math.max(...xs) + 0.05) * mw;
        for (let y = Math.floor(kneeY * mh); y < mh; y++) for (let x = 0; x < mw; x++) {
          if (x < x0 || x > x1 || y > (footY + 0.025) * mh) on[y * mw + x] = 0;
        }
      }
      while (stack.length) {
        const i = stack.pop()!, x = i % mw, y = (i - x) / mw;
        const nb = [x > 0 ? i - 1 : -1, x < mw - 1 ? i + 1 : -1, y > 0 ? i - mw : -1, y < mh - 1 ? i + mw : -1];
        for (const n of nb) if (n >= 0 && on[n] && !keep[n]) { keep[n] = 1; stack.push(n); }
      }
    }
    const c = document.createElement('canvas');
    c.width = mw; c.height = mh;
    const ctx = c.getContext('2d')!;
    const img = ctx.createImageData(mw, mh);
    for (let i = 0; i < keep.length; i++) {
      const v = keep[i] ? 255 : 0;
      img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    const out = document.createElement('canvas');
    out.width = canvas.width; out.height = canvas.height;
    out.getContext('2d')!.drawImage(c, 0, 0, out.width, out.height);
    return out.toDataURL('image/png');
  } catch (e) {
    console.warn('몸 마스크 실패', e);
    return undefined;
  }
}

export async function processBodyScan(frames: BodyFrame[], heightCm: number, onProgress?: (m: string) => void): Promise<BodyScanData> {
  if (frames.length < 8) throw new Error('각도가 너무 적어요');
  const N = 33;
  const ref = frames.reduce((b, f, i) => (Math.min(f.yaw, 360 - f.yaw) < Math.min(frames[b].yaw, 360 - frames[b].yaw) ? i : b), 0);
  const rigid = new Set(RIGID_JOINTS);

  onProgress?.('한 바퀴 카메라 위치 계산 중…');
  const obs = frames.map((f) => {
    const r = f.canvas.height / f.canvas.width;
    const pts = new Float64Array(N * 2), conf = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      pts[i * 2] = f.pts[i * 3]; pts[i * 2 + 1] = f.pts[i * 3 + 1] * r;
      conf[i] = rigid.has(i) ? Math.max(0, Math.min(1, f.pts[i * 3 + 2])) : 0;
    }
    return { pts, conf };
  });
  // 초기 3D: 기준 프레임 2D + MediaPipe 3D 깊이(미터 → 화면 단위로 환산)
  const F = frames[ref], o = obs[ref];
  const sh2d = Math.hypot(o.pts[22] - o.pts[24], o.pts[23] - o.pts[25]);
  const sh3d = Math.hypot(F.world[33] - F.world[36], F.world[34] - F.world[37]) || 0.35;
  const k0 = sh2d / sh3d;
  const init = new Float64Array(N * 3);
  for (let i = 0; i < N; i++) { init[i * 3] = o.pts[i * 2]; init[i * 3 + 1] = o.pts[i * 2 + 1]; init[i * 3 + 2] = F.world[i * 3 + 2] * k0; }
  const rec = reconstruct(obs, init, ref, null, 40);
  const X = Array.from(rec.X);

  // 실제 크기
  const noseY = X[1], heelY = (X[29 * 3 + 1] + X[30 * 3 + 1]) / 2;
  const metersPerUnit = (0.9 * heightCm) / 100 / Math.max(1e-6, heelY - noseY); // 코~발뒤꿈치 ≈ 키의 90%
  const shY = (X[11 * 3 + 1] + X[12 * 3 + 1]) / 2;
  const neckY = noseY + (shY - noseY) * 0.55;
  const cx = (X[23 * 3] + X[24 * 3]) / 2, cz = (X[23 * 3 + 2] + X[24 * 3 + 2]) / 2;
  let radius = 0;
  for (const i of RIGID_JOINTS) radius = Math.max(radius, Math.hypot(X[i * 3] - cx, X[i * 3 + 2] - cz));
  radius += (0.12 / metersPerUnit); // 몸 두께/옷 여유 12cm
  const topY = noseY - (0.16 * heightCm) / 100 / metersPerUnit;

  const out: BodyScanData['frames'] = [];
  for (let k = 0; k < frames.length; k++) {
    onProgress?.(`사람 영역 분리 중… (${k + 1}/${frames.length})`);
    const f = frames[k], w = f.canvas.width;
    const a = rec.A[k], t = rec.t[k];
    // 관측 단위(가로폭) → 픽셀
    const mask = await maskOf(f.canvas, f.pts);
    if (!mask) continue; // 사람을 제대로 못 잘라낸 장면은 학습에서 뺌 (배경·다른 사람이 섞이면 3D 가 지저분해짐)
    out.push({
      image: f.canvas.toDataURL('image/jpeg', 0.9),
      mask,
      w, h: f.canvas.height,
      A: Array.from(a, (v) => v * w), t: [t[0] * w, t[1] * w], yaw: f.yaw,
    });
  }
  if (out.length < 8) throw new Error(`사람을 깨끗하게 잘라낼 수 있는 장면이 ${out.length}개뿐이에요 (8개 이상 필요). 배경에 다른 사람이 없고, 몸이 화면에 다 나오게 다시 찍어 주세요.`);
  return { frames: out, X, metersPerUnit, floorY: heelY, center: [cx, cz], neckY, topY, radius, createdAt: Date.now() };
}

/** Brush/nerfstudio 학습 데이터 (images/, masks/, transforms.json, points.ply) */
export async function buildBodyDataset(b: BodyScanData): Promise<Uint8Array> {
  const files: Record<string, Uint8Array> = {};
  const frames: unknown[] = [];
  const toBytes = async (dataUrl: string) => new Uint8Array(await (await fetch(dataUrl)).arrayBuffer());
  const origin = [b.center[0], b.floorY, b.center[1]];
  for (let k = 0; k < b.frames.length; k++) {
    const f = b.frames[k];
    const name = `frame_${String(k).padStart(3, '0')}`;
    // 사람 바깥은 투명하게 (학습기가 배경을 몸 주변의 빛나는 점으로 배우지 않게). 마스크도 따로 넣어 둠 (GPU 서버용)
    let file = `images/${name}.jpg`;
    if (f.mask) {
      files[`masks/${name}.png`] = await toBytes(f.mask);
      try {
        const [im, mk] = await Promise.all([loadImage(f.image), loadImage(f.mask)]);
        const c = document.createElement('canvas');
        c.width = f.w; c.height = f.h;
        const ctx = c.getContext('2d', { willReadFrequently: true })!;
        ctx.drawImage(mk, 0, 0, f.w, f.h);
        const md = ctx.getImageData(0, 0, f.w, f.h).data;
        ctx.drawImage(im, 0, 0, f.w, f.h);
        const id = ctx.getImageData(0, 0, f.w, f.h);
        const alpha = new Float32Array(f.w * f.h);
        for (let i = 0; i < alpha.length; i++) alpha[i] = md[i * 4] / 255;
        file = `images/${name}.png`;
        files[file] = rgbaPng(id, alpha, Math.round(Math.max(f.w, f.h) / 60));
      } catch (e) {
        console.warn('투명 배경 만들기 실패 (원본 사진 사용)', e);
      }
    }
    if (file.endsWith('.jpg')) files[file] = await toBytes(f.image);
    const A = f.A, s = (Math.hypot(A[0], A[1], A[2]) + Math.hypot(A[3], A[4], A[5])) / 2;
    const q1 = norm([A[0], A[1], A[2]]), q2 = norm([A[3], A[4], A[5]]), q3 = norm(cross(q1, q2));
    // 원점을 발 아래 몸 중심으로
    const tx = f.t[0] + A[0] * origin[0] + A[1] * origin[1] + A[2] * origin[2];
    const ty = f.t[1] + A[3] * origin[0] + A[4] * origin[1] + A[5] * origin[2];
    const fpx = (0.5 * Math.hypot(f.w, f.h)) / Math.tan((37.5 * Math.PI) / 180); // 대각 화각 75° 가정
    const cx = f.w / 2, cy = f.h / 2, D = fpx / s;
    const T = [(tx - cx) / s, (ty - cy) / s, D];
    const R = [q1, q2, q3];
    const C = [0, 1, 2].map((j) => -(R[0][j] * T[0] + R[1][j] * T[1] + R[2][j] * T[2]));
    frames.push({
      file_path: file,
      fl_x: fpx, fl_y: fpx, cx, cy, w: f.w, h: f.h,
      transform_matrix: [
        [R[0][0], -R[1][0], -R[2][0], C[0]],
        [R[0][1], -R[1][1], -R[2][1], C[1]],
        [R[0][2], -R[1][2], -R[2][2], C[2]],
        [0, 0, 0, 1],
      ],
    });
  }
  // 초기 점구름: 모든 방향의 실루엣(마스크)으로 깎아낸 실제 몸 형태(비주얼 헐) + 사진 색
  const pts: string[] = await visualHullSeed(b, origin);
  for (let i = 0; i < 33; i++) pts.push(`${b.X[i * 3] - origin[0]} ${b.X[i * 3 + 1] - origin[1]} ${b.X[i * 3 + 2] - origin[2]} 150 130 120`);
  let seed = 11;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const r = b.radius * 0.6, top = b.topY - b.floorY;
  while (pts.length < 3000) {
    const ang = rnd() * Math.PI * 2, rr = Math.sqrt(rnd()) * r;
    pts.push(`${Math.cos(ang) * rr} ${rnd() * top} ${Math.sin(ang) * rr} 140 120 110`);
  }
  files['points.ply'] = strToU8(`ply\nformat ascii 1.0\nelement vertex ${pts.length}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n${pts.join('\n')}\n`);
  files['transforms.json'] = strToU8(JSON.stringify({ camera_model: 'OPENCV', frames, ply_file_path: 'points.ply' }));
  return zipSync(files, { level: 0 });
}

/** 불러온 전신 실사(.ply)에서 사람 영역만 남길 범위 (데이터셋 좌표 = 몸 좌표 - 발밑 원점) */
export function bodyCropMeta(b: BodyScanData, removeHead: boolean) {
  return {
    radius: b.radius,
    minY: b.topY - b.floorY - 0.05 / b.metersPerUnit, // y 는 아래가 + (머리가 음수)
    maxY: 0.03 / b.metersPerUnit,
    headCutY: removeHead ? b.neckY - b.floorY : null,
  };
}

async function imageData(src: string, maxW = 480) {
  const img = await new Promise<HTMLImageElement>((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });
  const s = Math.min(1, maxW / img.width);
  const c = document.createElement('canvas');
  c.width = Math.round(img.width * s); c.height = Math.round(img.height * s);
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(img, 0, 0, c.width, c.height);
  return { d: ctx.getImageData(0, 0, c.width, c.height).data, w: c.width, h: c.height, s };
}

/** 실루엣 교집합(비주얼 헐)으로 몸 표면 점 + 색 */
async function visualHullSeed(b: BodyScanData, origin: number[]): Promise<string[]> {
  const views = await Promise.all(b.frames.filter((f) => f.mask).map(async (f) => {
    const [im, mk] = await Promise.all([imageData(f.image), imageData(f.mask!)]);
    const q = norm(cross([f.A[0], f.A[1], f.A[2]], [f.A[3], f.A[4], f.A[5]]));
    return { f, im, mk, q };
  }));
  if (views.length < 6) return [];
  const H = b.floorY - b.topY, R = b.radius;
  const NY = 120, vox = H / NY, NX = Math.ceil((2 * R) / vox);
  const inside = new Uint8Array(NX * NY * NX);
  const id = (i: number, j: number, k: number) => (k * NY + j) * NX + i;
  const P = (i: number, j: number, k: number) => [b.center[0] - R + (i + 0.5) * vox, b.topY + (j + 0.5) * vox, b.center[1] - R + (k + 0.5) * vox];
  for (let k = 0; k < NX; k++) for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    const X = P(i, j, k);
    let inAll = 1;
    for (const v of views) {
      const u = (v.f.A[0] * X[0] + v.f.A[1] * X[1] + v.f.A[2] * X[2] + v.f.t[0]) * v.mk.s;
      const w = (v.f.A[3] * X[0] + v.f.A[4] * X[1] + v.f.A[5] * X[2] + v.f.t[1]) * v.mk.s;
      if (u < 0 || w < 0 || u >= v.mk.w || w >= v.mk.h) continue;
      if (v.mk.d[((w | 0) * v.mk.w + (u | 0)) * 4] < 128) { inAll = 0; break; }
    }
    inside[id(i, j, k)] = inAll;
  }
  const out: string[] = [];
  for (let k = 1; k < NX - 1; k++) for (let j = 1; j < NY - 1; j++) for (let i = 1; i < NX - 1; i++) {
    if (!inside[id(i, j, k)]) continue;
    const nb = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
    const open = nb.filter(([a, c, e]) => !inside[id(i + a, j + c, k + e)]);
    if (!open.length) continue; // 표면만
    const X = P(i, j, k);
    const n = norm(open.reduce((s2, o) => [s2[0] + o[0], s2[1] + o[1], s2[2] + o[2]], [0, 0, 0]));
    // 이 표면을 가장 정면으로 본 사진의 색
    let best = -1, col = [140, 120, 110];
    for (const v of views) {
      const facing = -(n[0] * v.q[0] + n[1] * v.q[1] + n[2] * v.q[2]);
      if (facing <= best) continue;
      const u = (v.f.A[0] * X[0] + v.f.A[1] * X[1] + v.f.A[2] * X[2] + v.f.t[0]) * v.im.s;
      const w = (v.f.A[3] * X[0] + v.f.A[4] * X[1] + v.f.A[5] * X[2] + v.f.t[1]) * v.im.s;
      if (u < 0 || w < 0 || u >= v.im.w || w >= v.im.h) continue;
      const pi = ((w | 0) * v.im.w + (u | 0)) * 4;
      best = facing; col = [v.im.d[pi], v.im.d[pi + 1], v.im.d[pi + 2]];
    }
    out.push(`${X[0] - origin[0]} ${X[1] - origin[1]} ${X[2] - origin[2]} ${col[0]} ${col[1]} ${col[2]}`);
  }
  // 너무 많으면 고르게 줄이기 (학습 시작점으로 3만 개면 충분)
  if (out.length > 30000) { const st = out.length / 30000; return Array.from({ length: 30000 }, (_, i) => out[Math.floor(i * st)]); }
  return out;
}

/**
 * 3D 로 입어보기: 전신 스캔의 각 방향 사진에 가상 피팅 AI 로 옷을 입힌 뒤,
 * 같은 카메라 위치 그대로 새 학습 데이터로 만든다 (→ Brush 학습 → 옷 입은 실사 3D).
 * 옷을 여러 벌 고르면 방향마다 순서대로 겹쳐 입힘. 실패한 방향(주로 등 쪽)은 건너뜀.
 */
export async function dressBodyScan(
  b: BodyScanData,
  dressOne: (person: string, idx: number) => Promise<string>,
  maxViews: number,
  onProgress?: (m: string) => void,
): Promise<{ scan: BodyScanData; used: number; failed: number }> {
  // 방향이 고르게 퍼지도록 고르기 (앞쪽 우선: 쇼핑몰 사진은 대부분 앞모습)
  const sorted = [...b.frames].sort((x, y) => Math.min(x.yaw, 360 - x.yaw) - Math.min(y.yaw, 360 - y.yaw));
  const step = Math.max(1, sorted.length / maxViews);
  const pick = Array.from({ length: Math.min(maxViews, sorted.length) }, (_, i) => sorted[Math.floor(i * step)]);
  const out: BodyScanData['frames'] = [];
  let failed = 0;
  for (let i = 0; i < pick.length; i++) {
    const f = pick[i];
    onProgress?.(`방향 ${i + 1}/${pick.length} 입히는 중 (${Math.round(f.yaw)}°)`);
    try {
      const dressed = await dressOne(f.image, i);
      // 결과를 원래 프레임 크기로 맞춤 (카메라 위치를 그대로 쓰기 위해)
      const img = await new Promise<HTMLImageElement>((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = dressed; });
      const c = document.createElement('canvas');
      c.width = f.w; c.height = f.h;
      c.getContext('2d')!.drawImage(img, 0, 0, f.w, f.h);
      out.push({ ...f, image: c.toDataURL('image/jpeg', 0.92), mask: (await maskOf(c)) ?? f.mask });
    } catch (e) {
      console.warn('입히기 실패한 방향', f.yaw, e);
      failed++;
    }
  }
  if (out.length < 6) throw new Error(`옷을 입힌 방향이 너무 적어요 (${out.length}개). 정면이 잘 보이는 전신 스캔으로 다시 시도해 주세요.`);
  return { scan: { ...b, frames: out, createdAt: Date.now() }, used: out.length, failed };
}
