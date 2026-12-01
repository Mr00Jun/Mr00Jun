import * as THREE from 'three';
import { FACE_TRIANGLES, FACE_UV } from './faceTopology';
import { LM } from '../lib/faceMesh';
import { delightPixels, loadImage } from '../lib/image';
import type { FaceScan } from '../lib/types';
import { HEAD_TO_FACE } from '../lib/faceMetrics';

/**
 * 정면 사진의 MediaPipe 랜드마크로 실제 얼굴 형상 메시를 만들고,
 * 그 뒤에 두개골(타원체)을 맞춰 붙인 3D 머리.
 *
 * - 얼굴: 468개 랜드마크 → 삼각형 메시. 텍스처는 정면 사진 그대로(UV = 이미지 좌표)
 * - 두개골: 얼굴 폭/높이에 맞춘 타원체. 앞쪽은 정면 사진을 같은 투영으로 구워 넣어
 *   이마·머리카락·귀가 얼굴과 이어지고, 옆/뒤는 측면/후면 사진 합성 텍스처를 사용.
 */

export interface HeadResult {
  group: THREE.Group; // 원점 = 목 위쪽(턱 높이), +z 가 얼굴 방향
  height: number; // 턱 ~ 정수리 (미터)
  width: number; // 머리 폭 (미터)
  dispose: () => void;
}

const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

// ---------- 다각도 샘플링 (영상 스캔이 있을 때) ----------
export interface View {
  data: Uint8ClampedArray; w: number; h: number;
  A: number[]; t: number[];
  mask?: { data: Uint8ClampedArray; w: number; h: number };
  d: [number, number, number]; // 카메라 시선 방향(크롭 좌표계)
  /** 얼굴 메시 깊이 버퍼(저해상도): 이 프레임에서 얼굴이 가리는 곳 판별 */
  zbuf: Float32Array; zw: number; zh: number;
}

const ZS = 4; // 깊이 버퍼 축소 배율

/** 프레임마다 얼굴 메시를 투영해 '카메라에서 가장 가까운 깊이'를 기록 */
function buildZBuffer(v: Omit<View, 'zbuf' | 'zw' | 'zh'>, lm: number[]) {
  const zw = Math.ceil(v.w / ZS), zh = Math.ceil(v.h / ZS);
  const z = new Float32Array(zw * zh).fill(Infinity);
  const N = 468;
  const sx = new Float64Array(N), sy = new Float64Array(N), sd = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const X = lm[i * 3], Y = lm[i * 3 + 1], Z = lm[i * 3 + 2];
    sx[i] = (v.A[0] * X + v.A[1] * Y + v.A[2] * Z + v.t[0]) / ZS;
    sy[i] = (v.A[3] * X + v.A[4] * Y + v.A[5] * Z + v.t[1]) / ZS;
    sd[i] = v.d[0] * X + v.d[1] * Y + v.d[2] * Z;
  }
  for (let t = 0; t < FACE_TRIANGLES.length; t += 3) {
    const a = FACE_TRIANGLES[t], b = FACE_TRIANGLES[t + 1], c = FACE_TRIANGLES[t + 2];
    const den = (sy[b] - sy[c]) * (sx[a] - sx[c]) + (sx[c] - sx[b]) * (sy[a] - sy[c]);
    if (Math.abs(den) < 1e-9) continue;
    const x0 = Math.max(0, Math.floor(Math.min(sx[a], sx[b], sx[c])));
    const x1 = Math.min(zw - 1, Math.ceil(Math.max(sx[a], sx[b], sx[c])));
    const y0 = Math.max(0, Math.floor(Math.min(sy[a], sy[b], sy[c])));
    const y1 = Math.min(zh - 1, Math.ceil(Math.max(sy[a], sy[b], sy[c])));
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const w0 = ((sy[b] - sy[c]) * (x - sx[c]) + (sx[c] - sx[b]) * (y - sy[c])) / den;
      const w1 = ((sy[c] - sy[a]) * (x - sx[c]) + (sx[a] - sx[c]) * (y - sy[c])) / den;
      const w2 = 1 - w0 - w1;
      if (w0 < -0.05 || w1 < -0.05 || w2 < -0.05) continue;
      const d = w0 * sd[a] + w1 * sd[b] + w2 * sd[c];
      const i = y * zw + x;
      if (d < z[i]) z[i] = d;
    }
  }
  return { zbuf: z, zw, zh };
}

async function pixels(src: string) {
  const img = await loadImage(src);
  const c = document.createElement('canvas');
  c.width = img.width; c.height = img.height;
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(img, 0, 0);
  return { data: ctx.getImageData(0, 0, c.width, c.height).data, w: c.width, h: c.height };
}

export async function loadViews(scan: FaceScan, lm: number[], delight = false): Promise<View[]> {
  return Promise.all(scan.frames.map(async (f) => {
    const img = await pixels(f.image);
    if (delight) img.data.set(delightPixels(img.data, img.w, img.h));
    const mask = f.mask ? await pixels(f.mask) : undefined;
    const a = f.A;
    const cx = a[1] * a[5] - a[2] * a[4], cy = a[2] * a[3] - a[0] * a[5], cz = a[0] * a[4] - a[1] * a[3];
    const l = Math.hypot(cx, cy, cz) || 1;
    const base = { ...img, A: f.A, t: f.t, mask, d: [cx / l, cy / l, cz / l] as [number, number, number] };
    return { ...base, ...buildZBuffer(base, lm) };
  }));
}

/**
 * 크롭 좌표의 3D 점(+법선)을 모든 프레임에 투영해, 그 부위를 가장 정면으로 본 프레임 위주로 색을 섞는다.
 * 배경 마스크 밖(배경)은 쓰지 않는다. 반환: [r,g,b,가중치합]
 */
export function sampleViews(views: View[], x: number, y: number, z: number, nx: number, ny: number, nz: number, out: number[], power = 4, zEps = 0.012) {
  let r = 0, g = 0, b = 0, ws = 0;
  for (const v of views) {
    const facing = -(nx * v.d[0] + ny * v.d[1] + nz * v.d[2]);
    if (facing <= 0.05) continue;
    const px = v.A[0] * x + v.A[1] * y + v.A[2] * z + v.t[0];
    const py = v.A[3] * x + v.A[4] * y + v.A[5] * z + v.t[1];
    if (px < 0 || py < 0 || px >= v.w - 1 || py >= v.h - 1) continue;
    // 가림 판정: 이 프레임에서 얼굴 표면이 이 점보다 앞에 있으면 이 점은 안 보임
    const zi = Math.floor(py / ZS) * v.zw + Math.floor(px / ZS);
    const depth = v.d[0] * x + v.d[1] * y + v.d[2] * z;
    if (depth > v.zbuf[zi] + zEps) continue;
    let w = facing ** power;
    if (v.mask) {
      const mx = Math.floor((px / v.w) * v.mask.w), my = Math.floor((py / v.h) * v.mask.h);
      w *= v.mask.data[(my * v.mask.w + mx) * 4] / 255;
    }
    if (w < 1e-4) continue;
    // 쌍선형 보간
    const ix = Math.floor(px), iy = Math.floor(py), fx = px - ix, fy = py - iy;
    const i00 = (iy * v.w + ix) * 4, i10 = i00 + 4, i01 = i00 + v.w * 4, i11 = i01 + 4;
    const d = v.data;
    for (let ch = 0; ch < 3; ch++) {
      const val = (d[i00 + ch] * (1 - fx) + d[i10 + ch] * fx) * (1 - fy) + (d[i01 + ch] * (1 - fx) + d[i11 + ch] * fx) * fy;
      if (ch === 0) r += w * val; else if (ch === 1) g += w * val; else b += w * val;
    }
    ws += w;
  }
  out[0] = r; out[1] = g; out[2] = b; out[3] = ws;
}

/** 얼굴 메시 표준 UV 펼침 위에 다각도 사진을 합쳐 얼굴 텍스처(아틀라스)를 굽는다 */
function bakeFaceAtlas(views: View[], landmarks: number[], fallback: string, size = 1024): HTMLCanvasElement {
  const N = 468;
  // 크롭 좌표계 정점 법선 (카메라 쪽 = -z 가 되도록)
  const nrm = new Float64Array(N * 3);
  for (let t = 0; t < FACE_TRIANGLES.length; t += 3) {
    const [i, j, k] = [FACE_TRIANGLES[t], FACE_TRIANGLES[t + 1], FACE_TRIANGLES[t + 2]];
    const ax = landmarks[i * 3], ay = landmarks[i * 3 + 1], az = landmarks[i * 3 + 2];
    const e1 = [landmarks[j * 3] - ax, landmarks[j * 3 + 1] - ay, landmarks[j * 3 + 2] - az];
    const e2 = [landmarks[k * 3] - ax, landmarks[k * 3 + 1] - ay, landmarks[k * 3 + 2] - az];
    const c = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    for (const v of [i, j, k]) for (let d = 0; d < 3; d++) nrm[v * 3 + d] += c[d];
  }
  let sz = 0;
  for (let i = 0; i < N; i++) sz += nrm[i * 3 + 2];
  const flip = sz > 0 ? -1 : 1;
  for (let i = 0; i < N; i++) {
    const l = Math.hypot(nrm[i * 3], nrm[i * 3 + 1], nrm[i * 3 + 2]) || 1;
    for (let d = 0; d < 3; d++) nrm[i * 3 + d] *= flip / l;
  }

  const c = document.createElement('canvas');
  c.width = c.height = size;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = fallback;
  ctx.fillRect(0, 0, size, size);
  const img = ctx.getImageData(0, 0, size, size);
  const o = [0, 0, 0, 0];
  for (let t = 0; t < FACE_TRIANGLES.length; t += 3) {
    const vi = [FACE_TRIANGLES[t], FACE_TRIANGLES[t + 1], FACE_TRIANGLES[t + 2]];
    const P = vi.map((i) => [FACE_UV[i * 2] * size, (1 - FACE_UV[i * 2 + 1]) * size]);
    const den = (P[1][1] - P[2][1]) * (P[0][0] - P[2][0]) + (P[2][0] - P[1][0]) * (P[0][1] - P[2][1]);
    if (Math.abs(den) < 1e-9) continue;
    const x0 = Math.max(0, Math.floor(Math.min(P[0][0], P[1][0], P[2][0])) - 1);
    const x1 = Math.min(size - 1, Math.ceil(Math.max(P[0][0], P[1][0], P[2][0])) + 1);
    const y0 = Math.max(0, Math.floor(Math.min(P[0][1], P[1][1], P[2][1])) - 1);
    const y1 = Math.min(size - 1, Math.ceil(Math.max(P[0][1], P[1][1], P[2][1])) + 1);
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const px = x + 0.5, py = y + 0.5;
        const w0 = ((P[1][1] - P[2][1]) * (px - P[2][0]) + (P[2][0] - P[1][0]) * (py - P[2][1])) / den;
        const w1 = ((P[2][1] - P[0][1]) * (px - P[2][0]) + (P[0][0] - P[2][0]) * (py - P[2][1])) / den;
        const w2 = 1 - w0 - w1;
        if (w0 < -0.02 || w1 < -0.02 || w2 < -0.02) continue; // 살짝 넉넉하게 → 이음새 방지
        const bw = [w0, w1, w2];
        let X = 0, Y = 0, Z = 0, nx = 0, ny = 0, nz = 0;
        for (let q = 0; q < 3; q++) {
          const i = vi[q];
          X += bw[q] * landmarks[i * 3]; Y += bw[q] * landmarks[i * 3 + 1]; Z += bw[q] * landmarks[i * 3 + 2];
          nx += bw[q] * nrm[i * 3]; ny += bw[q] * nrm[i * 3 + 1]; nz += bw[q] * nrm[i * 3 + 2];
        }
        const nl = Math.hypot(nx, ny, nz) || 1;
        sampleViews(views, X, Y, Z, nx / nl, ny / nl, nz / nl, o, 6);
        if (o[3] <= 1e-4) continue;
        const di = (y * size + x) * 4;
        img.data[di] = o[0] / o[3]; img.data[di + 1] = o[1] / o[3]; img.data[di + 2] = o[2] / o[3];
      }
    }
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

export async function buildHead(opts: {
  landmarks: number[];
  frontPhoto: string;
  baseTexture: HTMLCanvasElement; // composeHeadTexture 결과 (피부/머리카락/옆/뒤)
  headWidth: number; // 미터 (실측값이 없을 때의 기본 머리 폭)
  /** 실측: 크롭 좌표 1단위 = 몇 미터 (홍채 기준). 있으면 얼굴/머리를 실제 크기로 */
  metersPerUnit?: number;
  /** 추가 크기 보정 배율 (줄자로 잰 머리둘레 ÷ 추정 머리둘레) */
  sizeScale?: number;
  scan?: FaceScan; // 영상 스캔: 있으면 얼굴/머리 텍스처를 여러 각도에서 합성
  skinTone?: string;
  /** 실사 머리(3D 가우시안). 좌표 = 정면 크롭 좌표 - splatOrigin. 있으면 메시 머리 대신 표시 */
  splat?: THREE.Object3D;
  splatOrigin?: [number, number, number];
}): Promise<HeadResult> {
  const { landmarks, frontPhoto, baseTexture, scan } = opts;
  let headWidth = opts.headWidth;
  const views = scan?.frames.length ? await loadViews(scan, landmarks) : null;
  const N = 468;
  const P = (i: number) => new THREE.Vector3(landmarks[i * 3] - 0.5, 0.5 - landmarks[i * 3 + 1], -landmarks[i * 3 + 2]);

  // ---- 1) 이미지 좌표 → 머리 로컬 좌표(미터) 변환: 기울기(roll)/좌우 회전(yaw) 보정 후 스케일 ----
  const eyeR = P(LM.rightEyeOuter), eyeL = P(LM.leftEyeOuter);
  const roll = Math.atan2(eyeL.y - eyeR.y, eyeL.x - eyeR.x);
  const edgeR = P(LM.rightFaceEdge), edgeL = P(LM.leftFaceEdge);
  const mid = edgeR.clone().add(edgeL).multiplyScalar(0.5);
  const rollM = new THREE.Matrix4().makeRotationZ(-roll);
  const dEdge = edgeL.clone().sub(edgeR).applyMatrix4(rollM);
  const yaw = Math.atan2(dEdge.z, dEdge.x);
  const faceW = Math.hypot(dEdge.x, dEdge.z);
  let k = (headWidth * HEAD_TO_FACE) / faceW;
  if (opts.metersPerUnit) {
    // 실측 크기: 얼굴 폭이 실제 mm 가 되도록 하고, 머리 폭은 얼굴 폭에서 계산
    k = opts.metersPerUnit;
    headWidth = (faceW * k) / HEAD_TO_FACE;
  }
  if (opts.sizeScale) {
    k *= opts.sizeScale;
    headWidth *= opts.sizeScale;
  }

  const M = new THREE.Matrix4()
    .makeScale(k, k, k)
    .multiply(new THREE.Matrix4().makeRotationY(yaw))
    .multiply(rollM)
    .multiply(new THREE.Matrix4().makeTranslation(-mid.x, -mid.y, -mid.z));
  const Minv = M.clone().invert();

  const Q: THREE.Vector3[] = [];
  for (let i = 0; i < N; i++) Q.push(P(i).applyMatrix4(M));

  // ---- 2) 두개골 타원체 맞추기 ----
  const chinY = Q[LM.chin].y;
  const topY = Q[LM.foreheadTop].y;
  const fh = topY - chinY;
  let crownY = topY + fh * 0.36;
  const rx = headWidth / 2;
  const cy = (crownY + chinY) / 2 + fh * 0.02; // 아래로 길게 → 턱 뒤까지 채움
  const ry = crownY - cy;
  const rz = rx * 1.15;

  // 외곽 경계(얼굴 테두리) 찾기
  const edgeCount = new Map<number, number>();
  const ekey = (a: number, b: number) => (a < b ? a * 1000 + b : b * 1000 + a);
  for (let t = 0; t < FACE_TRIANGLES.length; t += 3) {
    for (const [a, b] of [[0, 1], [1, 2], [2, 0]]) {
      const kk = ekey(FACE_TRIANGLES[t + a], FACE_TRIANGLES[t + b]);
      edgeCount.set(kk, (edgeCount.get(kk) ?? 0) + 1);
    }
  }
  const boundary = new Set<number>();
  const adj = new Map<number, number[]>();
  for (const [kk, c] of edgeCount) {
    const a = Math.floor(kk / 1000), b = kk % 1000;
    if (c === 1) { boundary.add(a); boundary.add(b); }
    (adj.get(a) ?? adj.set(a, []).get(a)!).push(b);
    (adj.get(b) ?? adj.set(b, []).get(b)!).push(a);
  }
  // 정수리 쪽 랜드마크(10)에서 이어지는 경계만 '바깥 테두리'로 (눈/입 구멍 제외)
  const outer = new Set<number>();
  const stack = [LM.foreheadTop as number];
  while (stack.length) {
    const v = stack.pop()!;
    if (outer.has(v) || !boundary.has(v)) continue;
    outer.add(v);
    for (const n of adj.get(v) ?? []) {
      if (boundary.has(n) && edgeCount.get(ekey(v, n)) === 1) stack.push(n);
    }
  }
  const ring2 = new Set<number>();
  for (const v of outer) for (const n of adj.get(v) ?? []) if (!outer.has(n)) ring2.add(n);

  const skullFrontZ = (x: number, y: number, cz: number) => {
    const s = 1 - (x / rx) ** 2 - ((y - cy) / ry) ** 2;
    return s > 0 ? cz + rz * Math.sqrt(s) : null;
  };
  // 두개골이 얼굴 테두리(옆선)를 지나가도록 cz 결정 (테두리 점들 기준 중앙값)
  const cands: number[] = [];
  for (const i of outer) {
    const sv = 1 - (Q[i].x / rx) ** 2 - ((Q[i].y - cy) / ry) ** 2;
    if (sv > 0 && sv < 0.6) cands.push(Q[i].z - rz * Math.sqrt(sv));
  }
  cands.sort((a, b) => a - b);
  const cz = cands.length ? cands[Math.floor(cands.length / 2)] : -rz * 0.5;

  // 테두리 정점은 두개골 표면에 붙이고, 한 칸 안쪽은 절반만 붙여서 이음새를 자연스럽게
  // (실제 머리 형상이 있으면 타원체에 붙이지 않음 — 얼굴 테두리가 측정된 머리 표면과 이미 맞음)
  if (!scan?.headMesh) for (const [set, w] of [[outer, 1], [ring2, 0.5]] as const) {
    for (const i of set) {
      const z = skullFrontZ(Q[i].x, Q[i].y, cz);
      if (z !== null) Q[i].z = Q[i].z * (1 - w) + z * w;
    }
  }

  // 얼굴 표면 깊이 맵(정면에서 본 x,y → z). 두개골이 얼굴 앞으로 튀어나오지 않도록 눌러 넣는 데 사용
  const G = 128;
  const gx0 = -rx, gx1 = rx, gy0 = chinY - fh * 0.1, gy1 = crownY;
  const depth = new Float32Array(G * G).fill(-Infinity);
  for (let t = 0; t < FACE_TRIANGLES.length; t += 3) {
    const a = Q[FACE_TRIANGLES[t]], b = Q[FACE_TRIANGLES[t + 1]], c = Q[FACE_TRIANGLES[t + 2]];
    const toG = (v: THREE.Vector3) => [((v.x - gx0) / (gx1 - gx0)) * (G - 1), ((v.y - gy0) / (gy1 - gy0)) * (G - 1)];
    const [ax, ay] = toG(a), [bx, by] = toG(b), [cx2, cy2] = toG(c);
    const den = (by - cy2) * (ax - cx2) + (cx2 - bx) * (ay - cy2);
    if (Math.abs(den) < 1e-9) continue;
    for (let gy = Math.max(0, Math.floor(Math.min(ay, by, cy2))); gy <= Math.min(G - 1, Math.ceil(Math.max(ay, by, cy2))); gy++) {
      for (let gx = Math.max(0, Math.floor(Math.min(ax, bx, cx2))); gx <= Math.min(G - 1, Math.ceil(Math.max(ax, bx, cx2))); gx++) {
        const w1 = ((by - cy2) * (gx - cx2) + (cx2 - bx) * (gy - cy2)) / den;
        const w2 = ((cy2 - ay) * (gx - cx2) + (ax - cx2) * (gy - cy2)) / den;
        const w3 = 1 - w1 - w2;
        if (w1 < -0.02 || w2 < -0.02 || w3 < -0.02) continue;
        const z = w1 * a.z + w2 * b.z + w3 * c.z;
        const gi = gy * G + gx;
        if (z > depth[gi]) depth[gi] = z;
      }
    }
  }
  /** 두개골 점이 얼굴 표면보다 앞이면 얼굴 바로 뒤로 밀어 넣음 */
  const hug = (x: number, y: number, z: number) => {
    const gx = Math.round(((x - gx0) / (gx1 - gx0)) * (G - 1)), gy = Math.round(((y - gy0) / (gy1 - gy0)) * (G - 1));
    if (gx < 0 || gy < 0 || gx >= G || gy >= G) return z;
    const d = depth[gy * G + gx];
    return d > -Infinity && z > d - 0.002 ? d - 0.002 : z;
  };

  // ---- 3) 얼굴 메시 ----
  const pos = new Float32Array(N * 3);
  const uv = new Float32Array(N * 2);
  for (let i = 0; i < N; i++) {
    pos.set([Q[i].x, Q[i].y, Q[i].z], i * 3);
    uv.set([landmarks[i * 3], 1 - landmarks[i * 3 + 1]], i * 2);
  }
  // 얼굴 테두리는 사진 배경이 섞이지 않게 UV 를 살짝 안쪽으로 (다각도 아틀라스는 표준 UV 사용)
  if (views) uv.set(FACE_UV);
  const cu = landmarks[LM.noseTip * 3], cv = 1 - landmarks[LM.noseTip * 3 + 1];
  if (!views) for (const [set, a] of [[outer, 0.06], [ring2, 0.03]] as const) {
    for (const i of set) {
      uv[i * 2] += (cu - uv[i * 2]) * a;
      uv[i * 2 + 1] += (cv - uv[i * 2 + 1]) * a;
    }
  }
  const idx = new Uint16Array(FACE_TRIANGLES);
  // 삼각형 방향(법선)이 얼굴 바깥(+z)을 향하도록 확인
  let nz = 0;
  for (let t = 0; t < idx.length; t += 3) {
    const a = Q[idx[t]], b = Q[idx[t + 1]], c = Q[idx[t + 2]];
    nz += (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  }
  if (nz < 0) for (let t = 0; t < idx.length; t += 3) [idx[t + 1], idx[t + 2]] = [idx[t + 2], idx[t + 1]];
  const faceGeo = new THREE.BufferGeometry();
  faceGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  faceGeo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  faceGeo.setIndex(new THREE.BufferAttribute(idx, 1));
  faceGeo.computeVertexNormals();

  const frontImg = await loadImage(frontPhoto);
  const faceTex = views
    ? new THREE.CanvasTexture(bakeFaceAtlas(views, landmarks, opts.skinTone ?? '#c99470'))
    : new THREE.Texture(frontImg);
  faceTex.colorSpace = THREE.SRGBColorSpace;
  faceTex.anisotropy = 4;
  faceTex.needsUpdate = true;
  const faceMat = new THREE.MeshStandardMaterial({
    // 사진에 이미 조명이 들어 있으므로 일부는 자체 발광으로 표시해 '이중 그림자'를 줄임
    map: faceTex, emissiveMap: faceTex, emissive: new THREE.Color(0.32, 0.32, 0.32), color: new THREE.Color(0.8, 0.8, 0.8),
    roughness: 0.7, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
  });
  const faceMesh = new THREE.Mesh(faceGeo, faceMat);

  // ---- 4) 두개골 텍스처 굽기: 앞쪽은 얼굴과 같은 투영으로 정면 사진을 입힘 ----
  const W = baseTexture.width, H = baseTexture.height;
  const out = document.createElement('canvas');
  out.width = W; out.height = H;
  const octx = out.getContext('2d')!;
  octx.drawImage(baseTexture, 0, 0);
  const dst = octx.getImageData(0, 0, W, H);
  const fc = document.createElement('canvas');
  fc.width = frontImg.width; fc.height = frontImg.height;
  const fctx = fc.getContext('2d', { willReadFrequently: true })!;
  fctx.drawImage(frontImg, 0, 0);
  const src = fctx.getImageData(0, 0, fc.width, fc.height);
  const v = new THREE.Vector3();
  const headMidY = (crownY + chinY) / 2, headHalfH = (crownY - chinY) / 2;
  const o4 = [0, 0, 0, 0];
  const nv = new THREE.Vector3(), tip = new THREE.Vector3();
  for (let r = 0; r < H; r++) {
    const theta = ((r + 0.5) / H) * Math.PI;
    const st = Math.sin(theta), ct = Math.cos(theta);
    for (let c = 0; c < W; c++) {
      const phi = ((c + 0.5) / W) * Math.PI * 2;
      const dz = Math.sin(phi) * st;
      const dx = -Math.cos(phi) * st;
      const x = rx * dx, y = cy + ry * ct;
      if (views) {
        // 다각도: 크롭 좌표의 점/법선으로 변환해 모든 프레임에서 샘플 (배경은 마스크로 제외)
        const z = hug(x, y, cz + rz * dz);
        v.set(x, y, z).applyMatrix4(Minv);
        // 타원체 법선을 같은 변환으로 옮김 (점+법선을 변환한 뒤 차이)
        nv.set(dx / rx, ct / ry, dz / rz).normalize();
        tip.set(x + nv.x * 0.01, y + nv.y * 0.01, z + nv.z * 0.01).applyMatrix4(Minv);
        nv.copy(tip).sub(v).normalize();
        sampleViews(views, v.x + 0.5, 0.5 - v.y, -v.z, nv.x, -nv.y, -nv.z, o4, 4);
        if (o4[3] <= 1e-4) continue;
        const w = smooth(0.0, 0.12, o4[3]);
        const di = (r * W + c) * 4;
        dst.data[di] = dst.data[di] * (1 - w) + (o4[0] / o4[3]) * w;
        dst.data[di + 1] = dst.data[di + 1] * (1 - w) + (o4[1] / o4[3]) * w;
        dst.data[di + 2] = dst.data[di + 2] * (1 - w) + (o4[2] / o4[3]) * w;
        continue;
      }
      if (dz < 0.3) continue;
      // 머리 윤곽 바깥(사진 배경)은 쓰지 않음
      const e = (x / (rx * 0.97)) ** 2 + ((y - headMidY) / (headHalfH * 1.08)) ** 2;
      const w = smooth(0.3, 0.6, dz) * (1 - smooth(0.65, 1.0, e));
      if (w <= 0) continue;
      v.set(x, y, hug(x, y, cz + rz * dz)).applyMatrix4(Minv);
      const ix = Math.round((v.x + 0.5) * src.width), iy = Math.round((0.5 - v.y) * src.height);
      if (ix < 0 || iy < 0 || ix >= src.width || iy >= src.height) continue;
      const si = (iy * src.width + ix) * 4, di = (r * W + c) * 4;
      for (let ch = 0; ch < 3; ch++) dst.data[di + ch] = dst.data[di + ch] * (1 - w) + src.data[si + ch] * w;
    }
  }
  octx.putImageData(dst, 0, 0);
  const skullTex = new THREE.CanvasTexture(out);
  skullTex.colorSpace = THREE.SRGBColorSpace;
  skullTex.anisotropy = 4;
  const skullMat = new THREE.MeshStandardMaterial({
    map: skullTex, emissiveMap: skullTex, emissive: new THREE.Color(0.32, 0.32, 0.32), color: new THREE.Color(0.8, 0.8, 0.8), roughness: 0.75,
  });
  const skullGeo = new THREE.SphereGeometry(1, 96, 64);
  const sp = skullGeo.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < sp.count; i++) {
    const x = sp.getX(i) * rx, y = cy + sp.getY(i) * ry;
    sp.setXYZ(i, x, y, hug(x, y, cz + sp.getZ(i) * rz));
  }
  skullGeo.computeVertexNormals();
  const skull = new THREE.Mesh(skullGeo, skullMat);

  // ---- 5) 원점을 턱 높이 / 목 중심으로 ----
  const group = new THREE.Group();
  const inner = new THREE.Group();
  inner.add(skull, faceMesh);
  // 크롭 좌표 → P(x-0.5, 0.5-y, -z) → M(머리 로컬)
  const cropToLocal = (o: [number, number, number]) => new THREE.Matrix4()
    .copy(M)
    .multiply(new THREE.Matrix4().makeRotationX(Math.PI))
    .multiply(new THREE.Matrix4().makeTranslation(o[0] - 0.5, o[1] - 0.5, o[2]));
  let realHeadMesh: THREE.Mesh | null = null;
  if (scan?.headMesh) {
    // 깊이 AI 로 측정한 실제 머리 형상이 타원체 두개골을 대신함
    const hm = scan.headMesh;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(hm.positions), 3));
    g.setAttribute('color', new THREE.BufferAttribute(Float32Array.from(hm.colors), 3));
    g.setIndex(new THREE.BufferAttribute(Uint32Array.from(hm.indices), 1));
    g.applyMatrix4(cropToLocal([0, 0, 0]));
    // 얼굴 부분은 랜드마크 얼굴 메시가 더 정확하므로, 머리 메시가 얼굴 앞으로 튀어나오지 않게 뒤로 밀어 넣음
    const gp = g.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < gp.count; i++) gp.setZ(i, hug(gp.getX(i), gp.getY(i), gp.getZ(i)));
    g.computeVertexNormals();
    const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.8, color: new THREE.Color(0.8, 0.8, 0.8), emissive: new THREE.Color(0, 0, 0) });
    // 사진 색에 조명이 이미 있으므로 발광을 조금 섞음 (얼굴 메시와 같은 비율)
    mat.onBeforeCompile = (sh) => {
      sh.fragmentShader = sh.fragmentShader.replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\n totalEmissiveRadiance += vColor.rgb * 0.32;');
    };
    realHeadMesh = new THREE.Mesh(g, mat);
    realHeadMesh.castShadow = realHeadMesh.receiveShadow = true;
    inner.add(realHeadMesh);
    skull.visible = false;
    // 실제 정수리 높이
    g.computeBoundingBox();
    crownY = Math.max(g.boundingBox!.max.y, chinY + fh * 1.1);
  }
  if (opts.splat) {
    // 크롭 좌표 → P(x-0.5, 0.5-y, -z) → M(머리 로컬). 회전+균일 스케일이므로 분해해서 적용
    const o = opts.splatOrigin ?? [0, 0, 0];
    const T = cropToLocal(o);
    T.decompose(opts.splat.position, opts.splat.quaternion, opts.splat.scale);
    inner.add(opts.splat);
    skull.visible = false;
    faceMesh.visible = false;
    if (realHeadMesh) realHeadMesh.visible = false;
  }
  inner.position.set(0, -chinY, -(cz + rz * 0.15));
  group.add(inner);
  for (const m of [skull, faceMesh]) { m.castShadow = true; m.receiveShadow = true; }

  return {
    group,
    height: crownY - chinY,
    width: headWidth,
    dispose: () => {
      faceGeo.dispose(); faceTex.dispose(); faceMat.dispose();
      skull.geometry.dispose(); skullTex.dispose(); skullMat.dispose();
      if (realHeadMesh) { realHeadMesh.geometry.dispose(); (realHeadMesh.material as THREE.Material).dispose(); }
    },
  };
}
