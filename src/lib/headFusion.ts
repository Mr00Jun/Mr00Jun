/**
 * 실제 머리 형상 복원 (휴대폰에서 실행)
 *
 * 1) 영상 스캔의 각 각도 사진에 깊이 추정 AI(Depth Anything V2) 적용
 * 2) AI 깊이는 '상대값'이라, 이미 측정한 얼굴 점 468개의 실제 깊이에 맞춰 보정
 * 3) 모든 각도의 깊이 + 배경 마스크(실루엣)를 3D 격자(TSDF)에 누적 → 실제 머리 부피
 * 4) 표면 추출(Surface Nets) → 매끈하게 → 각 정점에 가장 잘 보이는 사진의 색
 *
 * 결과: 머리카락 볼륨, 귀, 뒤통수, 턱선이 실제 모양을 따르는 머리 메시 (정면 크롭 좌표계)
 */
import { FACE_TRIANGLES } from '../avatar/faceTopology';
import { DEPTH_SIZE, estimateDepth, getDepthSession } from './depth';
import { loadImage } from './image';
import type { ScanFrame } from './types';

export interface HeadMesh {
  positions: Float32Array; // 크롭 좌표
  colors: Float32Array; // 0~1 RGB
  indices: Uint32Array;
  /** 디버그/품질: 사용한 프레임 수, 실행 장치 */
  frames: number;
  backend: string;
}

type V3 = [number, number, number];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: V3): V3 => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

interface FrameData {
  A: number[]; t: number[];
  q3: V3;
  x0: number; y0: number; sc: number; // 프레임 픽셀 → 518 크롭 픽셀
  zmap: Float32Array; // 카메라 시선 방향 깊이(크롭 좌표 단위), 배경은 NaN
  mask: Float32Array; // 0~1
  rgb: Uint8ClampedArray; // 518² RGBA
}

/** 얼굴 메시 기준 랜드마크 법선 (카메라 쪽 = -z) */
function landmarkNormals(lm: number[]): V3[] {
  const n: V3[] = Array.from({ length: 468 }, () => [0, 0, 0] as V3);
  for (let t = 0; t < FACE_TRIANGLES.length; t += 3) {
    const [i, j, k] = [FACE_TRIANGLES[t], FACE_TRIANGLES[t + 1], FACE_TRIANGLES[t + 2]];
    const a: V3 = [lm[i * 3], lm[i * 3 + 1], lm[i * 3 + 2]];
    const c = cross([lm[j * 3] - a[0], lm[j * 3 + 1] - a[1], lm[j * 3 + 2] - a[2]], [lm[k * 3] - a[0], lm[k * 3 + 1] - a[1], lm[k * 3 + 2] - a[2]]);
    for (const v of [i, j, k]) { n[v][0] += c[0]; n[v][1] += c[1]; n[v][2] += c[2]; }
  }
  const flip = n.reduce((s, v) => s + v[2], 0) > 0 ? -1 : 1;
  return n.map((v) => norm([v[0] * flip, v[1] * flip, v[2] * flip]));
}

function bilinear(m: Float32Array, S: number, x: number, y: number) {
  const ix = Math.floor(x), iy = Math.floor(y);
  if (ix < 0 || iy < 0 || ix >= S - 1 || iy >= S - 1) return NaN;
  const fx = x - ix, fy = y - iy, i = iy * S + ix;
  return (m[i] * (1 - fx) + m[i + 1] * fx) * (1 - fy) + (m[i + S] * (1 - fx) + m[i + S + 1] * fx) * fy;
}

/** 각도가 고르게 퍼지도록 최대 n장 고르기 */
function pickFrames(frames: ScanFrame[], n: number) {
  if (frames.length <= n) return frames;
  const sorted = [...frames].sort((a, b) => a.yaw - b.yaw);
  return Array.from({ length: n }, (_, i) => sorted[Math.round((i * (sorted.length - 1)) / (n - 1))]);
}

export async function fuseHead(
  allFrames: ScanFrame[],
  lm: number[],
  /** 아무 사진에도 안 보이는 곳(뒤통수 등)의 색: 머리 중심에서의 방향 → RGB(0~255) */
  fallbackColor: (dir: V3, y: number) => V3,
  onProgress?: (msg: string) => void,
): Promise<HeadMesh | null> {
  const { backend } = await getDepthSession();
  const frames = pickFrames(allFrames, backend === 'webgpu' ? 16 : 8);
  const S = DEPTH_SIZE;

  // ---- 머리 영역(격자 범위) ----
  const P = (i: number): V3 => [lm[i * 3], lm[i * 3 + 1], lm[i * 3 + 2]];
  const fh = Math.hypot(lm[152 * 3] - lm[10 * 3], lm[152 * 3 + 1] - lm[10 * 3 + 1]);
  const earR = P(234), earL = P(454);
  const faceW = Math.hypot(earL[0] - earR[0], earL[2] - earR[2]);
  const rx = faceW / 0.9 / 2, ry = fh * 0.68, rz = rx * 1.27;
  const chinY = lm[152 * 3 + 1];
  const C: V3 = [(earR[0] + earL[0]) / 2, (lm[10 * 3 + 1] + chinY) / 2 - fh * 0.12, (earR[2] + earL[2]) / 2 + rx * 0.3];
  const H: V3 = [rx * 1.45, ry * 1.35, rz * 1.35]; // 격자 반폭 (머리카락 여유)

  // ---- 1) 프레임별 깊이 추정 + 실제 깊이로 보정 ----
  const normals = landmarkNormals(lm);
  const data: FrameData[] = [];
  for (let k = 0; k < frames.length; k++) {
    onProgress?.(`머리 모양 측정 중… (${k + 1}/${frames.length}, ${backend === 'webgpu' ? 'GPU' : 'CPU'})`);
    const f = frames[k];
    const A = f.A, t = f.t;
    const s = (Math.hypot(A[0], A[1], A[2]) + Math.hypot(A[3], A[4], A[5])) / 2;
    const q3 = norm(cross(norm([A[0], A[1], A[2]]), norm([A[3], A[4], A[5]])));
    const cpx = A[0] * C[0] + A[1] * C[1] + A[2] * C[2] + t[0];
    const cpy = A[3] * C[0] + A[4] * C[1] + A[5] * C[2] + t[1];
    const size = s * 2 * Math.max(H[0], H[1]) * 1.05;
    const x0 = cpx - size / 2, y0 = cpy - size / 2, sc = S / size;

    const img = await loadImage(f.image);
    const cv = document.createElement('canvas');
    cv.width = cv.height = S;
    const ctx = cv.getContext('2d', { willReadFrequently: true })!;
    ctx.fillStyle = '#808080';
    ctx.fillRect(0, 0, S, S);
    ctx.drawImage(img, x0, y0, size, size, 0, 0, S, S);
    const rgb = ctx.getImageData(0, 0, S, S).data;
    const mask = new Float32Array(S * S);
    if (f.mask) {
      const mi = await loadImage(f.mask);
      const mc = document.createElement('canvas');
      mc.width = mc.height = S;
      const mctx = mc.getContext('2d', { willReadFrequently: true })!;
      mctx.drawImage(mi, (x0 / f.w) * mi.width, (y0 / f.h) * mi.height, (size / f.w) * mi.width, (size / f.h) * mi.height, 0, 0, S, S);
      const md = mctx.getImageData(0, 0, S, S).data;
      for (let i = 0; i < S * S; i++) mask[i] = md[i * 4] / 255;
    } else mask.fill(1);

    const disp = await estimateDepth(cv);

    // 보정: disp ≈ α·(시선 깊이) + β  (보이는 얼굴 점으로 최소제곱, 이상치 제거)
    let pts: [number, number][] = [];
    for (let i = 0; i < 468; i++) {
      if (dot(normals[i], q3) > -0.3) continue; // 이 각도에서 잘 안 보이는 점 제외
      const X = P(i);
      const u = (A[0] * X[0] + A[1] * X[1] + A[2] * X[2] + t[0] - x0) * sc;
      const v = (A[3] * X[0] + A[4] * X[1] + A[5] * X[2] + t[1] - y0) * sc;
      const d = bilinear(disp, S, u, v);
      if (Number.isFinite(d)) pts.push([dot(q3, X), d]);
    }
    let alpha = 0, beta = 0;
    for (let iter = 0; iter < 3 && pts.length > 30; iter++) {
      const n = pts.length;
      const mz = pts.reduce((a, p) => a + p[0], 0) / n, md = pts.reduce((a, p) => a + p[1], 0) / n;
      let sxy = 0, sxx = 0;
      for (const [z, d] of pts) { sxy += (z - mz) * (d - md); sxx += (z - mz) ** 2; }
      alpha = sxy / (sxx || 1e-12); beta = md - alpha * mz;
      const res = pts.map(([z, d]) => d - (alpha * z + beta));
      const sd = Math.sqrt(res.reduce((a, r) => a + r * r, 0) / n) || 1;
      pts = pts.filter((_, i) => Math.abs(res[i]) < 2.5 * sd);
    }
    if (!(alpha < 0)) { console.warn('깊이 보정 실패, 프레임 건너뜀', k); continue; }
    const zmap = new Float32Array(S * S);
    for (let i = 0; i < S * S; i++) zmap[i] = mask[i] > 0.8 ? (disp[i] - beta) / alpha : NaN; // 윤곽 경계(배경 섞임)는 제외
    data.push({ A, t, q3, x0, y0, sc, zmap, mask, rgb });
  }
  if (data.length < 3) return null;

  // ---- 2) TSDF 누적 ----
  onProgress?.('여러 각도를 하나의 3D 머리로 합치는 중…');
  await new Promise((r) => setTimeout(r, 0));
  const NY = 88;
  const vox = (2 * H[1]) / NY;
  const NX = Math.ceil((2 * H[0]) / vox), NZ = Math.ceil((2 * H[2]) / vox);
  const N = NX * NY * NZ;
  const tsdf = new Float32Array(N), W = new Float32Array(N);
  const tau = vox * 3;
  const ox = C[0] - H[0], oy = C[1] - H[1], oz = C[2] - H[2];
  const idx = (i: number, j: number, k: number) => (k * NY + j) * NX + i;

  // 사전 모양(타원체): 어느 사진에도 안 보이는 곳(정수리/뒤통수)을 자연스럽게 닫기
  for (let k = 0; k < NZ; k++) for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    const x = ox + (i + 0.5) * vox, y = oy + (j + 0.5) * vox, z = oz + (k + 0.5) * vox;
    const e = Math.hypot((x - C[0]) / rx, (y - C[1]) / ry, (z - C[2]) / rz);
    const id = idx(i, j, k);
    tsdf[id] = Math.max(-1, Math.min(1, ((e - 1) * Math.min(rx, ry, rz)) / tau));
    W[id] = 0.15;
  }
  for (const fd of data) {
    const { A, t, q3, x0, y0, sc, zmap, mask } = fd;
    for (let k = 0; k < NZ; k++) {
      const z = oz + (k + 0.5) * vox;
      for (let j = 0; j < NY; j++) {
        const y = oy + (j + 0.5) * vox;
        for (let i = 0; i < NX; i++) {
          const x = ox + (i + 0.5) * vox;
          const u = (A[0] * x + A[1] * y + A[2] * z + t[0] - x0) * sc;
          const v = (A[3] * x + A[4] * y + A[5] * z + t[1] - y0) * sc;
          if (u < 2 || v < 2 || u >= S - 2 || v >= S - 2) continue;
          const pi = (v | 0) * S + (u | 0);
          let sdf: number, w: number;
          if (mask[pi] < 0.35) { sdf = 1; w = 0.6; } // 배경으로 보이는 곳 = 머리 밖 (실루엣으로 깎아내기)
          else {
            const zs = zmap[pi];
            if (!Number.isFinite(zs)) continue;
            sdf = (zs - (q3[0] * x + q3[1] * y + q3[2] * z)) / tau; // 표면보다 카메라 쪽이면 +
            if (sdf < -1) continue; // 표면 뒤(가려진 곳)는 정보 없음
            if (sdf > 1) sdf = 1;
            w = 1;
          }
          const id = idx(i, j, k);
          tsdf[id] = (tsdf[id] * W[id] + sdf * w) / (W[id] + w);
          W[id] += w;
        }
      }
    }
  }

  // ---- 3) 표면 추출 (Surface Nets) ----
  onProgress?.('표면 만드는 중…');
  await new Promise((r) => setTimeout(r, 0));
  const cellVert = new Int32Array((NX - 1) * (NY - 1) * (NZ - 1)).fill(-1);
  const cidx = (i: number, j: number, k: number) => (k * (NY - 1) + j) * (NX - 1) + i;
  const pos: number[] = [];
  const corners = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
  const edges = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
  for (let k = 0; k < NZ - 1; k++) for (let j = 0; j < NY - 1; j++) for (let i = 0; i < NX - 1; i++) {
    const vals = corners.map(([a, b, c]) => tsdf[idx(i + a, j + b, k + c)]);
    let neg = 0;
    for (const v of vals) if (v < 0) neg++;
    if (neg === 0 || neg === 8) continue;
    let sx = 0, sy = 0, sz = 0, n = 0;
    for (const [a, b] of edges) {
      const va = vals[a], vb = vals[b];
      if ((va < 0) === (vb < 0)) continue;
      const f = va / (va - vb);
      sx += corners[a][0] + f * (corners[b][0] - corners[a][0]);
      sy += corners[a][1] + f * (corners[b][1] - corners[a][1]);
      sz += corners[a][2] + f * (corners[b][2] - corners[a][2]);
      n++;
    }
    cellVert[cidx(i, j, k)] = pos.length / 3;
    pos.push(ox + (i + 0.5 + sx / n) * vox, oy + (j + 0.5 + sy / n) * vox, oz + (k + 0.5 + sz / n) * vox);
  }
  const tris: number[] = [];
  const quad = (a: number, b: number, c: number, d: number) => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    tris.push(a, b, c, a, c, d);
  };
  for (let k = 1; k < NZ - 1; k++) for (let j = 1; j < NY - 1; j++) for (let i = 1; i < NX - 1; i++) {
    const v0 = tsdf[idx(i, j, k)] < 0;
    if (v0 !== (tsdf[idx(i + 1, j, k)] < 0) && i < NX - 1)
      quad(cellVert[cidx(i, j - 1, k - 1)], cellVert[cidx(i, j, k - 1)], cellVert[cidx(i, j, k)], cellVert[cidx(i, j - 1, k)]);
    if (v0 !== (tsdf[idx(i, j + 1, k)] < 0) && j < NY - 1)
      quad(cellVert[cidx(i - 1, j, k - 1)], cellVert[cidx(i, j, k - 1)], cellVert[cidx(i, j, k)], cellVert[cidx(i - 1, j, k)]);
    if (v0 !== (tsdf[idx(i, j, k + 1)] < 0) && k < NZ - 1)
      quad(cellVert[cidx(i - 1, j - 1, k)], cellVert[cidx(i, j - 1, k)], cellVert[cidx(i, j, k)], cellVert[cidx(i - 1, j, k)]);
  }

  // 삼각형 방향: SDF 기울기(바깥 방향)와 맞추기
  const grad = (x: number, y: number, z: number): V3 => {
    const i = Math.min(NX - 2, Math.max(1, Math.round((x - ox) / vox - 0.5)));
    const j = Math.min(NY - 2, Math.max(1, Math.round((y - oy) / vox - 0.5)));
    const k = Math.min(NZ - 2, Math.max(1, Math.round((z - oz) / vox - 0.5)));
    return [tsdf[idx(i + 1, j, k)] - tsdf[idx(i - 1, j, k)], tsdf[idx(i, j + 1, k)] - tsdf[idx(i, j - 1, k)], tsdf[idx(i, j, k + 1)] - tsdf[idx(i, j, k - 1)]];
  };
  for (let q = 0; q < tris.length; q += 3) {
    const a = tris[q] * 3, b = tris[q + 1] * 3, c = tris[q + 2] * 3;
    const nrm = cross([pos[b] - pos[a], pos[b + 1] - pos[a + 1], pos[b + 2] - pos[a + 2]], [pos[c] - pos[a], pos[c + 1] - pos[a + 1], pos[c + 2] - pos[a + 2]]);
    const g = grad((pos[a] + pos[b] + pos[c]) / 3, (pos[a + 1] + pos[b + 1] + pos[c + 1]) / 3, (pos[a + 2] + pos[b + 2] + pos[c + 2]) / 3);
    if (dot(nrm, g) < 0) { const tmp = tris[q + 1]; tris[q + 1] = tris[q + 2]; tris[q + 2] = tmp; }
  }

  // ---- 4) 턱 아래(목/어깨) 잘라내기 + 매끈하게 ----
  const nv = pos.length / 3;
  const cutY = chinY + fh * 0.1;
  const keepTri: number[] = [];
  for (let q = 0; q < tris.length; q += 3) {
    if (pos[tris[q] * 3 + 1] > cutY || pos[tris[q + 1] * 3 + 1] > cutY || pos[tris[q + 2] * 3 + 1] > cutY) continue;
    keepTri.push(tris[q], tris[q + 1], tris[q + 2]);
  }
  const nbr: number[][] = Array.from({ length: nv }, () => []);
  for (let q = 0; q < keepTri.length; q += 3) {
    const [a, b, c] = [keepTri[q], keepTri[q + 1], keepTri[q + 2]];
    nbr[a].push(b, c); nbr[b].push(a, c); nbr[c].push(a, b);
  }
  let P0 = Float32Array.from(pos);
  for (let it = 0; it < 4; it++) {
    const lam = it % 2 === 0 ? 0.5 : -0.52; // Taubin: 줄어들지 않게 매끈하게
    const P1 = Float32Array.from(P0);
    for (let v = 0; v < nv; v++) {
      const ns = nbr[v];
      if (!ns.length) continue;
      let mx = 0, my = 0, mz = 0;
      for (const u of ns) { mx += P0[u * 3]; my += P0[u * 3 + 1]; mz += P0[u * 3 + 2]; }
      mx /= ns.length; my /= ns.length; mz /= ns.length;
      P1[v * 3] += lam * (mx - P0[v * 3]); P1[v * 3 + 1] += lam * (my - P0[v * 3 + 1]); P1[v * 3 + 2] += lam * (mz - P0[v * 3 + 2]);
    }
    P0 = P1;
  }

  // 정점 법선
  const vn = new Float32Array(nv * 3);
  for (let q = 0; q < keepTri.length; q += 3) {
    const a = keepTri[q] * 3, b = keepTri[q + 1] * 3, c = keepTri[q + 2] * 3;
    const n = cross([P0[b] - P0[a], P0[b + 1] - P0[a + 1], P0[b + 2] - P0[a + 2]], [P0[c] - P0[a], P0[c + 1] - P0[a + 1], P0[c + 2] - P0[a + 2]]);
    for (const v of [a, b, c]) { vn[v] += n[0]; vn[v + 1] += n[1]; vn[v + 2] += n[2]; }
  }

  // ---- 5) 색: 그 점을 가장 정면으로, 실제로 보이게 찍은 사진에서 ----
  onProgress?.('색 입히는 중…');
  const colors = new Float32Array(nv * 3);
  const seen = new Uint8Array(nv);
  for (let v = 0; v < nv; v++) {
    const X: V3 = [P0[v * 3], P0[v * 3 + 1], P0[v * 3 + 2]];
    const n = norm([vn[v * 3], vn[v * 3 + 1], vn[v * 3 + 2]]);
    let r = 0, g = 0, b = 0, ws = 0;
    for (const fd of data) {
      const facing = -dot(n, fd.q3);
      if (facing < 0.15) continue;
      const u = (fd.A[0] * X[0] + fd.A[1] * X[1] + fd.A[2] * X[2] + fd.t[0] - fd.x0) * fd.sc;
      const w2 = (fd.A[3] * X[0] + fd.A[4] * X[1] + fd.A[5] * X[2] + fd.t[1] - fd.y0) * fd.sc;
      if (u < 0 || w2 < 0 || u >= S - 1 || w2 >= S - 1) continue;
      const pi = (w2 | 0) * S + (u | 0);
      if (fd.mask[pi] < 0.92) continue; // 윤곽 근처는 배경색이 섞여 있어 제외
      const zs = fd.zmap[pi];
      if (Number.isFinite(zs) && dot(fd.q3, X) - zs > tau * 4) continue; // 다른 표면 뒤에 가려짐
      const w = facing ** 4;
      r += w * fd.rgb[pi * 4]; g += w * fd.rgb[pi * 4 + 1]; b += w * fd.rgb[pi * 4 + 2]; ws += w;
    }
    if (ws > 1e-3) {
      colors[v * 3] = r / ws / 255; colors[v * 3 + 1] = g / ws / 255; colors[v * 3 + 2] = b / ws / 255;
      seen[v] = 1;
    }
  }
  // 어느 사진에도 안 보인 곳(정수리/뒤통수)은 주변에 보인 색을 번지듯 채움
  for (let it = 0; it < 60; it++) {
    let changed = 0;
    const next = Uint8Array.from(seen);
    for (let v = 0; v < nv; v++) {
      if (seen[v] || !nbr[v].length) continue;
      let r = 0, g = 0, b = 0, n = 0;
      for (const u of nbr[v]) if (seen[u]) { r += colors[u * 3]; g += colors[u * 3 + 1]; b += colors[u * 3 + 2]; n++; }
      if (!n) continue;
      colors[v * 3] = r / n; colors[v * 3 + 1] = g / n; colors[v * 3 + 2] = b / n;
      next[v] = 1; changed++;
    }
    seen.set(next);
    if (!changed) break;
  }
  for (let v = 0; v < nv; v++) {
    if (seen[v]) continue;
    const c = fallbackColor(norm([P0[v * 3] - C[0], P0[v * 3 + 1] - C[1], P0[v * 3 + 2] - C[2]]), P0[v * 3 + 1]);
    colors[v * 3] = c[0] / 255; colors[v * 3 + 1] = c[1] / 255; colors[v * 3 + 2] = c[2] / 255;
  }

  return { positions: P0, colors, indices: Uint32Array.from(keepTri), frames: data.length, backend };
}
