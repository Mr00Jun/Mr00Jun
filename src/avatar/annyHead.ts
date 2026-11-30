/**
 * 사람 체형 모델(Anny)의 '원래 머리'를 내 얼굴로 만들기 — 따로 만든 머리를 올리지 않아 목 이음새가 없음
 *
 * 1) 머리 크기: 홍채로 잰 내 동공 간 거리에 맞춰 머리 전체를 확대/축소 (목은 부드럽게 연결)
 * 2) 위치 맞춤: 내 눈동자·코끝을 모델의 눈·코끝에 겹치도록 얼굴 점들을 배치
 * 3) 얼굴 모양: 얼굴 영역의 깊이를 측정된 내 얼굴 표면에 맞춤 (테두리는 부드럽게)
 * 4) 피부: 모델의 텍스처 좌표(UV)에 내 사진을 구워 넣음 (영상 스캔이면 여러 각도, 아니면 정면)
 *    사진에 안 보인 정수리/뒤통수는 머리카락 색, 나머지 몸은 피부색
 */
import * as THREE from 'three';
import { FACE_TRIANGLES } from './faceTopology';
import { loadViews, sampleViews, type View } from './buildHead';
import { hexToRgb, loadImage } from '../lib/image';
import type { FaceScan } from '../lib/types';

export interface HeadInput {
  positions: Float32Array; // Anny 몸 정점 (미터) — 복사본을 만들어 수정함
  index: Uint16Array;
  uv: Float32Array;
  joints: Record<string, THREE.Vector3>;
  landmarks: number[]; // 정면 크롭 좌표 478
  mmPerUnit: number; // 홍채 실측
  frontPhoto: string;
  scan?: FaceScan;
  skinTone: string;
  hairColor: string;
  texSize?: number;
}

const smooth = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

export async function personalizeHead(inp: HeadInput): Promise<{ positions: Float32Array; texture: HTMLCanvasElement }> {
  const { landmarks: lm, joints: J } = inp;
  const pos = Float32Array.from(inp.positions);
  const n = pos.length / 3;
  const k = inp.mmPerUnit / 1000; // 크롭 단위 → 미터

  // ---- 1) 머리 크기: 동공 간 거리 ----
  const eyeL0 = J['l-eye'], eyeR0 = J['r-eye'];
  const ipdModel = eyeL0.distanceTo(eyeR0);
  const ipdUser = Math.hypot(lm[468 * 3] - lm[473 * 3], lm[468 * 3 + 1] - lm[473 * 3 + 1]) * k;
  const s = Math.min(1.25, Math.max(0.8, ipdUser / ipdModel));
  const pivot = J.head.clone();
  const y0 = J.neck.y, y1 = J.head.y;
  const headW = (y: number) => smooth(y0, y1, y);
  for (let i = 0; i < n; i++) {
    const w = headW(pos[i * 3 + 1]);
    if (w <= 0) continue;
    const f = 1 + (s - 1) * w;
    pos[i * 3] = pivot.x + (pos[i * 3] - pivot.x) * f;
    pos[i * 3 + 1] = pivot.y + (pos[i * 3 + 1] - pivot.y) * f;
    pos[i * 3 + 2] = pivot.z + (pos[i * 3 + 2] - pivot.z) * f;
  }
  const scaleP = (v: THREE.Vector3) => v.clone().sub(pivot).multiplyScalar(s).add(pivot);
  const eyeL = scaleP(eyeL0), eyeR = scaleP(eyeR0);
  const eyeMid = eyeL.clone().add(eyeR).multiplyScalar(0.5);

  // 모델 코끝: 두 눈 아래 정중앙에서 가장 앞으로 나온 점
  let nose = new THREE.Vector3(eyeMid.x, eyeMid.y - 0.035, eyeMid.z + 0.03), nz = -Infinity;
  for (let i = 0; i < n; i++) {
    const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
    if (Math.abs(x - eyeMid.x) < 0.006 && y < eyeMid.y - 0.01 && y > eyeMid.y - 0.07 && z > nz) { nz = z; nose = new THREE.Vector3(x, y, z); }
  }

  // ---- 2) 내 얼굴 점 → 모델 좌표 (기울기 보정 + 눈동자·코끝 평균 위치 맞춤) ----
  const P = (i: number) => new THREE.Vector3(lm[i * 3] - 0.5, 0.5 - lm[i * 3 + 1], -lm[i * 3 + 2]).multiplyScalar(k);
  // 좌우 순서를 'x 가 작은 쪽 → 큰 쪽'으로 통일 (사진의 왼쪽 눈 ↔ 모델의 -x 쪽 눈)
  const byX = (a: THREE.Vector3, b: THREE.Vector3) => (a.x <= b.x ? [a, b] : [b, a]);
  const [pL, pR] = byX(P(468), P(473));
  const [mL, mR] = byX(eyeL, eyeR);
  const pN = P(1);
  const roll = Math.atan2(pR.y - pL.y, pR.x - pL.x) - Math.atan2(mR.y - mL.y, mR.x - mL.x);
  const R = new THREE.Matrix4().makeRotationZ(-roll);
  // 모델 눈 관절은 안구 중심이라 각막(홍채)보다 약 1cm 뒤
  const irisFwd = 0.011;
  const tgt = [mL.clone().setZ(mL.z + irisFwd), mR.clone().setZ(mR.z + irisFwd), nose];
  const src = [pL, pR, pN].map((v) => v.clone().applyMatrix4(R));
  const T = new THREE.Vector3();
  for (let j = 0; j < 3; j++) T.add(tgt[j].clone().sub(src[j]));
  T.multiplyScalar(1 / 3);
  const M = new THREE.Matrix4().makeTranslation(T.x, T.y, T.z).multiply(R); // 크롭P(미터) → 모델
  const Minv = M.clone().invert();
  const L = Array.from({ length: 468 }, (_, i) => P(i).applyMatrix4(M));

  // ---- 3) 얼굴 깊이 맞춤: 정면에서 본 얼굴 점 표면 깊이 맵 ----
  let gx0 = Infinity, gx1 = -Infinity, gy0 = Infinity, gy1 = -Infinity;
  for (const v of L) { gx0 = Math.min(gx0, v.x); gx1 = Math.max(gx1, v.x); gy0 = Math.min(gy0, v.y); gy1 = Math.max(gy1, v.y); }
  const G = 160, depth = new Float32Array(G * G).fill(-Infinity);
  const toG = (x: number, y: number) => [((x - gx0) / (gx1 - gx0)) * (G - 1), ((y - gy0) / (gy1 - gy0)) * (G - 1)];
  for (let t = 0; t < FACE_TRIANGLES.length; t += 3) {
    const a = L[FACE_TRIANGLES[t]], b = L[FACE_TRIANGLES[t + 1]], c = L[FACE_TRIANGLES[t + 2]];
    const [ax, ay] = toG(a.x, a.y), [bx, by] = toG(b.x, b.y), [cx, cy] = toG(c.x, c.y);
    const den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
    if (Math.abs(den) < 1e-9) continue;
    for (let gy = Math.max(0, Math.floor(Math.min(ay, by, cy))); gy <= Math.min(G - 1, Math.ceil(Math.max(ay, by, cy))); gy++)
      for (let gx = Math.max(0, Math.floor(Math.min(ax, bx, cx))); gx <= Math.min(G - 1, Math.ceil(Math.max(ax, bx, cx))); gx++) {
        const w1 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den, w2 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den, w3 = 1 - w1 - w2;
        if (w1 < -0.01 || w2 < -0.01 || w3 < -0.01) continue;
        const z = w1 * a.z + w2 * b.z + w3 * c.z, gi = gy * G + gx;
        if (z > depth[gi]) depth[gi] = z;
      }
  }
  // 얼굴 테두리에서 안쪽으로 10칸에 걸쳐 0→1 (테두리 이음새를 부드럽게)
  const inside = (i: number) => depth[i] > -Infinity;
  const dist = new Int16Array(G * G);
  let frontier: number[] = [];
  for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) {
    const i = y * G + x;
    if (!inside(i)) continue;
    const edge = x === 0 || y === 0 || x === G - 1 || y === G - 1 || !inside(i - 1) || !inside(i + 1) || !inside(i - G) || !inside(i + G);
    if (edge) { dist[i] = 1; frontier.push(i); }
  }
  for (let d = 2; d <= 12 && frontier.length; d++) {
    const next: number[] = [];
    for (const i of frontier) for (const j of [i - 1, i + 1, i - G, i + G]) {
      if (j >= 0 && j < G * G && inside(j) && !dist[j]) { dist[j] = d; next.push(j); }
    }
    frontier = next;
  }
  const feather = (i: number) => (dist[i] === 0 ? 1 : Math.min(1, (dist[i] - 1) / 10));
  const faceFrontZ = eyeMid.z - 0.03;
  for (let i = 0; i < n; i++) {
    const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
    if (z < faceFrontZ || y < gy0 || y > gy1 || x < gx0 || x > gx1) continue;
    const [fx, fy] = toG(x, y);
    const gi = Math.round(fy) * G + Math.round(fx);
    if (!inside(gi)) continue;
    pos[i * 3 + 2] = z + (depth[gi] - z) * feather(gi);
  }

  // ---- 4) 텍스처 굽기 (모델 UV) ----
  const S = inp.texSize ?? 2048;
  const tex = document.createElement('canvas');
  tex.width = tex.height = S;
  const ctx = tex.getContext('2d')!;
  ctx.fillStyle = inp.skinTone;
  ctx.fillRect(0, 0, S, S);
  const img = ctx.getImageData(0, 0, S, S);
  const views: View[] | null = inp.scan?.frames.length ? await loadViews(inp.scan, lm) : null;
  const front = await loadImage(inp.frontPhoto);
  const fc = document.createElement('canvas');
  fc.width = front.width; fc.height = front.height;
  const fctx = fc.getContext('2d', { willReadFrequently: true })!;
  fctx.drawImage(front, 0, 0);
  const fd = fctx.getImageData(0, 0, fc.width, fc.height).data;
  // 텍스처에는 sRGB 값을 그대로 써야 함 (THREE.Color 는 선형 색공간이라 쓰면 어둡고 붉게 나옴)
  const hair = hexToRgb(inp.hairColor), skin = hexToRgb(inp.skinTone);
  // 사진 속 '머리' 영역 (배경 제외): 얼굴 점 가로 범위 + 이마 위로 머리카락까지
  const lmMinX = Math.min(...L.map((v) => v.x)), lmMaxX = Math.max(...L.map((v) => v.x));
  const headCx = (lmMinX + lmMaxX) / 2, headRx = (lmMaxX - lmMinX) / 2 * 0.9; // 얼굴 윤곽 안쪽만 (바깥은 사진 배경일 수 있음)
  const chinY = Math.min(...L.map((v) => v.y)), browTop = Math.max(...L.map((v) => v.y));
  const headCy = (chinY + browTop + (browTop - chinY) * 0.35) / 2, headRy = (browTop - chinY) * 0.72;

  const geoNormals = (() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setIndex(new THREE.BufferAttribute(inp.index, 1));
    g.computeVertexNormals();
    return g.attributes.normal.array as Float32Array;
  })();
  const o4 = [0, 0, 0, 0];
  const v3 = new THREE.Vector3(), n3 = new THREE.Vector3(), tip = new THREE.Vector3();
  const idx = inp.index, uv = inp.uv;
  const headMinY = J.neck.y + (J.head.y - J.neck.y) * 0.2;
  for (let t = 0; t < idx.length; t += 3) {
    const vi = [idx[t], idx[t + 1], idx[t + 2]];
    if (vi.some((v) => pos[v * 3 + 1] < headMinY)) continue; // 머리/목 윗부분만
    const Pt = vi.map((v) => [uv[v * 2] * S, (1 - uv[v * 2 + 1]) * S]);
    const den = (Pt[1][1] - Pt[2][1]) * (Pt[0][0] - Pt[2][0]) + (Pt[2][0] - Pt[1][0]) * (Pt[0][1] - Pt[2][1]);
    if (Math.abs(den) < 1e-9) continue;
    const x0 = Math.max(0, Math.floor(Math.min(Pt[0][0], Pt[1][0], Pt[2][0])) - 1), x1 = Math.min(S - 1, Math.ceil(Math.max(Pt[0][0], Pt[1][0], Pt[2][0])) + 1);
    const y0b = Math.max(0, Math.floor(Math.min(Pt[0][1], Pt[1][1], Pt[2][1])) - 1), y1b = Math.min(S - 1, Math.ceil(Math.max(Pt[0][1], Pt[1][1], Pt[2][1])) + 1);
    for (let py = y0b; py <= y1b; py++) for (let px = x0; px <= x1; px++) {
      const cx = px + 0.5, cy = py + 0.5;
      const w0 = ((Pt[1][1] - Pt[2][1]) * (cx - Pt[2][0]) + (Pt[2][0] - Pt[1][0]) * (cy - Pt[2][1])) / den;
      const w1 = ((Pt[2][1] - Pt[0][1]) * (cx - Pt[2][0]) + (Pt[0][0] - Pt[2][0]) * (cy - Pt[2][1])) / den;
      const w2 = 1 - w0 - w1;
      if (w0 < -0.02 || w1 < -0.02 || w2 < -0.02) continue;
      const bw = [w0, w1, w2];
      v3.set(0, 0, 0); n3.set(0, 0, 0);
      for (let q = 0; q < 3; q++) {
        v3.x += bw[q] * pos[vi[q] * 3]; v3.y += bw[q] * pos[vi[q] * 3 + 1]; v3.z += bw[q] * pos[vi[q] * 3 + 2];
        n3.x += bw[q] * geoNormals[vi[q] * 3]; n3.y += bw[q] * geoNormals[vi[q] * 3 + 1]; n3.z += bw[q] * geoNormals[vi[q] * 3 + 2];
      }
      n3.normalize();
      // 사진이 없는 곳의 기본색: 귀 높이 위 + 뒤쪽은 머리카락, 나머지는 피부
      // 머리카락: 귀 윗선 위의 옆/뒤 + 정수리 (얼굴 옆 볼·목은 피부)
      const scalp = smooth(eyeMid.y + 0.01, eyeMid.y + 0.035, v3.y) * (1 - smooth(0.0, 0.45, n3.z)) + smooth(eyeMid.y + 0.06, eyeMid.y + 0.09, v3.y);
      const hm = Math.min(1, scalp);
      let r = skin[0] + (hair[0] - skin[0]) * hm, g = skin[1] + (hair[1] - skin[1]) * hm, b = skin[2] + (hair[2] - skin[2]) * hm;
      // 크롭 좌표로 되돌려 사진에서 색 가져오기
      const c = v3.clone().applyMatrix4(Minv).multiplyScalar(1 / k);
      tip.copy(v3).addScaledVector(n3, 0.01).applyMatrix4(Minv).multiplyScalar(1 / k);
      const nC = tip.sub(c).normalize(); // P 공간 법선
      const cropX = c.x + 0.5, cropY = 0.5 - c.y, cropZ = -c.z;
      if (views) {
        sampleViews(views, cropX, cropY, cropZ, nC.x, -nC.y, -nC.z, o4, 4);
        if (o4[3] > 1e-4) {
          const a = smooth(0, 0.12, o4[3]) * smooth(chinY - 0.03, chinY, v3.y);
          r = r * (1 - a) + (o4[0] / o4[3]) * a; g = g * (1 - a) + (o4[1] / o4[3]) * a; b = b * (1 - a) + (o4[2] / o4[3]) * a;
        }
      } else {
        const e = ((v3.x - headCx) / headRx) ** 2 + ((v3.y - headCy) / headRy) ** 2;
        // 턱 아래(목·옷깃)는 사진을 쓰지 않음
        const a = smooth(0.4, 0.7, nC.z) * (1 - smooth(0.6, 1.0, e)) * smooth(chinY - 0.004, chinY + 0.01, v3.y);
        const ix = Math.round(cropX * fc.width), iy = Math.round(cropY * fc.height);
        if (a > 0 && ix >= 0 && iy >= 0 && ix < fc.width && iy < fc.height) {
          const si = (iy * fc.width + ix) * 4;
          r = r * (1 - a) + fd[si] * a; g = g * (1 - a) + fd[si + 1] * a; b = b * (1 - a) + fd[si + 2] * a;
        }
      }
      const di = (py * S + px) * 4;
      img.data[di] = r; img.data[di + 1] = g; img.data[di + 2] = b;
    }
  }
  ctx.putImageData(img, 0, 0);
  return { positions: pos, texture: tex };
}
