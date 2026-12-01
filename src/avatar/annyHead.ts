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
import { similarity } from '../lib/perspectiveBA';
import { delightPixels, hexToRgb, loadImage, rgbToHex } from '../lib/image';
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
  /** 모델 기본 얼굴 위 얼굴 점 위치: [정점a, b, c, 무게중심 a, b, c] (public/models/anny_face_landmarks.json) */
  faceLm: (number[] | null)[];
  skinTone: string;
  hairColor: string;
  texSize?: number;
}

const smooth = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

export interface EyeInfo { center: THREE.Vector3; gaze: THREE.Vector3; radius: number; irisColor: string }

export async function personalizeHead(inp: HeadInput): Promise<{ positions: Float32Array; texture: HTMLCanvasElement; skinTone: string; eyes: EyeInfo[] }> {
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

  // ---- 2) 모델 얼굴의 점 468개 위치 (기본 얼굴에서 찾아 둔 삼각형 + 무게중심) ----
  const Amodel: (THREE.Vector3 | null)[] = inp.faceLm.slice(0, 468).map((c) => c && new THREE.Vector3(
    c[3] * pos[c[0] * 3] + c[4] * pos[c[1] * 3] + c[5] * pos[c[2] * 3],
    c[3] * pos[c[0] * 3 + 1] + c[4] * pos[c[1] * 3 + 1] + c[5] * pos[c[2] * 3 + 1],
    c[3] * pos[c[0] * 3 + 2] + c[4] * pos[c[1] * 3 + 2] + c[5] * pos[c[2] * 3 + 2],
  ));
  const P = (i: number) => new THREE.Vector3(lm[i * 3] - 0.5, 0.5 - lm[i * 3 + 1], -lm[i * 3 + 2]).multiplyScalar(k);
  // 내 얼굴 점 → 모델 얼굴에 가장 잘 겹치도록 유사변환 (크기·회전·위치)
  const ids = Amodel.map((v, i) => (v ? i : -1)).filter((i) => i >= 0);
  const src = new Float64Array(ids.length * 3), dst = new Float64Array(ids.length * 3);
  ids.forEach((i, j) => { const p = P(i); src.set([p.x, p.y, p.z], j * 3); dst.set([Amodel[i]!.x, Amodel[i]!.y, Amodel[i]!.z], j * 3); });
  const g = similarity(src, dst);
  const M = new THREE.Matrix4().set(
    g.s * g.R[0][0], g.s * g.R[0][1], g.s * g.R[0][2], g.t[0],
    g.s * g.R[1][0], g.s * g.R[1][1], g.s * g.R[1][2], g.t[1],
    g.s * g.R[2][0], g.s * g.R[2][1], g.s * g.R[2][2], g.t[2],
    0, 0, 0, 1,
  ); // 크롭P(미터) → 모델
  const Minv = M.clone().invert();
  const L = Array.from({ length: 468 }, (_, i) => P(i).applyMatrix4(M));

  // ---- 3) 얼굴 변형: 모델의 각 얼굴 점을 내 얼굴 점으로, 주변 정점은 부드럽게 따라가게 ----
  // 가우시안 가중 평균 + 바닥값(eps) → 얼굴에서 멀어질수록(두피·귀) 이동량이 0 으로
  const sigma = 0.011, inv2s2 = 1 / (2 * sigma * sigma), eps = 0.04;
  const D = ids.map((i) => L[i].clone().sub(Amodel[i]!));
  const Ap = ids.map((i) => Amodel[i]!);
  const near = eyeMid.y - 0.16;
  for (let i = 0; i < n; i++) {
    const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
    if (y < near || z < eyeMid.z - 0.09) continue;
    let sw = 0, dx = 0, dy = 0, dz = 0;
    for (let j = 0; j < Ap.length; j++) {
      const a = Ap[j], d2 = (x - a.x) ** 2 + (y - a.y) ** 2 + (z - a.z) ** 2;
      if (d2 > 9 * sigma * sigma * 4) continue;
      const w = Math.exp(-d2 * inv2s2);
      sw += w; dx += w * D[j].x; dy += w * D[j].y; dz += w * D[j].z;
    }
    if (sw < 1e-6) continue;
    const f = 1 / (sw + eps);
    pos[i * 3] += dx * f; pos[i * 3 + 1] += dy * f; pos[i * 3 + 2] += dz * f;
  }

  // ---- 4) 텍스처 굽기 (모델 UV) ----
  const S = inp.texSize ?? 2048;
  const tex = document.createElement('canvas');
  tex.width = tex.height = S;
  const ctx = tex.getContext('2d')!;
  ctx.fillStyle = inp.skinTone;
  ctx.fillRect(0, 0, S, S);
  const img = ctx.getImageData(0, 0, S, S);
  const views: View[] | null = inp.scan?.frames.length ? await loadViews(inp.scan, lm, true) : null;
  const front = await loadImage(inp.frontPhoto);
  const fc = document.createElement('canvas');
  fc.width = front.width; fc.height = front.height;
  const fctx = fc.getContext('2d', { willReadFrequently: true })!;
  fctx.drawImage(front, 0, 0);
  const fd = delightPixels(fctx.getImageData(0, 0, fc.width, fc.height).data, fc.width, fc.height);
  // 피부색 맞추기: 조명을 걷어낸 사진의 양 볼·이마 평균 → 사진이 없는 곳(목·몸·옆머리 아래)도 같은 피부색
  const skinSample = (() => {
    let r = 0, g2 = 0, b = 0, c = 0;
    for (const id of [205, 425, 151, 50, 280]) {
      const cx0 = lm[id * 3] * fc.width, cy0 = lm[id * 3 + 1] * fc.height, rad = fc.width * 0.02;
      for (let yy = Math.round(cy0 - rad); yy <= cy0 + rad; yy += 2) for (let xx = Math.round(cx0 - rad); xx <= cx0 + rad; xx += 2) {
        if (xx < 0 || yy < 0 || xx >= fc.width || yy >= fc.height) continue;
        const i = (yy * fc.width + xx) * 4;
        r += fd[i]; g2 += fd[i + 1]; b += fd[i + 2]; c++;
      }
    }
    return c ? [r / c, g2 / c, b / c] : null;
  })();
  const skinHex = skinSample ? rgbToHex(skinSample[0], skinSample[1], skinSample[2]) : inp.skinTone;
  ctx.fillStyle = skinHex;
  ctx.fillRect(0, 0, S, S);
  img.data.set(ctx.getImageData(0, 0, S, S).data);
  // 텍스처에는 sRGB 값을 그대로 써야 함 (THREE.Color 는 선형 색공간이라 쓰면 어둡고 붉게 나옴)
  const hair = hexToRgb(inp.hairColor), skin = hexToRgb(skinHex);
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

  // ---- 눈: 홍채 중심(사진) 뒤 1cm 에 안구, 시선은 얼굴 정면 ----
  const fwd = new THREE.Vector3(g.R[0][2], g.R[1][2], g.R[2][2]).normalize(); // 사진 정면(+z)이 모델에서 향하는 방향
  const irisColor = (id: number) => {
    // 홍채 테두리 점들의 평균 반지름 안쪽, 동공 제외한 고리에서 어두운 쪽 절반 평균
    const cx0 = lm[id * 3] * fc.width, cy0 = lm[id * 3 + 1] * fc.height;
    let rr = 0;
    for (let q = 1; q <= 4; q++) rr += Math.hypot(lm[(id + q) * 3] * fc.width - cx0, lm[(id + q) * 3 + 1] * fc.height - cy0) / 4;
    const px: number[][] = [];
    for (let yy = Math.round(cy0 - rr); yy <= cy0 + rr; yy++) for (let xx = Math.round(cx0 - rr); xx <= cx0 + rr; xx++) {
      const d = Math.hypot(xx - cx0, yy - cy0);
      if (d < rr * 0.45 || d > rr * 0.9 || xx < 0 || yy < 0 || xx >= fc.width || yy >= fc.height) continue;
      const i = (yy * fc.width + xx) * 4;
      px.push([fd[i], fd[i + 1], fd[i + 2]]);
    }
    if (!px.length) return '#4a3526';
    px.sort((a, b) => a[0] + a[1] + a[2] - (b[0] + b[1] + b[2]));
    const half = px.slice(0, Math.max(1, Math.floor(px.length / 2)));
    const m = half.reduce((acc, p) => [acc[0] + p[0], acc[1] + p[1], acc[2] + p[2]], [0, 0, 0]).map((v) => v / half.length);
    return rgbToHex(m[0], m[1], m[2]);
  };
  const eyes: EyeInfo[] = [468, 473].map((id) => {
    const iris = P(id).applyMatrix4(M);
    // 변형된 눈꺼풀 표면 깊이(시선 방향)의 평균 → 안구 앞면을 그보다 살짝 뒤에 둬서 튀어나오지 않게
    let sum = 0, n = 0;
    const v = new THREE.Vector3();
    for (let i = 0; i < pos.length / 3; i++) {
      v.set(pos[i * 3] - iris.x, pos[i * 3 + 1] - iris.y, pos[i * 3 + 2] - iris.z);
      const along = v.dot(fwd);
      if (Math.abs(along) > 0.012) continue;
      if (v.addScaledVector(fwd, -along).length() > 0.007) continue;
      sum += along; n++;
    }
    const surf = n ? sum / n : 0;
    const radius = 0.0118;
    return { center: iris.clone().addScaledVector(fwd, surf - 0.0012 - radius), gaze: fwd.clone(), radius, irisColor: irisColor(id) };
  });
  return { positions: pos, texture: tex, skinTone: skinHex, eyes };
}
