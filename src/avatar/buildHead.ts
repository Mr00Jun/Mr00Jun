import * as THREE from 'three';
import { FACE_TRIANGLES } from './faceTopology';
import { LM } from '../lib/faceMesh';
import { loadImage } from '../lib/image';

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
  height: number; // 턱 ~ 정수리
  dispose: () => void;
}

const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

export async function buildHead(opts: {
  landmarks: number[];
  frontPhoto: string;
  baseTexture: HTMLCanvasElement; // composeHeadTexture 결과 (피부/머리카락/옆/뒤)
  headWidth: number; // 미터
}): Promise<HeadResult> {
  const { landmarks, frontPhoto, baseTexture, headWidth } = opts;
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
  const k = (headWidth * 0.93) / faceW;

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
  const crownY = topY + fh * 0.36;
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
  for (const [set, w] of [[outer, 1], [ring2, 0.5]] as const) {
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
  // 얼굴 테두리는 사진 배경이 섞이지 않게 UV 를 살짝 안쪽으로
  const cu = landmarks[LM.noseTip * 3], cv = 1 - landmarks[LM.noseTip * 3 + 1];
  for (const [set, a] of [[outer, 0.06], [ring2, 0.03]] as const) {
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
  const faceTex = new THREE.Texture(frontImg);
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
  for (let r = 0; r < H; r++) {
    const theta = ((r + 0.5) / H) * Math.PI;
    const st = Math.sin(theta), ct = Math.cos(theta);
    for (let c = 0; c < W; c++) {
      const phi = ((c + 0.5) / W) * Math.PI * 2;
      const dz = Math.sin(phi) * st;
      if (dz < 0.3) continue;
      const dx = -Math.cos(phi) * st;
      const x = rx * dx, y = cy + ry * ct;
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
  inner.position.set(0, -chinY, -(cz + rz * 0.15));
  group.add(inner);
  for (const m of [skull, faceMesh]) { m.castShadow = true; m.receiveShadow = true; }

  return {
    group,
    height: crownY - chinY,
    dispose: () => {
      faceGeo.dispose(); faceTex.dispose(); faceMat.dispose();
      skull.geometry.dispose(); skullTex.dispose(); skullMat.dispose();
    },
  };
}
