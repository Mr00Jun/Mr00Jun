/**
 * 실제 사람 체형(Anny)으로 아바타 만들기 — 기존 마네킹(buildAvatar)과 같은 AvatarParts 를 돌려줌
 *  - 피부: Anny 메시 그대로 (얼굴·손가락·근육선 포함)
 *  - 속옷: 골반/가슴 부위 피부를 살짝 띄워 만든 얇은 껍질
 *  - 줄자 치수(가슴/허리/엉덩이 둘레)가 있으면 그 높이의 단면을 실제 둘레에 맞게 조절
 */
import * as THREE from 'three';
import type { Profile } from '../lib/types';
import type { AvatarParts } from './buildAvatar';
import type { AnnyBody } from './annyBody';

function hullPerimeter(pts: [number, number][]) {
  if (pts.length < 3) return 0;
  const p = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o: number[], a: number[], b: number[]) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: [number, number][] = [], upper: [number, number][] = [];
  for (const q of p) { while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop(); lower.push(q); }
  for (const q of [...p].reverse()) { while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop(); upper.push(q); }
  const h = lower.slice(0, -1).concat(upper.slice(0, -1));
  let per = 0;
  for (let i = 0; i < h.length; i++) { const a = h[i], b = h[(i + 1) % h.length]; per += Math.hypot(b[0] - a[0], b[1] - a[1]); }
  return per;
}

export function buildAnnyAvatar(p: Profile, skin: string, underwear: string, body: AnnyBody): AvatarParts {
  const H = p.heightCm / 100;
  const female = p.gender === 'female';
  const J = body.joints;
  const pos = Float32Array.from(body.positions);
  const n = pos.length / 3;
  const shoulderX = Math.max(Math.abs(J['l-shoulder'].x), Math.abs(J['r-shoulder'].x));
  const legX = Math.max(Math.abs(J['l-upper-leg'].x), Math.abs(J['r-upper-leg'].x));
  // 몸통 판정 (팔 제외): 높이에 따라 허용 가로폭
  const torsoLimit = (y: number) => (y > J['l-shoulder'].y - 0.02 * H ? shoulderX * 1.1 : y > J.pelvis.y + 0.05 * H ? shoulderX * 0.8 : legX * 2.5);

  // 가슴 높이: 상체 앞쪽으로 가장 튀어나온 곳
  let apexY = J['l-shoulder'].y - 0.1 * H, apexZ = -Infinity;
  for (let i = 0; i < n; i++) {
    const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
    if (y > J.pelvis.y + 0.18 * H && y < J.neck.y - 0.06 * H && Math.abs(x) < shoulderX * 0.7 && z > apexZ) { apexZ = z; apexY = y; }
  }

  // ---- 줄자 치수에 맞춰 단면 조절 ----
  const slice = (y0: number) => {
    const pts: [number, number][] = [];
    let cz = 0;
    for (let i = 0; i < n; i++) {
      const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
      if (Math.abs(y - y0) < 0.006 * H && Math.abs(x) < torsoLimit(y0)) { pts.push([x, z]); cz += z; }
    }
    return { per: hullPerimeter(pts), cz: pts.length ? cz / pts.length : 0 };
  };
  let waistY = J.pelvis.y + 0.08 * H, minPer = Infinity;
  for (let y = J.pelvis.y + 0.04 * H; y < apexY - 0.06 * H; y += 0.005 * H) { const s = slice(y).per; if (s > 0 && s < minPer) { minPer = s; waistY = y; } }
  const hipY = J.pelvis.y - 0.035 * H;
  // 줄자 치수가 없으면 키·몸무게(BMI)로 추정한 둘레를 사용 (체형 모델만으로는 몸무게 차이가 거의 안 보임)
  const bmi = p.weightKg / (H * H);
  const est = female
    ? { chest: 2.1 * bmi + 44, waist: 2.4 * bmi + 18, hip: 2.3 * bmi + 48 }
    : { chest: 2.2 * bmi + 42, waist: 2.7 * bmi + 20, hip: 1.9 * bmi + 50 };
  const belly = p.bodyType === 'chubby' ? 1.04 : p.bodyType === 'athletic' ? 0.96 : p.bodyType === 'slim' ? 0.97 : 1;
  const m = { chest: p.measure?.chest ?? est.chest, waist: p.measure?.waist ?? est.waist * belly, hip: p.measure?.hip ?? est.hip };
  const keys: [number, number | undefined][] = [[hipY, m.hip], [waistY, m.waist], [apexY, m.chest]];
  const ctrl = keys.map(([y, cm]) => {
    const sl = slice(y);
    return { y, f: cm && sl.per > 0 ? (cm / 100) / sl.per : 1, cz: sl.cz };
  });
  if (ctrl.some((c) => Math.abs(c.f - 1) > 0.005)) {
    const fall = 0.07 * H;
    for (let i = 0; i < n; i++) {
      const x = pos[i * 3], y = pos[i * 3 + 1];
      if (Math.abs(x) > torsoLimit(y)) continue;
      // 제어점 사이 선형 보간, 바깥은 부드럽게 1 로
      let f = 1, cz = 0;
      if (y <= ctrl[0].y) { const t = Math.max(0, 1 - (ctrl[0].y - y) / fall); f = 1 + (ctrl[0].f - 1) * t; cz = ctrl[0].cz; }
      else if (y >= ctrl[2].y) { const t = Math.max(0, 1 - (y - ctrl[2].y) / fall); f = 1 + (ctrl[2].f - 1) * t; cz = ctrl[2].cz; }
      else {
        const k = y < ctrl[1].y ? 0 : 1, a = ctrl[k], b = ctrl[k + 1], t = (y - a.y) / (b.y - a.y);
        f = a.f + (b.f - a.f) * t; cz = a.cz + (b.cz - a.cz) * t;
      }
      pos[i * 3] *= f;
      pos[i * 3 + 2] = cz + (pos[i * 3 + 2] - cz) * f;
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setIndex(new THREE.BufferAttribute(Uint16Array.from(body.index), 1));
  geo.setAttribute('uv', new THREE.BufferAttribute(Float32Array.from(body.uv), 2));
  geo.computeVertexNormals();
  const basePositions = Float32Array.from(pos);

  // 피부: 살짝 번지는 빛(시인) + 얇은 유분 반사 → 플라스틱/마네킹 느낌 대신 사람 피부
  const skinMaterial = new THREE.MeshPhysicalMaterial({ color: skin, roughness: 0.55, metalness: 0, sheen: 0.35, sheenRoughness: 0.6, sheenColor: new THREE.Color(skin).multiplyScalar(0.5), clearcoat: 0.08, clearcoatRoughness: 0.45, specularIntensity: 0.5 });
  const headMaterial = new THREE.MeshStandardMaterial({ color: '#ffffff', roughness: 0.65 });
  const underwearMaterial = new THREE.MeshStandardMaterial({ color: underwear, roughness: 0.8 }); // 색 보관용 (피부 셰이더가 사용)
  const group = new THREE.Group();
  const bodyMesh = new THREE.Mesh(geo, skinMaterial);
  bodyMesh.castShadow = bodyMesh.receiveShadow = true;
  bodyMesh.name = 'anny-body';
  group.add(bodyMesh);

  // ---- 속옷: 피부 위에 픽셀 단위로 매끈하게 그림 (삼각형 계단 없이) ----
  const briefTop = briefTopFor(female, J.pelvis.y, H);
  const crotchY = Math.min(J['l-upper-leg'].y, J['r-upper-leg'].y) - 0.02 * H;
  const uni = {
    uwColor: { value: underwearMaterial.color }, // 색 변경이 바로 반영되도록 같은 Color 객체 공유
    uwTop: { value: briefTop },
    uwCrotch: { value: crotchY },
    uwLegCut: { value: female ? 0.42 : 0.0 }, // 여성: 다리 쪽이 비스듬히 올라가는 삼각 팬티, 남성: 드로즈
    uwLegDrop: { value: female ? 0.012 * H : 0.055 * H },
    uwHalfW: { value: legX * 2.6 },
    braOn: { value: female ? 1 : 0 },
    braLo: { value: apexY - 0.048 * H },
    braHi: { value: apexY + 0.03 * H },
    braHalfW: { value: shoulderX * 0.86 },
  };
  // ---- 옷 입히기 (쇼핑몰 사진에서 뽑은 옷을 몸 앞뒤에 투영) ----
  const blank = new THREE.DataTexture(new Uint8Array(4), 1, 1);
  blank.needsUpdate = true;
  const gUni = {
    gTex0: { value: blank as THREE.Texture }, gBack0: { value: blank as THREE.Texture }, gRect0: { value: new THREE.Vector4(0, 0, 1, 1) }, gOn0: { value: 0 },
    gTex1: { value: blank as THREE.Texture }, gBack1: { value: blank as THREE.Texture }, gRect1: { value: new THREE.Vector4(0, 0, 1, 1) }, gOn1: { value: 0 },
  };
  const setGarments = (list: WornGarment[]) => {
    for (const k of [0, 1] as const) {
      const g = list.find((x) => (k === 0 ? x.kind !== 'bottom' : x.kind === 'bottom'));
      const u = gUni as Record<string, { value: unknown }>;
      if (!g) { u[`gOn${k}`].value = 0; continue; }
      (u[`gRect${k}`].value as THREE.Vector4).set(...g.rect);
      u[`gTex${k}`].value = g.front;
      u[`gBack${k}`].value = g.back;
      u[`gOn${k}`].value = 1;
    }
  };

  skinMaterial.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, uni, gUni);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vWPos;')
      .replace('#include <common>', '#include <common>\nvarying vec3 vWNrm;')
      .replace('#include <project_vertex>', '#include <project_vertex>\nvWPos = (modelMatrix * vec4(transformed, 1.0)).xyz;\nvWNrm = normalize(mat3(modelMatrix) * objectNormal);');
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>
varying vec3 vWPos;
uniform vec3 uwColor; uniform float uwTop, uwCrotch, uwLegCut, uwLegDrop, uwHalfW, braOn, braLo, braHi, braHalfW;
varying vec3 vWNrm;
uniform sampler2D gTex0, gBack0, gTex1, gBack1; uniform vec4 gRect0, gRect1; uniform float gOn0, gOn1;
vec4 garmentAt(sampler2D fr, sampler2D bk, vec4 r) {
  float u = (vWPos.x - r.x) / r.z, v = (r.y - vWPos.y) / r.w;
  if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) return vec4(0.0);
  // 앞쪽은 옷 사진, 뒤쪽은 같은 원단 (좌우 반전)
  vec4 f = texture2D(fr, vec2(u, 1.0 - v)), b = texture2D(bk, vec2(1.0 - u, 1.0 - v));
  float front = smoothstep(-0.25, 0.25, vWNrm.z);
  return mix(b, f, front);
}`)
      .replace('#include <map_fragment>', `#include <map_fragment>
{
  float ax = abs(vWPos.x);
  float px = fwidth(vWPos.y) * 1.5;
  // 팬티/드로즈: 위 = 허리선, 아래 = 다리 구멍 (여성은 바깥쪽으로 올라감)
  float bottom = uwCrotch - uwLegDrop + uwLegCut * ax;
  float brief = smoothstep(bottom - px, bottom + px, vWPos.y) * (1.0 - smoothstep(uwTop - px, uwTop + px, vWPos.y)) * step(ax, uwHalfW);
  // 브라: 가슴 높이 띠
  float bra = braOn * smoothstep(braLo - px, braLo + px, vWPos.y) * (1.0 - smoothstep(braHi - px, braHi + px, vWPos.y)) * step(ax, braHalfW);
  float m = max(brief, bra);
  diffuseColor.rgb = mix(diffuseColor.rgb, uwColor, m);
  // 입힌 옷 (하의 먼저, 상의가 위로 덮음)
  if (gOn1 > 0.5) { vec4 g = garmentAt(gTex1, gBack1, gRect1); diffuseColor.rgb = mix(diffuseColor.rgb, g.rgb, g.a); }
  if (gOn0 > 0.5) { vec4 g = garmentAt(gTex0, gBack0, gRect0); diffuseColor.rgb = mix(diffuseColor.rgb, g.rgb, g.a); }
}`);
  };
  skinMaterial.customProgramCacheKey = () => `anny-uw-${female ? 'f' : 'm'}`;

  // 기존 코드와의 호환: 마네킹용 머리/목은 빈 메시 (Anny 메시에 이미 머리·목이 있음)
  const empty = () => new THREE.Mesh(new THREE.BufferGeometry(), skinMaterial);
  const head = empty(), neck = empty();
  group.add(head, neck);

  return {
    group, head, neck,
    neckBaseY: J.neck.y - 0.03 * H,
    height: H,
    headAnchor: { chinY: J.neck.y + 0.02 * H, width: H * (female ? 0.09 : 0.094) },
    skinMaterial, headMaterial, underwearMaterial,
    isAnny: true,
    setGarments,
    anny: { mesh: bodyMesh, base: basePositions, index: body.index, uv: body.uv, joints: J },
  } as AvatarParts;
}

function briefTopFor(female: boolean, pelvisY: number, H: number) { return pelvisY + (female ? 0.03 : 0.036) * H; }

/** 아바타에 입힐 옷: 아바타 정면 좌표로 펼친 그림 (rect = [왼쪽 x, 위 y, 폭, 높이] 미터) */
export interface WornGarment {
  kind: 'top' | 'bottom' | 'dress';
  front: THREE.Texture; back: THREE.Texture;
  rect: [number, number, number, number];
  /** 사진 속 모델 관절에 맞춰 입혔는지 */
  fitted: boolean;
}
