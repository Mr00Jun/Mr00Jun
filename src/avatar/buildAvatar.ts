import * as THREE from 'three';
import type { BodyType, MeasureKey, Profile } from '../lib/types';

/**
 * 키/몸무게/체형(+선택 치수)으로 파라메트릭 인체 메시를 만든다.
 * 단위: 미터. 발바닥 y=0, 얼굴은 +z 방향.
 */

interface Shape {
  shoulder: number;
  chest: number;
  waist: number;
  hip: number;
  limb: number; // 팔다리 굵기
  belly: number;
  glute: number; // 엉덩이 볼륨
}

const BODY_SHAPE: Record<BodyType, Shape> = {
  slim: { shoulder: 0.95, chest: 0.92, waist: 0.88, hip: 0.92, limb: 0.85, belly: 0, glute: 0.9 },
  normal: { shoulder: 1, chest: 1, waist: 1, hip: 1, limb: 1, belly: 0, glute: 1 },
  athletic: { shoulder: 1.12, chest: 1.1, waist: 0.95, hip: 0.97, limb: 1.15, belly: 0, glute: 1.05 },
  curvy: { shoulder: 0.98, chest: 1.12, waist: 0.92, hip: 1.15, limb: 1.05, belly: 0, glute: 1.25 },
  chubby: { shoulder: 1.05, chest: 1.1, waist: 1.22, hip: 1.12, limb: 1.15, belly: 0.06, glute: 1.15 },
};

export interface AvatarParts {
  group: THREE.Group;
  head: THREE.Mesh;
  /** 실사 얼굴 머리를 붙일 위치(턱 높이)와 머리 폭 */
  headAnchor: { chinY: number; width: number };
  skinMaterial: THREE.MeshStandardMaterial;
  headMaterial: THREE.MeshStandardMaterial;
  underwearMaterial: THREE.MeshStandardMaterial;
}

export function bmiOf(p: Profile) {
  const m = p.heightCm / 100;
  return p.weightKg / (m * m);
}

// 몸통 단면 = 타원 (좌우 X_SCALE·r, 앞뒤 depth·r)
const X_SCALE = 1.12;
/** 라마누잔 근사 타원 둘레 */
function ellipsePerimeter(a: number, b: number) {
  return Math.PI * (3 * (a + b) - Math.sqrt((3 * a + b) * (a + 3 * b)));
}

interface Dims {
  H: number;
  fat: number;
  depth: number;
  s: Shape;
  female: boolean;
  shoulderW: number; // 어깨 반폭(팔 관절 위치 기준)
  chestR: number;
  waistR: number;
  bellyR: number;
  hipR: number;
  neckR: number;
}

/** 키/몸무게/체형 → 기본 치수. 사용자가 입력한 치수가 있으면 그 값으로 덮어씀 */
function bodyDims(p: Profile, useMeasure = true): Dims {
  const H = THREE.MathUtils.clamp(p.heightCm, 120, 220) / 100;
  const bmi = THREE.MathUtils.clamp(bmiOf(p), 14, 45);
  // BMI 22 기준 1.0, 1 증가당 약 3.2% 두꺼워짐
  const fat = THREE.MathUtils.clamp(1 + (bmi - 22) * 0.032, 0.78, 1.7);
  const s = BODY_SHAPE[p.bodyType];
  const female = p.gender === 'female';
  const depth = 0.62 + (fat - 1) * 0.25;
  const d: Dims = {
    H, fat, depth, s, female,
    shoulderW: H * (female ? 0.105 : 0.122) * s.shoulder * Math.sqrt(fat),
    chestR: H * (female ? 0.088 : 0.098) * s.chest * fat,
    waistR: H * (female ? 0.072 : 0.084) * s.waist * fat * (1 + s.belly),
    bellyR: H * (female ? 0.078 : 0.086) * s.waist * fat * (1 + s.belly * 2),
    hipR: H * (female ? 0.1 : 0.092) * s.hip * fat,
    neckR: H * 0.031 * Math.sqrt(fat),
  };
  const m = useMeasure ? p.measure : undefined;
  if (m) {
    const per = ellipsePerimeter(X_SCALE, depth);
    const bust = female ? 1.06 : 1; // 여성 가슴둘레는 가슴 볼륨 포함
    if (m.shoulder) d.shoulderW = m.shoulder / 100 / 2 / 1.03;
    if (m.chest) d.chestR = m.chest / 100 / per / bust;
    if (m.waist) {
      const r = m.waist / 100 / per;
      d.bellyR *= r / d.waistR;
      d.waistR = r;
    }
    if (m.hip) d.hipR = m.hip / 100 / per;
  }
  return d;
}

/** 현재 몸 모델의 치수(cm) — 입력칸에 '자동 추정값'으로 보여줌 */
export function estimateMeasurements(p: Profile): Record<MeasureKey, number> {
  const d = bodyDims(p, false);
  const per = ellipsePerimeter(X_SCALE, d.depth);
  return {
    shoulder: Math.round(d.shoulderW * 2 * 1.03 * 100),
    chest: Math.round(d.chestR * per * (d.female ? 1.06 : 1) * 100),
    waist: Math.round(d.waistR * per * 100),
    hip: Math.round(d.hipR * per * 100),
  };
}

const lathe = (profile: [number, number][], seg = 40) =>
  new THREE.LatheGeometry(profile.map(([y, r]) => new THREE.Vector2(Math.max(r, 0.0005), y)), seg);

export function buildAvatar(p: Profile, skin: string, underwear: string): AvatarParts {
  const d = bodyDims(p);
  const { H, fat, depth, s, female, shoulderW, chestR, waistR, bellyR, hipR, neckR } = d;

  const skinMaterial = new THREE.MeshStandardMaterial({ color: skin, roughness: 0.62, metalness: 0 });
  const headMaterial = new THREE.MeshStandardMaterial({ color: '#ffffff', roughness: 0.65 });
  const underwearMaterial = new THREE.MeshStandardMaterial({ color: underwear, roughness: 0.8, side: THREE.DoubleSide });

  const group = new THREE.Group();
  const add = (
    geo: THREE.BufferGeometry, mat: THREE.Material, pos: THREE.Vector3Tuple,
    rot?: THREE.Vector3Tuple, scale?: THREE.Vector3Tuple, parent: THREE.Object3D = group,
  ) => {
    const m = new THREE.Mesh(geo, mat);
    m.position.set(...pos);
    if (rot) m.rotation.set(...rot);
    if (scale) m.scale.set(...scale);
    m.castShadow = true;
    m.receiveShadow = true;
    parent.add(m);
    return m;
  };

  // ---- 몸통 (Lathe: y, 반지름 프로파일) ----
  const crotchY = H * 0.47;
  const torsoProfile: [number, number][] = [
    [crotchY - 0.005, 0.001],
    [crotchY, hipR * 0.55],
    [H * 0.49, hipR * 0.92],
    [H * 0.52, hipR],
    [H * 0.555, bellyR],
    [H * 0.6, waistR],
    [H * 0.65, (waistR + chestR) / 2],
    [H * 0.7, chestR],
    [H * 0.75, chestR * 0.98],
    [H * 0.79, shoulderW * 0.82],
    [H * 0.815, shoulderW * 0.55],
    [H * 0.83, neckR * 1.3],
    [H * 0.835, neckR],
  ];
  add(lathe(torsoProfile, 48), skinMaterial, [0, 0, 0], undefined, [X_SCALE, 1, depth]);

  // 엉덩이 볼륨 (뒤쪽)
  // 엉덩이: 옆으로는 골반 안쪽에 머물고 뒤로만 볼륨이 생기도록 납작한 타원체 (속옷이 전체를 덮음)
  const gluteR = hipR * 0.46;
  const glutePos = (side: number): THREE.Vector3Tuple => [side * hipR * 0.38, H * 0.505, -hipR * depth * (0.38 + 0.08 * s.glute)];
  const gluteScale: THREE.Vector3Tuple = [0.95, 1.05, 0.7 * s.glute];
  // ---- 목 / 머리 ----
  add(new THREE.CylinderGeometry(neckR, neckR * 1.12, H * 0.065, 28), skinMaterial, [0, H * 0.858, 0]);
  const headR = H * 0.066;
  const head = add(new THREE.SphereGeometry(headR, 64, 48), headMaterial, [0, H * 0.93, 0], [0, 0, 0], [0.86, 1.12, 0.98]);

  // ---- 팔 (한 덩어리 Lathe 로 어깨~손목 근육선) ----
  const limb = s.limb * Math.sqrt(fat);
  const L1 = H * 0.186, L2 = H * 0.146;
  const armTop = H * 0.79;
  const armAngle = THREE.MathUtils.degToRad(11); // 살짝 벌린 A포즈
  const ua = H * 0.03 * limb, el = H * 0.022 * limb, wr = H * 0.0165 * Math.sqrt(limb);
  const armProfile: [number, number][] = [
    [-(L1 + L2), wr],
    [-(L1 + L2 * 0.78), (el + wr) / 2 * 1.02],
    [-(L1 + L2 * 0.32), el * 1.15],
    [-(L1 + L2 * 0.05), el * 1.02],
    [-L1, el * 0.95],
    [-L1 * 0.85, el * 1.05],
    [-L1 * 0.5, ua * 0.98],
    [-L1 * 0.18, ua * 1.08],
    [0, ua * 1.12],
    [ua * 0.55, ua * 0.85],
    [ua * 0.95, 0.001],
  ];
  for (const side of [-1, 1]) {
    const arm = new THREE.Group();
    arm.position.set(side * shoulderW * 1.03, armTop, 0);
    arm.rotation.z = side * armAngle;
    group.add(arm);
    add(lathe(armProfile, 28), skinMaterial, [0, 0, 0], undefined, [1, 1, 0.92], arm);
    // 손: 손바닥(납작) + 손가락 묶음 + 엄지
    const handY = -(L1 + L2);
    const palmL = H * 0.058, fingL = H * 0.048;
    const handProfile: [number, number][] = [
      [-palmL - fingL, 0.001],
      [-palmL - fingL * 0.85, wr * 0.75],
      [-palmL - fingL * 0.2, wr * 1.05],
      [-palmL, wr * 1.3],
      [-palmL * 0.5, wr * 1.35],
      [-palmL * 0.1, wr * 1.05],
      [0.004, wr * 0.95],
    ];
    add(lathe(handProfile, 24), skinMaterial, [0, handY, 0], undefined, [1, 1, 0.42], arm);
    add(new THREE.CapsuleGeometry(wr * 0.38, fingL * 0.7, 6, 12), skinMaterial,
      [-side * wr * 0.2, handY - palmL * 0.55, wr * 0.55], [0.5, 0, -side * 0.35], undefined, arm);
  }

  // ---- 다리 (허벅지~발목 Lathe) ----
  const T = H * 0.245, S = H * 0.235;
  const hipX = hipR * 0.52;
  const legTop = H * 0.5;
  const th = hipR * 0.56 * Math.sqrt(s.limb), kn = H * 0.033 * limb, an = H * 0.019 * Math.sqrt(limb);
  const legProfile: [number, number][] = [
    [-(T + S), an],
    [-(T + S * 0.82), an * 1.2],
    [-(T + S * 0.38), kn * 1.15],
    [-(T + S * 0.12), kn * 0.98],
    [-T, kn * 0.92],
    [-T * 0.85, kn * 1.08],
    [-T * 0.45, th * 0.84],
    [-T * 0.1, th * 0.98],
    [0.012, th * 0.9],
    [0.028, 0.001],
  ];
  const footL = H * 0.152, footW = an * 1.45;
  const footProfile: [number, number][] = [
    [0, 0.001],
    [footL * 0.05, footW * 0.6],
    [footL * 0.22, footW * 0.85],
    [footL * 0.55, footW * 0.92],
    [footL * 0.75, footW * 1.05],
    [footL * 0.92, footW * 0.8],
    [footL, 0.001],
  ];
  for (const side of [-1, 1]) {
    const leg = new THREE.Group();
    leg.position.set(side * hipX, legTop, 0);
    leg.rotation.z = side * THREE.MathUtils.degToRad(-2);
    group.add(leg);
    add(lathe(legProfile, 32), skinMaterial, [0, 0, 0], undefined, [1, 1, 0.95], leg);
    // 발: 길이 방향을 z 축으로 눕힌 Lathe, 높이는 납작하게
    add(lathe(footProfile, 24), skinMaterial,
      [side * an * 0.15, -(T + S) - an * 0.55, -footL * 0.22], [Math.PI / 2, 0, 0], [1, 1, 0.55], leg);
  }

  // ---- 속옷 ----
  const briefTop = female ? H * 0.525 : H * 0.535;
  const briefs: [number, number][] = torsoProfile
    .filter(([y]) => y <= briefTop + 0.0001)
    .map(([y, r]) => [y, r * 1.025 + 0.0015]);
  briefs.push([briefTop, hipR * 1.025]);
  add(lathe(briefs, 48), underwearMaterial, [0, 0, 0], undefined, [X_SCALE, 1, depth]);
  // 엉덩이 (속옷으로 덮인 상태)
  for (const side of [-1, 1]) {
    add(new THREE.SphereGeometry(gluteR, 32, 24), underwearMaterial, glutePos(side), undefined, gluteScale);
  }
  // 허벅지 윗부분
  for (const side of [-1, 1]) {
    const len = female ? H * 0.025 : H * 0.06; // 남성은 드로즈 스타일
    const up = 0.03; // 허벅지 윗부분이 속옷 밖으로 비치지 않게 위로도 덮음
    const m = add(
      new THREE.CylinderGeometry(th * 0.98, th * 0.99, len + up, 32, 1, true),
      underwearMaterial,
      [side * hipX, legTop - len / 2 + up / 2, 0],
      [0, 0, side * THREE.MathUtils.degToRad(-2)],
      [1.03, 1, 0.98],
    );
    m.renderOrder = 1;
  }
  if (female) {
    // 브라: 가슴 + 컵 + 밴드
    const cupR = chestR * 0.42 * Math.sqrt(s.chest);
    for (const side of [-1, 1]) {
      const pos: THREE.Vector3Tuple = [side * chestR * 0.42, H * 0.715, chestR * depth * 0.62];
      add(new THREE.SphereGeometry(cupR, 28, 20), skinMaterial, pos, undefined, [1, 0.9, 0.75]);
      add(new THREE.SphereGeometry(cupR * 1.06, 28, 20, 0, Math.PI * 2, 0, Math.PI * 0.62), underwearMaterial,
        pos, [Math.PI / 2 - 0.25, 0, 0], [1, 0.75, 0.9]);
    }
    const bandProfile: [number, number][] = [[H * 0.68, chestR * 1.02], [H * 0.7, chestR * 1.02 + 0.002], [H * 0.715, chestR * 1.01]];
    add(lathe(bandProfile, 48), underwearMaterial, [0, 0, 0], undefined, [X_SCALE, 1, depth]);
  }

  const headAnchor = { chinY: H * 0.872, width: H * (female ? 0.09 : 0.094) };
  return { group, head, headAnchor, skinMaterial, headMaterial, underwearMaterial };
}
