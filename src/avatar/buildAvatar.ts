import * as THREE from 'three';
import type { BodyType, Profile } from '../lib/types';

/**
 * 키/몸무게/체형/성별로 파라메트릭 인체 메시를 만든다.
 * 단위: 미터. 발바닥 y=0, 얼굴은 +z 방향.
 */

interface Shape {
  shoulder: number; // 어깨 반폭 배수
  chest: number;
  waist: number;
  hip: number;
  limb: number; // 팔다리 굵기
  belly: number;
}

const BODY_SHAPE: Record<BodyType, Shape> = {
  slim: { shoulder: 0.95, chest: 0.92, waist: 0.88, hip: 0.92, limb: 0.85, belly: 0 },
  normal: { shoulder: 1, chest: 1, waist: 1, hip: 1, limb: 1, belly: 0 },
  athletic: { shoulder: 1.12, chest: 1.1, waist: 0.95, hip: 0.97, limb: 1.15, belly: 0 },
  curvy: { shoulder: 0.98, chest: 1.12, waist: 0.92, hip: 1.15, limb: 1.05, belly: 0 },
  chubby: { shoulder: 1.05, chest: 1.1, waist: 1.22, hip: 1.12, limb: 1.15, belly: 0.06 },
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

export function buildAvatar(p: Profile, skin: string, underwear: string): AvatarParts {
  const H = THREE.MathUtils.clamp(p.heightCm, 120, 220) / 100;
  const bmi = THREE.MathUtils.clamp(bmiOf(p), 14, 45);
  // BMI 22 기준 1.0, 1 증가당 약 3.2% 두꺼워짐
  const fat = THREE.MathUtils.clamp(1 + (bmi - 22) * 0.032, 0.78, 1.7);
  const s = BODY_SHAPE[p.bodyType];
  const female = p.gender === 'female';

  const skinMaterial = new THREE.MeshStandardMaterial({ color: skin, roughness: 0.62, metalness: 0 });
  const headMaterial = new THREE.MeshStandardMaterial({ color: '#ffffff', roughness: 0.65 });
  const underwearMaterial = new THREE.MeshStandardMaterial({ color: underwear, roughness: 0.8, side: THREE.DoubleSide });

  const group = new THREE.Group();
  const add = (geo: THREE.BufferGeometry, mat: THREE.Material, pos: THREE.Vector3Tuple, rot?: THREE.Vector3Tuple, scale?: THREE.Vector3Tuple) => {
    const m = new THREE.Mesh(geo, mat);
    m.position.set(...pos);
    if (rot) m.rotation.set(...rot);
    if (scale) m.scale.set(...scale);
    m.castShadow = true;
    m.receiveShadow = true;
    group.add(m);
    return m;
  };

  // ---- 몸통 (Lathe: y, 반지름 프로파일) ----
  const shoulderW = H * (female ? 0.105 : 0.122) * s.shoulder * Math.sqrt(fat);
  const chestR = H * (female ? 0.088 : 0.098) * s.chest * fat;
  const waistR = H * (female ? 0.072 : 0.084) * s.waist * fat * (1 + s.belly);
  const bellyR = H * (female ? 0.078 : 0.086) * s.waist * fat * (1 + s.belly * 2);
  const hipR = H * (female ? 0.1 : 0.092) * s.hip * fat;
  const neckR = H * 0.031 * Math.sqrt(fat);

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
  const lathe = (profile: [number, number][], seg = 40) =>
    new THREE.LatheGeometry(profile.map(([y, r]) => new THREE.Vector2(r, y)), seg);

  // 단면을 타원으로: 앞뒤(z) 두께는 좌우의 0.62배, 상체는 어깨폭 반영해 x 방향 확장
  const depth = 0.62 + (fat - 1) * 0.25;
  add(lathe(torsoProfile), skinMaterial, [0, 0, 0], undefined, [1.12, 1, depth]);

  // ---- 목 / 머리 ----
  add(new THREE.CylinderGeometry(neckR, neckR * 1.1, H * 0.06, 24), skinMaterial, [0, H * 0.86, 0]);
  const headR = H * 0.066;
  const headGeo = new THREE.SphereGeometry(headR, 64, 48);
  const head = add(headGeo, headMaterial, [0, H * 0.93, 0], [0, 0, 0], [0.86, 1.12, 0.98]);

  // ---- 팔 ----
  const limb = s.limb * Math.sqrt(fat);
  const upperArmL = H * 0.186, foreArmL = H * 0.146;
  const armTop = H * 0.79;
  const armAngle = THREE.MathUtils.degToRad(11); // 살짝 벌린 A포즈
  for (const side of [-1, 1]) {
    const arm = new THREE.Group();
    arm.position.set(side * shoulderW * 1.03, armTop, 0);
    arm.rotation.z = side * armAngle;
    group.add(arm);
    const ua = H * 0.03 * limb, el = H * 0.024 * limb, wr = H * 0.017 * Math.sqrt(limb);
    const seg = (geo: THREE.BufferGeometry, y: number, scale?: THREE.Vector3Tuple) => {
      const m = new THREE.Mesh(geo, skinMaterial);
      m.position.y = y;
      if (scale) m.scale.set(...scale);
      m.castShadow = true;
      arm.add(m);
    };
    seg(new THREE.SphereGeometry(ua * 1.15, 24, 16), 0);
    seg(new THREE.CylinderGeometry(ua, el, upperArmL, 24), -upperArmL / 2);
    seg(new THREE.SphereGeometry(el, 20, 14), -upperArmL);
    seg(new THREE.CylinderGeometry(el, wr, foreArmL, 24), -upperArmL - foreArmL / 2);
    // 손
    seg(new THREE.SphereGeometry(wr * 1.5, 20, 14), -upperArmL - foreArmL - wr * 1.6, [0.75, 1.6, 0.45]);
  }

  // ---- 다리 ----
  const thighL = H * 0.245, shinL = H * 0.235;
  const hipX = hipR * 0.52;
  const legTop = H * 0.5;
  for (const side of [-1, 1]) {
    const leg = new THREE.Group();
    leg.position.set(side * hipX, legTop, 0);
    leg.rotation.z = side * THREE.MathUtils.degToRad(-2);
    group.add(leg);
    const th = hipR * 0.56 * Math.sqrt(s.limb), kn = H * 0.034 * limb, an = H * 0.02 * Math.sqrt(limb);
    const seg = (geo: THREE.BufferGeometry, pos: THREE.Vector3Tuple, scale?: THREE.Vector3Tuple) => {
      const m = new THREE.Mesh(geo, skinMaterial);
      m.position.set(...pos);
      if (scale) m.scale.set(...scale);
      m.castShadow = true;
      leg.add(m);
    };
    seg(new THREE.CylinderGeometry(th, kn, thighL, 28), [0, -thighL / 2, 0]);
    seg(new THREE.SphereGeometry(kn, 20, 14), [0, -thighL, 0]);
    // 종아리 근육 볼륨
    seg(new THREE.SphereGeometry(kn * 1.05, 20, 14), [0, -thighL - shinL * 0.3, -kn * 0.15], [1, 2.2, 1]);
    seg(new THREE.CylinderGeometry(kn * 0.95, an, shinL, 24), [0, -thighL - shinL / 2, 0]);
    // 발
    const footL = H * 0.15;
    seg(new THREE.SphereGeometry(an * 1.3, 20, 14), [0, -thighL - shinL - an * 0.4, footL * 0.25], [1.1, 0.75, footL / (an * 2.6) * 1.0]);
  }

  // ---- 속옷 ----
  // 팬티: 골반 부분 프로파일을 살짝 크게
  const briefTop = female ? H * 0.525 : H * 0.535;
  const briefs: [number, number][] = torsoProfile
    .filter(([y]) => y <= briefTop + 0.0001)
    .map(([y, r]) => [y, r * 1.025 + 0.0015]);
  briefs.push([briefTop, hipR * 1.025]);
  add(lathe(briefs), underwearMaterial, [0, 0, 0], undefined, [1.12, 1, depth]);
  // 허벅지 윗부분 덮기
  for (const side of [-1, 1]) {
    const th = hipR * 0.56 * Math.sqrt(s.limb);
    const len = female ? H * 0.025 : H * 0.06; // 남성은 드로즈 스타일
    const m = add(
      new THREE.CylinderGeometry(th * 1.04, th * 1.02, len, 28, 1, true),
      underwearMaterial,
      [side * hipX, legTop - len / 2 + 0.002, 0],
      [0, 0, side * THREE.MathUtils.degToRad(-2)],
    );
    m.renderOrder = 1;
  }
  if (female) {
    // 브라: 가슴 + 밴드
    const cupR = chestR * 0.42 * Math.sqrt(s.chest);
    for (const side of [-1, 1]) {
      add(new THREE.SphereGeometry(cupR, 24, 16), skinMaterial, [side * chestR * 0.42, H * 0.715, chestR * depth * 0.62], undefined, [1, 0.9, 0.75]);
      add(new THREE.SphereGeometry(cupR * 1.06, 24, 16, 0, Math.PI * 2, 0, Math.PI * 0.62), underwearMaterial,
        [side * chestR * 0.42, H * 0.715, chestR * depth * 0.62], [Math.PI / 2 - 0.25, 0, 0], [1, 0.75, 0.9]);
    }
    const bandProfile: [number, number][] = [[H * 0.68, chestR * 1.02], [H * 0.7, chestR * 1.02 + 0.002], [H * 0.715, chestR * 1.01]];
    add(lathe(bandProfile), underwearMaterial, [0, 0, 0], undefined, [1.12, 1, depth]);
  }

  const headAnchor = { chinY: H * 0.872, width: H * (female ? 0.09 : 0.094) };
  return { group, head, headAnchor, skinMaterial, headMaterial, underwearMaterial };
}
