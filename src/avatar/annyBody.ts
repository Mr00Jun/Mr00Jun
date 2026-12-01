/**
 * 실제 사람 체형 모델 (Anny, NAVER LABS · Apache-2.0 / MakeHuman MPFB2 데이터 · CC0)
 *
 * 성별·근육·체중·키·비율에 따라 수천 명분의 인체 측정 데이터로 만든 '형태 타깃'을 섞어
 * 사람 몸을 만든다. 휴대폰에서 바로 계산 (정점 1.3만 개, 타깃 92개).
 * 데이터는 scripts/export_anny.py 로 원본 텍스트 파일에서 만든 public/models/anny_adult.*
 */
import * as THREE from 'three';
import type { Profile } from '../lib/types';
import { bmiOf } from './bodyMath';

interface AnnyMeta {
  nBody: number; nVerts: number; nTris: number;
  joints: Record<string, number>;
  targets: { name: string; tokens: Record<string, string>; scale: [number, number, number] }[];
}

export interface AnnyData {
  meta: AnnyMeta;
  template: Float32Array; // nVerts*3 (데시미터)
  index: Uint16Array; // nTris*3
  uv: Float32Array; // nBody*2 (MakeHuman 기본 텍스처 좌표)
  offsets: Int8Array; // targets × nVerts × 3
}

let loading: Promise<AnnyData> | null = null;
export function loadAnny(): Promise<AnnyData> {
  if (!loading) {
    loading = (async () => {
      const base = `${import.meta.env.BASE_URL}models/anny_adult`;
      const [meta, buf] = await Promise.all([
        fetch(`${base}.json`).then((r) => r.json() as Promise<AnnyMeta>),
        fetch(`${base}.bin`).then((r) => { if (!r.ok) throw new Error('인체 모델을 받지 못했어요'); return r.arrayBuffer(); }),
      ]);
      const tBytes = meta.nVerts * 3 * 4, iBytes = meta.nTris * 3 * 2, uBytes = meta.nBody * 2 * 4;
      return {
        meta,
        template: new Float32Array(buf, 0, meta.nVerts * 3),
        index: new Uint16Array(buf, tBytes, meta.nTris * 3),
        uv: new Float32Array(buf, tBytes + iBytes, meta.nBody * 2),
        offsets: new Int8Array(buf, tBytes + iBytes + uBytes, meta.targets.length * meta.nVerts * 3),
      };
    })();
    loading.catch(() => { loading = null; });
  }
  return loading;
}

/** 0~1 값을 앵커(0, 0.5, 1 또는 0, 1) 사이 선형 보간 가중치로 */
function interp(v: number, keys: string[]): Record<string, number> {
  const n = keys.length - 1, t = Math.min(1, Math.max(0, v)) * n;
  const i = Math.min(n - 1, Math.floor(t)), f = t - i;
  const out: Record<string, number> = {};
  keys.forEach((k, j) => { out[k] = j === i ? 1 - f : j === i + 1 ? f : 0; });
  return out;
}

export interface Phenotype { gender: number; muscle: number; weight: number; height: number; proportions: number }

/** 내 정보 → 체형 특성값 (0~1) */
export function phenotypeOf(p: Profile): Phenotype {
  const bmi = bmiOf(p);
  const female = p.gender === 'female';
  const weight = bmi < 22 ? (bmi - 15) / 14 : 0.5 + (bmi - 22) / 26; // BMI 15→0, 22→0.5, 35→1
  const muscle = { slim: 0.35, normal: 0.5, athletic: 0.85, curvy: 0.5, chubby: 0.45 }[p.bodyType];
  const height = female ? (p.heightCm - 148) / 34 : (p.heightCm - 158) / 38; // 키 범위 안에서 다리/몸통 비율
  return { gender: female ? 1 : 0, muscle, weight: Math.min(1, Math.max(0, weight)), height: Math.min(1, Math.max(0, height)), proportions: 0.3 };
}

export interface AnnyBody {
  positions: Float32Array; // 본체 정점 (미터, 발바닥 y=0)
  index: Uint16Array;
  uv: Float32Array;
  joints: Record<string, THREE.Vector3>;
}

/** 체형 섞기 + 미터 변환 + 정확한 키로 맞춤 */
export function blendAnny(d: AnnyData, ph: Phenotype, heightM: number): AnnyBody {
  const tw: Record<string, Record<string, number>> = {
    gender: { male: 1 - ph.gender, female: ph.gender },
    muscle: interp(ph.muscle, ['minmuscle', 'averagemuscle', 'maxmuscle']),
    weight: interp(ph.weight, ['minweight', 'averageweight', 'maxweight']),
    height: interp(ph.height, ['minheight', 'maxheight']),
    proportions: interp(ph.proportions, ['idealproportions', 'uncommonproportions']),
  };
  const N = d.meta.nVerts;
  const pos = Float32Array.from(d.template);
  d.meta.targets.forEach((t, k) => {
    let w = 1;
    for (const [feat, val] of Object.entries(t.tokens)) w *= tw[feat]?.[val] ?? 1;
    if (w < 1e-4) return;
    const [sx, sy, sz] = t.scale, off = k * N * 3;
    for (let i = 0; i < N; i++) {
      const o = off + i * 3;
      pos[i * 3] += w * d.offsets[o] * sx;
      pos[i * 3 + 1] += w * d.offsets[o + 1] * sy;
      pos[i * 3 + 2] += w * d.offsets[o + 2] * sz;
    }
  });
  // 발바닥 = 0, 정수리 = 키
  const nb = d.meta.nBody;
  let minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < nb; i++) { minY = Math.min(minY, pos[i * 3 + 1]); maxY = Math.max(maxY, pos[i * 3 + 1]); }
  const s = heightM / (maxY - minY);
  for (let i = 0; i < N; i++) { pos[i * 3] *= s; pos[i * 3 + 1] = (pos[i * 3 + 1] - minY) * s; pos[i * 3 + 2] *= s; }
  const joints: Record<string, THREE.Vector3> = {};
  for (const [name, i] of Object.entries(d.meta.joints)) joints[name.replace('joint-', '')] = new THREE.Vector3(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
  return { positions: pos.subarray(0, nb * 3), index: d.index, uv: d.uv, joints };
}

let faceLmPromise: Promise<(number[] | null)[]> | null = null;
/** 모델 기본 얼굴 위 MediaPipe 얼굴 점 대응 (scripts 로 한 번 만들어 둔 표) */
export function loadAnnyFaceLandmarks(): Promise<(number[] | null)[]> {
  if (!faceLmPromise) {
    faceLmPromise = fetch(`${import.meta.env.BASE_URL}models/anny_face_landmarks.json`).then((r) => r.json()).then((j) => j.points);
    faceLmPromise.catch(() => { faceLmPromise = null; });
  }
  return faceLmPromise;
}
