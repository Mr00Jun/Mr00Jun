/**
 * 옷 사이즈(S~XXXL) ↔ 내 몸 — 표준 치수표(한국 성인 기본 핏)로 옷의 실제 크기를 정하고,
 * 내 가슴·허리 둘레와 비교해 '얼마나 여유 있는지'를 계산
 */
import type { ClothCategory, ClothSize, Profile } from './types';

export const CLOTH_SIZES: ClothSize[] = ['S', 'M', 'L', 'XL', 'XXL', 'XXXL'];

/** 사이즈별 표준 치수 (cm). 몸 = 그 사이즈를 입는 사람의 몸 둘레, 옷 = 옷 자체 치수 */
const TABLE = {
  male: {
    bodyChest: [88, 93, 98, 103, 108, 113],
    bodyWaist: [72, 77, 82, 87, 92, 97],
    chest: [98, 103, 108, 113, 118, 123], // 옷 가슴 둘레 (단면 x2)
    shoulder: [43, 44.5, 46, 47.5, 49, 50.5],
    length: [66, 68, 70, 72, 74, 76], // 총장 (목 옆 어깨점 → 밑단)
    sleeve: [59, 60, 61, 62, 63, 64], // 긴소매 소매 길이 (어깨선 → 소맷단)
    waist: [76, 81, 86, 91, 96, 101], // 바지 허리 둘레
    inseam: [74, 75, 76, 77, 78, 79],
  },
  female: {
    bodyChest: [82, 86, 90, 94, 98, 102],
    bodyWaist: [64, 68, 72, 76, 80, 84],
    chest: [90, 94, 98, 102, 106, 110],
    shoulder: [37, 38.5, 40, 41.5, 43, 44.5],
    length: [58, 60, 62, 64, 66, 68],
    sleeve: [55, 56, 57, 58, 59, 60],
    waist: [66, 70, 74, 78, 82, 86],
    inseam: [70, 71, 72, 73, 74, 75],
  },
};

export function sizeIndex(s: ClothSize | undefined) { return Math.max(0, CLOTH_SIZES.indexOf(s ?? 'L')); }

export function garmentDims(size: ClothSize | undefined, gender: Profile['gender']) {
  const t = TABLE[gender];
  const i = sizeIndex(size);
  return { chest: t.chest[i], shoulder: t.shoulder[i], length: t.length[i], sleeve: t.sleeve[i], waist: t.waist[i], inseam: t.inseam[i] };
}

/** 내 몸 둘레 (직접 입력 > 3D 아바타에서 잰 값 > 키·몸무게로 추정)
 *  top = 상의가 지나가는 몸통에서 가장 넓은 둘레 (잰 값이 있으면 가슴·허리·엉덩이 중 최대 — 배가 나온 체형은 가슴보다 배·엉덩이가 품을 정함) */
export function bodyGirth(p: Profile, measured?: { chest?: number; waist?: number }) {
  const bmi = p.weightKg / (p.heightCm / 100) ** 2;
  const est = p.gender === 'male' ? { chest: 2.1 * bmi + 44, waist: 2.4 * bmi + 18 } : { chest: 2.2 * bmi + 42, waist: 2.7 * bmi + 20 };
  const chest = p.measure?.chest ?? measured?.chest ?? est.chest;
  const waist = p.measure?.waist ?? measured?.waist ?? est.waist;
  const m = p.measure ?? {};
  const top = Math.max(chest, m.waist ?? 0, m.hip ?? 0);
  return { chest, waist, top, topBy: (top === chest ? 'chest' : 'max') as 'chest' | 'max' };
}

export function recommendSize(p: Profile, kind: 'top' | 'bottom', measured?: { chest?: number; waist?: number }): ClothSize {
  const t = TABLE[p.gender];
  const g = bodyGirth(p, measured);
  // 표준표의 '몸 둘레'는 옷 둘레 - 10cm (상의) → 가장 넓은 둘레 + 여유 10cm 에 가장 가까운 옷
  const v = kind === 'bottom' ? g.waist : g.top;
  const ref = kind === 'bottom' ? t.bodyWaist : t.bodyChest;
  let best = 0;
  for (let i = 0; i < ref.length; i++) if (Math.abs(ref[i] - v) < Math.abs(ref[best] - v)) best = i;
  return CLOTH_SIZES[best];
}

export interface FitInfo {
  size: ClothSize;
  recommended: ClothSize;
  /** 옷 둘레 - 몸 둘레 (cm) */
  ease: number;
  label: string;
  tone: 'tight' | 'fit' | 'loose' | 'over';
}

export function fitInfo(cat: ClothCategory, size: ClothSize | undefined, p: Profile, measured?: { chest?: number; waist?: number }): FitInfo {
  const kind = cat === 'bottom' ? 'bottom' : 'top';
  const s = size ?? recommendSize(p, kind, measured);
  const d = garmentDims(s, p.gender);
  const g = bodyGirth(p, measured);
  const ease = kind === 'bottom' ? d.waist - g.waist : d.chest - g.top;
  const part = g.topBy === 'chest' ? '가슴' : '품';
  const r = Math.round(ease);
  const [label, tone]: [string, FitInfo['tone']] = kind === 'bottom'
    ? ease < 0 ? [`허리가 ${-r}cm 작아요 · 끼어요`, 'tight'] : ease < 6 ? [`허리 여유 ${r}cm · 잘 맞아요`, 'fit'] : ease < 12 ? [`허리 여유 ${r}cm · 넉넉해요`, 'loose'] : [`허리 여유 ${r}cm · 많이 커요`, 'over']
    : ease < 3 ? [`${part} 여유 ${r}cm · 작아요(끼어요)`, 'tight'] : ease < 10 ? [`${part} 여유 ${r}cm · 딱 맞는 핏`, 'fit'] : ease < 18 ? [`${part} 여유 ${r}cm · 여유 있는 핏`, 'loose'] : [`${part} 여유 ${r}cm · 오버핏`, 'over'];
  return { size: s, recommended: recommendSize(p, kind, measured), ease, label, tone };
}
