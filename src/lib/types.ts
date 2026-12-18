export type Gender = 'female' | 'male';
export type BodyType = 'slim' | 'normal' | 'athletic' | 'curvy' | 'chubby';

export type MeasureKey = 'head' | 'shoulder' | 'chest' | 'waist' | 'hip' | 'inseam' | 'arm';

export const MEASURES: Record<MeasureKey, { label: string; help: string }> = {
  head: { label: '머리둘레', help: '눈썹 위 ~ 뒤통수 가장 튀어나온 곳 둘레' },
  shoulder: { label: '어깨너비', help: '양쪽 어깨 끝 사이 직선 거리' },
  chest: { label: '가슴둘레', help: '가슴의 가장 두꺼운 부분 둘레' },
  waist: { label: '허리둘레', help: '배꼽 위 가장 잘록한 부분 둘레' },
  hip: { label: '엉덩이둘레', help: '엉덩이의 가장 넓은 부분 둘레' },
  inseam: { label: '다리 안쪽 길이', help: '가랑이 ~ 바닥 (맨발)' },
  arm: { label: '팔 길이', help: '어깨 끝 ~ 손목 (팔을 내린 상태)' },
};

export interface Profile {
  gender: Gender;
  heightCm: number;
  weightKg: number;
  bodyType: BodyType;
  /** 직접 입력한 치수(cm). 비어 있으면 키/몸무게/체형으로 자동 추정 */
  measure?: Partial<Record<MeasureKey, number>>;
}

export type FaceView = 'front' | 'side' | 'back';
export type BodyView = 'front' | 'side';

/** 영상 스캔의 한 프레임. A,t 는 '정면 크롭 좌표(x,y,z)' → 이 프레임 픽셀 좌표 투영 */
export interface ScanFrame {
  image: string; // JPEG dataURL
  mask?: string; // 사람 영역(배경 제거) 마스크 PNG dataURL
  w: number;
  h: number;
  A: number[]; // 2x3
  t: number[]; // 2
  yaw: number;
  /** 이 프레임에서 찾은 얼굴 점 468개의 픽셀 위치 [x,y]... (원근 보정 번들 조정용) */
  lm2d?: number[];
}

export interface FaceScan {
  frames: ScanFrame[];
  /** 깊이 AI + 다각도 융합으로 만든 실제 머리 형상 (정면 크롭 좌표) */
  headMesh?: { positions: Float32Array; colors: Float32Array; indices: Uint32Array; frames: number; backend: string };
  /** 프레임별 재투영 오차(얼굴 크기 대비 %) — 품질 확인용 */
  quality: number;
  createdAt: number;
}

/** dataURL 로 저장된 사진들 */
export interface Photos {
  face: Partial<Record<FaceView, string>>;
  body: Partial<Record<BodyView, string>>;
  /** 정면 사진에서 추출한 얼굴 3D 랜드마크 [x,y,z]*478 (없으면 단순 구형 머리) */
  frontLandmarks?: number[] | null;
  /** 영상 촬영 모드로 만든 다각도 스캔 (있으면 이걸로 얼굴을 만듦) */
  scan?: FaceScan;
}

export interface AvatarStyle {
  skinTone: string; // #rrggbb
  skinToneAuto: boolean; // 사진에서 자동 추출한 값인지
  underwearColor: string;
}

export type ClothCategory = 'top' | 'bottom' | 'set' | 'outer' | 'dress' | 'shoes' | 'acc';

export const CLOTH_CATEGORIES: Record<ClothCategory, string> = {
  top: '상의',
  bottom: '하의',
  set: '상하의 세트',
  outer: '아우터',
  dress: '원피스',
  shoes: '신발',
  acc: '액세서리',
};

/** 표준 의류 분류 (대분류 → 소분류). 대분류는 입히는 자리(상의/하의…)를 정함 */
export const CLOTH_TAXONOMY: Record<ClothCategory, { label: string; subs: string[] }> = {
  top: { label: '상의', subs: ['반소매 티셔츠', '긴소매 티셔츠', '민소매 티셔츠', '셔츠/블라우스', '피케/카라 티셔츠', '맨투맨/스웨트셔츠', '후드 티셔츠', '니트/스웨터', '터틀넥', '기타 상의'] },
  outer: { label: '아우터', subs: ['재킷', '블레이저/수트 재킷', '가디건', '점퍼/블루종', '코트', '패딩', '베스트', '기타 아우터'] },
  bottom: { label: '하의', subs: ['청바지', '면바지', '슬랙스/수트 팬츠', '트레이닝/조거 팬츠', '반바지', '스커트', '레깅스', '기타 하의'] },
  dress: { label: '원피스', subs: ['미니 원피스', '미디 원피스', '맥시 원피스', '점프수트'] },
  set: { label: '상하의 세트', subs: ['정장 세트', '트레이닝 세트', '기타 세트'] },
  shoes: { label: '신발', subs: ['운동화', '구두', '부츠', '샌들/슬리퍼'] },
  acc: { label: '액세서리', subs: ['모자', '가방', '안경/선글라스', '시계/주얼리', '기타'] },
};

export type ClothSize = 'S' | 'M' | 'L' | 'XL' | 'XXL' | 'XXXL';

/** 소분류 → 소매 길이 */
export function sleeveOf(sub?: string): 'long' | 'short' | 'none' | undefined {
  if (!sub) return undefined;
  if (/반소매|피케|카라/.test(sub)) return 'short';
  if (/민소매|베스트/.test(sub)) return 'none';
  return 'long';
}

export interface ClothItem {
  id: string;
  name: string;
  category: ClothCategory;
  /** 소분류 (예: 터틀넥, 청바지) */
  sub?: string;
  /** 옷 사이즈 — 이 크기로 아바타에 입힘 */
  size?: ClothSize;
  image: string; // 배경 제거된 PNG dataURL (옷만)
  createdAt: number;
  /** 원본 쇼핑몰 사진 (실사 입어보기에 그대로 사용 — 모델 착용 사진이 결과가 가장 좋음) */
  source?: string;
  /** 원본 사진 안에서 옷 PNG 위치 [왼쪽, 위, 원본 폭, 원본 높이] (아바타에 입힐 때 사용) */
  box?: [number, number, number, number];
}

/** 실사 입어보기 결과 */
export interface Look {
  id: string;
  image: string;
  itemIds: string[];
  createdAt: number;
}

export const BODY_TYPES: Record<BodyType, string> = {
  slim: '마른형',
  normal: '보통',
  athletic: '근육형',
  curvy: '글래머형',
  chubby: '통통형',
};

export const DEFAULT_PROFILE: Profile = {
  gender: 'female',
  heightCm: 165,
  weightKg: 55,
  bodyType: 'normal',
};

export const DEFAULT_STYLE: AvatarStyle = {
  skinTone: '#e0b293',
  skinToneAuto: false,
  underwearColor: '#f2f2f2',
};
