export type Gender = 'female' | 'male';
export type BodyType = 'slim' | 'normal' | 'athletic' | 'curvy' | 'chubby';

export interface Profile {
  gender: Gender;
  heightCm: number;
  weightKg: number;
  bodyType: BodyType;
}

export type FaceView = 'front' | 'side' | 'back';
export type BodyView = 'front' | 'side';

/** dataURL 로 저장된 사진들 */
export interface Photos {
  face: Partial<Record<FaceView, string>>;
  body: Partial<Record<BodyView, string>>;
  /** 정면 사진에서 추출한 얼굴 3D 랜드마크 [x,y,z]*478 (없으면 단순 구형 머리) */
  frontLandmarks?: number[] | null;
}

export interface AvatarStyle {
  skinTone: string; // #rrggbb
  skinToneAuto: boolean; // 사진에서 자동 추출한 값인지
  underwearColor: string;
}

export type ClothCategory = 'top' | 'bottom' | 'outer' | 'dress' | 'shoes' | 'acc';

export const CLOTH_CATEGORIES: Record<ClothCategory, string> = {
  top: '상의',
  bottom: '하의',
  outer: '아우터',
  dress: '원피스',
  shoes: '신발',
  acc: '액세서리',
};

export interface ClothItem {
  id: string;
  name: string;
  category: ClothCategory;
  image: string; // 배경 제거된 PNG dataURL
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
