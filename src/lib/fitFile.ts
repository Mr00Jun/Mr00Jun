/**
 * 정밀 피팅 결과 파일 (.zip) — 내 체형에 맞춰 옷본을 만들고 천을 시뮬레이션한 뒤
 * 실사로 다듬은 사진(앞·비스듬히·뒤)을 이 기기에 넣는다.
 * 개인 사진이라 공개 앱에는 넣지 않고, 받은 파일을 기기마다 한 번 넣어 쓴다 (이 기기에만 저장).
 *
 * fit.json: { magic: 'fitme-fit', v: 1|2,
 *   fits: [{ id, name, category?, sub?, size?(추천), chestCm?, lengthCm?, sleeveCm?, note?, garment: '경로',
 *            photos: [{ name, file }]            ← 내 몸 맞춤(옷본을 몸 치수로 만든 것)
 *            sizes?: { S: { chestCm, lengthCm, sleeveCm, note?, photos: [...] }, M: ... } }],   ← 사이즈별 (v2)
 *   body?: { values: [{ key, label, cm }], angles: [{ label, deg }], profile: { chest, waist, ... }, sheet?: '경로' } }   ← 정밀 몸 치수 (v2)
 */
import { strFromU8, unzipSync } from 'fflate';
import type { ClothCategory, ClothItem, ClothSize, MeasureKey } from './types';

export const FIT_MAGIC = 'fitme-fit';

export interface FitPhoto { name: string; ai: string }
/** 한 벌(사이즈 하나)의 치수와 사진 */
export interface FitSet {
  /** 만든 옷 치수(cm) */
  chestCm?: number;
  lengthCm?: number;
  sleeveCm?: number;
  note?: string;
  photos: FitPhoto[];
}
/** 'custom' = 내 몸 맞춤 */
export type FitPick = ClothSize | 'custom';
export interface FitResult extends FitSet {
  id: string;
  name: string;
  category: ClothCategory;
  sub?: string;
  /** 추천 사이즈 */
  size?: ClothSize;
  garment: string; // dataURL
  /** 사이즈별 결과 (없으면 내 몸 맞춤 하나만) */
  sizes?: Partial<Record<ClothSize, FitSet>>;
  /** 지금 보고 있는 사이즈 */
  pick?: FitPick;
  /** 옷장에 같이 넣은 옷 id */
  itemId?: string;
  createdAt: number;
}
/** 줄자·자·각도기로 구간별로 잰 몸 치수 */
export interface BodyMeasure {
  values: { key: string; label: string; cm: number }[];
  angles: { label: string; deg: number }[];
  profile: Partial<Record<MeasureKey, number>>;
  sheet?: string; // dataURL (측정 그림)
  createdAt: number;
}

interface FileSet { chestCm?: number; lengthCm?: number; sleeveCm?: number; note?: string; photos: { name: string; file: string }[] }
interface FitJson {
  magic?: string;
  v?: number;
  fits?: (FileSet & {
    id: string; name: string; category?: ClothCategory; sub?: string; size?: ClothSize;
    garment: string; sizes?: Partial<Record<ClothSize, FileSet>>;
  })[];
  body?: { values: BodyMeasure['values']; angles?: BodyMeasure['angles']; profile?: BodyMeasure['profile']; sheet?: string };
}

const MIME: Record<string, string> = { jpg: 'image/jpeg', jpeg: 'image/jpeg', png: 'image/png', webp: 'image/webp' };

function toDataUrl(u: Uint8Array, path: string): string {
  const ext = path.split('.').pop()?.toLowerCase() ?? 'jpg';
  let s = '';
  const CH = 0x8000;
  for (let i = 0; i < u.length; i += CH) s += String.fromCharCode(...u.subarray(i, i + CH));
  return `data:${MIME[ext] ?? 'image/jpeg'};base64,${btoa(s)}`;
}

/** zip 열기 (안 열리면 null) */
export async function readZip(file: Blob): Promise<Record<string, Uint8Array> | null> {
  try {
    return unzipSync(new Uint8Array(await file.arrayBuffer()));
  } catch {
    return null;
  }
}

export function isFitZip(files: Record<string, Uint8Array>): boolean {
  return !!files['fit.json'];
}

/** 피팅 결과 zip → 결과 목록 + 몸 치수 (사진은 dataURL 로) */
export function parseFitZip(files: Record<string, Uint8Array>): { fits: FitResult[]; body?: BodyMeasure } {
  const meta = files['fit.json'];
  if (!meta) throw new Error('정밀 피팅 결과 파일이 아니에요');
  const j = JSON.parse(strFromU8(meta)) as FitJson;
  if (j.magic !== FIT_MAGIC || !Array.isArray(j.fits)) throw new Error('정밀 피팅 결과 파일이 아니에요');
  const img = (path: string) => {
    const u = files[path];
    if (!u) throw new Error(`파일 일부가 빠져 있어요 (${path})`);
    return toDataUrl(u, path);
  };
  const set = (s: FileSet): FitSet => ({
    chestCm: s.chestCm, lengthCm: s.lengthCm, sleeveCm: s.sleeveCm, note: s.note,
    photos: (s.photos ?? []).map((p) => ({ name: p.name, ai: img(p.file) })),
  });
  const now = Date.now();
  const fits = j.fits.map((f, k): FitResult => {
    const sizes: Partial<Record<ClothSize, FitSet>> | undefined = f.sizes
      ? Object.fromEntries(Object.entries(f.sizes).map(([z, s]) => [z, set(s as FileSet)]))
      : undefined;
    const avail = sizes ? (Object.keys(sizes) as ClothSize[]) : [];
    const pick: FitPick = sizes && f.size && sizes[f.size] ? f.size : f.photos?.length || !avail.length ? 'custom' : avail[0];
    return {
      ...set(f), id: f.id, name: f.name, category: f.category ?? 'top', sub: f.sub, size: f.size,
      garment: img(f.garment), sizes, pick, createdAt: now + k,
    };
  });
  const body: BodyMeasure | undefined = j.body
    ? { values: j.body.values, angles: j.body.angles ?? [], profile: j.body.profile ?? {}, sheet: j.body.sheet ? img(j.body.sheet) : undefined, createdAt: now }
    : undefined;
  return { fits, body };
}

/** 기존 결과에 합치기 (같은 id 는 새 것으로) + 옷장에 없는 옷은 추가 */
export function mergeFits(
  prev: FitResult[], incoming: FitResult[], closet: ClothItem[],
): { fits: FitResult[]; closet: ClothItem[] } {
  const nextCloset = [...closet];
  const added: FitResult[] = [];
  // 파일 안 순서 그대로 맨 앞에 (옷장도 같은 순서)
  for (const n of [...incoming].reverse()) {
    const itemId = `fit-${n.id}`;
    const at = nextCloset.findIndex((c) => c.id === itemId);
    const size = n.pick && n.pick !== 'custom' ? n.pick : n.size;
    const item: ClothItem = { id: itemId, name: n.name, category: n.category, sub: n.sub, size, image: n.garment, createdAt: n.createdAt };
    if (at >= 0) nextCloset[at] = { ...nextCloset[at], ...item };
    else nextCloset.unshift(item);
    added.unshift({ ...n, itemId });
  }
  return { fits: [...added, ...prev.filter((p) => !incoming.some((n) => n.id === p.id))], closet: nextCloset };
}

/** 지금 고른 사이즈의 치수·사진 (없으면 내 몸 맞춤) */
export function fitSet(f: FitResult, pick: FitPick | undefined = f.pick): FitSet {
  const s = pick && pick !== 'custom' ? f.sizes?.[pick] : undefined;
  if (s) return s;
  if (f.photos.length || !f.sizes) return f;
  return Object.values(f.sizes).find((x) => x && x.photos.length) ?? f;
}

/** 고를 수 있는 사이즈 목록 (사이즈별 결과 + 내 몸 맞춤) */
export function fitPicks(f: FitResult, order: readonly ClothSize[]): FitPick[] {
  const z = order.filter((s) => f.sizes?.[s]);
  return f.photos.length ? [...z, 'custom'] : z;
}

export function pickLabel(p: FitPick): string {
  return p === 'custom' ? '내 몸 맞춤' : p;
}

/** 치수 한 줄 요약 */
export function fitSummary(f: FitSet): string {
  const p: string[] = [];
  if (f.chestCm) p.push(`가슴 ${Math.round(f.chestCm)}cm`);
  if (f.lengthCm) p.push(`길이 ${Math.round(f.lengthCm)}cm`);
  if (f.sleeveCm) p.push(`소매 ${Math.round(f.sleeveCm)}cm`);
  return p.join(' · ');
}
