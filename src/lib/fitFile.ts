/**
 * 정밀 피팅 결과 파일 (.zip) — 내 체형에 맞춰 옷본을 만들고 천을 시뮬레이션한 뒤
 * 실사로 다듬은 사진(앞·비스듬히·뒤)을 이 기기에 넣는다.
 * 개인 사진이라 공개 앱에는 넣지 않고, 받은 파일을 기기마다 한 번 넣어 쓴다 (이 기기에만 저장).
 *
 * fit.json: { magic: 'fitme-fit', v: 1, fits: [{ id, name, category?, sub?, size?, chestCm?, lengthCm?, sleeveCm?,
 *             note?, garment: '경로', photos: [{ name, file: '경로' }] }] }
 */
import { strFromU8, unzipSync } from 'fflate';
import type { ClothCategory, ClothItem, ClothSize } from './types';

export const FIT_MAGIC = 'fitme-fit';

export interface FitPhoto { name: string; ai: string }
export interface FitResult {
  id: string;
  name: string;
  category: ClothCategory;
  sub?: string;
  size?: ClothSize;
  /** 만든 옷 치수(cm) — 내 몸 둘레 + 여유로 정한 품 */
  chestCm?: number;
  lengthCm?: number;
  sleeveCm?: number;
  note?: string;
  garment: string; // dataURL
  photos: FitPhoto[];
  /** 옷장에 같이 넣은 옷 id */
  itemId?: string;
  createdAt: number;
}

interface FitJson {
  magic?: string;
  v?: number;
  fits?: {
    id: string; name: string; category?: ClothCategory; sub?: string; size?: ClothSize;
    chestCm?: number; lengthCm?: number; sleeveCm?: number; note?: string;
    garment: string; photos: { name: string; file: string }[];
  }[];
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

/** 피팅 결과 zip → 결과 목록 (사진은 dataURL 로) */
export function parseFitZip(files: Record<string, Uint8Array>): FitResult[] {
  const meta = files['fit.json'];
  if (!meta) throw new Error('정밀 피팅 결과 파일이 아니에요');
  const j = JSON.parse(strFromU8(meta)) as FitJson;
  if (j.magic !== FIT_MAGIC || !Array.isArray(j.fits)) throw new Error('정밀 피팅 결과 파일이 아니에요');
  const now = Date.now();
  return j.fits.map((f, k) => {
    const g = files[f.garment];
    if (!g) throw new Error(`파일 일부가 빠져 있어요 (${f.garment})`);
    const photos = f.photos.map((p) => {
      const u = files[p.file];
      if (!u) throw new Error(`파일 일부가 빠져 있어요 (${p.file})`);
      return { name: p.name, ai: toDataUrl(u, p.file) };
    });
    return {
      id: f.id, name: f.name, category: f.category ?? 'top', sub: f.sub, size: f.size,
      chestCm: f.chestCm, lengthCm: f.lengthCm, sleeveCm: f.sleeveCm, note: f.note,
      garment: toDataUrl(g, f.garment), photos, createdAt: now + k,
    };
  });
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
    const item: ClothItem = { id: itemId, name: n.name, category: n.category, sub: n.sub, size: n.size, image: n.garment, createdAt: n.createdAt };
    if (at >= 0) nextCloset[at] = { ...nextCloset[at], ...item };
    else nextCloset.unshift(item);
    added.unshift({ ...n, itemId });
  }
  return { fits: [...added, ...prev.filter((p) => !incoming.some((n) => n.id === p.id))], closet: nextCloset };
}

/** 치수 한 줄 요약 */
export function fitSummary(f: FitResult): string {
  const p: string[] = [];
  if (f.chestCm) p.push(`가슴 ${Math.round(f.chestCm)}cm`);
  if (f.lengthCm) p.push(`길이 ${Math.round(f.lengthCm)}cm`);
  if (f.sleeveCm) p.push(`소매 ${Math.round(f.sleeveCm)}cm`);
  return p.join(' · ');
}
