/**
 * 얼굴 깨짐 보정 (모두 휴대폰 안에서 처리)
 *  - keepFace: 옷 입힌 결과에서 얼굴이 뭉개지면, 원래 내 사진의 얼굴을 같은 자리에 부드럽게 다시 붙임
 *  - headBox / cropSquare / pasteSquare: 전신 사진의 작은 얼굴을 크게 잘라 보정한 뒤 다시 붙일 때 사용
 */
import { getPoseLandmarker } from './pose';
import { loadImage } from './image';

export interface HeadBox { cx: number; cy: number; s: number; w: number; h: number }

/** 몸 관절(코·눈·귀·어깨)로 머리 위치와 크기 (픽셀) — 얼굴이 작은 전신 사진에서도 잘 찾음 */
export async function headBox(src: string): Promise<HeadBox | null> {
  const img = await loadImage(src);
  const lm = await getPoseLandmarker('IMAGE');
  const r = lm.detect(img);
  const p = r.landmarks?.[0];
  try { r.segmentationMasks?.forEach((m) => m.close()); } catch { /* 무시 */ }
  if (!p) return null;
  const W = img.width, H = img.height;
  const v = (i: number) => (p[i].visibility ?? 1) > 0.5;
  if (!v(0) || !v(2) || !v(5)) return null;
  const X = (i: number) => p[i].x * W, Y = (i: number) => p[i].y * H;
  const eye = Math.hypot(X(2) - X(5), Y(2) - Y(5));
  const ear = v(7) && v(8) ? Math.hypot(X(7) - X(8), Y(7) - Y(8)) : eye * 2.2;
  const sh = v(11) && v(12) ? Math.hypot(X(11) - X(12), Y(11) - Y(12)) : ear * 2.6;
  const s = Math.max(ear * 2.2, eye * 5, sh * 0.62);
  // 머리 가운데는 코보다 살짝 위
  return { cx: X(0), cy: Y(0) - s * 0.08, s, w: W, h: H };
}

/** 머리 둘레 정사각형을 size 픽셀로 잘라냄 */
export async function cropSquare(src: string, b: HeadBox, size = 512): Promise<Blob> {
  const img = await loadImage(src);
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, size, size);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, b.cx - b.s / 2, b.cy - b.s / 2, b.s, b.s, 0, 0, size, size);
  return new Promise((r) => c.toBlob((x) => r(x!), 'image/png'));
}

/** patch 를 base 의 머리 자리에 타원 모양으로 부드럽게 붙임. inner: 타원 크기(정사각형 대비) */
export async function pasteSquare(base: string, patch: string, b: HeadBox, inner = { rx: 0.36, ry: 0.44 }): Promise<string> {
  const [bi, pi] = await Promise.all([loadImage(base), loadImage(patch)]);
  const c = document.createElement('canvas');
  c.width = bi.width; c.height = bi.height;
  const ctx = c.getContext('2d')!;
  ctx.drawImage(bi, 0, 0);
  // 붙일 조각 + 가장자리가 흐려지는 타원 마스크
  const n = Math.max(8, Math.round(b.s));
  const m = document.createElement('canvas');
  m.width = m.height = n;
  const mc = m.getContext('2d')!;
  mc.imageSmoothingQuality = 'high';
  mc.drawImage(pi, 0, 0, n, n);
  mc.globalCompositeOperation = 'destination-in';
  mc.save();
  mc.translate(n / 2, n / 2);
  mc.scale(inner.rx, inner.ry);
  const g = mc.createRadialGradient(0, 0, n * 0.6, 0, 0, n);
  g.addColorStop(0, 'rgba(0,0,0,1)');
  g.addColorStop(1, 'rgba(0,0,0,0)');
  mc.fillStyle = g;
  mc.beginPath();
  mc.arc(0, 0, n, 0, Math.PI * 2);
  mc.fill();
  mc.restore();
  ctx.drawImage(m, b.cx - b.s / 2, b.cy - b.s / 2, b.s, b.s);
  return c.toDataURL('image/jpeg', 0.94);
}

/** 두 머리 상자를 비교할 수 있게 0~1 비율로 */
const rel = (b: HeadBox) => ({ x: b.cx / b.w, y: b.cy / b.h, s: b.s / b.h });

/**
 * 옷 입힌 결과의 얼굴이 원래와 달라지거나 뭉개진 경우 → 원래 얼굴을 다시 붙임.
 * 구도가 크게 다르면(서버가 사진을 자르거나 늘린 경우) 원본을 결과 크기에 맞춰 옮겨 붙임.
 */
export async function keepFace(original: string, result: string): Promise<string> {
  try {
    const [a, b] = await Promise.all([headBox(original), headBox(result)]);
    if (!a || !b) return result;
    const ra = rel(a), rb = rel(b);
    // 같은 사람·같은 자세인지 (자세가 바뀌었으면 붙이면 어색함)
    if (Math.abs(ra.s / rb.s - 1) > 0.25) return result;
    const img = await loadImage(original);
    // 원본에서 머리 조각을 결과의 머리 크기로 잘라옴
    const c = document.createElement('canvas');
    const n = Math.round(b.s);
    c.width = c.height = n;
    const ctx = c.getContext('2d')!;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, a.cx - a.s / 2, a.cy - a.s / 2, a.s, a.s, 0, 0, n, n);
    // 얼굴(머리카락·목 일부 제외)만: 좁은 타원
    return await pasteSquare(result, c.toDataURL('image/png'), b, { rx: 0.3, ry: 0.38 });
  } catch (e) {
    console.warn('[keepFace]', e);
    return result;
  }
}
