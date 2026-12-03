/**
 * 쇼핑몰 착용 사진 → 옷만 자동 추출
 *
 * 1) 옷 분리 AI(MediaPipe selfie_multiclass: 배경/머리카락/피부/얼굴/옷/기타)로 '옷' 픽셀만 남김
 * 2) 아래에서부터 두 갈래(다리)로 갈라지는 지점 = 가랑이 → 바지가 있으면 상의/하의로 자동 분리
 * 3) 어깨/허리 폭(픽셀)을 재서 아바타 몸에 맞출 때 크기 기준으로 사용
 * 4) 뒷면용 텍스처: 앞면 디테일(단추·라펠)을 흐리게 지운 같은 색 원단
 */
import type { ImageSegmenter } from '@mediapipe/tasks-vision';
import { loadImage } from './image';

export type GarmentKind = 'top' | 'bottom' | 'dress';

export interface GarmentPiece {
  kind: GarmentKind;
  image: string; // 옷만 남긴 PNG (투명 배경, 테두리 2px 투명)
  back: string; // 뒷면용 (디테일 제거한 같은 원단 색)
  /** 크기 기준: 상의/원피스 = 어깨선 폭, 하의 = 허리 폭 (이 PNG 픽셀 단위) */
  anchorPx: number;
  w: number;
  h: number;
  /** 원본(축소본) 안에서 이 PNG 의 위치: [왼쪽, 위, 원본 폭, 원본 높이] */
  box: [number, number, number, number];
}

let segPromise: Promise<ImageSegmenter> | null = null;
/** 사람 부위 분리 AI (0 배경 · 1 머리카락 · 2 몸 피부 · 3 얼굴 피부 · 4 옷 · 5 기타) */
export function getSegmenter() {
  if (!segPromise) {
    segPromise = (async () => {
      const { ImageSegmenter, FilesetResolver } = await import('@mediapipe/tasks-vision');
      const base = `${import.meta.env.BASE_URL}mediapipe`;
      const fileset = await FilesetResolver.forVisionTasks(`${base}/wasm`);
      return ImageSegmenter.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: `${base}/selfie_multiclass_256x256.tflite`, delegate: 'CPU' },
        runningMode: 'IMAGE',
        outputCategoryMask: true,
        outputConfidenceMasks: true,
      });
    })();
    segPromise.catch(() => { segPromise = null; });
  }
  return segPromise;
}

const CLOTHES = 4;

/** 한 줄에서 옷 픽셀 구간들 */
function runs(mask: Uint8Array, W: number, y: number, minLen: number): [number, number][] {
  const out: [number, number][] = [];
  let s = -1;
  for (let x = 0; x <= W; x++) {
    const on = x < W && mask[y * W + x] === 1;
    if (on && s < 0) s = x;
    if (!on && s >= 0) { if (x - s >= minLen) out.push([s, x - 1]); s = -1; }
  }
  return out;
}

function extentAt(mask: Uint8Array, W: number, y: number): [number, number] | null {
  let a = -1, b = -1;
  for (let x = 0; x < W; x++) if (mask[y * W + x]) { if (a < 0) a = x; b = x; }
  return a < 0 ? null : [a, b];
}

export async function analyzeGarment(src: string): Promise<{ pieces: GarmentPiece[]; message: string }> {
  const img = await loadImage(src);
  const s = Math.min(1, 1024 / Math.max(img.width, img.height));
  const W = Math.round(img.width * s), H = Math.round(img.height * s);
  const cv = document.createElement('canvas');
  cv.width = W; cv.height = H;
  const ctx = cv.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(img, 0, 0, W, H);
  const rgba = ctx.getImageData(0, 0, W, H);

  // ---- 1) 옷 마스크 (신뢰도 맵으로 부드럽게 업샘플) ----
  const seg = await getSegmenter();
  const res = seg.segment(cv);
  const conf = res.confidenceMasks?.[CLOTHES];
  if (!conf) throw new Error('옷을 찾지 못했어요');
  const cw = conf.width, ch = conf.height, cd = conf.getAsFloat32Array();
  const prob = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    const fy = Math.min(ch - 1.001, (y / H) * ch - 0.5);
    const y0 = Math.max(0, Math.floor(fy)), ty = Math.max(0, fy - y0);
    for (let x = 0; x < W; x++) {
      const fx = Math.min(cw - 1.001, (x / W) * cw - 0.5);
      const x0 = Math.max(0, Math.floor(fx)), tx = Math.max(0, fx - x0);
      const i = y0 * cw + x0;
      prob[y * W + x] = (cd[i] * (1 - tx) + cd[i + 1] * tx) * (1 - ty) + (cd[i + cw] * (1 - tx) + cd[i + cw + 1] * tx) * ty;
    }
  }
  res.close?.();
  const mask = new Uint8Array(W * H);
  let total = 0;
  for (let i = 0; i < W * H; i++) if (prob[i] > 0.5) { mask[i] = 1; total++; }
  if (total < W * H * 0.02) throw new Error('사진에서 옷을 찾지 못했어요. 옷이 크게 보이는 사진을 올려 주세요.');

  let top = 0, bottom = H - 1;
  while (top < H && !extentAt(mask, W, top)) top++;
  while (bottom > 0 && !extentAt(mask, W, bottom)) bottom--;
  const garH = bottom - top;

  // ---- 2) 다리 갈라짐(가랑이) 찾기: 아래에서 위로, 두 갈래가 이어지는 구간의 맨 위 ----
  const minLen = Math.max(3, Math.round(W * 0.012));
  const gapMin = W * 0.012;
  let crotch = -1;
  let y = bottom - Math.round(garH * 0.03);
  for (; y > top; y--) {
    const r = runs(mask, W, y, minLen);
    const twoLegs = r.length >= 2 && r.some((a, i) => i > 0 && a[0] - r[i - 1][1] > gapMin);
    if (!twoLegs) break;
  }
  const legLen = bottom - y;
  if (legLen > garH * 0.22) crotch = y;

  const pieces: GarmentPiece[] = [];
  const makePiece = async (kind: GarmentKind, y0: number, y1: number, anchorRowFrac: number) => {
    // 가로 범위
    let x0 = W, x1 = 0;
    for (let yy = y0; yy <= y1; yy++) { const e = extentAt(mask, W, yy); if (e) { x0 = Math.min(x0, e[0]); x1 = Math.max(x1, e[1]); } }
    const pw = x1 - x0 + 1 + 4, ph = y1 - y0 + 1 + 4;
    const c = document.createElement('canvas');
    c.width = pw; c.height = ph;
    const pc = c.getContext('2d')!;
    const out = pc.createImageData(pw, ph);
    for (let yy = y0; yy <= y1; yy++) for (let xx = x0; xx <= x1; xx++) {
      const si = (yy * W + xx) * 4, di = ((yy - y0 + 2) * pw + (xx - x0 + 2)) * 4;
      const a = Math.max(0, Math.min(1, (prob[yy * W + xx] - 0.35) / 0.3)); // 가장자리 부드럽게
      out.data[di] = rgba.data[si]; out.data[di + 1] = rgba.data[si + 1]; out.data[di + 2] = rgba.data[si + 2];
      out.data[di + 3] = Math.round(a * 255);
    }
    pc.putImageData(out, 0, 0);
    // 뒷면: 같은 원단 색, 디테일 제거 (강한 흐림 후 원래 실루엣으로 자르기)
    const b = document.createElement('canvas');
    b.width = pw; b.height = ph;
    const bc = b.getContext('2d')!;
    bc.filter = `blur(${Math.round(Math.max(pw, ph) * 0.04)}px)`;
    for (let k = 0; k < 3; k++) bc.drawImage(c, 0, 0); // 흐림으로 옅어진 알파 보충
    bc.filter = 'none';
    bc.globalCompositeOperation = 'destination-in';
    bc.drawImage(c, 0, 0);
    // 기준 폭
    const ar = Math.round(y0 + (y1 - y0) * anchorRowFrac);
    const e = extentAt(mask, W, ar) ?? [x0, x1];
    pieces.push({ kind, image: c.toDataURL('image/png'), back: b.toDataURL('image/png'), anchorPx: e[1] - e[0] + 1, w: pw, h: ph, box: [x0 - 2, y0 - 2, W, H] });
  };

  let message: string;
  if (crotch > 0) {
    const topEnd = crotch - Math.round(legLen * 0.02);
    const upper = topEnd - top;
    if (upper > garH * 0.18) {
      // 상의 + 하의 (정장 등). 상의는 가랑이 높이까지, 하의는 허리(가랑이보다 위)부터
      await makePiece('top', top, Math.min(bottom, crotch + Math.round(legLen * 0.04)), 0.07);
      const waist = Math.max(top, crotch - Math.round(legLen * 0.42));
      await makePiece('bottom', waist, bottom, 0.03);
      message = '상의와 하의를 찾았어요';
    } else {
      await makePiece('bottom', top, bottom, 0.03);
      message = '하의를 찾았어요';
    }
  } else {
    // 다리 갈라짐 없음: 상의 또는 원피스 (세로로 길면 원피스로 추정)
    const ext = extentAt(mask, W, Math.round(top + garH * 0.07));
    const shoulder = ext ? ext[1] - ext[0] : W * 0.4;
    const kind: GarmentKind = garH > shoulder * 2.2 ? 'dress' : 'top';
    await makePiece(kind, top, bottom, 0.07);
    message = kind === 'dress' ? '원피스를 찾았어요' : '상의를 찾았어요';
  }
  return { pieces, message };
}
