// 영상 스캔 처리: 프레임들 → 배경 마스크 + 다각도 3D 복원 + 정면/옆 크롭
import type { ImageSegmenter } from '@mediapipe/tasks-vision';
import { FACE_TRIANGLES } from '../avatar/faceTopology';
import { LM } from './faceMesh';
import { reconstruct } from './reconstruct';
import { fuseHead } from './headFusion';
import { hexToRgb, sampleHairColor } from './image';
import type { FaceScan, ScanFrame } from './types';

export interface CapturedFrame {
  canvas: HTMLCanvasElement;
  landmarks: number[]; // 478*3 정규화 (MediaPipe)
  yaw: number;
}

export interface ScanOutput {
  front: string; // 정면 얼굴 크롭 (512)
  frontLandmarks: number[]; // 크롭 좌표의 복원된 3D 랜드마크
  scan: FaceScan;
}

let segmenterPromise: Promise<ImageSegmenter> | null = null;
function getSegmenter() {
  if (!segmenterPromise) {
    segmenterPromise = (async () => {
      const { ImageSegmenter, FilesetResolver } = await import('@mediapipe/tasks-vision');
      const base = `${import.meta.env.BASE_URL}mediapipe`;
      const fileset = await FilesetResolver.forVisionTasks(`${base}/wasm`);
      return ImageSegmenter.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: `${base}/selfie_segmenter.tflite`, delegate: 'CPU' },
        runningMode: 'IMAGE',
        outputConfidenceMasks: true,
        outputCategoryMask: false,
      });
    })();
    segmenterPromise.catch(() => { segmenterPromise = null; });
  }
  return segmenterPromise;
}

/** 사람(머리카락 포함) 영역 마스크를 회색조 PNG 로 */
async function personMask(canvas: HTMLCanvasElement): Promise<string | undefined> {
  try {
    const seg = await getSegmenter();
    const res = seg.segment(canvas);
    const m = res.confidenceMasks?.[0];
    if (!m) return undefined;
    const data = m.getAsFloat32Array();
    const c = document.createElement('canvas');
    c.width = m.width; c.height = m.height;
    const ctx = c.getContext('2d')!;
    const img = ctx.createImageData(m.width, m.height);
    for (let i = 0; i < data.length; i++) {
      const v = Math.round(Math.min(1, Math.max(0, data[i])) * 255);
      img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    res.close?.();
    return c.toDataURL('image/png');
  } catch (e) {
    console.warn('배경 분리 실패', e);
    return undefined;
  }
}

function cropAt(src: HTMLCanvasElement, sx: number, sy: number, size: number, out = 512) {
  const c = document.createElement('canvas');
  c.width = c.height = out;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#808080';
  ctx.fillRect(0, 0, out, out);
  ctx.drawImage(src, sx, sy, size, size, 0, 0, out, out);
  return c.toDataURL('image/jpeg', 0.92);
}

function downscaleCanvas(src: HTMLCanvasElement, maxW: number) {
  const s = Math.min(1, maxW / src.width);
  const c = document.createElement('canvas');
  c.width = Math.round(src.width * s);
  c.height = Math.round(src.height * s);
  c.getContext('2d')!.drawImage(src, 0, 0, c.width, c.height);
  return c;
}

/** 얼굴 크롭 영역: 이마(10)~턱(152) 중심, 얼굴 길이의 2.1배 정사각형 */
function faceBox(lm: number[], w: number, h: number) {
  const tx = lm[LM.foreheadTop * 3] * w, ty = lm[LM.foreheadTop * 3 + 1] * h;
  const bx = lm[LM.chin * 3] * w, by = lm[LM.chin * 3 + 1] * h;
  const size = Math.hypot(bx - tx, by - ty) * 2.1;
  const cx = (tx + bx) / 2, cy = (ty + by) / 2 - size * 0.04;
  return { sx: cx - size / 2, sy: cy - size / 2, size };
}

export async function processScan(frames: CapturedFrame[], onProgress?: (msg: string) => void, maxWidth = 720): Promise<ScanOutput> {
  if (frames.length < 3) throw new Error('프레임이 부족해요');
  // 1) 정면 프레임 = |yaw| 최소
  const ref = frames.reduce((b, f, i) => (Math.abs(f.yaw) < Math.abs(frames[b].yaw) ? i : b), 0);
  const N = 468;

  // 2) 다각도 3D 복원 (관측 단위: 각 프레임 가로폭)
  onProgress?.('여러 각도에서 얼굴 모양 계산 중…');
  const obs = frames.map((f) => {
    const r = f.canvas.height / f.canvas.width;
    const pts = new Float64Array(N * 2);
    for (let i = 0; i < N; i++) { pts[i * 2] = f.landmarks[i * 3]; pts[i * 2 + 1] = f.landmarks[i * 3 + 1] * r; }
    return { pts };
  });
  const F = frames[ref];
  const rF = F.canvas.height / F.canvas.width;
  const init = new Float64Array(N * 3);
  for (let i = 0; i < N; i++) {
    init[i * 3] = F.landmarks[i * 3];
    init[i * 3 + 1] = F.landmarks[i * 3 + 1] * rF;
    init[i * 3 + 2] = F.landmarks[i * 3 + 2];
  }
  const rec = reconstruct(obs, init, ref, FACE_TRIANGLES);
  await new Promise((r) => setTimeout(r, 0));

  // 3) 정면 크롭 좌표로 변환
  const wF = F.canvas.width;
  const box = faceBox(F.landmarks, wF, F.canvas.height);
  const frontLandmarks: number[] = [];
  for (let i = 0; i < N; i++) {
    frontLandmarks.push(
      (rec.X[i * 3] * wF - box.sx) / box.size,
      (rec.X[i * 3 + 1] * wF - box.sy) / box.size,
      (rec.X[i * 3 + 2] * wF) / box.size,
    );
  }
  // 홍채(468~477)는 복원 대상이 아니므로 정면 프레임 값 사용
  for (let i = N; i < F.landmarks.length / 3; i++) {
    frontLandmarks.push(
      (F.landmarks[i * 3] * wF - box.sx) / box.size,
      (F.landmarks[i * 3 + 1] * F.canvas.height - box.sy) / box.size,
      (F.landmarks[i * 3 + 2] * wF) / box.size,
    );
  }
  const front = cropAt(F.canvas, box.sx, box.sy, box.size);

  // 4) 프레임 저장 + 배경 마스크 + 크롭좌표 → 프레임 픽셀 투영
  const out: ScanFrame[] = [];
  for (let k = 0; k < frames.length; k++) {
    onProgress?.(`사진 정리 중… (${k + 1}/${frames.length})`);
    const f = frames[k];
    const small = downscaleCanvas(f.canvas, maxWidth);
    const wk = small.width;
    const a = rec.A[k], tk = rec.t[k];
    // X' = (Xc*size + [sx,sy,0]) / wF  →  pix = wk * (a X' + tk)
    const sc = (wk * box.size) / wF;
    const A = [a[0] * sc, a[1] * sc, a[2] * sc, a[3] * sc, a[4] * sc, a[5] * sc];
    const ox = box.sx / wF, oy = box.sy / wF;
    const t = [
      wk * (a[0] * ox + a[1] * oy + tk[0]),
      wk * (a[3] * ox + a[4] * oy + tk[1]),
    ];
    out.push({
      image: small.toDataURL('image/jpeg', 0.88),
      mask: await personMask(small),
      w: small.width, h: small.height, A, t, yaw: f.yaw,
      lm2d: Array.from({ length: 468 * 2 }, (_, j) => Math.round((j % 2 ? f.landmarks[(j >> 1) * 3 + 1] * small.height : f.landmarks[(j >> 1) * 3] * small.width) * 10) / 10),
    });
  }

  // 6) 실제 머리 형상: 깊이 AI + 다각도 융합 (실패해도 스캔은 계속 사용)
  let headMesh: FaceScan['headMesh'];
  try {
    const hairAt: [number, number] = [frontLandmarks[10 * 3], frontLandmarks[10 * 3 + 1] - (frontLandmarks[152 * 3 + 1] - frontLandmarks[10 * 3 + 1]) * 0.2];
    const hairHex = await sampleHairColor(front, hairAt);
    const hair = hexToRgb(hairHex ?? '#3a2a22') as [number, number, number];
    headMesh = (await fuseHead(out, frontLandmarks, () => hair, onProgress)) ?? undefined;
  } catch (e) {
    console.warn('머리 형상 복원 실패 (기본 머리 사용)', e);
  }

  const faceSize = Math.hypot(
    F.landmarks[LM.chin * 3] - F.landmarks[LM.foreheadTop * 3],
    (F.landmarks[LM.chin * 3 + 1] - F.landmarks[LM.foreheadTop * 3 + 1]) * rF,
  );
  const quality = (rec.error.reduce((s, e) => s + e, 0) / rec.error.length / faceSize) * 100;

  return { front, frontLandmarks, scan: { frames: out, quality, createdAt: Date.now(), headMesh } };
}
