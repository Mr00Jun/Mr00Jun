/**
 * 얼굴 영상에서 각도별로 가장 좋은 프레임 고르기 (실시간 촬영 · 올린 영상 공용)
 *
 * 사용자가 평소 찍는 셀카 영상 그대로 받는다: 얼굴이 화면에 꽉 차도, 가운데가 아니어도,
 * 폰을 움직이며 찍어도 OK. 각 각도 칸에서 흔들림이 가장 적은(선명한) 프레임을 남긴다.
 */
import type { NormalizedLandmark } from '@mediapipe/tasks-vision';
import { getVideoLandmarker, LM } from './faceMesh';
import type { CapturedFrame } from './faceScan';

export const DENSE_BINS = Array.from({ length: 25 }, (_, i) => 60 - i * 5);
export const NORMAL_BINS = [50, 40, 30, 20, 10, 0, -10, -20, -30, -40, -50];

export class FramePicker {
  readonly best = new Map<number, { frame: CapturedFrame; score: number }>();
  constructor(readonly bins: number[], readonly tol: number) {}

  /** 프레임 하나 검토. 얼굴이 보이면 { yaw, faceH } 를 돌려줌 */
  offer(src: HTMLCanvasElement, ctx: CanvasRenderingContext2D, pts: NormalizedLandmark[] | undefined): { yaw: number; faceH: number } | null {
    if (!pts) return null;
    const W = src.width, H = src.height;
    const p = (i: number) => ({ x: pts[i].x * W, y: pts[i].y * H, z: pts[i].z * W });
    const r = p(LM.rightFaceEdge), l = p(LM.leftFaceEdge), top = p(LM.foreheadTop), chin = p(LM.chin);
    const faceH = Math.hypot(chin.x - top.x, chin.y - top.y) / Math.min(W, H);
    const yaw = (Math.atan2(l.z - r.z, l.x - r.x) * 180) / Math.PI;
    // 얼굴 점 대부분이 화면 안이어야 (반쯤 잘린 얼굴은 각도·모양이 부정확)
    let inside = 0;
    for (let i = 0; i < 468; i += 3) if (pts[i].x > 0 && pts[i].x < 1 && pts[i].y > 0 && pts[i].y < 1) inside++;
    if (inside < 156 * 0.9) return { yaw, faceH };
    const bin = this.bins.reduce((b, c) => (Math.abs(c - yaw) < Math.abs(b - yaw) ? c : b), this.bins[0]);
    const dist = Math.abs(bin - yaw);
    if (dist > this.tol) return { yaw, faceH };
    const score = sharpness(ctx, pts, W, H) - dist * 4;
    const prev = this.best.get(bin);
    if (!prev || score > prev.score) {
      const snap = document.createElement('canvas');
      snap.width = W; snap.height = H;
      snap.getContext('2d')!.drawImage(src, 0, 0);
      const landmarks: number[] = [];
      for (const q of pts) landmarks.push(q.x, q.y, q.z);
      this.best.set(bin, { frame: { canvas: snap, landmarks, yaw }, score });
    }
    return { yaw, faceH };
  }

  frames(): CapturedFrame[] {
    return [...this.best.entries()].sort((a, b) => a[0] - b[0]).map(([, v]) => v.frame);
  }
}

/** 얼굴 부분의 선명도 (라플라시안 분산) — 흔들린 프레임일수록 작음 */
function sharpness(ctx: CanvasRenderingContext2D, pts: NormalizedLandmark[], W: number, H: number): number {
  let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
  for (const q of pts) { x0 = Math.min(x0, q.x); x1 = Math.max(x1, q.x); y0 = Math.min(y0, q.y); y1 = Math.max(y1, q.y); }
  const bx = Math.max(1, Math.floor(x0 * W)), by = Math.max(1, Math.floor(y0 * H));
  const bw = Math.min(W - 1, Math.ceil(x1 * W)) - bx, bh = Math.min(H - 1, Math.ceil(y1 * H)) - by;
  if (bw < 8 || bh < 8) return 0;
  const d = ctx.getImageData(bx - 1, by - 1, bw + 2, bh + 2).data, w = bw + 2;
  const g = (x: number, y: number) => d[(y * w + x) * 4 + 1];
  const step = Math.max(1, Math.round(Math.max(bw, bh) / 160));
  let s = 0, s2 = 0, n = 0;
  for (let y = 1; y <= bh; y += step) for (let x = 1; x <= bw; x += step) {
    const v = 4 * g(x, y) - g(x - 1, y) - g(x + 1, y) - g(x, y - 1) - g(x, y + 1);
    s += v; s2 += v * v; n++;
  }
  return n ? s2 / n - (s / n) ** 2 : 0;
}

/**
 * 찍어 둔 얼굴 영상 파일 → 각도별 프레임
 * 폰을 들고 자연스럽게 찍은 영상(가까이, 흔들림, 폰을 움직이며)도 그대로 받는다.
 */
export async function framesFromVideoFile(file: Blob, onProgress?: (msg: string) => void): Promise<CapturedFrame[]> {
  const url = URL.createObjectURL(file);
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';
  video.src = url;
  try {
    await new Promise<void>((res, rej) => {
      video.onloadeddata = () => res();
      video.onerror = () => rej(new Error('이 영상 형식은 열 수 없어요. 휴대폰 기본 카메라로 찍은 영상을 올려 주세요.'));
    });
    const dur = video.duration;
    if (!isFinite(dur) || dur <= 0) throw new Error('영상 길이를 알 수 없어요');
    const lm = await getVideoLandmarker();
    // 긴 변 1280 으로 (원본 해상도가 커도 충분, 메모리 절약)
    const s = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
    const c = document.createElement('canvas');
    c.width = Math.round(video.videoWidth * s); c.height = Math.round(video.videoHeight * s);
    const ctx = c.getContext('2d', { willReadFrequently: true })!;
    const picker = new FramePicker(DENSE_BINS, 2.5);
    const fps = Math.min(15, Math.max(6, 240 / dur)); // 짧은 영상은 촘촘하게, 긴 영상은 성기게
    const n = Math.floor(dur * fps);
    let ts = 0;
    for (let i = 0; i < n; i++) {
      const t = (i + 0.5) / fps;
      await new Promise<void>((res) => { video.onseeked = () => res(); video.currentTime = Math.min(t, dur - 0.01); });
      ctx.drawImage(video, 0, 0, c.width, c.height);
      ts += 1000 / fps;
      picker.offer(c, ctx, lm.detectForVideo(c, ts).faceLandmarks[0]);
      if (i % 10 === 0) onProgress?.(`영상에서 얼굴 각도 찾는 중… ${Math.round((i / n) * 100)}% (${picker.best.size}개 각도)`);
    }
    const frames = picker.frames();
    const front = frames.some((f) => Math.abs(f.yaw) <= 7.5);
    if (!front || frames.length < 5) {
      throw new Error(frames.length
        ? `얼굴 각도가 ${frames.length}개만 찾혔어요. 정면과 양옆이 조금씩 나오게 고개를 돌린 영상이면 돼요.`
        : '영상에서 얼굴을 찾지 못했어요. 얼굴이 보이는 영상을 올려 주세요.');
    }
    return frames;
  } finally {
    URL.revokeObjectURL(url);
  }
}
