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
 *
 * 휴대폰 브라우저마다 영상 '되감기(seek)'가 안 되거나 아주 느린 경우가 있어서,
 * 영상을 소리 없이 재생하면서 지나가는 프레임을 잡는 방식으로 읽는다 (어느 폰에서나 동작).
 */
export async function framesFromVideoFile(file: Blob, onProgress?: (msg: string) => void): Promise<CapturedFrame[]> {
  const url = URL.createObjectURL(file);
  const video = document.createElement('video');
  video.muted = true;
  video.defaultMuted = true;
  video.playsInline = true;
  video.setAttribute('playsinline', '');
  video.setAttribute('muted', '');
  video.preload = 'auto';
  // 화면 밖에 붙여 둬야 일부 폰에서 영상이 실제로 디코딩됨
  video.style.cssText = 'position:fixed;left:-10px;top:-10px;width:2px;height:2px;opacity:0;pointer-events:none';
  document.body.appendChild(video);
  video.src = url;
  try {
    const lm = await getVideoLandmarker();
    const picker = new FramePicker(DENSE_BINS, 2.5);
    await new Promise<void>((res) => {
      const t = setTimeout(() => res(), 20000); // 못 열면 아래에서 앱이 직접 변환
      video.onloadedmetadata = () => { clearTimeout(t); res(); };
      video.onerror = () => { clearTimeout(t); res(); }; // 못 여는 형식 → 아래에서 앱이 직접 변환
    });
    let c: HTMLCanvasElement | null = null, ctx: CanvasRenderingContext2D | null = null;
    let busy = false, ts = 0, seen = 0;
    const grab = () => {
      if (busy || !video.videoWidth) return;
      busy = true;
      try {
        if (!c) {
          const s = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
          c = document.createElement('canvas');
          c.width = Math.round(video.videoWidth * s); c.height = Math.round(video.videoHeight * s);
          ctx = c.getContext('2d', { willReadFrequently: true })!;
        }
        ctx!.drawImage(video, 0, 0, c.width, c.height);
        ts = Math.max(ts + 1, Math.round(video.currentTime * 1000));
        picker.offer(c, ctx!, lm.detectForVideo(c, ts).faceLandmarks[0]);
        seen++;
        if (seen % 5 === 0) {
          const pct = video.duration ? Math.round((video.currentTime / video.duration) * 100) : 0;
          onProgress?.(`영상에서 얼굴 각도 찾는 중… ${pct}% (${picker.best.size}개 각도)`);
        }
      } finally {
        busy = false;
      }
    };
    if (!video.videoWidth) {
      onProgress?.('이 브라우저가 못 읽는 영상 형식이라 앱이 직접 변환하는 중… (1~3분)');
      await framesViaFfmpeg(file, picker, lm, onProgress);
      return finishFrames(picker);
    }
    // 천천히 재생할수록 더 많은 프레임을 볼 수 있음 (얼굴 인식이 따라올 수 있게)
    video.playbackRate = 0.5;
    await new Promise<void>((res, rej) => {
      const hasRVFC = 'requestVideoFrameCallback' in video;
      let iv = 0;
      const done = () => { clearInterval(iv); res(); };
      video.onended = done;
      video.onerror = () => { clearInterval(iv); rej(new Error('영상을 재생하지 못했어요')); };
      if (hasRVFC) {
        const loop = () => { grab(); if (!video.ended) (video as HTMLVideoElement & { requestVideoFrameCallback(cb: () => void): number }).requestVideoFrameCallback(loop); };
        (video as HTMLVideoElement & { requestVideoFrameCallback(cb: () => void): number }).requestVideoFrameCallback(loop);
      } else {
        iv = window.setInterval(grab, 60);
      }
      // 안전장치: 영상 길이 × 3 + 10초가 지나면 그때까지 모은 것으로 끝냄
      const limit = (isFinite(video.duration) ? video.duration * 3 : 60) * 1000 + 10000;
      setTimeout(done, limit);
      video.play().catch(() => rej(new Error('영상을 재생하지 못했어요. 다시 시도해 주세요.')));
    });
    video.pause();
    if (picker.best.size === 0) {
      // 브라우저가 영상을 열긴 했지만 화면을 못 그림 (HEVC 등) → 앱이 직접 풀어서 다시 시도
      onProgress?.('이 브라우저가 못 읽는 영상 형식이라 앱이 직접 변환하는 중… (1~3분)');
      await framesViaFfmpeg(file, picker, lm, onProgress);
    }
    return finishFrames(picker);
  } finally {
    video.pause();
    video.remove();
    URL.revokeObjectURL(url);
  }
}

function finishFrames(picker: FramePicker): CapturedFrame[] {
  const frames = picker.frames();
  const front = frames.some((f) => Math.abs(f.yaw) <= 7.5);
  if (!front || frames.length < 5) {
    throw new Error(frames.length
      ? `얼굴 각도가 ${frames.length}개만 찾혔어요. 정면과 양옆이 조금씩 나오게 고개를 돌린 영상이면 돼요.`
      : '영상에서 얼굴을 찾지 못했어요. 얼굴이 보이는 영상을 올려 주세요.');
  }
  return frames;
}

/** 브라우저가 못 여는 영상(HEVC 등): ffmpeg(WebAssembly)로 직접 프레임을 꺼냄 */
async function framesViaFfmpeg(
  file: Blob, picker: FramePicker,
  lm: Awaited<ReturnType<typeof getVideoLandmarker>>, onProgress?: (msg: string) => void,
) {
  const { FFmpeg } = await import('@ffmpeg/ffmpeg');
  const ff = new FFmpeg();
  ff.on('progress', ({ progress }) => {
    if (progress >= 0 && progress <= 1) onProgress?.(`영상 변환 중… ${Math.round(progress * 100)}%`);
  });
  const base = `${location.origin}${import.meta.env.BASE_URL}ffmpeg`;
  onProgress?.('영상 변환기 받는 중… (처음 한 번 30MB)');
  await ff.load({ coreURL: `${base}/ffmpeg-core.js`, wasmURL: `${base}/ffmpeg-core.wasm` });
  try {
    await ff.writeFile('in.mp4', new Uint8Array(await file.arrayBuffer()));
    await ff.exec(['-i', 'in.mp4', '-an', '-vf', 'fps=8,scale=-2:960', '-q:v', '3', 'f_%04d.jpg']);
    const names = (await ff.listDir('/')).map((e) => e.name).filter((n) => n.startsWith('f_')).sort();
    const c = document.createElement('canvas');
    const ctx = c.getContext('2d', { willReadFrequently: true })!;
    let ts = 0;
    for (let i = 0; i < names.length; i++) {
      const data = await ff.readFile(names[i]);
      await ff.deleteFile(names[i]);
      const bmp = await createImageBitmap(new Blob([data as BlobPart], { type: 'image/jpeg' }));
      if (c.width !== bmp.width || c.height !== bmp.height) { c.width = bmp.width; c.height = bmp.height; }
      ctx.drawImage(bmp, 0, 0);
      bmp.close();
      ts += 125;
      picker.offer(c, ctx, lm.detectForVideo(c, ts).faceLandmarks[0]);
      if (i % 5 === 0) onProgress?.(`영상에서 얼굴 각도 찾는 중… ${Math.round((i / names.length) * 100)}% (${picker.best.size}개 각도)`);
    }
  } finally {
    ff.terminate();
  }
}

/**
 * 브라우저가 못 여는 영상(삼성 '고효율 동영상' HEVC 등) → 앱 안에서 일반 mp4 로 변환 (휴대폰 안에서만, 전송 없음)
 * 몸 인식용이라 작게(긴 변 960, 초당 15장) 만들어 빠르게.
 */
export async function toPlayableMp4(file: Blob, onProgress?: (msg: string) => void): Promise<Blob> {
  const { FFmpeg } = await import('@ffmpeg/ffmpeg');
  const ff = new FFmpeg();
  ff.on('progress', ({ progress }) => {
    if (progress >= 0 && progress <= 1) onProgress?.(`영상 변환 중… ${Math.round(progress * 100)}%`);
  });
  const base = `${location.origin}${import.meta.env.BASE_URL}ffmpeg`;
  onProgress?.('이 폰 브라우저가 못 여는 영상 형식이라 변환해요… (처음 한 번 30MB 받기)');
  await ff.load({ coreURL: `${base}/ffmpeg-core.js`, wasmURL: `${base}/ffmpeg-core.wasm` });
  try {
    await ff.writeFile('in.mp4', new Uint8Array(await file.arrayBuffer()));
    await ff.exec(['-i', 'in.mp4', '-an', '-vf', "fps=15,scale='if(gt(iw,ih),960,-2)':'if(gt(iw,ih),-2,960)'", '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '23', '-pix_fmt', 'yuv420p', 'out.mp4']);
    const data = await ff.readFile('out.mp4');
    return new Blob([data as BlobPart], { type: 'video/mp4' });
  } finally {
    ff.terminate();
  }
}

/** 이 브라우저가 영상을 열 수 있는지 (몇 초 안에 크기를 알 수 있으면 OK) */
export function canPlay(file: Blob, ms = 8000): Promise<boolean> {
  return new Promise((res) => {
    const v = document.createElement('video');
    const url = URL.createObjectURL(file);
    const end = (ok: boolean) => { clearTimeout(t); URL.revokeObjectURL(url); v.removeAttribute('src'); res(ok); };
    const t = setTimeout(() => end(false), ms);
    v.muted = true; v.playsInline = true; v.preload = 'auto';
    v.onloadeddata = () => end(!!v.videoWidth);
    v.onerror = () => end(false);
    v.src = url;
  });
}
