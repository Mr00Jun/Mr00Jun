/**
 * 전신 영상 → 입어보기에 가장 좋은 전신 사진 고르기 (휴대폰 안에서만 처리, 영상은 어디에도 안 보냄)
 * 좋은 사진: 머리부터 발끝까지 다 나오고 · 정면 · 팔이 몸에서 살짝 떨어지고 · 흔들리지 않은 장면
 */
import { getPoseLandmarker } from './pose';

export interface BodyPick { image: string; score: number; t: number }

const seek = (v: HTMLVideoElement, t: number) => new Promise<void>((res) => {
  const done = () => { v.removeEventListener('seeked', done); res(); };
  v.addEventListener('seeked', done);
  v.currentTime = t;
  setTimeout(done, 3000);
});

/** 흔들림 정도 (클수록 선명) — 작은 흑백 그림의 밝기 변화량 */
function sharpness(ctx: CanvasRenderingContext2D, w: number, h: number) {
  const d = ctx.getImageData(0, 0, w, h).data;
  let s = 0, n = 0;
  for (let y = 1; y < h - 1; y += 2) for (let x = 1; x < w - 1; x += 2) {
    const i = (y * w + x) * 4, g = d[i] + d[i + 1] + d[i + 2];
    const l = d[i - 4] + d[i - 3] + d[i - 2], u = d[i - w * 4] + d[i - w * 4 + 1] + d[i - w * 4 + 2];
    s += Math.abs(g - l) + Math.abs(g - u); n++;
  }
  return s / Math.max(1, n);
}

export async function bestBodyFrames(file: Blob, onProgress?: (m: string) => void, count = 3): Promise<BodyPick[]> {
  {
    const { canPlay, toPlayableMp4 } = await import('./framePick');
    if (!(await canPlay(file))) file = await toPlayableMp4(file, onProgress);
  }
  const url = URL.createObjectURL(file);
  const v = document.createElement('video');
  v.muted = true; v.playsInline = true; v.preload = 'auto'; v.src = url;
  try {
    await new Promise<void>((res, rej) => { v.onloadedmetadata = () => res(); v.onerror = () => rej(new Error('영상을 열 수 없어요. mp4/mov 영상을 올려 주세요.')); });
    // 아이폰은 한 번 재생해야 원하는 위치로 이동 가능
    try { await v.play(); v.pause(); } catch { /* 무시 */ }
    const dur = v.duration && isFinite(v.duration) ? v.duration : 10;
    const N = Math.min(36, Math.max(12, Math.round(dur * 3)));
    const pose = await getPoseLandmarker('IMAGE');
    const W = v.videoWidth, H = v.videoHeight;
    const sc = Math.min(1, 1280 / Math.max(W, H));
    const c = document.createElement('canvas');
    c.width = Math.round(W * sc); c.height = Math.round(H * sc);
    const ctx = c.getContext('2d', { willReadFrequently: true })!;
    const small = document.createElement('canvas');
    small.width = 160; small.height = Math.round((160 * c.height) / c.width);
    const sctx = small.getContext('2d', { willReadFrequently: true })!;
    const picks: (BodyPick & { why?: string })[] = [];
    const reasons: Record<string, number> = {};
    for (let k = 0; k < N; k++) {
      const t = (dur * (k + 0.5)) / N;
      onProgress?.(`영상에서 전신 장면 찾는 중 ${k + 1}/${N}`);
      await seek(v, t);
      ctx.drawImage(v, 0, 0, c.width, c.height);
      const r = pose.detect(c);
      try { r.segmentationMasks?.forEach((m) => m.close()); } catch { /* 무시 */ }
      const p = r.landmarks?.[0];
      const why = (w: string) => { reasons[w] = (reasons[w] ?? 0) + 1; };
      if (!p) { why('사람이 안 보여요'); continue; }
      const vis = (i: number) => (p[i].visibility ?? 1);
      // 머리(코)와 두 발목·발끝이 화면 안에 보여야 함
      const need = [11, 12, 23, 24, 27, 28];
      if (need.some((i) => vis(i) < 0.5)) { why('어깨부터 발끝까지 다 나오지 않았어요'); continue; }
      const headTop = Math.min(p[0].y, p[2].y, p[5].y) - 0.05;
      const headIn = vis(0) > 0.5 && headTop >= 0.01;
      const shTop = Math.min(p[11].y, p[12].y);
      const top = headIn ? headTop : shTop - 0.12, bottom = Math.max(p[27].y, p[28].y, p[31]?.y ?? 0, p[32]?.y ?? 0);
      if (bottom > 0.985) { why('발이 화면 아래에 잘렸어요'); continue; }
      if (!headIn && shTop < 0.03) { why('어깨가 화면 위에 잘렸어요'); continue; }
      const height = bottom - top;
      if (height < 0.45) { why('사람이 너무 작게 나왔어요 (더 가까이)'); continue; }
      // 정면: 어깨 폭이 넓을수록, 코가 어깨 가운데에 있을수록
      const shW = Math.abs(p[11].x - p[12].x) * c.width, hipW = Math.abs(p[23].x - p[24].x) * c.width;
      const bodyH = height * c.height;
      // 정면 정도: 3D 관절에서 어깨·엉덩이 선이 카메라와 나란할수록 1
      const w = r.worldLandmarks?.[0];
      const flat = (a: number, b: number) => (w ? Math.abs(w[a].x - w[b].x) / Math.max(1e-3, Math.hypot(w[a].x - w[b].x, w[a].z - w[b].z)) : 1);
      const front = Math.min(Math.min(1, shW / (bodyH * 0.22)), (flat(11, 12) + flat(23, 24)) / 2);
      const mid = (p[11].x + p[12].x) / 2;
      const center = !headIn ? 0.5 : 1 - Math.min(1, Math.abs(p[0].x - mid) / Math.max(0.01, Math.abs(p[11].x - p[12].x)));
      if (front < 0.75 || p[11].x < p[12].x) { why('정면이 아니에요'); continue; }
      // 팔이 몸에서 살짝 떨어졌는지 (손목이 엉덩이보다 바깥)
      const armsOut = Math.min(1, (Math.abs(p[15].x - p[16].x) * c.width) / Math.max(1, hipW * 1.6));
      sctx.drawImage(c, 0, 0, small.width, small.height);
      const sharp = Math.min(1, sharpness(sctx, small.width, small.height) / 40);
      const score = (headIn ? 0.25 : 0) + front * 0.35 + center * 0.2 + armsOut * 0.15 + sharp * 0.2 + Math.min(1, height / 0.8) * 0.1;
      picks.push({ image: c.toDataURL('image/jpeg', 0.92), score, t });
    }
    if (!picks.length) {
      const top = Object.entries(reasons).sort((a, b) => b[1] - a[1]).slice(0, 2).map((x) => x[0]);
      throw new Error(`쓸 수 있는 전신 장면을 못 찾았어요.\n${top.map((x) => `· ${x}`).join('\n') || ''}\n\n휴대폰을 허리 높이에 세워 두고, 2~3m 떨어져 머리부터 발끝까지 나오게 정면으로 서서 찍어 주세요.`);
    }
    // 점수 높은 순, 시간이 너무 붙은 장면은 하나만
    picks.sort((a, b) => b.score - a.score);
    const out: BodyPick[] = [];
    for (const p of picks) {
      if (out.some((o) => Math.abs(o.t - p.t) < dur / 8)) continue;
      out.push(p);
      if (out.length >= count) break;
    }
    return out;
  } finally {
    URL.revokeObjectURL(url);
    v.removeAttribute('src'); v.load();
  }
}
