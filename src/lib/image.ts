// 사진 처리 유틸: 로드/크롭, 피부톤 추출, 옷 배경 제거, 3D 머리 텍스처 합성

export function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

export function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result as string);
    r.onerror = reject;
    r.readAsDataURL(file);
  });
}

function makeCanvas(w: number, h: number) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  return { c, ctx };
}

/** 긴 변이 maxSide 이하가 되도록 줄여서 JPEG/PNG dataURL 반환 */
export async function downscale(src: string, maxSide = 1280, type = 'image/jpeg'): Promise<string> {
  const img = await loadImage(src);
  const s = Math.min(1, maxSide / Math.max(img.width, img.height));
  const { c, ctx } = makeCanvas(Math.round(img.width * s), Math.round(img.height * s));
  ctx.drawImage(img, 0, 0, c.width, c.height);
  return c.toDataURL(type, 0.9);
}

/** 좌우 반전 */
export async function flipHorizontal(src: string): Promise<string> {
  const img = await loadImage(src);
  const { c, ctx } = makeCanvas(img.width, img.height);
  ctx.translate(img.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(img, 0, 0);
  return c.toDataURL('image/jpeg', 0.9);
}

/**
 * 촬영 가이드(타원) 영역에 맞춰 얼굴 부분만 정사각형으로 잘라냄.
 * 가이드는 화면 중앙, 짧은 변의 FACE_GUIDE 비율 크기.
 */
export const FACE_GUIDE = { w: 0.62, h: 0.8 }; // 짧은 변 대비 비율
export function cropFaceRegion(source: CanvasImageSource, sw: number, sh: number): string {
  const short = Math.min(sw, sh);
  const gw = short * FACE_GUIDE.w;
  const gh = short * FACE_GUIDE.h;
  const size = Math.max(gw, gh) * 1.08;
  const sx = (sw - size) / 2;
  const sy = (sh - size) / 2;
  const { c, ctx } = makeCanvas(512, 512);
  ctx.drawImage(source, sx, sy, size, size, 0, 0, 512, 512);
  return c.toDataURL('image/jpeg', 0.9);
}

const hex = (n: number) => Math.round(Math.max(0, Math.min(255, n))).toString(16).padStart(2, '0');
export const rgbToHex = (r: number, g: number, b: number) => `#${hex(r)}${hex(g)}${hex(b)}`;
export function hexToRgb(h: string): [number, number, number] {
  const v = parseInt(h.slice(1), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}

/** 일반적인 RGB 피부색 판별 규칙 (Kovac et al.) */
function isSkin(r: number, g: number, b: number) {
  return (
    r > 95 && g > 40 && b > 20 &&
    Math.max(r, g, b) - Math.min(r, g, b) > 15 &&
    Math.abs(r - g) > 15 && r > g && r > b
  );
}

/**
 * 얼굴 정면 사진(크롭된 512x512)에서 양 볼 + 이마 영역을 샘플링해 피부톤 추출.
 * 조명 영향을 줄이기 위해 밝기 기준 중앙값을 사용.
 */
export async function extractSkinTone(
  faceSrc: string,
  extra: string[] = [],
  landmarkPoints?: [number, number][], // 얼굴 랜드마크(볼/이마) 좌표가 있으면 그 주변만 정확히 샘플
): Promise<string | null> {
  const samples: [number, number, number][] = [];
  const collect = async (src: string, regions: [number, number, number, number][]) => {
    const img = await loadImage(src);
    const { c, ctx } = makeCanvas(256, Math.round((256 * img.height) / img.width));
    ctx.drawImage(img, 0, 0, c.width, c.height);
    const d = ctx.getImageData(0, 0, c.width, c.height).data;
    for (const [x0, y0, x1, y1] of regions) {
      for (let y = Math.floor(y0 * c.height); y < y1 * c.height; y += 2) {
        for (let x = Math.floor(x0 * c.width); x < x1 * c.width; x += 2) {
          const i = (y * c.width + x) * 4;
          const r = d[i], g = d[i + 1], b = d[i + 2];
          if (isSkin(r, g, b)) samples.push([r, g, b]);
        }
      }
    }
  };
  // 랜드마크가 있으면 그 주변, 없으면 크롭된 얼굴 기준 고정 위치(왼볼, 오른볼, 이마)
  if (landmarkPoints?.length) {
    await collect(faceSrc, landmarkPoints.map(([x, y]) => [x - 0.035, y - 0.035, x + 0.035, y + 0.035]));
  } else await collect(faceSrc, [
    [0.28, 0.52, 0.4, 0.66],
    [0.6, 0.52, 0.72, 0.66],
    [0.42, 0.28, 0.58, 0.36],
  ]);
  // 몸 사진이 있으면 가운데 넓은 영역에서 보조 샘플
  for (const s of extra) await collect(s, [[0.3, 0.2, 0.7, 0.7]]);

  if (samples.length < 30) return null;
  samples.sort((a, b) => a[0] + a[1] + a[2] - (b[0] + b[1] + b[2]));
  // 너무 어둡거나(그림자) 밝은(하이라이트) 부분 제외: 25~75% 구간 평균
  const lo = Math.floor(samples.length * 0.25);
  const hi = Math.ceil(samples.length * 0.75);
  let r = 0, g = 0, b = 0;
  for (let i = lo; i < hi; i++) { r += samples[i][0]; g += samples[i][1]; b += samples[i][2]; }
  const n = hi - lo;
  return rgbToHex(r / n, g / n, b / n);
}

/**
 * 옷 사진 배경 제거: 테두리에서 시작하는 flood fill 로
 * 테두리 색과 비슷한 연결된 픽셀을 투명하게 만듦. (단색 배경에서 잘 동작)
 */
export async function removeBackground(src: string, tolerance = 40): Promise<string> {
  const img = await loadImage(src);
  const s = Math.min(1, 800 / Math.max(img.width, img.height));
  const w = Math.round(img.width * s), h = Math.round(img.height * s);
  const { c, ctx } = makeCanvas(w, h);
  ctx.drawImage(img, 0, 0, w, h);
  const data = ctx.getImageData(0, 0, w, h);
  const d = data.data;

  const visited = new Uint8Array(w * h);
  const stack: number[] = [];
  const tol2 = tolerance * tolerance * 3;
  // 각 테두리 픽셀을 시드로, 시드 색과의 거리 기준으로 확장
  const seedColor = new Int32Array(w * h * 3);
  const pushSeed = (x: number, y: number) => {
    const p = y * w + x;
    if (visited[p]) return;
    visited[p] = 1;
    seedColor[p * 3] = d[p * 4]; seedColor[p * 3 + 1] = d[p * 4 + 1]; seedColor[p * 3 + 2] = d[p * 4 + 2];
    stack.push(p);
  };
  for (let x = 0; x < w; x++) { pushSeed(x, 0); pushSeed(x, h - 1); }
  for (let y = 0; y < h; y++) { pushSeed(0, y); pushSeed(w - 1, y); }

  while (stack.length) {
    const p = stack.pop()!;
    const sr = seedColor[p * 3], sg = seedColor[p * 3 + 1], sb = seedColor[p * 3 + 2];
    d[p * 4 + 3] = 0;
    const x = p % w, y = (p / w) | 0;
    const nb = [x > 0 ? p - 1 : -1, x < w - 1 ? p + 1 : -1, y > 0 ? p - w : -1, y < h - 1 ? p + w : -1];
    for (const q of nb) {
      if (q < 0 || visited[q]) continue;
      const dr = d[q * 4] - sr, dg = d[q * 4 + 1] - sg, db = d[q * 4 + 2] - sb;
      if (dr * dr + dg * dg + db * db <= tol2) {
        visited[q] = 1;
        // 시드 색을 천천히 갱신해서 그라데이션 배경에도 대응
        seedColor[q * 3] = (sr * 3 + d[q * 4]) >> 2;
        seedColor[q * 3 + 1] = (sg * 3 + d[q * 4 + 1]) >> 2;
        seedColor[q * 3 + 2] = (sb * 3 + d[q * 4 + 2]) >> 2;
        stack.push(q);
      }
    }
  }
  // 가장자리 부드럽게: 투명 픽셀과 맞닿은 불투명 픽셀은 반투명
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const p = y * w + x;
      if (d[p * 4 + 3] === 0) continue;
      const t = (d[(p - 1) * 4 + 3] === 0 ? 1 : 0) + (d[(p + 1) * 4 + 3] === 0 ? 1 : 0) +
        (d[(p - w) * 4 + 3] === 0 ? 1 : 0) + (d[(p + w) * 4 + 3] === 0 ? 1 : 0);
      if (t) d[p * 4 + 3] = 255 - t * 50;
    }
  }
  ctx.putImageData(data, 0, 0);
  return c.toDataURL('image/png');
}

/**
 * 정면/옆/뒤 사진을 구(sphere) UV 에 맞춰 1024x512 텍스처로 합성.
 * three.js SphereGeometry 기준: u=0.25 정면(+z), u=0.5 +x 측면, u=0.75 뒤, u=0/1 -x 측면
 * 측면 사진은 "코가 화면 왼쪽을 향하는" 왼쪽 옆모습 기준이며, 반대쪽은 좌우 반전해서 사용.
 */
export async function composeHeadTexture(
  photos: { front?: string; side?: string; back?: string },
  skinTone: string,
  hairPoint?: [number, number], // 정면 사진에서 머리카락이 있는 위치(이마 위)를 알면 지정
): Promise<HTMLCanvasElement> {
  const W = 1024, H = 512;
  const { c, ctx } = makeCanvas(W, H);
  ctx.fillStyle = skinTone;
  ctx.fillRect(0, 0, W, H);

  // 정면 사진 정수리 쪽에서 머리카락 색을 추정해 두피/뒷머리를 칠함 (뒷모습 사진이 없을 때 대머리 방지)
  const hair = photos.front ? await sampleHairColor(photos.front, hairPoint) : null;
  if (hair) {
    ctx.save();
    ctx.filter = 'blur(18px)';
    ctx.fillStyle = hair;
    ctx.fillRect(-40, -40, W + 80, H * 0.3 + 40); // 정수리
    ctx.beginPath(); // 뒷머리 (u=0.75 중심)
    ctx.ellipse(W * 0.75, H * 0.3, W * 0.2, H * 0.42, 0, 0, Math.PI * 2);
    ctx.fill();
    for (const cx of [W * 0.5, 0, W]) { // 옆머리 (귀 윗부분)
      ctx.beginPath();
      ctx.ellipse(cx + (cx === W * 0.5 ? W * 0.06 : cx === 0 ? -W * 0.06 : -W * 0.06), H * 0.28, W * 0.09, H * 0.2, 0, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  /** 크롭 사진(가이드 타원이 가운데)을 cx 위치에 너비 pw 로 붙이고 타원 바깥은 페이드 */
  const place = async (src: string, cx: number, pw: number, mirror: boolean, cy = H * 0.5) => {
    const img = await loadImage(src);
    const ph = pw * (img.height / img.width) * 0.9;
    const tmp = makeCanvas(Math.round(pw), Math.round(ph));
    if (mirror) { tmp.ctx.translate(pw, 0); tmp.ctx.scale(-1, 1); }
    tmp.ctx.drawImage(img, 0, 0, pw, ph);
    tmp.ctx.setTransform(1, 0, 0, 1, 0, 0);
    // 가이드 타원(크롭의 약 57% x 74%)에 맞춘 페더 마스크
    const rx = pw * 0.29, ry = ph * 0.38;
    tmp.ctx.globalCompositeOperation = 'destination-in';
    const g = tmp.ctx.createRadialGradient(pw / 2, ph / 2, 0, pw / 2, ph / 2, rx);
    g.addColorStop(0, 'rgba(0,0,0,1)');
    g.addColorStop(0.78, 'rgba(0,0,0,1)');
    g.addColorStop(1, 'rgba(0,0,0,0)');
    tmp.ctx.save();
    tmp.ctx.translate(0, ph / 2 - (ph / 2) * (ry / rx));
    tmp.ctx.scale(1, ry / rx);
    tmp.ctx.fillStyle = g;
    tmp.ctx.fillRect(0, 0, pw, ph * (rx / ry));
    tmp.ctx.restore();
    // u=0/1 경계 래핑 대응
    for (const off of [-W, 0, W]) ctx.drawImage(tmp.c, cx - pw / 2 + off, cy - ph / 2);
  };

  // 얼굴 폭이 머리 둘레의 약 1/3 이 되도록 (0.33W / 0.58)
  const pw = W * 0.56;
  if (photos.back) await place(photos.back, W * 0.75, pw * 1.15, false, H * 0.48);
  if (photos.side) {
    await place(photos.side, W * 0.5, pw, false, H * 0.52);
    await place(photos.side, 0, pw, true, H * 0.52);
  }
  if (photos.front) await place(photos.front, W * 0.25, pw, false, H * 0.55);
  return c;
}

/** 크롭된 얼굴 정면 사진의 이마 위(가이드 타원 상단 안쪽)에서 머리카락 색 추정 */
export async function sampleHairColor(faceSrc: string, at?: [number, number]): Promise<string | null> {
  const img = await loadImage(faceSrc);
  const { c, ctx } = makeCanvas(128, 128);
  ctx.drawImage(img, 0, 0, 128, 128);
  const d = ctx.getImageData(0, 0, 128, 128).data;
  const px: [number, number, number][] = [];
  const [hx, hy] = at ?? [0.5, 0.185];
  for (let y = Math.max(0, Math.round(128 * (hy - 0.035))); y < Math.min(128, 128 * (hy + 0.035)); y++) {
    for (let x = Math.max(0, Math.round(128 * (hx - 0.1))); x < Math.min(128, 128 * (hx + 0.1)); x++) {
      const i = (y * 128 + x) * 4;
      if (!isSkin(d[i], d[i + 1], d[i + 2])) px.push([d[i], d[i + 1], d[i + 2]]);
    }
  }
  void c;
  if (px.length < 40) return null; // 대부분 피부면 (민머리/이마 노출) 추정 안 함
  px.sort((a, b) => a[0] + a[1] + a[2] - (b[0] + b[1] + b[2]));
  const mid = px.slice(Math.floor(px.length * 0.2), Math.ceil(px.length * 0.7));
  const avg = mid.reduce((s, p) => [s[0] + p[0], s[1] + p[1], s[2] + p[2]], [0, 0, 0]);
  return rgbToHex(avg[0] / mid.length, avg[1] / mid.length, avg[2] / mid.length);
}

/**
 * 사진 조명 제거(디라이팅): 큰 범위의 밝기 변화(그림자·조명 방향)는 평평하게, 작은 디테일(눈썹·잡티·주름)은 유지.
 * 밝기를 크게 흐린 값으로 나눠 '조명'만 걷어냄. 3D 장면의 조명이 다시 입체감을 줌.
 */
export function delightPixels(data: Uint8ClampedArray, w: number, h: number, strength = 0.85): Uint8ClampedArray {
  const lum = document.createElement('canvas');
  lum.width = w; lum.height = h;
  const lctx = lum.getContext('2d', { willReadFrequently: true })!;
  const li = lctx.createImageData(w, h);
  let sum = 0, cnt = 0;
  for (let i = 0; i < w * h; i++) {
    const l = data[i * 4] * 0.299 + data[i * 4 + 1] * 0.587 + data[i * 4 + 2] * 0.114;
    li.data[i * 4] = li.data[i * 4 + 1] = li.data[i * 4 + 2] = l; li.data[i * 4 + 3] = 255;
    if (l > 25 && l < 240) { sum += l; cnt++; }
  }
  lctx.putImageData(li, 0, 0);
  const blur = document.createElement('canvas');
  blur.width = w; blur.height = h;
  const bctx = blur.getContext('2d', { willReadFrequently: true })!;
  bctx.filter = `blur(${Math.max(4, Math.round(Math.max(w, h) * 0.035))}px)`;
  bctx.drawImage(lum, 0, 0);
  const lb = bctx.getImageData(0, 0, w, h).data;
  const mean = cnt ? sum / cnt : 128;
  const out = new Uint8ClampedArray(data.length);
  for (let i = 0; i < w * h; i++) {
    // 머리카락·눈썹·눈처럼 원래 어두운 곳은 그대로 (밝히면 회색으로 바래 보임) — 피부의 그림자만 걷어냄
    const L = lb[i * 4], dark = Math.min(1, Math.max(0, (L - 45) / 70));
    const g0 = Math.min(1.6, Math.max(0.7, Math.pow(mean / Math.max(8, L), strength)));
    const g = 1 + (g0 - 1) * dark;
    out[i * 4] = data[i * 4] * g; out[i * 4 + 1] = data[i * 4 + 1] * g; out[i * 4 + 2] = data[i * 4 + 2] * g; out[i * 4 + 3] = data[i * 4 + 3];
  }
  return out;
}
