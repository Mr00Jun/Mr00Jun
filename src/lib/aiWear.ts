/**
 * AI로 자연스럽게 입히기 (360° 실사 아바타)
 *
 * 1) realWear 로 사이즈(총장·소매·여유)에 맞는 3D 옷 형태를 먼저 입힘
 * 2) 원래 아바타(실제 체형)를 앞·비스듬히에서 사진처럼 찍음
 * 3) 사진마다 무료 AI 가상 피팅(FASHN 등, Hugging Face)이 체형은 그대로 두고 옷만 실제처럼 입힘
 * 4) 고른 사이즈의 여유만큼 옷을 몸 중심에서 부드럽게 넓힘 (몸은 줄이지 않음)
 * 3D 회전 보기는 계산으로 만든 옷(실제 체형 + 사이즈 여유)을 그대로 씀
 */
import * as THREE from 'three';
import type { ClothItem, Profile } from './types';
import { dressRealAvatar, type RealAvatarLike } from './realWear';

export interface AiView { name: string; angle: number }
export interface AiWearResult { ply: ArrayBuffer; views: { name: string; person: string; ai: string }[]; notes: string[] }

interface Cam { cam: THREE.PerspectiveCamera; pos: THREE.Vector3 }

const W = 768, H = 1024;

/** 몸 가운데·앞 방향에 맞춘 카메라 (머리부터 무릎 아래까지, 3:4) */
function makeCam(av: RealAvatarLike, angle: number): Cam {
  const Hm = av.heightM;
  const j = av.joints;
  const cx = j ? (j.shR[0] + j.shL[0]) / 2 : 0, cz = j ? (j.shR[2] + j.shL[2]) / 2 : 0;
  // 앞 방향 = 왼어깨-오른어깨 × 위
  let fx = 0, fz = 1;
  if (j) { const lx = j.shL[0] - j.shR[0], lz = j.shL[2] - j.shR[2], l = Math.hypot(lx, lz) || 1; fx = -lz / l; fz = lx / l; }
  const ca = Math.cos(angle), sa = Math.sin(angle);
  const dx = fx * ca + fz * sa, dz = -fx * sa + fz * ca; // y축 회전
  const y0 = 0.26 * Hm, y1 = 1.03 * Hm, fov = 28;
  const d = ((y1 - y0) / 2) / Math.tan((fov / 2) * Math.PI / 180);
  const cam = new THREE.PerspectiveCamera(fov, W / H, 0.05, 20);
  const target = new THREE.Vector3(cx, (y0 + y1) / 2, cz);
  const pos = new THREE.Vector3(cx + dx * d, (y0 + y1) / 2, cz + dz * d);
  cam.position.copy(pos);
  cam.lookAt(target);
  cam.updateMatrixWorld(true);
  cam.updateProjectionMatrix();
  return { cam, pos };
}

/** 아바타를 사진처럼 찍기 (흰 배경) */
async function renderViews(ply: ArrayBuffer, cams: Cam[]): Promise<string[]> {
  const { SparkRenderer, SplatMesh, SplatFileType } = await import('@sparkjsdev/spark');
  // 2배 크기로 찍고 줄여서 → 점 가장자리가 매끈하고 또렷한 사진 (AI가 원본 화질을 그대로 이어받음)
  const SS = 2;
  const canvas = document.createElement('canvas');
  canvas.width = W * SS; canvas.height = H * SS;
  canvas.style.cssText = 'position:fixed;left:-99999px;top:0;width:768px;height:1024px;pointer-events:none';
  document.body.appendChild(canvas);
  const small = document.createElement('canvas');
  small.width = W; small.height = H;
  const sctx = small.getContext('2d')!;
  sctx.imageSmoothingEnabled = true; sctx.imageSmoothingQuality = 'high';
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1);
  renderer.setSize(W * SS, H * SS, false);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xffffff);
  const spark = new SparkRenderer({ renderer });
  scene.add(spark);
  const mesh = new SplatMesh({ fileBytes: ply.slice(0), fileType: SplatFileType.PLY });
  await mesh.initialized;
  scene.add(mesh);
  const out: string[] = [];
  try {
    for (const c of cams) {
      for (let k = 0; k < 12; k++) { renderer.render(scene, c.cam); await new Promise((r) => setTimeout(r, 100)); }
      sctx.fillStyle = '#fff'; sctx.fillRect(0, 0, W, H);
      sctx.drawImage(canvas, 0, 0, W, H);
      out.push(small.toDataURL('image/jpeg', 0.94));
    }
  } finally {
    mesh.dispose?.();
    renderer.dispose();
    canvas.remove();
  }
  return out;
}

/**
 * 사이즈만큼 옷을 자연스럽게 키우기: AI는 옷을 몸에 딱 맞게 그리므로,
 * 고른 사이즈의 여유(옷 가슴둘레 - 몸)만큼 목 아래~밑단 줄을 몸 중심에서 부드럽게 넓힘 (팔도 같이 바깥으로)
 * 몸보다 작은 사이즈여도 몸을 줄이지는 않음
 */
async function sizeAdjust(src: string, c: Cam, av: RealAvatarLike, base: { chestCm: number; fit?: { garmentChestCm: number; topY: number; hemY: number } }): Promise<string> {
  const f = base.fit, j = av.joints;
  if (!f || !j || !base.chestCm) return src;
  const extra = f.garmentChestCm - (base.chestCm + 3) - 6; // AI 옷은 이미 6cm 정도 여유
  const sMax = 1 + Math.min(0.12, Math.max(0, extra) / (base.chestCm + 3) * 0.6);
  if (sMax < 1.005) return src;
  const img = await new Promise<HTMLImageElement>((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });
  const cw = img.width, ch = img.height;
  const cx3 = (j.shR[0] + j.shL[0]) / 2, cz3 = (j.shR[2] + j.shL[2]) / 2;
  const m = new THREE.Matrix4().multiplyMatrices(c.cam.projectionMatrix, c.cam.matrixWorldInverse);
  const proj = (y: number) => { const v = new THREE.Vector3(cx3, y, cz3).applyMatrix4(m); return { x: ((v.x + 1) / 2) * cw, y: ((1 - v.y) / 2) * ch }; };
  const pt = proj(f.topY), ph = proj(f.hemY);
  const span = Math.max(10, ph.y - pt.y);
  const smooth = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  const out = document.createElement('canvas'); out.width = cw; out.height = ch;
  const ctx = out.getContext('2d')!;
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, cw, ch);
  ctx.drawImage(img, 0, 0);
  for (let y = 0; y < ch; y++) {
    const k = smooth(pt.y - 0.05 * span, pt.y + 0.3 * span, y) * (1 - smooth(ph.y, ph.y + 0.15 * span, y));
    const s = 1 + (sMax - 1) * k;
    if (s < 1.001) continue;
    const t = Math.min(1, Math.max(0, (y - pt.y) / span));
    const cx = pt.x + (ph.x - pt.x) * t;
    // 목적지 줄 전체 = 원본에서 cx 기준 1/s 로 줄인 구간
    ctx.drawImage(img, cx - cx / s, y, cw / s, 1, 0, y, cw, 1);
  }
  return out.toDataURL('image/jpeg', 0.93);
}

export async function aiDressRealAvatar(
  av: RealAvatarLike, item: ClothItem, profile: Profile,
  opts: {
    /** AI 피팅 (사람 사진 dataURL → 결과 dataURL). 기본: Hugging Face 무료 서버 */
    tryOnFn: (person: string, view: string) => Promise<string>;
    views?: AiView[];
    onStatus?: (s: string) => void;
    /** 사진 한 장이 끝날 때마다 바로 보여 주기 (자라처럼 실사 사진부터) */
    onView?: (name: string, ai: string, person: string) => void;
  },
): Promise<AiWearResult> {
  const say = opts.onStatus ?? (() => {});
  say('사이즈에 맞게 옷 모양 만드는 중');
  const base = await dressRealAvatar(av, [item], profile);
  const views = opts.views ?? [{ name: '앞', angle: 0 }, { name: '뒤', angle: Math.PI }];
  const cams = views.map((v) => makeCam(av, v.angle));
  say('아바타 사진 찍는 중');
  // AI 에는 옷 입히기 전 원래 아바타(실제 체형이 드러나는 모습)를 보냄
  //  → 3D 옷 껍데기를 입힌 사진을 주면 AI가 그 안의 몸을 짐작하느라 체형·팔 위치가 바뀜
  const people = await renderViews(av.ply, cams);
  const ai: string[] = [];
  for (let k = 0; k < views.length; k++) {
    say(`AI가 옷 입히는 중 (${views[k].name} ${k + 1}/${views.length})`);
    const one = await sizeAdjust(await opts.tryOnFn(people[k], views[k].name), cams[k], av, base);
    ai.push(one);
    opts.onView?.(views[k].name, one, people[k]);
  }
  // AI 실사 결과는 사진으로 보여 줌. 방향마다 AI 옷 길이·띠 위치가 조금씩 달라 3D 점에 칠하면 얼룩지므로,
  // 3D 회전 보기는 계산으로 만든 옷(실제 체형 + 사이즈 여유)을 그대로 씀
  return { ply: base.ply, views: views.map((vw, k) => ({ name: vw.name, person: people[k], ai: ai[k] })), notes: [...base.notes, `AI 실사 사진 ${ai.length}장`] };
}

async function loadImg(src: string) {
  return new Promise<HTMLImageElement>((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });
}
/** 배경 지운 옷 PNG → 흰 바탕 JPEG (투명 부분을 검게 읽는 서버가 있음) */
async function onWhite(src: string): Promise<Blob> {
  const img = await loadImg(src);
  const pad = Math.round(Math.max(img.width, img.height) * 0.06);
  const c = document.createElement('canvas');
  c.width = img.width + pad * 2; c.height = img.height + pad * 2;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, c.width, c.height);
  ctx.drawImage(img, pad, pad);
  return new Promise((res) => c.toBlob((b) => res(b!), 'image/jpeg', 0.95));
}
/** 원본 쇼핑몰 사진에서 옷 부분만 넉넉히 잘라냄 (캡처 화면의 글자·버튼 제외) → '모델 착용 사진'으로 */
async function sourceCrop(item: ClothItem): Promise<Blob | undefined> {
  if (!item.source || !item.box) return undefined;
  const img = await loadImg(item.source);
  const [l, t, bw, bh] = item.box;
  // box: 분석용 축소본 안에서 옷 PNG 의 왼쪽·위 + 축소본 폭·높이 → 원본 배율로
  const sx = img.width / bw, sy = img.height / bh;
  const cut = await loadImg(item.image);
  const x0 = l * sx, y0 = t * sy, w0 = cut.width * sx, h0 = cut.height * sy;
  const m = 0.1;
  const X0 = Math.max(0, x0 - w0 * m), Y0 = Math.max(0, y0 - h0 * m);
  const X1 = Math.min(img.width, x0 + w0 * (1 + m)), Y1 = Math.min(img.height, y0 + h0 * (1 + 2 * m));
  if (X1 - X0 < 64 || Y1 - Y0 < 64) return undefined;
  const c = document.createElement('canvas');
  c.width = Math.round(X1 - X0); c.height = Math.round(Y1 - Y0);
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, c.width, c.height);
  ctx.drawImage(img, X0, Y0, X1 - X0, Y1 - Y0, 0, 0, c.width, c.height);
  return new Promise((res) => c.toBlob((b) => res(b ?? undefined), 'image/jpeg', 0.95));
}

/** Hugging Face 무료 AI 피팅으로 한 장 (설정의 토큰 사용) */
export async function hfTryOnView(person: string, garment: ClothItem, hfToken: string | undefined, onStatus?: (s: string) => void): Promise<string> {
  const { tryOnHF } = await import('./tryonHF');
  const toBlob = async (d: string) => (await fetch(d)).blob();
  const model = await sourceCrop(garment).catch(() => undefined);
  return tryOnHF(await toBlob(person), { cut: await onWhite(garment.image), model }, 'tops', { token: hfToken, onStatus });
}
