/**
 * AI로 자연스럽게 입히기 (360° 실사 아바타)
 *
 * 1) realWear 로 사이즈(총장·소매·여유)에 맞는 3D 옷 형태를 먼저 입힘
 * 2) 그 모습을 앞·뒤(+ 토큰이 있으면 비스듬히 양쪽)에서 사진처럼 찍음
 * 3) 사진마다 무료 AI 가상 피팅(IDM-VTON 등, Hugging Face)이 옷을 실제처럼 다시 그림
 *    — 옷 사진이 반듯하게 펼쳐져 있지 않아도 학습된 모델이 주름·마감을 자연스럽게 만듦
 * 4) AI 가 그린 사진들을 3D 옷 점마다 보이는 방향에서 가져와 다시 칠함 → 돌려 봐도 자연스럽게
 */
import * as THREE from 'three';
import type { ClothItem, Profile } from './types';
import { dressRealAvatar, type RealAvatarLike } from './realWear';

const C0 = 0.28209479177387814;

export interface AiView { name: string; angle: number }
export interface AiWearResult { ply: ArrayBuffer; views: { name: string; person: string; ai: string }[]; notes: string[] }

interface Cam { cam: THREE.PerspectiveCamera; pos: THREE.Vector3 }

const W = 768, H = 1024;

function readPly(buf: ArrayBuffer) {
  const head = new TextDecoder().decode(new Uint8Array(buf, 0, Math.min(8192, buf.byteLength)));
  const end = head.indexOf('end_header\n') + 'end_header\n'.length;
  const off: Record<string, number> = {};
  let n = 0, k = 0;
  for (const l of head.slice(0, end).split('\n')) {
    const t = l.trim().split(/\s+/);
    if (t[0] === 'element' && t[1] === 'vertex') n = +t[2];
    if (t[0] === 'property') off[t[2]] = k++;
  }
  const base = new TextEncoder().encode(head.slice(0, end)).length;
  return { base, n, S: k, off, f32: new Float32Array(buf.slice(base, base + n * k * 4)) };
}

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

async function pixels(src: string): Promise<Uint8ClampedArray> {
  const img = await new Promise<HTMLImageElement>((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });
  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, W, H);
  // AI 결과가 다른 비율이면 가운데 맞춤으로 늘림 (보통 768x1024 그대로)
  ctx.drawImage(img, 0, 0, W, H);
  return ctx.getImageData(0, 0, W, H).data;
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
  const shots = await renderViews(base.ply, cams);
  const ai: string[] = [];
  for (let k = 0; k < views.length; k++) {
    say(`AI가 옷 입히는 중 (${views[k].name} ${k + 1}/${views.length})`);
    const one = await opts.tryOnFn(shots[k], views[k].name);
    ai.push(one);
    opts.onView?.(views[k].name, one, shots[k]);
  }
  say('AI 결과를 3D에 입히는 중');
  const P = readPly(base.ply);
  const { f32: F, n, S, off } = P;
  const X = off.x, Y = off.y, Z = off.z, NX = off.nx, D0 = off.f_dc_0, OP = off.opacity;
  // 보이는지 판정용 깊이 지도 (1/4 해상도)
  const ZW = W / 4, ZH = H / 4;
  const imgs = await Promise.all(ai.map(pixels));
  const shotPx = await Promise.all(shots.map(pixels));
  const v = new THREE.Vector3();
  const proj = cams.map((c) => {
    const m = new THREE.Matrix4().multiplyMatrices(c.cam.projectionMatrix, c.cam.matrixWorldInverse);
    const zb = new Float32Array(ZW * ZH).fill(Infinity);
    for (let i = 0; i < n; i++) {
      if (F[i * S + OP] < 0) continue; // 흐린 점 제외
      v.set(F[i * S + X], F[i * S + Y], F[i * S + Z]);
      const d = v.distanceTo(c.pos);
      v.applyMatrix4(m);
      const px = Math.floor(((v.x + 1) / 2) * ZW), py = Math.floor(((1 - v.y) / 2) * ZH);
      for (let oy = 0; oy <= 1; oy++) for (let ox = 0; ox <= 1; ox++) {
        const qx = px + ox, qy = py + oy;
        if (qx < 0 || qy < 0 || qx >= ZW || qy >= ZH) continue;
        if (d < zb[qy * ZW + qx]) zb[qy * ZW + qx] = d;
      }
    }
    return { m, zb };
  });
  let painted = 0;
  for (let i = base.genStart; i < n; i++) {
    const px3 = new THREE.Vector3(F[i * S + X], F[i * S + Y], F[i * S + Z]);
    const nrm = new THREE.Vector3(F[i * S + NX], F[i * S + NX + 1], F[i * S + NX + 2]);
    let r = 0, g = 0, b = 0, ws = 0;
    for (let k = 0; k < cams.length; k++) {
      const c = cams[k];
      const dir = c.pos.clone().sub(px3);
      const dist = dir.length();
      const cos = nrm.dot(dir.divideScalar(dist));
      if (cos <= 0.15) continue;
      v.copy(px3).applyMatrix4(proj[k].m);
      const fx = ((v.x + 1) / 2) * W, fy = ((1 - v.y) / 2) * H;
      if (fx < 1 || fy < 1 || fx >= W - 1 || fy >= H - 1) continue;
      const zx = Math.floor(fx / 4), zy = Math.floor(fy / 4);
      let zmin = Infinity;
      for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) {
        const qx = zx + ox, qy = zy + oy;
        if (qx >= 0 && qy >= 0 && qx < ZW && qy < ZH) zmin = Math.min(zmin, proj[k].zb[qy * ZW + qx]);
      }
      if (dist > zmin + 0.02) continue; // 가려짐
      const pi = (Math.floor(fy) * W + Math.floor(fx)) * 4;
      const im = imgs[k];
      const cr = im[pi], cg = im[pi + 1], cb = im[pi + 2];
      if (cr > 236 && cg > 236 && cb > 236) continue; // AI 결과에서 배경
      const sr = shotPx[k][pi], sg = shotPx[k][pi + 1], sb = shotPx[k][pi + 2];
      // 배경과 섞인 옷 가장자리(밝은 무채색)는 옷이 원래 밝은 색이 아니면 건너뜀 → 흰 줄 안 생김
      const lo = Math.min(cr, cg, cb), hi = Math.max(cr, cg, cb);
      if (lo > 185 && hi - lo < 30 && Math.min(sr, sg, sb) < 150) continue;
      // AI가 몸 밖으로 옷을 줄였거나 살을 드러낸 곳: 원래 찍은 사진과 너무 다르면서 살색이면 건너뜀
      const skin = cr - cb > 30 && cr > 110 && cr > cg;
      if (skin && Math.abs(cr - sr) + Math.abs(cg - sg) + Math.abs(cb - sb) > 90) continue;
      const w = cos * cos;
      r += cr * w; g += cg * w; b += cb * w; ws += w;
    }
    if (ws < 0.02) continue;
    const t = Math.min(1, ws * 2.5);
    for (let ch = 0; ch < 3; ch++) {
      const old = F[i * S + D0 + ch] * C0 + 0.5;
      const nw = [r, g, b][ch] / ws / 255;
      F[i * S + D0 + ch] = (old * (1 - t) + nw * t - 0.5) / C0;
    }
    painted++;
  }
  const out = new Uint8Array(base.ply.byteLength);
  out.set(new Uint8Array(base.ply, 0, P.base), 0);
  out.set(new Uint8Array(F.buffer), P.base);
  const notes = [...base.notes, `AI 결과로 옷 ${Math.round((painted / Math.max(1, n - base.genStart)) * 100)}% 칠함`];
  return { ply: out.buffer, views: views.map((vw, k) => ({ name: vw.name, person: shots[k], ai: ai[k] })), notes };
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
