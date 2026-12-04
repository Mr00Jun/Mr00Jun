/**
 * 옷장 옷 → 내 3D 아바타에 바로 입히기 (서버 없이 휴대폰에서)
 *
 * 쇼핑몰 사진 속 모델의 관절(어깨·팔꿈치·손목·골반·무릎·발목)을 찾아,
 * 내 아바타의 같은 관절 위치로 옷 그림을 늘이고 옮긴다 (팔 소매는 팔을 따라, 바지는 다리를 따라).
 * 결과는 '아바타 정면에서 본 좌표' 그림 한 장 → 몸 앞에 입히고, 뒤에는 같은 원단 색.
 */
import * as THREE from 'three';
import type { WornGarment } from '../avatar/annyAvatar';
import type { ClothCategory, ClothItem } from './types';
import { loadImage } from './image';
import { getPoseLandmarker } from './pose';
import { analyzeGarment } from './garment';

export function wearKind(c: ClothCategory): WornGarment['kind'] | null {
  return c === 'top' || c === 'outer' ? 'top' : c === 'bottom' ? 'bottom' : c === 'dress' || c === 'set' ? 'dress' : null;
}

/** 아바타 관절 (미터, 정면에서 본 x 오른쪽 + / y 위 +) */
export interface BodyFrame { joints: Record<string, THREE.Vector3>; H: number; bmi: number }

type P2 = [number, number];
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const lerp2 = (a: P2, b: P2, t: number): P2 => [lerp(a[0], b[0], t), lerp(a[1], b[1], t)];

/** 원본 사진의 관절 (원본 축소본 픽셀). 못 찾으면 null */
async function photoJoints(src: HTMLImageElement, W: number, H: number) {
  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  c.getContext('2d')!.drawImage(src, 0, 0, W, H);
  const pl = await getPoseLandmarker('IMAGE');
  const r = pl.detect(c);
  const lm = r.landmarks?.[0];
  (r as unknown as { close?: () => void }).close?.();
  if (!lm) return null;
  const p = (i: number): P2 => [lm[i].x * W, lm[i].y * H];
  // 화면 기준 왼쪽/오른쪽으로 정리 (사람의 왼쪽/오른쪽 대신 → 아바타와 같은 기준)
  const side = (a: number, b: number) => (lm[a].x < lm[b].x ? [p(a), p(b)] : [p(b), p(a)]) as [P2, P2];
  const [shL, shR] = side(11, 12), [elL, elR] = side(13, 14), [wrL, wrR] = side(15, 16);
  const [hpL, hpR] = side(23, 24), [knL, knR] = side(25, 26), [anL, anR] = side(27, 28);
  if (shR[0] - shL[0] < W * 0.05) return null; // 옆모습 등
  // 잘못 찾은 관절(얼굴 잘린 사진에서 엉뚱한 곳)을 쓰면 옷이 반쪽만/한쪽 다리만 입혀짐 → 확실할 때만 사용
  const vis = [11, 12, 23, 24, 25, 26, 27, 28].every((i) => (lm[i].visibility ?? 1) > 0.6);
  const my = (a: P2, b: P2) => (a[1] + b[1]) / 2;
  const ordered = my(shL, shR) < my(hpL, hpR) && my(hpL, hpR) < my(knL, knR) && my(knL, knR) < my(anL, anR);
  const ratio = (shR[0] - shL[0]) / Math.max(1, hpR[0] - hpL[0]);
  if (!vis || !ordered || ratio < 0.9 || ratio > 3) return null;
  return { shL, shR, elL, elR, wrL, wrR, hpL, hpR, knL, knR, anL, anR };
}

function bodyJoints(f: BodyFrame) {
  const J = f.joints;
  const g = (n: string): P2 => [J[n].x, J[n].y];
  const side = (a: string, b: string) => (J[a].x < J[b].x ? [g(a), g(b)] : [g(b), g(a)]) as [P2, P2];
  const [shL, shR] = side('l-shoulder', 'r-shoulder'), [elL, elR] = side('l-elbow', 'r-elbow'), [wrL, wrR] = side('l-hand', 'r-hand');
  const [hpL, hpR] = side('l-upper-leg', 'r-upper-leg'), [knL, knR] = side('l-knee', 'r-knee'), [anL, anR] = side('l-ankle', 'r-ankle');
  return { shL, shR, elL, elR, wrL, wrR, hpL, hpR, knL, knR, anL, anR };
}

/** 폴리라인 위 가장 가까운 점: [매개변수 t(0~구간수), 수직 거리(부호), 거리] */
function nearestOnPolyline(pts: P2[], q: P2) {
  let best = { t: 0, d: 0, dist: Infinity };
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i], b = pts[i + 1];
    const vx = b[0] - a[0], vy = b[1] - a[1], L2 = vx * vx + vy * vy || 1e-9;
    const t = Math.max(0, Math.min(1, ((q[0] - a[0]) * vx + (q[1] - a[1]) * vy) / L2));
    const px = a[0] + vx * t, py = a[1] + vy * t;
    const dist = Math.hypot(q[0] - px, q[1] - py);
    if (dist < best.dist) {
      const L = Math.sqrt(L2);
      best = { t: i + t, d: ((q[0] - a[0]) * -vy + (q[1] - a[1]) * vx) / L, dist };
    }
  }
  return best;
}
const pointOnPolyline = (pts: P2[], t: number, d: number): P2 => {
  const i = Math.min(pts.length - 2, Math.max(0, Math.floor(t))), f = t - i;
  const a = pts[i], b = pts[i + 1];
  const vx = b[0] - a[0], vy = b[1] - a[1], L = Math.hypot(vx, vy) || 1e-9;
  return [a[0] + vx * f + (-vy / L) * d, a[1] + vy * f + (vx / L) * d];
};
const polyLen = (pts: P2[]) => pts.slice(1).reduce((s, p, i) => s + Math.hypot(p[0] - pts[i][0], p[1] - pts[i][1]), 0);

const cache = new Map<string, Promise<WornGarment>>();

export function loadWornGarment(item: ClothItem, body: BodyFrame): Promise<WornGarment> {
  const kind = wearKind(item.category);
  if (!kind) return Promise.reject(new Error('신발·액세서리는 아직 입힐 수 없어요'));
  const key = `${item.id}:${body.H.toFixed(3)}:${body.bmi.toFixed(1)}:${body.joints['l-shoulder'].x.toFixed(3)}`;
  if (!cache.has(key)) {
    const p = build(item, kind, body);
    p.catch(() => cache.delete(key));
    cache.set(key, p);
  }
  return cache.get(key)!;
}

async function build(item: ClothItem, kind: WornGarment['kind'], body: BodyFrame): Promise<WornGarment> {
  // 옷 그림과 원본 속 위치(box)가 반드시 짝이 맞아야 함 → 원본이 있으면 원본에서 다시 찾아 같은 종류 조각을 씀
  // (예전에 저장했거나 종류를 바꿔 저장한 옷은 그림과 위치가 어긋나 엉뚱한 곳에 입혀졌음)
  let image = item.image;
  let box = item.box;
  if (item.source && !box) {
    try {
      const r = await analyzeGarment(item.source);
      const want = kind === 'bottom' ? 'bottom' : 'top';
      const same = r.pieces.find((x) => x.kind === want) ?? r.pieces.find((x) => x.kind === 'dress' && kind !== 'bottom');
      if (same) { image = same.image; box = same.box; }
    } catch { /* 그림만으로 입힘 */ }
  }
  const piece = await loadImage(image);
  const pw = piece.naturalWidth || piece.width, ph = piece.naturalHeight || piece.height;
  // 저장된 box 가 이 그림 크기와 안 맞으면 버림
  if (box && (box[0] < -4 || box[1] < -4 || box[0] + pw > box[2] + 8 || box[1] + ph > box[3] + 8)) box = undefined;
  const pc = document.createElement('canvas');
  pc.width = pw; pc.height = ph;
  const pctx = pc.getContext('2d', { willReadFrequently: true })!;
  pctx.drawImage(piece, 0, 0);
  const pix = pctx.getImageData(0, 0, pw, ph).data;
  // 뒷면용: 같은 원단 색, 무늬·글씨 없이
  const bc = document.createElement('canvas');
  bc.width = pw; bc.height = ph;
  const bctx = bc.getContext('2d', { willReadFrequently: true })!;
  bctx.filter = `blur(${Math.round(Math.max(pw, ph) * 0.04)}px)`;
  for (let k = 0; k < 3; k++) bctx.drawImage(pc, 0, 0);
  bctx.filter = 'none';
  bctx.globalCompositeOperation = 'destination-in';
  bctx.drawImage(pc, 0, 0);
  const bpix = bctx.getImageData(0, 0, pw, ph).data;

  // 원본 사진에서 모델 관절 찾기
  let pj: Awaited<ReturnType<typeof photoJoints>> = null;
  if (item.source && box) {
    try {
      const src = await loadImage(item.source);
      pj = await photoJoints(src, box[2], box[3]);
    } catch { pj = null; }
  }
  // 하의: 두 다리가 갈라지는 줄(가랑이)의 바깥 폭 → 그 위쪽은 이 폭 안만 사용 (재킷 소매·셔츠 소매 끝·손 제거)
  let legSpan: [number, number, number] | null = null; // [왼, 오, 가랑이 줄]
  if (kind === 'bottom') {
    for (let y = ph - 1; y >= 0 && !legSpan; y--) {
      let a = -1, b = -1, segs = 0, on = false;
      for (let x = 0; x < pw; x++) {
        const v = pix[(y * pw + x) * 4 + 3] > 128;
        if (v) { if (a < 0) a = x; b = x; if (!on) segs++; }
        on = v;
      }
      if (segs < 2 && a >= 0 && y < ph * 0.6) {
        // 바로 아래 줄(두 갈래)의 바깥 폭
        let a2 = -1, b2 = -1;
        const yy = Math.min(ph - 1, y + 2);
        for (let x = 0; x < pw; x++) if (pix[(yy * pw + x) * 4 + 3] > 128) { if (a2 < 0) a2 = x; b2 = x; }
        if (a2 >= 0) legSpan = [a2 - pw * 0.03, b2 + pw * 0.03, y];
      }
    }
  }
  const B = bodyJoints(body);
  const H = body.H;
  // 결과 그림 = 아바타 정면 좌표 (x: -0.5H~0.5H, y: H~0)
  const OUT = 640;
  const rect: [number, number, number, number] = [-0.5 * H, H, H, H];
  const out = new ImageData(OUT, OUT), outB = new ImageData(OUT, OUT);
  const m2px = OUT / H;
  const fat = Math.pow(Math.min(1.6, Math.max(1, body.bmi / 21)), 0.9); // 통통할수록 옷이 옆으로 넓게

  const sample = (u: number, v: number, o: number) => {
    // u,v: 원본 축소본 픽셀 → 옷 PNG 픽셀
    const x = Math.round(u - (box ? box[0] : 0)), y = Math.round(v - (box ? box[1] : 0));
    if (x < 0 || y < 0 || x >= pw || y >= ph) return;
    const i = (y * pw + x) * 4;
    if (pix[i + 3] < 150) return; // 반투명 가장자리 = 배경(흰 벽) 색이 섞여 하얗게 보임 → 버림
    if (legSpan && y <= legSpan[2] && (x < legSpan[0] || x > legSpan[1])) return;
    for (let k = 0; k < 4; k++) { out.data[o + k] = pix[i + k]; outB.data[o + k] = bpix[i + k]; }
  };

  if (pj && box) {
    const mid = (a: P2, b: P2): P2 => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    // 세로: 어깨·골반·무릎·발목 높이를 서로 맞춤 (아바타 y 위+, 사진 v 아래+)
    const shoulderLift = 0.012 * H; // 사진 어깨점은 관절보다 살짝 위(어깨 윗면)
    const keysA = [mid(B.shL, B.shR)[1] + shoulderLift, mid(B.hpL, B.hpR)[1], mid(B.knL, B.knR)[1], mid(B.anL, B.anR)[1]];
    const keysP = [mid(pj.shL, pj.shR)[1], mid(pj.hpL, pj.hpR)[1], mid(pj.knL, pj.knR)[1], mid(pj.anL, pj.anR)[1]];
    const vOf = (y: number) => {
      for (let i = 0; i < 3; i++) {
        const a0 = keysA[i], a1 = keysA[i + 1];
        if (y >= a1 || i === 2) {
          const t = (y - a0) / (a1 - a0 || -1e-6);
          return keysP[i] + (keysP[i + 1] - keysP[i]) * t;
        }
      }
      return keysP[0];
    };
    const shW = (B.shR[0] - B.shL[0]) / (pj.shR[0] - pj.shL[0]); // m / px
    const hpW = (B.hpR[0] - B.hpL[0]) / (pj.hpR[0] - pj.hpL[0]);
    const vScale = (keysA[0] - keysA[1]) / (keysP[1] - keysP[0]);
    const sTorso = (y: number) => {
      const t = Math.max(0, Math.min(1, (keysA[0] - y) / (keysA[0] - keysA[1])));
      return lerp(shW, Math.min(hpW, shW * 1.4), t) * fat;
    };
    const armsA = [[B.shL, B.elL, B.wrL], [B.shR, B.elR, B.wrR]];
    const armsP = [[pj.shL, pj.elL, pj.wrL], [pj.shR, pj.elR, pj.wrR]];
    const armRatio = armsA.map((a, i) => polyLen(a) / Math.max(1, polyLen(armsP[i])));
    const legsA = [[B.hpL, B.knL, B.anL], [B.hpR, B.knR, B.anR]];
    const legsP = [[pj.hpL, pj.knL, pj.anL], [pj.hpR, pj.knR, pj.anR]];
    const armR = 0.06 * H;
    for (let oy = 0; oy < OUT; oy++) {
      const y = rect[1] - oy / m2px;
      for (let ox = 0; ox < OUT; ox++) {
        const x = rect[0] + ox / m2px;
        const o = (oy * OUT + ox) * 4;
        const q: P2 = [x, y];
        // 1) 팔: 아바타 팔 선 가까이 + 몸통 바깥
        const side = x < 0 ? 0 : 1;
        if (kind !== 'bottom' && Math.abs(x) > Math.abs(B.shL[0]) * 0.8) {
          const n = nearestOnPolyline(armsA[side], q);
          if (n.dist < armR && n.t > 0.15) {
            const pp = pointOnPolyline(armsP[side], n.t, n.d / armRatio[side] / fat);
            sample(pp[0], pp[1], o);
            continue;
          }
        }
        const v = vOf(y);
        if (y > keysA[1] + 0.04 * H || kind !== 'bottom' && y > keysA[1]) {
          // 2) 몸통: 가운데 기준 좌우 확대
          const cxP = lerp(mid(pj.shL, pj.shR)[0], mid(pj.hpL, pj.hpR)[0], Math.max(0, Math.min(1, (keysA[0] - y) / (keysA[0] - keysA[1]))));
          sample(cxP + x / sTorso(y), v, o);
        } else {
          // 3) 다리: 각 다리 선 기준
          const legA = legsA[side], legP = legsP[side];
          const ta = y >= legA[1][1] ? (legA[0][1] - y) / (legA[0][1] - legA[1][1]) : 1 + (legA[1][1] - y) / (legA[1][1] - legA[2][1]);
          const ca = ta <= 1 ? lerp2(legA[0], legA[1], ta) : lerp2(legA[1], legA[2], Math.min(1.3, ta - 1));
          const cp = ta <= 1 ? lerp2(legP[0], legP[1], ta) : lerp2(legP[1], legP[2], Math.min(1.3, ta - 1));
          sample(cp[0] + (x - ca[0]) / (hpW * Math.sqrt(fat)), v, o);
        }
      }
    }
    void vScale;
  } else {
    // 관절을 못 찾은 사진(얼굴이 잘린 쇼핑몰 사진 등): 옷 폭을 어깨/허리 폭에 맞추고,
    // 바지 다리는 사진 속 다리 가운데선을 아바타 다리 선으로 옮김 (아바타는 다리를 살짝 벌리고 있음)
    const anchorW = kind === 'bottom' ? (B.hpR[0] - B.hpL[0]) * 1.9 * fat : (B.shR[0] - B.shL[0]) * 1.25 * fat;
    const m = anchorW / pw; // m per px
    const yTop = kind === 'bottom' ? (B.hpL[1] + B.hpR[1]) / 2 + 0.06 * H : (B.shL[1] + B.shR[1]) / 2 + 0.03 * H;
    // 옷 PNG 각 줄의 왼쪽/오른쪽 다리 가운데 (두 갈래로 나뉜 줄만)
    const legC: ([number, number] | null)[] = [];
    for (let y = 0; y < ph; y++) {
      const runs: [number, number][] = [];
      let st = -1;
      for (let x = 0; x <= pw; x++) {
        const on = x < pw && pix[(y * pw + x) * 4 + 3] > 128;
        if (on && st < 0) st = x;
        if (!on && st >= 0) { if (x - st > pw * 0.04) runs.push([st, x - 1]); st = -1; }
      }
      legC.push(runs.length >= 2 ? [(runs[0][0] + runs[0][1]) / 2, (runs[runs.length - 1][0] + runs[runs.length - 1][1]) / 2] : null);
    }
    const hipY = (B.hpL[1] + B.hpR[1]) / 2;
    const legsA = [[B.hpL, B.knL, B.anL], [B.hpR, B.knR, B.anR]];
    const legCenterA = (side: number, y: number) => {
      const L = legsA[side];
      if (y >= L[1][1]) return lerp(L[0][0], L[1][0], (L[0][1] - y) / (L[0][1] - L[1][1]));
      return lerp(L[1][0], L[2][0], Math.min(1.3, (L[1][1] - y) / (L[1][1] - L[2][1])));
    };
    const ox0 = box ? box[0] : 0, oy0 = box ? box[1] : 0;
    // 소매: 사진 옷의 양쪽 가장자리(팔 부분)가 얼마나 아래까지 내려오는지 → 팔에 같은 길이로 원단 입힘
    let sleeveFrac = 0, fr = 0, fg = 0, fb = 0, fn = 0;
    if (kind !== 'bottom') {
      let topRow = 0;
      while (topRow < ph && ![...Array(pw).keys()].some((x) => pix[(topRow * pw + x) * 4 + 3] > 128)) topRow++;
      const edge = Math.max(2, Math.round(pw * 0.1));
      let lowest = topRow;
      for (let y = topRow; y < ph; y++) for (const x of [...Array(edge).keys(), ...Array(edge).keys()].map((k, i) => (i < edge ? k : pw - 1 - k))) {
        if (pix[(y * pw + x) * 4 + 3] > 128) { lowest = Math.max(lowest, y); }
      }
      sleeveFrac = (lowest - topRow) * m; // 소매가 어깨에서 내려오는 길이(m)
      for (let i = 0; i < pw * ph; i += 7) if (bpix[i * 4 + 3] > 200) { fr += bpix[i * 4]; fg += bpix[i * 4 + 1]; fb += bpix[i * 4 + 2]; fn++; }
    }
    const armsA = [[B.shL, B.elL, B.wrL], [B.shR, B.elR, B.wrR]];
    const armLen = armsA.map(polyLen);
    const armR = 0.055 * H;
    for (let oy = 0; oy < OUT; oy++) {
      const y = rect[1] - oy / m2px;
      const v = (yTop - y) / m; // 옷 PNG 줄
      const row = legC[Math.round(v)] ?? null;
      for (let ox = 0; ox < OUT; ox++) {
        const x = rect[0] + ox / m2px;
        if (sleeveFrac > 0.03 && fn && Math.abs(x) > Math.abs(B.shL[0]) * 0.85) {
          const side = x < 0 ? 0 : 1;
          const n = nearestOnPolyline(armsA[side], [x, y]);
          const along = (n.t <= 1 ? n.t * polyLen(armsA[side].slice(0, 2)) : polyLen(armsA[side].slice(0, 2)) + (n.t - 1) * polyLen(armsA[side].slice(1)));
          if (n.dist < armR && n.t > 0.05) {
            if (along < Math.min(sleeveFrac * 1.05, armLen[side] * 0.97)) {
              const o = (oy * OUT + ox) * 4;
              out.data[o] = outB.data[o] = fr / fn; out.data[o + 1] = outB.data[o + 1] = fg / fn; out.data[o + 2] = outB.data[o + 2] = fb / fn;
              out.data[o + 3] = outB.data[o + 3] = 255;
            }
            continue;
          }
        }
        let u = x / m + pw / 2;
        if (row && y < hipY) {
          const side = x < 0 ? 0 : 1;
          u = row[side] + (x - legCenterA(side, y)) / m;
        }
        sample(u + ox0, v + oy0, (oy * OUT + ox) * 4);
      }
    }
  }
  // 사진 속 손·팔에 가려 비어 있던 옷 가장자리 메우기: 줄마다 옷 끝 색을 바깥으로 조금 늘림
  // (몸 밖으로 나간 부분은 어차피 안 보임)
  {
    const D = Math.round((kind === 'bottom' ? 0.035 : 0.015) * OUT);
    const armX = Math.abs(B.shL[0]) * 0.8 * m2px;
    for (const d of [out, outB]) {
      const a = d.data;
      for (let oy = 0; oy < OUT; oy++) {
        const r = oy * OUT * 4;
        const fill = (from: number, to: number, src: number) => {
          for (let x = from; x !== to; x += Math.sign(to - from)) {
            if (kind !== 'bottom' && Math.abs(x - OUT / 2) > armX) break; // 상의는 팔 쪽으로 번지지 않게
            const o = r + x * 4;
            if (a[o + 3]) break;
            a[o] = a[src]; a[o + 1] = a[src + 1]; a[o + 2] = a[src + 2]; a[o + 3] = a[src + 3];
          }
        };
        for (let x = 1; x < OUT - 1; x++) {
          const o = r + x * 4;
          if (!a[o + 3]) continue;
          if (!a[o - 4 + 3]) fill(x - 1, Math.max(-1, x - 1 - D), o);
          if (!a[o + 4 + 3]) { fill(x + 1, Math.min(OUT, x + 1 + D), o); x += D; }
        }
      }
    }
  }
  if (kind === 'bottom') {
    // 하의는 허리선 위로 올라가지 않게 (사진 속 재킷 아랫단이 배·가슴에 그려지던 문제)
    const waist = (B.hpL[1] + B.hpR[1]) / 2 + 0.075 * H;
    const rows = Math.max(0, Math.min(OUT, Math.floor((rect[1] - waist) * m2px)));
    out.data.fill(0, 0, rows * OUT * 4);
    outB.data.fill(0, 0, rows * OUT * 4);
  }
  const tex = (d: ImageData) => {
    const c = document.createElement('canvas');
    c.width = OUT; c.height = OUT;
    c.getContext('2d')!.putImageData(d, 0, 0);
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = 4;
    return t;
  };
  return { kind, front: tex(out), back: tex(outB), rect, fitted: !!pj };
}
