/**
 * 실사 머리(3D 가우시안) 서버 연동
 *
 * 영상 스캔 프레임 → 학습용 데이터셋(zip) → GPU 서버 업로드 → 진행 확인 → head.ply 받기
 *
 * 카메라 자세는 앱이 이미 계산한 프레임별 약원근 투영(A,t)을 원근 카메라로 바꿔서 보낸다.
 * (피부/머리카락은 특징점이 적어 COLMAP 같은 일반 자세 추정이 자주 실패하므로)
 * 서버에서 학습 중 카메라 자세를 한 번 더 미세 조정한다.
 */
import { zipSync, strToU8 } from 'fflate';
import { loadImage } from './image';
import { getSegmenter } from './garment';
import type { FaceScan } from './types';
import { FACE_TRIANGLES } from '../avatar/faceTopology';
import { bundleAdjust, similarity, weakToPerspective } from './perspectiveBA';

export interface ServerConfig {
  url: string; // 예) https://xxxx-8000.proxy.runpod.net
  key: string;
  consent: boolean; // 사진을 내 서버로 보내는 데 동의
}

export interface SplatJobState {
  id: string;
  scanCreatedAt: number;
  status: 'uploading' | 'queued' | 'running' | 'done' | 'error';
  progress: number;
  message: string;
}

const HFOV_DEG = 62; // 휴대폰 전면 카메라 가로 화각 가정 (기기마다 55~75°, 학습 중 보정됨)
const OUT = 960; // 학습 이미지 한 변 (앱 안 학습의 최대 해상도와 같게)
/** 머리 중심(정면 크롭 좌표): 얼굴 면보다 약간 뒤 */
const HEAD_C: [number, number, number] = [0.5, 0.5, 0.12];

const cross = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: number[]) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

function plyAscii(points: { p: number[]; c: number[] }[]) {
  const head = `ply\nformat ascii 1.0\nelement vertex ${points.length}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n`;
  return head + points.map(({ p, c }) => `${p[0].toFixed(5)} ${p[1].toFixed(5)} ${p[2].toFixed(5)} ${c[0] | 0} ${c[1] | 0} ${c[2] | 0}`).join('\n') + '\n';
}

async function toCanvas(src: string) {
  const img = await loadImage(src);
  const c = document.createElement('canvas');
  c.width = img.width; c.height = img.height;
  c.getContext('2d')!.drawImage(img, 0, 0);
  return c;
}

/**
 * 학습 데이터셋 zip 만들기
 * 좌표계: 월드 = 정면 크롭 좌표 - HEAD_C (x 오른쪽, y 아래, z 카메라 반대)
 */
/**
 * 프레임별 원근 카메라 (월드 = 정면 크롭 좌표 - HEAD_C)
 * 얼굴 점 위치가 저장된 스캔이면 원근 번들 조정으로 정밀하게, 아니면 약원근 근사
 */
export function scanCameras(scan: FaceScan, landmarks: number[]) {
  const fr0 = scan.frames[0];
  const f0 = (0.5 * Math.hypot(fr0.w, fr0.h)) / Math.tan((37.5 * Math.PI) / 180); // 대각 화각 75° 가정 (번들 조정이 보정)
  const init = scan.frames.map((f) => ({ ...weakToPerspective(f.A, f.t, f.w, f.h, f0, HEAD_C), f: f0 }));
  if (!scan.frames.every((f) => f.lm2d && f.lm2d.length >= 936)) return { cams: init, rms: null as number | null };
  const X0 = new Float64Array(468 * 3);
  for (let i = 0; i < 468; i++) for (let d = 0; d < 3; d++) X0[i * 3 + d] = landmarks[i * 3 + d] - HEAD_C[d];
  const ba = bundleAdjust(
    scan.frames.map((f, k) => ({ w: f.w, h: f.h, obs: Float64Array.from(f.lm2d!), R: init[k].R, T: init[k].T })),
    X0, f0, FACE_TRIANGLES,
  );
  // 번들 조정 좌표계 → 원래 얼굴 좌표계 (X0 ≈ s·Rg·X + tg) — 카메라: R' = R·Rgᵀ, T' = s·T - R'·tg
  const g = similarity(ba.X, X0);
  const cams = ba.frames.map((fr, k) => {
    const Rn = fr.R.map((row) => [0, 1, 2].map((c) => row[0] * g.R[c][0] + row[1] * g.R[c][1] + row[2] * g.R[c][2])) as typeof fr.R;
    const T = [0, 1, 2].map((r) => g.s * fr.T[r] - (Rn[r][0] * g.t[0] + Rn[r][1] * g.t[1] + Rn[r][2] * g.t[2])) as [number, number, number];
    return { R: Rn, T, f: ba.f[k] };
  });
  return { cams, rms: ba.rms };
}

export async function buildDataset(scan: FaceScan, landmarks: number[], frontPhoto: string): Promise<Uint8Array> {
  const files: Record<string, Uint8Array> = {};
  const frames: unknown[] = [];
  const { cams } = scanCameras(scan, landmarks);

  for (let k = 0; k < scan.frames.length; k++) {
    const f = scan.frames[k];
    const { R: Rw, T, f: fpx } = cams[k];
    const cx = f.w / 2, cy = f.h / 2;
    // 머리 중심(월드 원점)이 찍힌 픽셀과, 그 깊이에서의 픽셀/단위
    const tx = (fpx * T[0]) / T[2] + cx, ty = (fpx * T[1]) / T[2] + cy;
    const s = fpx / T[2];

    // 배경을 흰색으로 + 머리 주변 정사각형 크롭
    const img = await toCanvas(f.image);
    const size = s * 1.05; // 크롭 1단위(얼굴 길이의 약 2배) 정도
    const x0 = tx - size / 2, y0 = ty - size / 2;
    const c = document.createElement('canvas');
    c.width = c.height = OUT;
    const ctx = c.getContext('2d')!;
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, OUT, OUT);
    if (f.mask) {
      // 마스크 영역만 남기기
      const tmp = document.createElement('canvas');
      tmp.width = tmp.height = OUT;
      const tctx = tmp.getContext('2d')!;
      tctx.drawImage(img, x0, y0, size, size, 0, 0, OUT, OUT);
      const m = await toCanvas(f.mask);
      const mc = document.createElement('canvas');
      mc.width = mc.height = OUT;
      const mctx = mc.getContext('2d', { willReadFrequently: true })!;
      mctx.drawImage(m, (x0 / f.w) * m.width, (y0 / f.h) * m.height, (size / f.w) * m.width, (size / f.h) * m.height, 0, 0, OUT, OUT);
      const md = mctx.getImageData(0, 0, OUT, OUT);
      const td = tctx.getImageData(0, 0, OUT, OUT);
      for (let i = 0; i < td.data.length; i += 4) {
        const a = md.data[i] / 255;
        for (let ch = 0; ch < 3; ch++) td.data[i + ch] = td.data[i + ch] * a + 255 * (1 - a);
        td.data[i + 3] = 255; // 사진 밖(크롭이 화면을 넘은 곳)도 검정이 아닌 흰색으로 — 학습에서는 crop_valid 로 제외
      }
      ctx.putImageData(td, 0, 0);
    } else {
      ctx.drawImage(img, x0, y0, size, size, 0, 0, OUT, OUT);
    }
    // 옷(스웨터 등)은 지움 → 실사 머리에 옷 조각이 붙지 않게. 머리카락·얼굴·목 피부만 남김
    try {
      const seg = await getSegmenter();
      const res = seg.segment(c);
      const cm = res.categoryMask;
      if (cm) {
        const cat = cm.getAsUint8Array();
        const sx = cm.width / OUT, sy = cm.height / OUT;
        const id = ctx.getImageData(0, 0, OUT, OUT);
        for (let y = 0; y < OUT; y++) for (let x = 0; x < OUT; x++) {
          const k = cat[Math.floor(y * sy) * cm.width + Math.floor(x * sx)];
          if (k === 4 || k === 5) { const i = (y * OUT + x) * 4; id.data[i] = id.data[i + 1] = id.data[i + 2] = 255; }
        }
        ctx.putImageData(id, 0, 0);
      }
      res.close?.();
    } catch (e) {
      console.warn('옷 지우기 실패 (그대로 진행)', e);
    }
    const blob: Blob = await new Promise((r) => c.toBlob((b) => r(b!), 'image/jpeg', 0.93));
    const name = `images/frame_${String(k).padStart(3, '0')}.jpg`;
    files[name] = new Uint8Array(await blob.arrayBuffer());

    // OpenCV world→cam [R|T] → OpenGL cam→world
    const C = [0, 1, 2].map((j) => -(Rw[0][j] * T[0] + Rw[1][j] * T[1] + Rw[2][j] * T[2])); // -Rᵀ T
    const sc = OUT / size;
    frames.push({
      file_path: name,
      fl_x: fpx * sc, fl_y: fpx * sc,
      cx: (cx - x0) * sc, cy: (cy - y0) * sc,
      w: OUT, h: OUT,
      // 원본 사진이 실제로 있는 영역 (얼굴이 화면에 꽉 차면 크롭이 사진 밖으로 나감 → 그 부분은 학습에서 제외)
      crop_valid: [Math.max(0, -x0 * sc), Math.max(0, -y0 * sc), Math.min(OUT, (f.w - x0) * sc), Math.min(OUT, (f.h - y0) * sc)],
      // 열 = 카메라 x, -y, -z 축(월드 기준), 마지막 열 = 카메라 위치
      transform_matrix: [
        [Rw[0][0], -Rw[1][0], -Rw[2][0], C[0]],
        [Rw[0][1], -Rw[1][1], -Rw[2][1], C[1]],
        [Rw[0][2], -Rw[1][2], -Rw[2][2], C[2]],
        [0, 0, 0, 1],
      ],
    });
  }

  // 초기 점구름: 얼굴 랜드마크(정면 사진 색) + 머리 영역 무작위 점
  const front = await toCanvas(frontPhoto);
  const fd = front.getContext('2d')!.getImageData(0, 0, front.width, front.height).data;
  const pts: { p: number[]; c: number[] }[] = [];
  for (let i = 0; i < 468; i++) {
    const x = landmarks[i * 3], y = landmarks[i * 3 + 1], z = landmarks[i * 3 + 2];
    const px = Math.min(front.width - 1, Math.max(0, Math.round(x * front.width)));
    const py = Math.min(front.height - 1, Math.max(0, Math.round(y * front.height)));
    const j = (py * front.width + px) * 4;
    pts.push({ p: [x - HEAD_C[0], y - HEAD_C[1], z - HEAD_C[2]], c: [fd[j], fd[j + 1], fd[j + 2]] });
  }
  const fh = Math.hypot(landmarks[152 * 3] - landmarks[10 * 3], landmarks[152 * 3 + 1] - landmarks[10 * 3 + 1]);
  // 깊이 융합으로 만든 실제 머리 표면이 있으면 그 점들(색 포함)로 시작 → 학습이 빠르고 정확해짐
  const hm = scan.headMesh;
  if (hm) {
    const n = hm.positions.length / 3;
    const step = Math.max(1, Math.floor(n / 20000));
    for (let i = 0; i < n; i += step) {
      pts.push({
        p: [hm.positions[i * 3] - HEAD_C[0], hm.positions[i * 3 + 1] - HEAD_C[1], hm.positions[i * 3 + 2] - HEAD_C[2]],
        c: [hm.colors[i * 3] * 255, hm.colors[i * 3 + 1] * 255, hm.colors[i * 3 + 2] * 255],
      });
    }
  }
  const R = [fh * 0.55, fh * 0.7, fh * 0.65];
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
  while (pts.length < (hm ? 468 + 2000 : 6000)) {
    const v = [rnd(), rnd(), rnd()];
    if (v[0] ** 2 + v[1] ** 2 + v[2] ** 2 > 1) continue;
    pts.push({ p: [v[0] * R[0], v[1] * R[1] - fh * 0.1, v[2] * R[2]], c: [128, 110, 100] });
  }
  files['points.ply'] = strToU8(plyAscii(pts));

  files['meta.json'] = strToU8(JSON.stringify(datasetMeta(landmarks)));
  // 얼굴 점 468개 (데이터셋 좌표) — 서버가 AI 로 옆·뒷머리를 채울 때 위치 맞추기에 씀
  files['landmarks.json'] = strToU8(JSON.stringify(Array.from({ length: 468 }, (_, i) => [
    landmarks[i * 3] - HEAD_C[0], landmarks[i * 3 + 1] - HEAD_C[1], landmarks[i * 3 + 2] - HEAD_C[2],
  ])));
  files['transforms.json'] = strToU8(JSON.stringify({
    camera_model: 'OPENCV',
    frames,
    ply_file_path: 'points.ply',
  }));
  return zipSync(files, { level: 0 });
}

/** 머리만 남기기 위한 범위 (데이터셋 좌표 = 크롭 좌표 - HEAD_C) */
export function datasetMeta(landmarks: number[]) {
  const fh = Math.hypot(landmarks[152 * 3] - landmarks[10 * 3], landmarks[152 * 3 + 1] - landmarks[10 * 3 + 1]);
  return { center: [0, -fh * 0.1, 0], radius: fh * 1.0, chinY: landmarks[152 * 3 + 1] - HEAD_C[1], neckMargin: fh * 0.02 }; // 턱 바로 아래까지만 (아래는 옷·몸)
}

/** 서버 결과(head.ply)는 '정면 크롭 좌표 - HEAD_C' 기준 → 앱에서 HEAD_C 를 더해 배치 */
export const SPLAT_ORIGIN = HEAD_C;

function api(cfg: ServerConfig, path: string, init: RequestInit = {}) {
  return fetch(cfg.url.replace(/\/+$/, '') + path, {
    ...init,
    headers: { ...(init.headers || {}), 'X-Access-Key': cfg.key },
  });
}

/** 무료 GPU(구글 Colab) 노트북 — 열고 '모두 실행'하면 앱과 자동 연결 */
export const COLAB_URL = 'https://colab.research.google.com/github/Mr00Jun/Mr00Jun/blob/ccr-0e678ceb-o63yc8/colab/FitMe_GPU.ipynb';

/** Colab 이 띄워 준 링크(#gpu=주소&key=키)로 들어오면 서버 설정을 꺼냄 */
export function serverFromHash(): ServerConfig | null {
  const h = new URLSearchParams(location.hash.replace(/^#/, ''));
  const url = h.get('gpu'), key = h.get('key');
  if (!url || !key || !/^(https:\/\/[\w.-]+|http:\/\/(localhost|127\.0\.0\.1))(:\d+)?\/?$/.test(url)) return null;
  history.replaceState(null, '', location.pathname + location.search);
  return { url, key, consent: true };
}

/**
 * 서버(무료 GPU)에서 학습 → 자르지 않은 결과 .ply (앱 안 학습과 같은 좌표계)
 */
export async function trainOnServer(cfg: ServerConfig, zip: Uint8Array, opts: {
  iters: number; onProgress: (step: number, total: number, elapsedMs: number, message: string) => void; isCancelled: () => boolean;
}): Promise<ArrayBuffer> {
  const id = await submitJob(cfg, zip, { raw: true, iters: opts.iters });
  let t0 = 0, fails = 0;
  for (;;) {
    await new Promise((r) => setTimeout(r, 3000));
    if (opts.isCancelled()) { await deleteJob(cfg, id); throw new Error('취소했어요'); }
    let st;
    try { st = await pollJob(cfg, id); fails = 0; } catch (e) { if (++fails > 10) throw e; continue; }
    if (st.status === 'error') { await deleteJob(cfg, id); throw new Error(st.message || '서버 학습 실패'); }
    if (st.status === 'done') break;
    if (st.status === 'running' && !t0) t0 = Date.now();
    opts.onProgress(Math.round(st.progress * opts.iters), opts.iters, t0 ? Date.now() - t0 : 0, st.message);
  }
  const ply = await fetchHead(cfg, id);
  await deleteJob(cfg, id); // 서버에 남기지 않음
  return ply;
}

export async function checkServer(cfg: ServerConfig): Promise<string> {
  const r = await fetch(cfg.url.replace(/\/+$/, '') + '/health');
  if (!r.ok) throw new Error(`서버 응답 ${r.status}`);
  const j = await r.json();
  return j.fake ? '연결됨 (시험 모드: GPU 학습 없이 동작)' : '연결됨';
}

export async function submitJob(cfg: ServerConfig, zip: Uint8Array, opts: { raw?: boolean; iters?: number } = {}): Promise<string> {
  const fd = new FormData();
  fd.append('file', new Blob([zip as BlobPart], { type: 'application/zip' }), 'scan.zip');
  if (opts.raw) fd.append('raw', '1');
  if (opts.iters) fd.append('iters', String(opts.iters));
  const r = await api(cfg, '/jobs', { method: 'POST', body: fd });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `업로드 실패 (${r.status})`);
  return (await r.json()).id;
}

export async function pollJob(cfg: ServerConfig, id: string): Promise<{ status: string; progress: number; message: string }> {
  const r = await api(cfg, `/jobs/${id}`);
  if (!r.ok) throw new Error(`상태 확인 실패 (${r.status})`);
  return r.json();
}

export async function fetchHead(cfg: ServerConfig, id: string): Promise<ArrayBuffer> {
  const r = await api(cfg, `/jobs/${id}/head.ply`);
  if (!r.ok) throw new Error(`결과 받기 실패 (${r.status})`);
  return r.arrayBuffer();
}

export async function deleteJob(cfg: ServerConfig, id: string) {
  await api(cfg, `/jobs/${id}`, { method: 'DELETE' }).catch(() => {});
}
