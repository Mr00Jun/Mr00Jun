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
import type { FaceScan } from './types';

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
const OUT = 640; // 학습 이미지 한 변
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
export async function buildDataset(scan: FaceScan, landmarks: number[], frontPhoto: string): Promise<Uint8Array> {
  const files: Record<string, Uint8Array> = {};
  const frames: unknown[] = [];

  for (let k = 0; k < scan.frames.length; k++) {
    const f = scan.frames[k];
    const A = f.A, t = f.t;
    // 머리 중심을 원점으로: t' = t + A·c
    const tx = t[0] + A[0] * HEAD_C[0] + A[1] * HEAD_C[1] + A[2] * HEAD_C[2];
    const ty = t[1] + A[3] * HEAD_C[0] + A[4] * HEAD_C[1] + A[5] * HEAD_C[2];
    const r1 = [A[0], A[1], A[2]], r2 = [A[3], A[4], A[5]];
    const s = (Math.hypot(...r1) + Math.hypot(...r2)) / 2; // 픽셀/크롭단위
    const q1 = norm(r1), q2 = norm(r2), q3 = norm(cross(q1, q2));
    const fpx = f.w / 2 / Math.tan((HFOV_DEG * Math.PI) / 360);
    const cx = f.w / 2, cy = f.h / 2;
    const D = fpx / s; // 카메라~머리 거리(크롭 단위)
    const T = [(tx - cx) / s, (ty - cy) / s, D];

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
      }
      ctx.putImageData(td, 0, 0);
    } else {
      ctx.drawImage(img, x0, y0, size, size, 0, 0, OUT, OUT);
    }
    const blob: Blob = await new Promise((r) => c.toBlob((b) => r(b!), 'image/jpeg', 0.93));
    const name = `images/frame_${String(k).padStart(3, '0')}.jpg`;
    files[name] = new Uint8Array(await blob.arrayBuffer());

    // OpenCV world→cam [R|T] → OpenGL cam→world
    const Rw = [q1, q2, q3]; // 행 = 카메라 축
    const C = [0, 1, 2].map((j) => -(Rw[0][j] * T[0] + Rw[1][j] * T[1] + Rw[2][j] * T[2])); // -Rᵀ T
    const sc = OUT / size;
    frames.push({
      file_path: name,
      fl_x: fpx * sc, fl_y: fpx * sc,
      cx: (cx - x0) * sc, cy: (cy - y0) * sc,
      w: OUT, h: OUT,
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
  return { center: [0, -fh * 0.1, 0], radius: fh * 1.0, chinY: landmarks[152 * 3 + 1] - HEAD_C[1], neckMargin: fh * 0.12 };
}

/** 서버 결과(head.ply)는 '정면 크롭 좌표 - HEAD_C' 기준 → 앱에서 HEAD_C 를 더해 배치 */
export const SPLAT_ORIGIN = HEAD_C;

function api(cfg: ServerConfig, path: string, init: RequestInit = {}) {
  return fetch(cfg.url.replace(/\/+$/, '') + path, {
    ...init,
    headers: { ...(init.headers || {}), 'X-Access-Key': cfg.key },
  });
}

export async function checkServer(cfg: ServerConfig): Promise<string> {
  const r = await fetch(cfg.url.replace(/\/+$/, '') + '/health');
  if (!r.ok) throw new Error(`서버 응답 ${r.status}`);
  const j = await r.json();
  return j.fake ? '연결됨 (시험 모드: GPU 학습 없이 동작)' : '연결됨';
}

export async function submitJob(cfg: ServerConfig, zip: Uint8Array): Promise<string> {
  const fd = new FormData();
  fd.append('file', new Blob([zip as BlobPart], { type: 'application/zip' }), 'scan.zip');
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
