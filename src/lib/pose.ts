// MediaPipe Pose Landmarker: 몸 관절 33개 (2D + 미터 단위 3D) + 사람 영역 마스크
import type { PoseLandmarker } from '@mediapipe/tasks-vision';

const cache: Partial<Record<'VIDEO' | 'IMAGE', Promise<PoseLandmarker>>> = {};

export function getPoseLandmarker(mode: 'VIDEO' | 'IMAGE'): Promise<PoseLandmarker> {
  if (!cache[mode]) {
    cache[mode] = (async () => {
      const { PoseLandmarker, FilesetResolver } = await import('@mediapipe/tasks-vision');
      const base = `${import.meta.env.BASE_URL}mediapipe`;
      const fileset = await FilesetResolver.forVisionTasks(`${base}/wasm`);
      return PoseLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: `${base}/pose_landmarker_full.task`, delegate: 'CPU' },
        runningMode: mode,
        numPoses: 1,
        outputSegmentationMasks: mode === 'IMAGE',
      });
    })();
    cache[mode]!.catch(() => { delete cache[mode]; });
  }
  return cache[mode]!;
}

/** 형태가 잘 안 변하는 관절만 사용 (손가락/손끝 제외) */
export const RIGID_JOINTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32];

/**
 * 몸이 카메라 기준 몇 도 돌아 있는지 (0 = 정면, 180 = 등).
 * 어깨선 방향으로 각도를 구하고, 뒤돌았을 때 좌우가 뒤바뀌는 문제는 직전 각도와의 연속성으로 해결.
 */
export function bodyYaw(world: { x: number; y: number; z: number }[], prev: number | null, noseVis: number): number {
  const l = world[11], r = world[12];
  const raw = (Math.atan2(l.z - r.z, l.x - r.x) * 180) / Math.PI; // 정면일 때 0
  const cands = [raw, raw + 180];
  if (prev === null) return ((noseVis > 0.5 ? raw : raw + 180) + 360) % 360;
  let best = cands[0], bd = Infinity;
  for (const c of cands) {
    const d = Math.abs((((c - prev) % 360) + 540) % 360 - 180);
    if (d < bd) { bd = d; best = c; }
  }
  return (best + 360) % 360;
}
