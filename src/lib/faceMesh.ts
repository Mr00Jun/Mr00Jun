// MediaPipe Face Landmarker: 사진 한 장에서 얼굴 3D 랜드마크 478개 추출 (브라우저에서 실행, 서버 전송 없음)
import type { FaceLandmarker } from '@mediapipe/tasks-vision';
import { loadImage } from './image';

let landmarkerPromise: Promise<FaceLandmarker> | null = null;

function getLandmarker(): Promise<FaceLandmarker> {
  if (!landmarkerPromise) {
    landmarkerPromise = (async () => {
      const { FaceLandmarker, FilesetResolver } = await import('@mediapipe/tasks-vision');
      const base = `${import.meta.env.BASE_URL}mediapipe`;
      const fileset = await FilesetResolver.forVisionTasks(`${base}/wasm`);
      return FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: `${base}/face_landmarker.task`, delegate: 'CPU' },
        runningMode: 'IMAGE',
        numFaces: 1,
      });
    })();
    landmarkerPromise.catch(() => { landmarkerPromise = null; });
  }
  return landmarkerPromise;
}

/**
 * 얼굴 랜드마크를 [x0,y0,z0, x1,y1,z1, ...] 로 반환. (x,y 는 0~1 이미지 좌표, z 는 x 와 같은 스케일의 깊이, 음수가 카메라 쪽)
 * 얼굴을 찾지 못하면 null.
 */
export async function detectFaceLandmarks(src: string): Promise<number[] | null> {
  const [lm, img] = await Promise.all([getLandmarker(), loadImage(src)]);
  const res = lm.detect(img);
  const face = res.faceLandmarks[0];
  if (!face) return null;
  // 정사각형이 아닌 이미지면 x 기준 스케일로 y/z 를 맞출 필요가 있으나, 정면 사진은 512x512 로 크롭해 저장함
  const out: number[] = [];
  for (const p of face) out.push(p.x, p.y, p.z);
  return out;
}

/** 자주 쓰는 랜드마크 번호 */
export const LM = {
  chin: 152,
  foreheadTop: 10,
  rightFaceEdge: 234, // 이미지 왼쪽 (본인의 오른쪽)
  leftFaceEdge: 454,
  rightEyeOuter: 33,
  leftEyeOuter: 263,
  noseTip: 1,
  rightCheek: 205,
  leftCheek: 425,
  forehead: 151,
} as const;
