// MediaPipe Face Landmarker: 사진 한 장에서 얼굴 3D 랜드마크 478개 추출 (브라우저에서 실행, 서버 전송 없음)
import type { FaceLandmarker } from '@mediapipe/tasks-vision';
import { loadImage } from './image';

let landmarkerPromise: Promise<FaceLandmarker> | null = null;
let videoLandmarkerPromise: Promise<FaceLandmarker> | null = null;

async function createLandmarker(runningMode: 'IMAGE' | 'VIDEO') {
  const { FaceLandmarker, FilesetResolver } = await import('@mediapipe/tasks-vision');
  const base = `${import.meta.env.BASE_URL}mediapipe`;
  const fileset = await FilesetResolver.forVisionTasks(`${base}/wasm`);
  return FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: `${base}/face_landmarker.task`, delegate: 'CPU' },
    runningMode,
    numFaces: 1,
  });
}

/** 카메라 미리보기용 (실시간) */
export function getVideoLandmarker(): Promise<FaceLandmarker> {
  if (!videoLandmarkerPromise) {
    videoLandmarkerPromise = createLandmarker('VIDEO');
    videoLandmarkerPromise.catch(() => { videoLandmarkerPromise = null; });
  }
  return videoLandmarkerPromise;
}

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

export type FacePose = 'front' | 'side';

export interface PoseCheck {
  ok: boolean;
  message: string;
  /** 옆모습일 때 코가 화면(원본) 오른쪽을 향하면 true → 저장 시 좌우 반전 */
  facingRight?: boolean;
}

/**
 * 실시간 촬영 안내: 얼굴 크기/위치/각도/밝기를 검사해 사용자에게 한 가지 행동만 알려줌.
 * pts: 정규화 랜드마크, frameW/H: 원본 영상 크기, luma: 얼굴 영역 평균 밝기(0~255)
 */
export function checkPose(
  pts: { x: number; y: number; z: number }[] | undefined,
  pose: FacePose,
  frameW: number,
  frameH: number,
  luma: number | null,
): PoseCheck {
  if (!pts) return { ok: false, message: pose === 'side' ? '옆으로 돌아 얼굴 옆선이 보이게 해 주세요' : '얼굴이 화면에 보이게 해 주세요' };
  const short = Math.min(frameW, frameH);
  const px = (i: number) => ({ x: pts[i].x * frameW, y: pts[i].y * frameH, z: pts[i].z * frameW });
  const r = px(LM.rightFaceEdge), l = px(LM.leftFaceEdge), nose = px(LM.noseTip);
  const top = px(LM.foreheadTop), chin = px(LM.chin);
  const faceH = Math.hypot(chin.x - top.x, chin.y - top.y) / short;
  const cx = ((top.x + chin.x) / 2 - frameW / 2) / short;
  const cy = ((top.y + chin.y) / 2 - frameH / 2) / short;
  const yaw = (Math.atan2(l.z - r.z, l.x - r.x) * 180) / Math.PI;
  const eR = px(LM.rightEyeOuter), eL = px(LM.leftEyeOuter);
  const roll = (Math.atan2(eL.y - eR.y, eL.x - eR.x) * 180) / Math.PI;
  const facingRight = nose.x > (r.x + l.x) / 2;

  if (faceH < 0.3) return { ok: false, message: '조금 더 가까이 와 주세요' };
  if (faceH > 0.62) return { ok: false, message: '조금 뒤로 가 주세요' };
  if (Math.abs(cx) > 0.09 || Math.abs(cy) > 0.1) return { ok: false, message: '얼굴을 타원 가운데에 맞춰 주세요' };
  if (luma !== null && luma < 70) return { ok: false, message: '조금 더 밝은 곳으로 가 주세요' };
  if (pose === 'front') {
    if (Math.abs(roll) > 7) return { ok: false, message: '고개를 기울이지 말고 똑바로 해 주세요' };
    if (Math.abs(yaw) > 9) return { ok: false, message: '카메라를 정면으로 바라봐 주세요' };
    return { ok: true, message: '좋아요! 그대로 계세요' };
  }
  if (Math.abs(yaw) < 35) return { ok: false, message: '고개를 옆으로 더 돌려 주세요' };
  return { ok: true, message: '좋아요! 그대로 계세요', facingRight };
}
