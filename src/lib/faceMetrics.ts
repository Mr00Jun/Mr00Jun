/**
 * 얼굴 실측: 사진에는 절대 크기가 없으므로 '눈동자(홍채)'를 자로 쓴다.
 *
 * - 사람의 홍채 가로 지름(HVID)은 체격과 무관하게 약 11.7mm(±0.5) 로 거의 일정하다.
 * - 두 눈동자 중심 사이 거리(IPD)는 평균 약 63mm(±3.5) — 보조 근거로 함께 사용.
 * MediaPipe 홍채 랜드마크: 오른쪽 468(중심) 469~472(테두리), 왼쪽 473(중심) 474~477(테두리)
 */
import type { Gender } from './types';

const IRIS_MM = 11.7;
/** 얼굴 폭(234-454) ÷ 머리 폭 — buildHead 와 같은 값 사용 */
export const HEAD_TO_FACE = 0.9;
const IPD_MM = { male: 64.0, female: 61.7 };

export interface FaceMetrics {
  /** 크롭 좌표 1단위 = 몇 mm */
  mmPerUnit: number;
  faceWidthMm: number; // 광대~광대 부근 (234-454)
  faceLengthMm: number; // 이마 위(10) ~ 턱끝(152)
  ipdMm: number; // 동공 간 거리
  /** 추정 머리둘레 (머리 폭·길이 타원 둘레) */
  headCircEstMm: number;
  /** 신뢰도 0~1 (홍채/IPD 두 추정이 얼마나 일치하는지) */
  confidence: number;
}

const d3 = (lm: number[], a: number, b: number) =>
  Math.hypot(lm[a * 3] - lm[b * 3], lm[a * 3 + 1] - lm[b * 3 + 1], lm[a * 3 + 2] - lm[b * 3 + 2]);
const d2 = (lm: number[], a: number, b: number) => Math.hypot(lm[a * 3] - lm[b * 3], lm[a * 3 + 1] - lm[b * 3 + 1]);

export function ellipsePerimeter(a: number, b: number) {
  return Math.PI * (3 * (a + b) - Math.sqrt((3 * a + b) * (a + 3 * b)));
}

/** landmarks: 정면 크롭 좌표 478개 (홍채 포함) */
export function computeFaceMetrics(landmarks: number[], gender: Gender): FaceMetrics | null {
  if (landmarks.length < 478 * 3) return null;
  // 홍채 지름: 가로(469-471, 474-476)가 눈꺼풀에 덜 가려져 더 정확 → 가로 위주, 세로는 보조
  const irisH = (d2(landmarks, 469, 471) + d2(landmarks, 474, 476)) / 2;
  const irisV = (d2(landmarks, 470, 472) + d2(landmarks, 475, 477)) / 2;
  const iris = irisH * 0.75 + Math.max(irisV, irisH * 0.85) * 0.25;
  if (!(iris > 0)) return null;
  const fromIris = IRIS_MM / iris;
  const ipdUnits = d2(landmarks, 468, 473);
  const fromIpd = IPD_MM[gender] / ipdUnits;
  // 두 추정의 가중 평균 (홍채 쪽 개인차가 더 작아 가중치 높게)
  const agree = Math.abs(fromIris - fromIpd) / ((fromIris + fromIpd) / 2);
  const measured = agree < 0.25 ? fromIris * 0.7 + fromIpd * 0.3 : fromIris;
  // 셀카 영상의 홍채는 몇 픽셀뿐이라 흔들림이 큼 → 성인 평균 머리둘레 쪽으로 절반쯤 당겨서 안정화
  const circAt = (k: number) => ellipsePerimeter((d3(landmarks, 234, 454) * k) / HEAD_TO_FACE / 2, ((d3(landmarks, 234, 454) * k) / HEAD_TO_FACE) * 1.27 / 2) * 1.04;
  const pull = Math.min(1.12, Math.max(0.92, 1 + 0.6 * ((gender === 'female' ? 555 : 575) / circAt(measured) - 1)));
  const mmPerUnit = measured * pull;
  const faceWidthMm = d3(landmarks, 234, 454) * mmPerUnit;
  const faceLengthMm = d3(landmarks, 10, 152) * mmPerUnit;
  // 머리 폭 ≈ 얼굴 폭(234-454, 귀 앞 안쪽) / 0.9, 머리 길이(앞뒤) ≈ 폭 × 1.27 (성인 평균 두형지수 약 0.79)
  const breadth = faceWidthMm / HEAD_TO_FACE;
  const length = breadth * 1.27;
  return {
    mmPerUnit,
    faceWidthMm,
    faceLengthMm,
    ipdMm: ipdUnits * mmPerUnit,
    headCircEstMm: ellipsePerimeter(breadth / 2, length / 2) * 1.04, // 머리카락/피부 두께 보정
    confidence: Math.max(0, 1 - agree * 3),
  };
}
