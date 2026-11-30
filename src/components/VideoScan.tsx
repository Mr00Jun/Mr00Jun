import { useEffect, useRef, useState } from 'react';
import { getVideoLandmarker, LM } from '../lib/faceMesh';
import type { CapturedFrame } from '../lib/faceScan';

interface Props {
  onDone: (frames: CapturedFrame[]) => void;
  onClose: () => void;
  /** 실사(서버) 모드: 5° 간격으로 더 많은 각도를 모음 */
  dense?: boolean;
}

// 각도 칸: +가 본인 기준 왼쪽으로 돌린 것 (거울 화면에서 화면 왼쪽)
const NORMAL = { bins: [50, 40, 30, 20, 10, 0, -10, -20, -30, -40, -50], tol: 5 };
const DENSE = { bins: Array.from({ length: 25 }, (_, i) => 60 - i * 5), tol: 2.5 };

/**
 * 영상 스캔: 정면을 본 뒤 고개를 천천히 왼쪽 → 오른쪽으로 돌리면
 * 각도별로 가장 좋은 프레임을 골라 모은다. 필요한 각도가 다 모이면 자동 완료.
 */
export default function VideoScan({ onDone, onClose, dense }: Props) {
  const { bins: BINS, tol: BIN_TOL } = dense ? DENSE : NORMAL;
  // 측정 yaw 는 실제보다 작게 나오는 편이라 ±30 이면 충분
  const REQUIRED = BINS.filter((b) => Math.abs(b) <= 30);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [error, setError] = useState<string | null>(null);
  const [filled, setFilled] = useState<Set<number>>(new Set());
  const [message, setMessage] = useState('얼굴 인식 준비 중…');
  const [ok, setOk] = useState(false);
  const [started, setStarted] = useState(false);
  const best = useRef(new Map<number, { frame: CapturedFrame; score: number }>());
  const doneRef = useRef(false);

  useEffect(() => {
    let stream: MediaStream | null = null;
    let stopped = false;
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('이 브라우저에서는 카메라를 쓸 수 없어요. (HTTPS 필요)');
      return;
    }
    navigator.mediaDevices
      .getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 960 } }, audio: false })
      .then((s) => {
        if (stopped) { s.getTracks().forEach((t) => t.stop()); return; }
        stream = s;
        if (videoRef.current) { videoRef.current.srcObject = s; videoRef.current.play().catch(() => {}); }
      })
      .catch(() => setError('카메라 권한이 없거나 사용할 수 없어요.'));
    return () => { stopped = true; stream?.getTracks().forEach((t) => t.stop()); };
  }, []);

  useEffect(() => {
    if (error) return;
    if (!started) { getVideoLandmarker().catch(() => {}); return; } // 시작 전에 모델 미리 로드
    let stop = false;
    let tid = 0;
    const work = document.createElement('canvas');
    const wctx = work.getContext('2d', { willReadFrequently: true })!;

    const finish = () => {
      if (doneRef.current) return;
      doneRef.current = true;
      setMessage('완료! 3D 얼굴을 만들고 있어요');
      const frames = [...best.current.values()].map((b) => b.frame);
      setTimeout(() => onDone(frames), 300);
    };

    getVideoLandmarker().then((lm) => {
      const tick = () => {
        if (stop || doneRef.current) return;
        const v = videoRef.current;
        if (v && v.readyState >= 2 && v.videoWidth) {
          if (work.width !== v.videoWidth) { work.width = v.videoWidth; work.height = v.videoHeight; }
          wctx.drawImage(v, 0, 0);
          const res = lm.detectForVideo(work, performance.now());
          const pts = res.faceLandmarks[0];
          const W = work.width, H = work.height, short = Math.min(W, H);
          if (!pts) {
            setOk(false);
            setMessage(best.current.size ? '얼굴이 화면에서 벗어났어요. 천천히 돌려 주세요' : '얼굴이 화면에 보이게 해 주세요');
          } else {
            const p = (i: number) => ({ x: pts[i].x * W, y: pts[i].y * H, z: pts[i].z * W });
            const r = p(LM.rightFaceEdge), l = p(LM.leftFaceEdge), top = p(LM.foreheadTop), chin = p(LM.chin);
            const faceH = Math.hypot(chin.x - top.x, chin.y - top.y) / short;
            const cx = ((top.x + chin.x) / 2 - W / 2) / short, cy = ((top.y + chin.y) / 2 - H / 2) / short;
            const yaw = (Math.atan2(l.z - r.z, l.x - r.x) * 180) / Math.PI;
            // 밝기
            const s = short * 0.15;
            const d = wctx.getImageData(Math.max(0, pts[1].x * W - s / 2), Math.max(0, pts[1].y * H - s / 2), s, s).data;
            let luma = 0;
            for (let i = 0; i < d.length; i += 16) luma += d[i] * 0.299 + d[i + 1] * 0.587 + d[i + 2] * 0.114;
            luma /= d.length / 16;

            let problem: string | null = null;
            if (faceH < 0.28) problem = '조금 더 가까이 와 주세요';
            else if (faceH > 0.6) problem = '조금 뒤로 가 주세요';
            // 고개를 돌리면 얼굴 중심이 자연스럽게 옆으로 이동하므로, 정면일 때만 엄격하게 확인
            else if (Math.abs(cx) > (Math.abs(yaw) < 12 ? 0.14 : 0.3) || Math.abs(cy) > 0.18) problem = '얼굴을 타원 가운데에 맞춰 주세요';
            else if (luma < 70) problem = '조금 더 밝은 곳으로 가 주세요';

            if (problem) { setOk(false); setMessage(problem); }
            else {
              setOk(true);
              // 가장 가까운 각도 칸에 저장 (칸 중심에 가까울수록 좋은 프레임)
              const bin = BINS.reduce((b, c) => (Math.abs(c - yaw) < Math.abs(b - yaw) ? c : b), BINS[0]);
              const dist = Math.abs(bin - yaw);
              if (dist <= BIN_TOL) {
                const score = -dist;
                const prev = best.current.get(bin);
                if (!prev || score > prev.score) {
                  const snap = document.createElement('canvas');
                  snap.width = W; snap.height = H;
                  snap.getContext('2d')!.drawImage(work, 0, 0);
                  const landmarks: number[] = [];
                  for (const q of pts) landmarks.push(q.x, q.y, q.z);
                  best.current.set(bin, { frame: { canvas: snap, landmarks, yaw }, score });
                  if (!prev) setFilled(new Set(best.current.keys()));
                }
              }
              const have = best.current;
              const leftMissing = REQUIRED.filter((b) => b > 0 && !have.has(b));
              const rightMissing = REQUIRED.filter((b) => b < 0 && !have.has(b));
              if (!have.has(0)) setMessage('먼저 카메라를 정면으로 봐 주세요');
              else if (leftMissing.length) setMessage('천천히 고개를 왼쪽으로 돌려 주세요  ←');
              else if (rightMissing.length) setMessage('이제 천천히 오른쪽으로 돌려 주세요  →');
              else finish();
            }
          }
        }
        tid = window.setTimeout(tick, 90);
      };
      tick();
    }).catch(() => setError('얼굴 인식 모델을 불러오지 못했어요. 네트워크를 확인해 주세요.'));
    return () => { stop = true; clearTimeout(tid); };
  }, [error, started]); // eslint-disable-line react-hooks/exhaustive-deps

  const count = REQUIRED.filter((b) => filled.has(b)).length;
  const canFinishEarly = filled.has(0) && filled.size >= 5;

  return (
    <div className="modal">
      <div className="modal-head">
        <button className="ghost" onClick={onClose} aria-label="닫기">✕</button>
        <strong>영상으로 얼굴 스캔</strong>
        <span style={{ width: 40 }} />
      </div>

      <div className="camera-box">
        {error ? <div className="camera-error">{error}</div> : <video ref={videoRef} playsInline muted className="mirror" />}
        {!error && <div className={`guide-face ${ok ? 'ok' : ''}`} />}
        {!started && !error && (
          <div className="scan-intro">
            <p><b>무표정으로 입을 다문 채</b><br />정면을 본 뒤 고개를 천천히<br />왼쪽 → 오른쪽으로 돌려 주세요</p>
            <button className="primary" onClick={() => setStarted(true)}>시작</button>
          </div>
        )}
      </div>

      <div className="scan-bins" aria-label={`각도 ${count}/${REQUIRED.length}`}>
        <span className="muted small">왼쪽</span>
        {BINS.map((b) => (
          <i key={b} className={`${filled.has(b) ? 'on' : ''} ${REQUIRED.includes(b) ? '' : 'extra'} ${b === 0 ? 'center' : ''} ${dense ? 'thin' : ''}`} />
        ))}
        <span className="muted small">오른쪽</span>
      </div>

      <p className={`guide-msg ${ok ? 'ok' : ''}`}>{started ? message : '준비되면 시작을 눌러 주세요'}</p>

      <div className="shutter-row">
        <span />
        {canFinishEarly && !doneRef.current ? (
          <button className="ghost" onClick={() => { doneRef.current = true; onDone([...best.current.values()].map((x) => x.frame)); }}>
            여기까지로 만들기
          </button>
        ) : <span className="muted small">{count}/{REQUIRED.length} 각도</span>}
        <span />
      </div>
    </div>
  );
}
