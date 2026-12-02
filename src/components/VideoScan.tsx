import { useEffect, useRef, useState } from 'react';
import { getVideoLandmarker } from '../lib/faceMesh';
import { DENSE_BINS, FramePicker, framesFromVideoFile, NORMAL_BINS } from '../lib/framePick';
import type { CapturedFrame } from '../lib/faceScan';

interface Props {
  onDone: (frames: CapturedFrame[]) => void;
  onClose: () => void;
  /** 실사(서버) 모드: 5° 간격으로 더 많은 각도를 모음 */
  dense?: boolean;
}

// 각도 칸: +가 본인 기준 왼쪽으로 돌린 것 (거울 화면에서 화면 왼쪽)
const NORMAL = { bins: NORMAL_BINS, tol: 5 };
const DENSE = { bins: DENSE_BINS, tol: 2.5 };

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
  const pickerRef = useRef<FramePicker | null>(null);
  const filledSize = useRef(0);
  const fileRef = useRef<HTMLInputElement>(null);
  const [fileMsg, setFileMsg] = useState<string | null>(null);
  const onFile = async (f: File | undefined) => {
    if (!f) return;
    doneRef.current = true; // 실시간 스캔 멈춤
    setFileMsg('영상 여는 중…');
    try {
      const frames = await framesFromVideoFile(f, setFileMsg);
      setFileMsg('완료! 3D 얼굴을 만들고 있어요');
      onDone(frames);
    } catch (e) {
      doneRef.current = false;
      setFileMsg('✕ ' + (e as Error).message);
    }
  };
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
      const frames = picker.frames();
      setTimeout(() => onDone(frames), 300);
    };

    const picker = new FramePicker(BINS, BIN_TOL);
    pickerRef.current = picker;
    getVideoLandmarker().then((lm) => {
      const tick = () => {
        if (stop || doneRef.current) return;
        const v = videoRef.current;
        if (v && v.readyState >= 2 && v.videoWidth) {
          if (work.width !== v.videoWidth) { work.width = v.videoWidth; work.height = v.videoHeight; }
          wctx.drawImage(v, 0, 0);
          const pts = lm.detectForVideo(work, performance.now()).faceLandmarks[0];
          const r = picker.offer(work, wctx, pts);
          if (!r) {
            setOk(false);
            setMessage(picker.best.size ? '얼굴이 화면에서 벗어났어요. 천천히 돌려 주세요' : '얼굴이 화면에 보이게 해 주세요');
          } else {
            // 가까이 찍든, 가운데가 아니든 그대로 받음. 너무 멀 때만 살짝 안내 (그래도 계속 모음)
            setOk(true);
            const have = picker.best;
            if (have.size !== filledSize.current) { filledSize.current = have.size; setFilled(new Set(have.keys())); }
            const leftMissing = REQUIRED.filter((b) => b > 0 && !have.has(b));
            const rightMissing = REQUIRED.filter((b) => b < 0 && !have.has(b));
            if (r.faceH < 0.18) setMessage('조금 더 가까이 오면 더 선명해요');
            else if (!have.has(0)) setMessage('카메라를 정면으로 봐 주세요');
            else if (leftMissing.length) setMessage('천천히 고개를 왼쪽으로 돌려 주세요  ←');
            else if (rightMissing.length) setMessage('이제 천천히 오른쪽으로 돌려 주세요  →');
            else finish();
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
        <input ref={fileRef} type="file" accept="video/*" hidden onChange={(e) => { onFile(e.target.files?.[0]); e.target.value = ''; }} />
        {fileMsg && (
          <div className="scan-intro upload-progress">
            {!fileMsg.startsWith('✕') && <div className="spinner" />}
            <p><b>{fileMsg.startsWith('✕') ? '영상을 처리하지 못했어요' : '영상 처리 중이에요'}</b><br />{fileMsg.replace(/^✕ /, '')}</p>
            {fileMsg.startsWith('✕') && <button className="primary" onClick={() => fileRef.current?.click()}>다른 영상 올리기</button>}
          </div>
        )}
        {error ? <div className="camera-error">{error}<br /><button className="primary" onClick={() => fileRef.current?.click()}>📁 찍어 둔 영상 올리기</button></div> : <video ref={videoRef} playsInline muted className="mirror" />}
        {!error && <div className={`guide-face ${ok ? 'ok' : ''}`} />}
        {!started && !error && !fileMsg && (
          <div className="scan-intro">
            <p>정면을 본 뒤 고개를 천천히<br />왼쪽 → 오른쪽으로 돌려 주세요<br /><span className="muted small">평소 셀카처럼 가까이 찍어도 괜찮아요</span></p>
            <button className="primary" onClick={() => setStarted(true)}>촬영 시작</button>
            <button className="ghost" onClick={() => fileRef.current?.click()}>📁 찍어 둔 영상 올리기</button>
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

      <p className={`guide-msg ${ok ? 'ok' : ''}`}>{fileMsg ? '화면을 켜 둔 채 잠시 기다려 주세요' : started ? message : '준비되면 시작을 눌러 주세요'}</p>

      <div className="shutter-row">
        <span />
        {canFinishEarly && !doneRef.current ? (
          <button className="ghost" onClick={() => { doneRef.current = true; onDone(pickerRef.current?.frames() ?? []); }}>
            여기까지로 만들기
          </button>
        ) : <span className="muted small">{count}/{REQUIRED.length} 각도</span>}
        <span />
      </div>
    </div>
  );
}
