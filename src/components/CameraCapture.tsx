import { useEffect, useRef, useState } from 'react';
import { cropFaceRegion, downscale, fileToDataUrl, flipHorizontal, loadImage } from '../lib/image';
import { checkPose, getVideoLandmarker, type FacePose } from '../lib/faceMesh';

interface Props {
  title: string;
  hint: string;
  mode: 'face' | 'body' | 'cloth';
  /** 얼굴 모드에서 자동 안내/촬영할 자세. back 은 얼굴이 안 보이므로 타이머 촬영 */
  pose?: FacePose | 'back';
  onCapture: (dataUrl: string) => void;
  onClose: () => void;
}

const HOLD_MS = 1200; // 자세가 이만큼 유지되면 자동 촬영

/** 카메라 촬영 모달. 얼굴은 실시간으로 안내하고 자세가 맞으면 자동 촬영 */
export default function CameraCapture({ title, hint, mode, pose, onCapture, onClose }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const [facing, setFacing] = useState<'user' | 'environment'>(mode === 'cloth' ? 'environment' : 'user');
  const [error, setError] = useState<string | null>(null);
  const [timer, setTimer] = useState(pose === 'back' ? 5 : 0);
  const [countdown, setCountdown] = useState<number | null>(null);
  const [guide, setGuide] = useState<{ ok: boolean; message: string } | null>(null);
  const [hold, setHold] = useState(0); // 0~1 자동 촬영 진행도
  const [autoOn, setAutoOn] = useState(true);
  const [flash, setFlash] = useState(false);
  const capturedRef = useRef(false);
  const live = mode === 'face' && (pose === 'front' || pose === 'side');

  useEffect(() => {
    let stream: MediaStream | null = null;
    let stopped = false;
    setError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('이 브라우저에서는 카메라를 쓸 수 없어요. (HTTPS 필요) 앨범에서 사진을 골라 주세요.');
      return;
    }
    navigator.mediaDevices
      .getUserMedia({ video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 1280 } }, audio: false })
      .then((s) => {
        if (stopped) { s.getTracks().forEach((t) => t.stop()); return; }
        stream = s;
        if (videoRef.current) {
          videoRef.current.srcObject = s;
          videoRef.current.play().catch(() => {});
        }
      })
      .catch(() => setError('카메라 권한이 없거나 사용할 수 없어요. 앨범에서 사진을 골라 주세요.'));
    return () => {
      stopped = true;
      stream?.getTracks().forEach((t) => t.stop());
    };
  }, [facing]);

  const finish = async (source: CanvasImageSource, w: number, h: number, flip = false) => {
    let out: string;
    if (mode === 'face') {
      out = cropFaceRegion(source, w, h);
    } else {
      const c = document.createElement('canvas');
      c.width = w; c.height = h;
      c.getContext('2d')!.drawImage(source, 0, 0, w, h);
      out = await downscale(c.toDataURL('image/jpeg', 0.92), 1280);
    }
    // 옆모습은 항상 '코가 왼쪽' 방향으로 통일 (사용자가 방향을 신경 쓸 필요 없게)
    if (flip) out = await flipHorizontal(out);
    onCapture(out);
  };

  const lastFacingRight = useRef(false);
  const shoot = () => {
    const v = videoRef.current;
    if (!v || !v.videoWidth || capturedRef.current) return;
    capturedRef.current = true;
    setFlash(true);
    finish(v, v.videoWidth, v.videoHeight, pose === 'side' && lastFacingRight.current);
  };

  // ---- 실시간 얼굴 안내 + 자동 촬영 ----
  useEffect(() => {
    if (!live || error) return;
    let stop = false;
    let okSince = 0;
    let timeoutId = 0;
    const lumaCanvas = document.createElement('canvas');
    lumaCanvas.width = lumaCanvas.height = 32;
    const lctx = lumaCanvas.getContext('2d', { willReadFrequently: true })!;
    setGuide({ ok: false, message: '얼굴 인식 준비 중…' });

    getVideoLandmarker().then((lm) => {
      const tick = () => {
        if (stop) return;
        const v = videoRef.current;
        if (v && v.readyState >= 2 && v.videoWidth) {
          const res = lm.detectForVideo(v, performance.now());
          const pts = res.faceLandmarks[0];
          let luma: number | null = null;
          if (pts) {
            // 얼굴 가운데 영역 밝기
            const s = Math.min(v.videoWidth, v.videoHeight) * 0.2;
            lctx.drawImage(v, pts[1].x * v.videoWidth - s / 2, pts[1].y * v.videoHeight - s / 2, s, s, 0, 0, 32, 32);
            const d = lctx.getImageData(0, 0, 32, 32).data;
            let sum = 0;
            for (let i = 0; i < d.length; i += 4) sum += d[i] * 0.299 + d[i + 1] * 0.587 + d[i + 2] * 0.114;
            luma = sum / (d.length / 4);
          }
          const c = checkPose(pts, pose as FacePose, v.videoWidth, v.videoHeight, luma);
          setGuide({ ok: c.ok, message: c.message });
          if (c.ok) {
            lastFacingRight.current = !!c.facingRight;
            if (!okSince) okSince = performance.now();
            const p = Math.min(1, (performance.now() - okSince) / HOLD_MS);
            setHold(p);
            if (p >= 1 && autoOnRef.current) { shoot(); return; }
          } else {
            okSince = 0;
            setHold(0);
          }
        }
        timeoutId = window.setTimeout(tick, 120);
      };
      tick();
    }).catch(() => setGuide({ ok: false, message: '자동 인식을 쓸 수 없어요. 셔터를 눌러 찍어 주세요.' }));

    return () => { stop = true; clearTimeout(timeoutId); };
  }, [live, error, pose]); // eslint-disable-line react-hooks/exhaustive-deps

  const autoOnRef = useRef(autoOn);
  autoOnRef.current = autoOn;

  const shootWithTimer = () => {
    if (!timer) return shoot();
    let n = timer;
    setCountdown(n);
    const id = setInterval(() => {
      n -= 1;
      if (n <= 0) { clearInterval(id); setCountdown(null); shoot(); }
      else setCountdown(n);
    }, 1000);
  };

  const onFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const img = await loadImage(await fileToDataUrl(f));
    capturedRef.current = true;
    finish(img, img.width, img.height);
  };

  const ringLen = 2 * Math.PI * 46;

  return (
    <div className="modal">
      <div className="modal-head">
        <button className="ghost" onClick={onClose} aria-label="닫기">✕</button>
        <strong>{title}</strong>
        <button className="ghost" onClick={() => setFacing((f) => (f === 'user' ? 'environment' : 'user'))} aria-label="카메라 전환">⟲</button>
      </div>

      <div className="camera-box">
        {error ? (
          <div className="camera-error">{error}</div>
        ) : (
          <video ref={videoRef} playsInline muted className={facing === 'user' ? 'mirror' : ''} />
        )}
        {!error && mode === 'face' && <div className={`guide-face ${guide?.ok ? 'ok' : ''}`} />}
        {!error && mode === 'body' && <div className="guide-body" />}
        {countdown !== null && <div className="countdown">{countdown}</div>}
        {flash && <div className="flash" />}
      </div>

      {live && guide ? (
        <p className={`guide-msg ${guide.ok ? 'ok' : ''}`}>{guide.message}</p>
      ) : (
        <p className="hint">{hint}</p>
      )}

      <div className="shutter-row">
        <button className="ghost small" onClick={() => fileRef.current?.click()}>앨범</button>
        <button className="shutter-wrap" onClick={shootWithTimer} disabled={!!error} aria-label="촬영">
          <svg viewBox="0 0 100 100">
            <circle cx="50" cy="50" r="46" className="ring-bg" />
            {live && autoOn && (
              <circle cx="50" cy="50" r="46" className="ring-fg"
                strokeDasharray={ringLen} strokeDashoffset={ringLen * (1 - hold)} />
            )}
          </svg>
          <span className="shutter" />
        </button>
        {live ? (
          <button className="ghost small" onClick={() => setAutoOn((a) => !a)}>자동 {autoOn ? '켬' : '끔'}</button>
        ) : (
          <button className="ghost small" onClick={() => setTimer((t) => (t === 0 ? 3 : t === 3 ? 5 : t === 5 ? 10 : 0))}>
            ⏱ {timer ? `${timer}초` : '끔'}
          </button>
        )}
      </div>
      {live && <p className="muted small center">자세가 맞으면 자동으로 찍혀요</p>}
      <input ref={fileRef} type="file" accept="image/*" hidden onChange={onFile} />
    </div>
  );
}
