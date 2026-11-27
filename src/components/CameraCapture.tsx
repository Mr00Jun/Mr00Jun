import { useEffect, useRef, useState } from 'react';
import { cropFaceRegion, downscale, fileToDataUrl, loadImage } from '../lib/image';

interface Props {
  title: string;
  hint: string;
  mode: 'face' | 'body' | 'cloth';
  onCapture: (dataUrl: string) => void;
  onClose: () => void;
}

/** 카메라 촬영 모달. 카메라를 쓸 수 없으면 앨범 업로드로 대체 */
export default function CameraCapture({ title, hint, mode, onCapture, onClose }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const [facing, setFacing] = useState<'user' | 'environment'>(mode === 'cloth' ? 'environment' : 'user');
  const [error, setError] = useState<string | null>(null);
  const [timer, setTimer] = useState(0);
  const [countdown, setCountdown] = useState<number | null>(null);

  useEffect(() => {
    let stream: MediaStream | null = null;
    let stopped = false;
    setError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('이 브라우저에서는 카메라를 쓸 수 없어요. (HTTPS 필요) 사진을 업로드해 주세요.');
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
      .catch(() => setError('카메라 권한이 없거나 사용할 수 없어요. 사진을 업로드해 주세요.'));
    return () => {
      stopped = true;
      stream?.getTracks().forEach((t) => t.stop());
    };
  }, [facing]);

  const finish = async (source: CanvasImageSource, w: number, h: number) => {
    if (mode === 'face') {
      onCapture(cropFaceRegion(source, w, h));
    } else {
      const c = document.createElement('canvas');
      c.width = w; c.height = h;
      c.getContext('2d')!.drawImage(source, 0, 0, w, h);
      onCapture(await downscale(c.toDataURL('image/jpeg', 0.92), 1280));
    }
  };

  const shoot = () => {
    const v = videoRef.current;
    if (!v || !v.videoWidth) return;
    finish(v, v.videoWidth, v.videoHeight);
  };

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
    finish(img, img.width, img.height);
  };

  return (
    <div className="modal">
      <div className="modal-head">
        <button className="ghost" onClick={onClose}>✕</button>
        <strong>{title}</strong>
        <button className="ghost" onClick={() => setFacing((f) => (f === 'user' ? 'environment' : 'user'))} title="카메라 전환">⟲</button>
      </div>

      <div className="camera-box">
        {error ? (
          <div className="camera-error">{error}</div>
        ) : (
          <video ref={videoRef} playsInline muted className={facing === 'user' ? 'mirror' : ''} />
        )}
        {!error && mode === 'face' && <div className="guide-face" />}
        {!error && mode === 'body' && <div className="guide-body" />}
        {countdown !== null && <div className="countdown">{countdown}</div>}
      </div>

      <p className="hint">{hint}</p>

      <div className="shutter-row">
        <button className="ghost small" onClick={() => fileRef.current?.click()}>앨범</button>
        <button className="shutter" onClick={shootWithTimer} disabled={!!error} aria-label="촬영" />
        <button className="ghost small" onClick={() => setTimer((t) => (t === 0 ? 3 : t === 3 ? 10 : 0))}>
          ⏱ {timer ? `${timer}초` : '끔'}
        </button>
      </div>
      <input ref={fileRef} type="file" accept="image/*" hidden onChange={onFile} />
    </div>
  );
}
