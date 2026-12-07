import { useEffect, useRef, useState } from 'react';
import { bodyYaw, getPoseLandmarker } from '../lib/pose';

export interface BodyFrame {
  canvas: HTMLCanvasElement;
  pts: number[]; // 33 * [x, y, visibility] (정규화)
  world: number[]; // 33 * [x, y, z] (미터)
  yaw: number;
}

interface Props {
  /** 찍어 둔 영상 파일로 바로 시작 */
  file?: File | null;
  onDone: (frames: BodyFrame[]) => void;
  onClose: () => void;
}

const STEP = 15; // 15° 마다 한 장 → 한 바퀴 24장
const BINS = Array.from({ length: 360 / STEP }, (_, i) => i * STEP);
const TOL = 5;
/** 찍어 둔 영상은 프레임이 많으니 7.5° 마다 (48장) → 3D 가 더 선명 */
const FILE_BINS = Array.from({ length: 48 }, (_, i) => i * 7.5);
const NEED = 20; // 24칸 중 이만큼 모이면 자동 완료

/**
 * 전신 스캔: 도와주는 사람이 내 주위를 한 바퀴 돌며 찍거나,
 * 휴대폰을 세워두고 내가 제자리에서 천천히 한 바퀴 돈다. (팔을 살짝 벌리고 가만히)
 */
export default function BodyScan({ onDone, onClose, file }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [facing, setFacing] = useState<'environment' | 'user'>('environment');
  const [error, setError] = useState<string | null>(null);
  const [started, setStarted] = useState(false);
  const [countdown, setCountdown] = useState<number | null>(null);
  const [msg, setMsg] = useState('');
  const [ok, setOk] = useState(false);
  const [filled, setFilled] = useState<Set<number>>(new Set());
  const best = useRef(new Map<number, { f: BodyFrame; score: number }>());
  const done = useRef(false);
  // 찍어 둔 영상 파일로 스캔 (카메라 대신)
  const [fileUrl, setFileUrl] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const fileMode = useRef(false);
  const pickFile = async (f?: Blob) => {
    if (!f) return;
    fileMode.current = true;
    setError(null);
    setStarted(true);
    setMsg('영상 여는 중…');
    let blob: Blob = f;
    try {
      const { canPlay, toPlayableMp4 } = await import('../lib/framePick');
      if (!(await canPlay(f))) blob = await toPlayableMp4(f, setMsg);
    } catch (e) {
      console.warn('[bodyscan] convert', e);
      setError('이 영상을 열 수 없어요. 카메라 설정에서 \'고효율 동영상\'을 끄고 다시 찍어 주세요.');
      return;
    }
    setFileUrl(URL.createObjectURL(blob));
  };
  useEffect(() => { if (file) pickFile(file); }, [file]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!fileUrl) return;
    const v = videoRef.current;
    if (!v) return;
    v.srcObject = null;
    v.src = fileUrl;
    v.muted = true;
    v.playbackRate = 0.5; // 천천히 재생해야 몸 인식이 모든 각도를 따라감
    v.onloadedmetadata = () => { v.playbackRate = 0.5; v.play().catch(() => setError('영상을 재생하지 못했어요. mp4 영상을 올려 주세요.')); };
    v.onerror = () => setError('이 영상은 열 수 없어요. 휴대폰 기본 카메라로 찍은 mp4 영상을 올려 주세요.');
    v.onended = () => {
      if (done.current) return;
      const n = best.current.size;
      if (n >= 8) finish();
      else setError(`영상에서 몸 각도를 ${n}개밖에 못 찾았어요 (8개 이상 필요).\n\n· 머리부터 발끝까지 화면에 다 나오게\n· 휴대폰을 세워 두고 2~3m 떨어져서\n· 제자리에서 천천히 한 바퀴 (10~20초)\n찍은 영상을 올려 주세요.`);
    };
    return () => { URL.revokeObjectURL(fileUrl); };
  }, [fileUrl]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (fileUrl) return;
    let stream: MediaStream | null = null, stopped = false;
    navigator.mediaDevices?.getUserMedia({ video: { facingMode: facing, width: { ideal: 1920 }, height: { ideal: 1440 } }, audio: false })
      .then((s) => {
        if (stopped) { s.getTracks().forEach((t) => t.stop()); return; }
        stream = s;
        if (videoRef.current) { videoRef.current.srcObject = s; videoRef.current.play().catch(() => {}); }
      })
      .catch(() => setError('카메라를 쓸 수 없어요. (HTTPS·권한 확인)'));
    if (!navigator.mediaDevices) setError('이 브라우저에서는 카메라를 쓸 수 없어요.');
    getPoseLandmarker('VIDEO').catch(() => {});
    return () => { stopped = true; stream?.getTracks().forEach((t) => t.stop()); };
  }, [facing, fileUrl]);

  const finish = () => {
    if (done.current) return;
    done.current = true;
    setMsg('완료! 처리 중…');
    onDone([...best.current.values()].map((b) => b.f));
  };

  useEffect(() => {
    if (!started || error) return;
    let stop = false, tid = 0, prevYaw: number | null = null;
    const work = document.createElement('canvas');
    const wctx = work.getContext('2d', { willReadFrequently: true })!;
    getPoseLandmarker('VIDEO').then((pl) => {
      const tick = () => {
        if (stop || done.current) return;
        const v = videoRef.current;
        // 영상 파일 모드인데 아직 변환 중이면 카메라 화면은 쓰지 않음
        if (v && v.readyState >= 2 && v.videoWidth && !(fileMode.current && !v.src)) {
          if (work.width !== v.videoWidth) { work.width = v.videoWidth; work.height = v.videoHeight; }
          wctx.drawImage(v, 0, 0);
          const res = pl.detectForVideo(work, performance.now());
          const p = res.landmarks[0], w = res.worldLandmarks[0];
          if (!p || !w) { setOk(false); setMsg('사람이 화면에 보이게 해 주세요'); }
          else {
            const vis = (i: number) => p[i].visibility ?? 1;
            const headTop = Math.min(p[0].y, p[7].y, p[8].y) - 0.08, bottom = Math.max(p[29].y, p[30].y, p[31].y, p[32].y);
            // 얼굴은 얼굴 스캔에서 가져오므로, 머리가 살짝 잘려도 어깨부터 발까지 보이면 OK
            const shTop = Math.min(p[11].y, p[12].y);
            const headIn = headTop >= 0.01;
            const top = headIn ? headTop : shTop - 0.12;
            const bodyIn = headIn || (shTop > 0.03 && Math.min(vis(11), vis(12)) > 0.5);
            if (!bodyIn || bottom > 0.99 || Math.max(vis(27), vis(28)) < 0.3) { setOk(false); setMsg('어깨부터 발끝까지 화면에 다 들어오게 해 주세요 (머리까지 나오면 더 좋아요)'); }
            else if (bottom - top < 0.55) { setOk(false); setMsg('조금 더 가까이 와 주세요 (몸이 화면 높이의 70% 정도)'); }
            else {
              setOk(true);
              const yaw = bodyYaw(w, prevYaw, vis(0));
              prevYaw = yaw;
              const bins = fileMode.current ? FILE_BINS : BINS, tol = fileMode.current ? 3.75 : TOL;
              const bin = bins.reduce((b, c) => (Math.abs((((c - yaw) % 360) + 540) % 360 - 180) < Math.abs((((b - yaw) % 360) + 540) % 360 - 180) ? c : b), 0);
              const dist = Math.abs((((bin - yaw) % 360) + 540) % 360 - 180);
              if (dist <= tol) {
                const prev = best.current.get(bin);
                if (!prev || -dist > prev.score) {
                  const s = Math.min(1, 1280 / Math.max(work.width, work.height));
                  const snap = document.createElement('canvas');
                  snap.width = Math.round(work.width * s); snap.height = Math.round(work.height * s);
                  snap.getContext('2d')!.drawImage(work, 0, 0, snap.width, snap.height);
                  const pts: number[] = [], world: number[] = [];
                  p.forEach((q) => pts.push(q.x, q.y, q.visibility ?? 1));
                  w.forEach((q) => world.push(q.x, q.y, q.z));
                  best.current.set(bin, { f: { canvas: snap, pts, world, yaw }, score: -dist });
                  if (!prev) setFilled(new Set(best.current.keys()));
                }
              }
              const n = best.current.size;
              if (fileMode.current) setMsg(`${n}개 각도 모음 (${Math.round(yaw)}°)`);
              else setMsg(n >= NEED ? '완료!' : `천천히 계속 돌아 주세요 (${Math.round(yaw)}°) — 팔은 살짝 벌린 채 가만히`);
              if (!fileMode.current && n >= NEED) finish();
            }
          }
        }
        tid = window.setTimeout(tick, 110);
      };
      tick();
    }).catch(() => setError('몸 인식 모델을 불러오지 못했어요.'));
    return () => { stop = true; clearTimeout(tid); };
  }, [started, error]); // eslint-disable-line react-hooks/exhaustive-deps

  const start = (delay: number) => {
    if (!delay) { setStarted(true); return; }
    let n = delay;
    setCountdown(n);
    const id = setInterval(() => { n -= 1; if (n <= 0) { clearInterval(id); setCountdown(null); setStarted(true); } else setCountdown(n); }, 1000);
  };

  const R = 46, C = 2 * Math.PI * R, seg = C / BINS.length;
  return (
    <div className="modal">
      <div className="modal-head">
        <button className="ghost" onClick={onClose} aria-label="닫기">✕</button>
        <strong>전신 스캔</strong>
        <button className="ghost" onClick={() => setFacing((f) => (f === 'user' ? 'environment' : 'user'))} aria-label="카메라 전환">⟲</button>
      </div>
      <div className="camera-box tall">
        {error ? (
          <div className="camera-error" style={{ whiteSpace: 'pre-line' }}>
            {error}
            <div className="row-btns" style={{ marginTop: 12 }}><button className="primary" onClick={() => fileRef.current?.click()}>🎞️ 영상 파일 올리기</button></div>
          </div>
        ) : <video ref={videoRef} playsInline muted className={facing === 'user' && !fileUrl ? 'mirror' : ''} />}
        <input ref={fileRef} type="file" accept="video/*" hidden onChange={(e) => { pickFile(e.target.files?.[0]); e.target.value = ''; }} />
        {!error && <div className={`guide-body ${ok ? 'ok' : ''}`} />}
        {countdown !== null && <div className="countdown">{countdown}</div>}
        {!started && countdown === null && !error && (
          <div className="scan-intro">
            <p>
              <b>몸에 붙는 옷</b>을 입고 <b>팔을 살짝 벌린 채</b> 가만히 서 주세요.<br />
              도와주는 사람이 휴대폰을 들고 <b>내 주위를 천천히 한 바퀴</b> 돌아요.<br />
              <span className="muted small">혼자라면: 휴대폰을 세워두고 제자리에서 천천히 한 바퀴 돌기</span>
            </p>
            <div className="row-btns">
              <button className="primary" onClick={() => start(0)}>찍어줄 사람 있음</button>
              <button className="ghost" onClick={() => { setFacing('user'); start(8); }}>혼자 (8초 후 시작)</button>
            </div>
            <button className="ghost wide" onClick={() => fileRef.current?.click()}>🎞️ 찍어 둔 영상 올리기</button>
            <span className="muted small">한 바퀴 도는 전신 영상 · 휴대폰 안에서만 처리하고 어디에도 보내지 않아요</span>
          </div>
        )}
      </div>
      <div className="body-ring">
        <svg viewBox="0 0 100 100" aria-label={`${filled.size}/${BINS.length}`}>
          {BINS.map((b, i) => (
            <circle key={b} cx="50" cy="50" r={R} fill="none" strokeWidth="7"
              className={[...filled].some((x) => Math.abs((((x - b) % 360) + 540) % 360 - 180) < 7.6) ? 'on' : ''}
              strokeDasharray={`${seg - 1.5} ${C - seg + 1.5}`} strokeDashoffset={-i * seg + C / 4} />
          ))}
          <text x="50" y="55" textAnchor="middle">{filled.size}/{fileUrl ? FILE_BINS.length : BINS.length}</text>
        </svg>
        <p className={`guide-msg ${ok ? 'ok' : ''}`}>{started ? (fileUrl && !msg.startsWith('완료') ? `영상 읽는 중 · ${msg}` : msg) : '준비되면 시작하거나 영상을 올려 주세요'}</p>
      </div>
      {!fileUrl && (
        <div className="shutter-row"><button className="ghost" onClick={() => fileRef.current?.click()}>🎞️ 찍어 둔 영상 올리기</button></div>
      )}
      {started && filled.size >= 12 && !done.current && (
        <div className="shutter-row"><button className="ghost" onClick={finish}>여기까지로 만들기</button></div>
      )}
    </div>
  );
}
