import { useEffect, useRef, useState } from 'react';
import Avatar3D, { type AvatarView } from './components/Avatar3D';
import Closet from './components/Closet';
import PhotoSlots, { BODY_SLOTS, FACE_SLOTS } from './components/PhotoSlots';
import ProfileForm from './components/ProfileForm';
import VideoScan from './components/VideoScan';
import { processScan, type CapturedFrame } from './lib/faceScan';
import { dbGet, dbSet } from './lib/db';
import { extractSkinTone } from './lib/image';
import { detectFaceLandmarks, LM } from './lib/faceMesh';
import {
  DEFAULT_PROFILE, DEFAULT_STYLE,
  type AvatarStyle, type ClothItem, type Photos, type Profile,
} from './lib/types';

type Tab = 'avatar' | 'closet' | 'me';
const SKIN_PRESETS = ['#f6d7c3', '#eac0a2', '#e0b293', '#c99470', '#a8734f', '#7a4e33', '#4f3222'];
const UNDERWEAR_PRESETS = ['#f2f2f2', '#1d1d20', '#e8c9c0', '#9aa6b8', '#c9a7ff'];

export default function App() {
  const [loaded, setLoaded] = useState(false);
  const [onboarded, setOnboarded] = useState(false);
  const [step, setStep] = useState(0);
  const [tab, setTab] = useState<Tab>('avatar');
  const [profile, setProfile] = useState<Profile>(DEFAULT_PROFILE);
  const [photos, setPhotos] = useState<Photos>({ face: {}, body: {} });
  const [style, setStyle] = useState<AvatarStyle>(DEFAULT_STYLE);
  const [closet, setCloset] = useState<ClothItem[]>([]);
  const [faceStatus, setFaceStatus] = useState<'idle' | 'analyzing' | 'ok' | 'fail' | 'error'>('idle');
  const [scanning, setScanning] = useState(false);
  const [processing, setProcessing] = useState<string | null>(null);
  const viewRef = useRef<((v: AvatarView) => void) | null>(null);
  const [view, setView] = useState<AvatarView>('front');

  // 불러오기
  useEffect(() => {
    (async () => {
      const [p, ph, st, cl, ob] = await Promise.all([
        dbGet<Profile>('profile'), dbGet<Photos>('photos'), dbGet<AvatarStyle>('style'),
        dbGet<ClothItem[]>('closet'), dbGet<boolean>('onboarded'),
      ]);
      if (p) setProfile(p);
      if (ph) setPhotos(ph);
      if (st) setStyle(st);
      if (cl) setCloset(cl);
      setOnboarded(!!ob);
      setLoaded(true);
    })();
  }, []);

  // 저장
  useEffect(() => { if (loaded) dbSet('profile', profile); }, [profile, loaded]);
  useEffect(() => { if (loaded) dbSet('photos', photos); }, [photos, loaded]);
  useEffect(() => { if (loaded) dbSet('style', style); }, [style, loaded]);
  useEffect(() => { if (loaded) dbSet('closet', closet); }, [closet, loaded]);
  useEffect(() => { if (loaded) dbSet('onboarded', onboarded); }, [onboarded, loaded]);

  // 정면 사진이 새로 들어오면 얼굴 3D 랜드마크 분석
  useEffect(() => {
    const front = photos.face.front;
    if (!loaded) return;
    if (!front) { setFaceStatus('idle'); return; }
    if (photos.frontLandmarks !== undefined) { setFaceStatus(photos.frontLandmarks ? 'ok' : 'fail'); return; }
    let cancelled = false;
    setFaceStatus('analyzing');
    detectFaceLandmarks(front)
      .then((lm) => {
        if (cancelled) return;
        setPhotos((p) => (p.face.front === front ? { ...p, frontLandmarks: lm } : p));
      })
      .catch((e) => { console.error(e); if (!cancelled) setFaceStatus('error'); });
    return () => { cancelled = true; };
  }, [photos.face.front, photos.frontLandmarks, loaded]);

  // 사진이 바뀌면 피부톤 자동 추출 (사용자가 직접 고른 경우 제외)
  useEffect(() => {
    if (!loaded || !photos.face.front || !style.skinToneAuto) return;
    if (photos.frontLandmarks === undefined) return; // 랜드마크 분석 후 정확한 위치에서 추출
    const extras = Object.values(photos.body).filter(Boolean) as string[];
    const lm = photos.frontLandmarks;
    const points = lm
      ? [LM.rightCheek, LM.leftCheek, LM.forehead].map((i) => [lm[i * 3], lm[i * 3 + 1]] as [number, number])
      : undefined;
    extractSkinTone(photos.face.front, extras, points).then((tone) => {
      if (tone) setStyle((s) => (s.skinToneAuto ? { ...s, skinTone: tone } : s));
    });
  }, [photos, loaded, style.skinToneAuto]);

  const faceStatusText = {
    idle: null,
    analyzing: '얼굴 형태 분석 중… (처음 한 번은 모델을 불러와서 몇 초 걸려요)',
    ok: '얼굴 3D 형태 인식 완료',
    fail: '얼굴을 찾지 못했어요. 밝은 곳에서 정면을 보고 다시 찍어 주세요.',
    error: '얼굴 분석 모델을 불러오지 못했어요. 네트워크를 확인해 주세요.',
  }[faceStatus];

  const setFace = (k: string, v?: string) => {
    setPhotos((p) => ({
      ...p,
      face: { ...p.face, [k]: v },
      // 정면 사진이 바뀌면 랜드마크 다시 분석 (영상 스캔 결과는 더 이상 맞지 않으므로 제거)
      ...(k === 'front' ? { frontLandmarks: undefined, scan: undefined } : {}),
    }));
    if (k === 'front' && v) setStyle((s) => ({ ...s, skinToneAuto: true }));
  };
  const onScanDone = async (frames: CapturedFrame[]) => {
    setScanning(false);
    setProcessing('3D 얼굴 만드는 중…');
    try {
      const r = await processScan(frames, (m) => setProcessing(m));
      setPhotos((p) => ({
        ...p,
        // 옆/뒤는 다각도 데이터가 직접 채우므로, 스캔 프레임(약 30°)을 옆모습 사진으로 쓰지 않음
        face: { ...p.face, front: r.front },
        frontLandmarks: r.frontLandmarks,
        scan: r.scan,
      }));
      setStyle((s) => ({ ...s, skinToneAuto: true }));
    } catch (e) {
      console.error(e);
      alert('스캔 처리에 실패했어요. 밝은 곳에서 다시 시도해 주세요.');
    } finally {
      setProcessing(null);
    }
  };

  /** 얼굴 등록: 영상 스캔(추천) + 사진 촬영(대안) */
  const faceSection = (
    <>
      <button className="primary cta" onClick={() => setScanning(true)}>
        🎥 {photos.scan ? '영상으로 다시 스캔' : '영상으로 얼굴 스캔 (추천)'}
      </button>
      <p className="muted small scan-note">
        {photos.scan
          ? `✓ ${photos.scan.frames.length}개 각도로 만든 3D 얼굴이에요`
          : '고개를 천천히 좌우로 돌리기만 하면 돼요. 여러 각도를 써서 실제 얼굴 모양을 측정해요.'}
      </p>
      <details className="alt">
        <summary>사진으로 찍기</summary>
        <PhotoSlots mode="face" slots={FACE_SLOTS} values={photos.face} onChange={setFace} />
      </details>
      {faceStatusText && !photos.scan && <p className={`status ${faceStatus}`}>{faceStatusText}</p>}
    </>
  );

  const overlays = (
    <>
      {scanning && <VideoScan onDone={onScanDone} onClose={() => setScanning(false)} />}
      {processing && (
        <div className="modal processing">
          <div className="spinner" />
          <p>{processing}</p>
          <p className="muted small">처음 한 번은 10초 정도 걸려요</p>
        </div>
      )}
    </>
  );

  const setBody = (k: string, v?: string) => setPhotos((p) => ({ ...p, body: { ...p.body, [k]: v } }));

  if (!loaded) return <div className="splash">FitMe</div>;

  // ---------- 온보딩 ----------
  if (!onboarded) {
    const steps = [
      {
        title: '기본 정보',
        desc: '키와 몸무게, 비슷한 체형만 골라 주세요.',
        body: <ProfileForm value={profile} onChange={setProfile} />,
        canNext: true,
      },
      {
        title: '얼굴 촬영',
        desc: '화면 안내만 따라 하면 돼요.',
        body: faceSection,
        canNext: !!photos.face.front && faceStatus !== 'analyzing',
      },
      {
        title: '전신 촬영 (선택)',
        desc: '전신 사진이 있으면 피부톤을 더 정확하게 잡아요. 건너뛰어도 괜찮아요.',
        body: <PhotoSlots mode="body" slots={BODY_SLOTS} values={photos.body} onChange={setBody} />,
        canNext: true,
      },
    ];
    const cur = steps[step];
    return (
      <div className="app onboarding">
        <div className="progress">{steps.map((_, i) => <i key={i} className={i <= step ? 'on' : ''} />)}</div>
        <h1>{cur.title}</h1>
        <p className="muted">{cur.desc}</p>
        <div className="onb-preview">
          <Avatar3D profile={profile} photos={photos} style={style} autoRotate />
        </div>
        {cur.body}
        {overlays}
        <div className="onb-nav">
          {step > 0 && <button className="ghost" onClick={() => setStep(step - 1)}>이전</button>}
          {step === 1 && !photos.face.front && <span className="muted small">정면 사진은 필수예요</span>}
          <button className="primary" disabled={!cur.canNext}
            onClick={() => (step < steps.length - 1 ? setStep(step + 1) : setOnboarded(true))}>
            {step < steps.length - 1 ? '다음' : (Object.values(photos.body).some(Boolean) ? '아바타 만들기' : '건너뛰고 완성')}
          </button>
        </div>
      </div>
    );
  }

  // ---------- 메인 ----------
  return (
    <div className="app">
      <header className="top">
        <strong>FitMe</strong>
        <span className="muted small">
          {profile.heightCm}cm · {profile.weightKg}kg
        </span>
      </header>

      <main>
        {tab === 'avatar' && (
          <div className="avatar-page">
            <div className="stage">
              <Avatar3D profile={profile} photos={photos} style={style} viewRef={viewRef} />
              <div className="view-btns">
                {([['front', '정면'], ['side', '옆'], ['back', '뒤'], ['face', '얼굴']] as const).map(([k, l]) => (
                  <button key={k} className={view === k ? 'on' : ''} onClick={() => { setView(k); viewRef.current?.(k); }}>{l}</button>
                ))}
              </div>
              <div className="stage-hint">손가락으로 돌려보기 · 두 손가락으로 확대</div>
            </div>
            <section className="panel">
              <div className="field">
                <span>피부톤 {style.skinToneAuto && <em className="badge">사진에서 추출</em>}</span>
                <div className="swatches">
                  {SKIN_PRESETS.map((c) => (
                    <button key={c} className={style.skinTone === c ? 'sw on' : 'sw'} style={{ background: c }}
                      onClick={() => setStyle({ ...style, skinTone: c, skinToneAuto: false })} />
                  ))}
                  <input type="color" value={style.skinTone}
                    onChange={(e) => setStyle({ ...style, skinTone: e.target.value, skinToneAuto: false })} />
                  {photos.face.front && !style.skinToneAuto && (
                    <button className="ghost small" onClick={() => setStyle({ ...style, skinToneAuto: true })}>자동</button>
                  )}
                </div>
              </div>
              <div className="field">
                <span>속옷 색상</span>
                <div className="swatches">
                  {UNDERWEAR_PRESETS.map((c) => (
                    <button key={c} className={style.underwearColor === c ? 'sw on' : 'sw'} style={{ background: c }}
                      onClick={() => setStyle({ ...style, underwearColor: c })} />
                  ))}
                </div>
              </div>
            </section>
          </div>
        )}

        {tab === 'closet' && <Closet items={closet} onChange={setCloset} />}

        {tab === 'me' && (
          <div className="me-page">
            <h2>신체 정보</h2>
            <ProfileForm value={profile} onChange={setProfile} />
            <h2>얼굴</h2>
            {faceSection}
            <h2>전신 사진 <span className="muted small">선택</span></h2>
            <PhotoSlots mode="body" slots={BODY_SLOTS} values={photos.body} onChange={setBody} />
            <p className="muted small privacy">모든 사진과 정보는 이 기기 안에만 저장되고 서버로 전송되지 않아요.</p>
          </div>
        )}
      </main>

      {overlays}
      <nav className="tabbar">
        {([['avatar', '아바타', '🧍'], ['closet', '옷장', '👕'], ['me', '내 정보', '⚙︎']] as const).map(([k, l, i]) => (
          <button key={k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>
            <span className="ic">{i}</span>{l}
          </button>
        ))}
      </nav>
    </div>
  );
}
