import { useEffect, useState } from 'react';
import Avatar3D from './components/Avatar3D';
import Closet from './components/Closet';
import PhotoSlots, { BODY_SLOTS, FACE_SLOTS } from './components/PhotoSlots';
import ProfileForm from './components/ProfileForm';
import { dbGet, dbSet } from './lib/db';
import { extractSkinTone } from './lib/image';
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

  // 사진이 바뀌면 피부톤 자동 추출 (사용자가 직접 고른 경우 제외)
  useEffect(() => {
    if (!loaded || !photos.face.front || !style.skinToneAuto) return;
    const extras = Object.values(photos.body).filter(Boolean) as string[];
    extractSkinTone(photos.face.front, extras).then((tone) => {
      if (tone) setStyle((s) => (s.skinToneAuto ? { ...s, skinTone: tone } : s));
    });
  }, [photos, loaded, style.skinToneAuto]);

  const setFace = (k: string, v?: string) => {
    setPhotos((p) => ({ ...p, face: { ...p.face, [k]: v } }));
    if (k === 'front' && v) setStyle((s) => ({ ...s, skinToneAuto: true }));
  };
  const setBody = (k: string, v?: string) => setPhotos((p) => ({ ...p, body: { ...p.body, [k]: v } }));

  if (!loaded) return <div className="splash">FitMe</div>;

  // ---------- 온보딩 ----------
  if (!onboarded) {
    const steps = [
      {
        title: '기본 정보',
        desc: '키·몸무게·체형으로 아바타의 몸을 만들어요.',
        body: <ProfileForm value={profile} onChange={setProfile} />,
        canNext: true,
      },
      {
        title: '얼굴 촬영',
        desc: '정면 · 옆 · 뒤 3장을 찍으면 3D 머리에 입혀지고, 피부톤도 자동으로 추출돼요.',
        body: <PhotoSlots mode="face" slots={FACE_SLOTS} values={photos.face} onChange={setFace} />,
        canNext: !!photos.face.front,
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
              <Avatar3D profile={profile} photos={photos} style={style} />
              <div className="stage-hint">드래그해서 돌려보기 · 핀치로 확대</div>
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
            <h2>얼굴 사진</h2>
            <PhotoSlots mode="face" slots={FACE_SLOTS} values={photos.face} onChange={setFace} />
            <h2>전신 사진 <span className="muted small">선택</span></h2>
            <PhotoSlots mode="body" slots={BODY_SLOTS} values={photos.body} onChange={setBody} />
            <p className="muted small privacy">모든 사진과 정보는 이 기기 안에만 저장되고 서버로 전송되지 않아요.</p>
          </div>
        )}
      </main>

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
