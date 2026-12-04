import { useEffect, useRef, useState } from 'react';
import CameraCapture from './CameraCapture';
import { fileToDataUrl, removeBackground } from '../lib/image';
import { analyzeGarment, type GarmentKind } from '../lib/garment';
import { photoTo3d, type Model3D } from '../lib/photoTo3d';
import Model3DViewer from './Model3DViewer';
import { tryOn, tryOnReady, warmTryOn, type TryOnCategory, type TryOnConfig } from '../lib/tryon';
import { bestBodyFrames, type BodyPick } from '../lib/bodyFromVideo';
import { CLOTH_CATEGORIES, type ClothCategory, type ClothItem, type Look, type Profile } from '../lib/types';
import { checkFullBody, makeFullBody, type FullBodyCheck } from '../lib/fullBody';
import { buildBodyDataset, dressBodyScan, type BodyScanData } from '../lib/bodyScan';

interface Props {
  /** clothes = 옷장, looks = 입어본 결과 모음 */
  mode: 'clothes' | 'looks';
  onShowLooks: () => void;
  items: ClothItem[];
  onChange: (items: ClothItem[]) => void;
  looks: Look[];
  onLooksChange: (looks: Look[]) => void;
  /** 내 전신 사진 (입어보기에 사용) */
  myPhoto: string | null;
  onMyPhoto: (p: string) => void;
  tryCfg: TryOnConfig;
  onOpenSettings: () => void;
  /** 전신 스캔 (3D 로 입어보기에 사용) */
  bodyScan: BodyScanData | null;
  /** 옷 입힌 학습 데이터 → 앱 안에서 학습/적용. 불가능하면 false (→ zip 저장) */
  onDressedDataset?: (zip: Uint8Array, label: string) => Promise<boolean>;
  /** 내 3D 아바타에 바로 입히기 (서버 없이) */
  onWear?: (item: ClothItem) => void;
  /** 얼굴 스캔 정면 얼굴 (전신 사진 만들기용) */
  facePhoto?: string | null;
  profile?: Profile;
}

interface DraftPiece { image: string; name: string; category: ClothCategory; keep: boolean; box?: [number, number, number, number] }

const KIND_TO_CAT: Record<GarmentKind, ClothCategory> = { top: 'top', bottom: 'bottom', dress: 'dress' };
const CAT_TO_TRYON: Partial<Record<ClothCategory, TryOnCategory>> = { top: 'tops', outer: 'tops', bottom: 'bottoms', set: 'one-pieces', dress: 'one-pieces' };
const uid = () => crypto.randomUUID?.() ?? String(Date.now() + Math.random());

const VIEWS_3D = 12;

export default function Closet({ mode, onShowLooks, items, onChange, looks, onLooksChange, myPhoto, onMyPhoto, tryCfg, onOpenSettings, bodyScan, onDressedDataset, onWear, facePhoto, profile }: Props) {
  const view = mode;
  const setView = (v: 'clothes' | 'looks') => { if (v === 'looks') onShowLooks(); };
  const [pickFor, setPickFor] = useState<ClothItem | null>(null);
  const [filter, setFilter] = useState<ClothCategory | 'all'>('all');
  const [busy, setBusy] = useState<string | null>(null);
  const [draft, setDraft] = useState<{ source: string; pieces: DraftPiece[]; message: string } | null>(null);
  const [capturing, setCapturing] = useState(false);
  const [fitting, setFitting] = useState<{ status: string; result?: string; itemIds: string[]; error?: string } | null>(null);
  const [chainPick, setChainPick] = useState(false);
  // ---- 내 얼굴로 전신 사진 만들기 ----
  const [fb, setFb] = useState<{ check?: FullBodyCheck; checking?: boolean; status?: string; result?: string; error?: string } | null>(null);
  const openFullBody = async () => {
    if (!profile) return;
    setFb({ checking: true });
    const check = await checkFullBody(facePhoto ?? null, profile);
    setFb({ check });
  };
  const runFullBody = async () => {
    if (!facePhoto || !profile) return;
    setFb((f) => ({ ...f, status: '시작하는 중', error: undefined }));
    try {
      const r = await makeFullBody(facePhoto, profile, { token: tryCfg.hfToken || undefined, onStatus: (status) => setFb((f) => f && { ...f, status }) });
      setFb((f) => ({ ...f, status: undefined, result: r.image }));
    } catch (e) {
      setFb((f) => ({ ...f, status: undefined, error: (e as Error).message }));
    }
  };
  const [m3d, setM3d] = useState<{ status: string; model?: Model3D; error?: string } | null>(null);
  const make3d = async (img: string) => {
    setM3d({ status: '준비 중' });
    try {
      const blob = await (await fetch(img)).blob();
      const model = await photoTo3d(blob, { token: tryCfg.hfToken || undefined, onStatus: (status) => setM3d((m) => m && { ...m, status }) });
      setM3d({ status: '완료', model });
    } catch (e) {
      setM3d({ status: '실패', error: (e as Error).message });
    }
  };
  const shopRef = useRef<HTMLInputElement>(null);
  const vidRef = useRef<HTMLInputElement>(null);
  // ---- 전신 영상 → 가장 좋은 전신 장면 ----
  const [vpick, setVpick] = useState<{ status?: string; picks?: BodyPick[]; error?: string } | null>(null);
  const fromVideo = async (f: File) => {
    setVpick({ status: '영상 여는 중' });
    try {
      const picks = await bestBodyFrames(f, (status) => setVpick({ status }));
      setVpick({ picks });
    } catch (e) {
      setVpick({ error: (e as Error).message });
    }
  };
  // 입어보기 경과 시간
  const [t0, setT0] = useState(0);
  const [, tick] = useState(0);
  const waiting = !!fitting && !fitting.result && !fitting.error;
  useEffect(() => {
    if (!waiting) return;
    const id = setInterval(() => tick((x) => x + 1), 1000);
    return () => clearInterval(id);
  }, [waiting]);
  // 옷장을 열면 입어보기 서버를 미리 깨워 둠 (첫 입히기가 빨라짐)
  useEffect(() => { if (view === 'clothes' && myPhoto) warmTryOn(tryCfg, 'tops'); }, [view, myPhoto, tryCfg]);
  const meRef = useRef<HTMLInputElement>(null);

  // ---- 쇼핑몰 사진 → 옷만 자동 추출 ----
  const addFromPhoto = async (src: string) => {
    setBusy('옷을 찾는 중…');
    try {
      const r = await analyzeGarment(src);
      const top = r.pieces.find((p) => p.kind === 'top'), bottom = r.pieces.find((p) => p.kind === 'bottom');
      const setPiece = top && bottom ? await joinPieces(top, bottom) : null;
      setDraft({
        source: src,
        message: setPiece ? `${r.message} · 위아래 한 벌로 한 번에 입히려면 '상하의 세트'를 쓰세요` : r.message,
        pieces: [...(setPiece ? [{ image: setPiece.image, box: setPiece.box, keep: true, category: 'set' as ClothCategory, name: '상하의 세트' }] : []), ...r.pieces.map((p) => ({
          image: p.image,
          box: p.box,
          keep: true,
          category: KIND_TO_CAT[p.kind],
          name: p.kind === 'top' ? '상의' : p.kind === 'bottom' ? '하의' : '원피스',
        }))],
      });
    } catch (e) {
      alert((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const saveDraft = () => {
    if (!draft) return;
    const now = Date.now();
    const added = draft.pieces.filter((p) => p.keep).map<ClothItem>((p) => ({
      id: uid(), name: p.name.trim() || CLOTH_CATEGORIES[p.category], category: p.category,
      image: p.image, source: draft.source, box: p.box, createdAt: now,
    }));
    onChange([...added, ...items]);
    setDraft(null);
  };

  // ---- 실사 입어보기 ----
  const fit = async (item: ClothItem, base?: { image: string; itemIds: string[] }) => {
    if (!tryOnReady(tryCfg)) { onOpenSettings(); return; }
    const person = base?.image ?? myPhoto;
    if (!person) { alert('먼저 내 전신 사진을 등록해 주세요.'); return; }
    const category = CAT_TO_TRYON[item.category];
    if (!category) { alert('신발/액세서리는 아직 입어보기를 지원하지 않아요.'); return; }
    const itemIds = [...(base?.itemIds ?? []), item.id];
    setFitting({ status: '사진 보내는 중', itemIds });
    setT0(Date.now());
    try {
      const result = await tryOn(tryCfg, {
        person, garment: item.source ?? item.image, garmentCut: item.image, category,
        onStatus: (status) => setFitting((f) => f && { ...f, status }),
      });
      setFitting({ status: '완료', result, itemIds });
    } catch (e) {
      setFitting({ status: '실패', itemIds, error: (e as Error).message });
    }
  };

  // ---- 3D 로 입어보기: 전신 스캔 모든 방향에 입힘 → Brush 학습 데이터 ----
  const [plan3d, setPlan3d] = useState<string[] | null>(null);
  const run3d = async (ids: string[]) => {
    setPlan3d(null);
    if (!bodyScan) return;
    const garments = ids.map((id) => items.find((i) => i.id === id)!).filter(Boolean);
    setBusy('3D 입어보기 준비 중…');
    try {
      const r = await dressBodyScan(bodyScan, async (person) => {
        let img = person;
        for (const g of garments) {
          img = await tryOn(tryCfg, { person: img, garment: g.source ?? g.image, garmentCut: g.image, category: CAT_TO_TRYON[g.category] ?? 'auto' });
        }
        return img;
      }, VIEWS_3D, (m) => setBusy(m));
      setBusy('학습 데이터 만드는 중…');
      const zip = await buildBodyDataset(r.scan);
      setBusy(null);
      const label = garments.map((g) => g.name).join(' + ');
      if (onDressedDataset && await onDressedDataset(zip, label)) return;
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([zip as BlobPart], { type: 'application/zip' }));
      a.download = `fitme-dressed-${garments.map((g) => g.name).join('-')}.zip`;
      a.click();
      alert(`옷 입힌 ${r.used}개 방향으로 학습 데이터를 만들었어요${r.failed ? ` (실패 ${r.failed}개 방향 제외)` : ''}.\n\nBrush 앱에서 이 zip 을 학습한 뒤 Export 한 .ply 를 '내 정보 → 전신 실사 파일 불러오기'로 올리면, 옷 입은 실사 3D 가 아바타에 적용돼요.`);
    } catch (e) {
      alert((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const shown = filter === 'all' ? items : items.filter((i) => i.category === filter);

  return (
    <div className="closet">
      {/* 내 사진 */}
      {view === 'clothes' && <div className="me-card">
        <button className="me-thumb" onClick={() => meRef.current?.click()}>
          {myPhoto ? <img src={myPhoto} alt="내 사진" /> : <span>＋</span>}
        </button>
        <div className="me-text">
          <b>내 전신 사진</b>
          <span className="muted small">
            {myPhoto ? '이 사진에 옷을 입혀요' : '머리부터 발끝까지, 정면, 몸에 붙는 옷이면 결과가 가장 좋아요'}
          </span>
          {!tryOnReady(tryCfg) && <button className="link small" onClick={onOpenSettings}>실사 입어보기 설정하기 →</button>}
          <button className="link small" onClick={() => vidRef.current?.click()}>🎥 전신 영상으로 올리기 →</button>
          {profile && <button className="link small" onClick={openFullBody}>🪄 전신 사진이 없으면: 내 얼굴로 만들기 →</button>}
        </div>
        <input ref={meRef} type="file" accept="image/*" hidden onChange={async (e) => {
          const f = e.target.files?.[0]; if (f) onMyPhoto(await fileToDataUrl(f)); e.target.value = '';
        }} />
        <input ref={vidRef} type="file" accept="video/*" hidden onChange={(e) => {
          const f = e.target.files?.[0]; if (f) fromVideo(f); e.target.value = '';
        }} />
      </div>}

      {vpick && (
        <div className="modal">
          <div className="modal-head">
            <button className="ghost" onClick={() => setVpick(null)}>✕</button>
            <strong>전신 영상에서 고르기</strong>
            <span />
          </div>
          <div className="modal-body">
            <p className="muted small">영상은 휴대폰 안에서만 살펴보고 어디에도 보내지 않아요. 머리부터 발끝까지 나온 정면 장면을 골라 드려요.</p>
            {vpick.status && <div className="fit-wait"><div className="spinner" /><p>{vpick.status}…</p></div>}
            {vpick.error && <p className="status error" style={{ whiteSpace: 'pre-line' }}>{vpick.error}</p>}
            {vpick.picks && (
              <>
                <p className="muted small">가장 좋은 장면 {vpick.picks.length}개예요. 하나를 누르면 내 전신 사진이 돼요.</p>
                <div className="vpicks">
                  {vpick.picks.map((p, i) => (
                    <button key={p.t} className="vpick" onClick={() => { onMyPhoto(p.image); setVpick(null); }}>
                      <img src={p.image} alt={`장면 ${i + 1}`} />
                      <span className="small">{i === 0 ? '⭐ 추천' : `${Math.round(p.t)}초`}</span>
                    </button>
                  ))}
                </div>
              </>
            )}
            {(vpick.error || vpick.picks) && <button className="ghost" onClick={() => vidRef.current?.click()}>다른 영상 고르기</button>}
          </div>
        </div>
      )}

      {fb && (
        <div className="modal">
          <div className="modal-head">
            <button className="ghost" onClick={() => setFb(null)}>✕</button>
            <strong>내 얼굴로 전신 사진 만들기</strong>
            <span />
          </div>
          <div className="modal-body">
            <p className="muted small">셀카 영상의 얼굴과 키·몸무게로, AI가 머리부터 발끝까지 나온 내 사진을 만들어요. 무료 AI 서버(InstantID 등)를 쓰고, 얼굴 사진이 그 서버로 보내져요.</p>
            {fb.checking && <div className="fit-wait"><div className="spinner" /><p>만들 수 있는지 확인 중…</p></div>}
            {fb.check && (
              <>
                <div className={fb.check.ok ? 'fb-signal ok' : 'fb-signal no'}>
                  {fb.check.ok ? '● 지금 만들 수 있어요' : '● 지금은 만들 수 없어요'}
                </div>
                <ul className="fb-checks">
                  {fb.check.items.map((it) => (
                    <li key={it.label} className={it.ok ? 'ok' : 'no'}>
                      <span>{it.ok ? (it.why ? '△' : '✓') : '✕'}</span>
                      <div><b>{it.label}</b>{it.why && <div className="muted small">{it.why}</div>}</div>
                    </li>
                  ))}
                </ul>
                {!fb.result && !fb.status && (
                  <div className="row-btns">
                    {fb.check.ok
                      ? <button className="primary" onClick={runFullBody}>만들기 (약 30초~1분)</button>
                      : <button className="ghost" onClick={openFullBody}>다시 확인</button>}
                  </div>
                )}
              </>
            )}
            {fb.status && <div className="fit-wait"><div className="spinner" /><p>{fb.status}…</p></div>}
            {fb.error && <p className="status error" style={{ whiteSpace: 'pre-line' }}>{fb.error}</p>}
            {fb.result && (
              <>
                <img className="fit-result" src={fb.result} alt="내 얼굴 전신 사진" />
                <p className="muted small">AI가 만든 사진이라 얼굴·몸이 실제와 조금 다를 수 있어요.</p>
                <div className="row-btns">
                  <button className="primary" onClick={() => { onMyPhoto(fb.result!); setFb(null); }}>이 사진을 내 전신 사진으로</button>
                  <button className="ghost" onClick={runFullBody}>다시 만들기</button>
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {view === 'clothes' && (
        <>
          <div className="chips scroll">
            <button className={filter === 'all' ? 'chip on' : 'chip'} onClick={() => setFilter('all')}>전체</button>
            {(Object.keys(CLOTH_CATEGORIES) as ClothCategory[]).map((c) => (
              <button key={c} className={filter === c ? 'chip on' : 'chip'} onClick={() => setFilter(c)}>{CLOTH_CATEGORIES[c]}</button>
            ))}
          </div>
          {shown.length === 0 ? (
            <div className="empty">
              <p>쇼핑몰 옷 사진을 올려 보세요.</p>
              <p className="muted">모델이 입은 사진이면 돼요. AI 가 옷만 찾아 상의/하의로 나눠 줘요.</p>
            </div>
          ) : (
            <div className="grid">
              {shown.map((it) => (
                <div key={it.id} className="card">
                  <div className="card-img checker"><img src={it.image} alt={it.name} /></div>
                  <div className="card-body">
                    <div>
                      <div className="card-name">{it.name}</div>
                      <div className="muted small">{CLOTH_CATEGORIES[it.category]}</div>
                    </div>
                    <button className="ghost small" onClick={() => onChange(items.filter((x) => x.id !== it.id))} aria-label="삭제">✕</button>
                  </div>
                  <button className="primary small-cta" onClick={() => setPickFor(it)}>입어보기</button>
                </div>
              ))}
            </div>
          )}
        </>
      )}

      {view === 'looks' && (
        looks.length === 0 ? (
          <div className="empty"><p>아직 저장한 룩이 없어요.</p><p className="muted">옷장에서 '입어보기'를 눌러 보세요.</p></div>
        ) : (
          <div className="grid looks">
            {looks.map((l) => (
              <div key={l.id} className="card">
                <img className="look-img" src={l.image} alt="룩" />
                <div className="card-body">
                  <span className="muted small">{l.itemIds.map((id) => items.find((i) => i.id === id)?.name).filter(Boolean).join(' + ')}</span>
                  <button className="ghost small" onClick={() => onLooksChange(looks.filter((x) => x.id !== l.id))} aria-label="삭제">✕</button>
                </div>
              </div>
            ))}
          </div>
        )
      )}

      {view === 'clothes' && <div className="fab-row">
        <button className="fab" onClick={() => shopRef.current?.click()}>＋ 쇼핑몰 사진으로 추가</button>
        <button className="fab ghost-fab" onClick={() => setCapturing(true)} aria-label="직접 찍기">📷</button>
      </div>}
      <input ref={shopRef} type="file" accept="image/*" hidden onChange={async (e) => {
        const f = e.target.files?.[0]; if (f) addFromPhoto(await fileToDataUrl(f)); e.target.value = '';
      }} />

      {capturing && (
        <CameraCapture mode="cloth" title="옷 촬영" hint="옷 전체가 화면에 들어오게, 단색 배경 위에서 찍어 주세요."
          onClose={() => setCapturing(false)}
          onCapture={async (img) => {
            setCapturing(false);
            setBusy('배경 지우는 중…');
            const cut = await removeBackground(img, 40);
            setBusy(null);
            setDraft({ source: img, message: '옷 사진', pieces: [{ image: cut, keep: true, category: 'top', name: '' }] });
          }} />
      )}

      {pickFor && (
        <div className="sheet-backdrop" onClick={() => setPickFor(null)}>
          <div className="sheet" onClick={(e) => e.stopPropagation()}>
            <div className="sheet-handle" />
            <b>{pickFor.name} 입어보기</b>
            <button className="sheet-opt" onClick={() => { const it = pickFor; setPickFor(null); onWear?.(it); }}>
              <span className="sheet-ic">🧍</span>
              <span><b>내 아바타에 입히기</b><span className="muted small">바로 · 돌려 보며 확인 · 서버 필요 없음</span></span>
            </button>
            <button className="sheet-opt" onClick={() => { const it = pickFor; setPickFor(null); fit(it); }}>
              <span className="sheet-ic">📸</span>
              <span><b>사진으로 (실사)</b><span className="muted small">내 전신 사진에 진짜처럼 입혀요 · 무료 AI 서버 · 1~3분</span></span>
            </button>
            <button className="sheet-opt" onClick={() => {
              const it = pickFor; setPickFor(null);
              if (!tryOnReady(tryCfg)) { onOpenSettings(); return; }
              if (!bodyScan) { alert('3D 로 입어보려면 먼저 아바타 탭에서 전신 스캔을 해 주세요.'); return; }
              setPlan3d([it.id]);
            }}>
              <span className="sheet-ic">🧊</span>
              <span><b>3D 로</b><span className="muted small">돌려볼 수 있는 실사 3D · 20~40분</span></span>
            </button>
          </div>
        </div>
      )}

      {plan3d && (
        <div className="modal">
          <div className="modal-head">
            <button className="ghost" onClick={() => setPlan3d(null)}>✕</button>
            <strong>3D 로 입어보기</strong>
            <span />
          </div>
          <div className="modal-body">
            <p className="muted small">
              전신 스캔의 {Math.min(VIEWS_3D, bodyScan?.frames.length ?? 0)}개 방향 사진에 옷을 입힌 뒤, Brush 로 학습하면 옷 입은 실사 3D 가 돼요.
              같이 입을 옷을 더 고를 수 있어요.
            </p>
            <div className="grid mini">
              {items.filter((i) => CAT_TO_TRYON[i.category]).map((i) => {
                const on = plan3d.includes(i.id);
                return (
                  <button key={i.id} className={`card mini-card ${on ? 'picked' : ''}`} onClick={() => setPlan3d(on ? plan3d.filter((x) => x !== i.id) : [...plan3d, i.id])}>
                    <div className="card-img checker"><img src={i.image} alt={i.name} /></div>
                    <span className="small">{on ? '✓ ' : ''}{i.name}</span>
                  </button>
                );
              })}
            </div>
            <p className="status analyzing">
              가상 피팅 AI 호출 {Math.min(VIEWS_3D, bodyScan?.frames.length ?? 0) * plan3d.length}회 · 방향당 약 15초
              {' · 내 서버'}
            </p>
            <button className="primary" disabled={!plan3d.length} onClick={() => run3d(plan3d)}>시작</button>
          </div>
        </div>
      )}

      {busy && <div className="modal processing"><div className="spinner" /><p>{busy}</p></div>}

      {/* 추출 결과 확인 */}
      {draft && (
        <div className="modal">
          <div className="modal-head">
            <button className="ghost" onClick={() => setDraft(null)}>✕</button>
            <strong>{draft.message}</strong>
            <span />
          </div>
          <div className="modal-body">
            <img className="source-thumb" src={draft.source} alt="원본" />
            {draft.pieces.map((p, i) => {
              const set = (patch: Partial<DraftPiece>) => setDraft({ ...draft, pieces: draft.pieces.map((q, j) => (j === i ? { ...q, ...patch } : q)) });
              return (
                <div key={i} className={`piece ${p.keep ? '' : 'off'}`}>
                  <div className="piece-img checker"><img src={p.image} alt="" /></div>
                  <div className="piece-form">
                    <label className="field row"><input type="checkbox" checked={p.keep} onChange={(e) => set({ keep: e.target.checked })} /><span>옷장에 넣기</span></label>
                    <input type="text" placeholder="이름 (예: 차콜 정장 재킷)" value={p.name} onChange={(e) => set({ name: e.target.value })} />
                    <div className="chips">
                      {(Object.keys(CLOTH_CATEGORIES) as ClothCategory[]).map((c) => (
                        <button key={c} className={p.category === c ? 'chip on' : 'chip'} onClick={() => set({ category: c })}>{CLOTH_CATEGORIES[c]}</button>
                      ))}
                    </div>
                  </div>
                </div>
              );
            })}
            <button className="primary" onClick={saveDraft} disabled={!draft.pieces.some((p) => p.keep)}>옷장에 저장</button>
          </div>
        </div>
      )}

      {m3d && (
        <div className="modal">
          <div className="modal-head">
            <button className="ghost" onClick={() => setM3d(null)}>✕</button>
            <strong>실사 3D</strong>
            <span />
          </div>
          <div className="modal-body">
            {m3d.model ? (
              <>
                <Model3DViewer model={m3d.model} />
                <p className="muted small">손가락으로 돌려 보세요 · 사진 한 장으로 만든 3D라 뒷모습은 AI가 추정한 모습이에요</p>
              </>
            ) : m3d.error ? (
              <p className="status error" style={{ whiteSpace: 'pre-line' }}>{m3d.error}</p>
            ) : (
              <div className="fit-wait"><div className="spinner" /><p>{m3d.status}… (2~3분)</p></div>
            )}
          </div>
        </div>
      )}

      {/* 입어보기 결과 */}
      {fitting && (
        <div className="modal">
          <div className="modal-head">
            <button className="ghost" onClick={() => { setFitting(null); setChainPick(false); }}>✕</button>
            <strong>입어보기</strong>
            <span />
          </div>
          <div className="modal-body">
            {fitting.result ? (
              <>
                <img className="fit-result" src={fitting.result} alt="입어본 사진" />
                {!chainPick ? (
                  <div className="row-btns">
                    <button className="primary" onClick={() => {
                      onLooksChange([{ id: uid(), image: fitting.result!, itemIds: fitting.itemIds, createdAt: Date.now() }, ...looks]);
                      setFitting(null); setView('looks');
                    }}>내 룩에 저장</button>
                    <button className="ghost" onClick={() => setChainPick(true)}>＋ 다른 옷 같이 입기</button>
                    <button className="primary" onClick={() => make3d(fitting.result!)}>🧊 3D로 돌려보기</button>
                  </div>
                ) : (
                  <>
                    <p className="muted small">이 사진 위에 입힐 옷을 고르세요</p>
                    <div className="grid mini">
                      {items.filter((i) => !fitting.itemIds.includes(i.id) && CAT_TO_TRYON[i.category]).map((i) => (
                        <button key={i.id} className="card mini-card" onClick={() => { setChainPick(false); fit(i, { image: fitting.result!, itemIds: fitting.itemIds }); }}>
                          <div className="card-img checker"><img src={i.image} alt={i.name} /></div>
                          <span className="small">{i.name}</span>
                        </button>
                      ))}
                    </div>
                  </>
                )}
              </>
            ) : fitting.error ? (
              <p className="status error">{fitting.error}</p>
            ) : (
              <div className="fit-wait"><div className="spinner" /><p>{fitting.status}… <b>{Math.round((Date.now() - t0) / 1000)}초</b></p><p className="muted small">보통 30초~1분 · 서버가 자고 있으면 처음 한 번은 더 걸려요</p></div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

/** 상의 + 하의 조각을 원래 자리대로 합쳐 한 벌 그림으로 */
async function joinPieces(a: { image: string; box: [number, number, number, number] }, b: { image: string; box: [number, number, number, number] }) {
  const load = (src: string) => new Promise<HTMLImageElement>((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });
  const [ia, ib] = await Promise.all([load(a.image), load(b.image)]);
  const x0 = Math.min(a.box[0], b.box[0]), y0 = Math.min(a.box[1], b.box[1]);
  const x1 = Math.max(a.box[0] + ia.width, b.box[0] + ib.width), y1 = Math.max(a.box[1] + ia.height, b.box[1] + ib.height);
  const c = document.createElement('canvas');
  c.width = x1 - x0; c.height = y1 - y0;
  const ctx = c.getContext('2d')!;
  ctx.drawImage(ib, b.box[0] - x0, b.box[1] - y0);
  ctx.drawImage(ia, a.box[0] - x0, a.box[1] - y0);
  return { image: c.toDataURL('image/png'), box: [x0, y0, a.box[2], a.box[3]] as [number, number, number, number] };
}
