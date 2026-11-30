import { useRef, useState } from 'react';
import CameraCapture from './CameraCapture';
import { fileToDataUrl, removeBackground } from '../lib/image';
import { analyzeGarment, type GarmentKind } from '../lib/garment';
import { tryOn, tryOnReady, type TryOnCategory, type TryOnConfig } from '../lib/tryon';
import { CLOTH_CATEGORIES, type ClothCategory, type ClothItem, type Look } from '../lib/types';

interface Props {
  items: ClothItem[];
  onChange: (items: ClothItem[]) => void;
  looks: Look[];
  onLooksChange: (looks: Look[]) => void;
  /** 내 전신 사진 (입어보기에 사용) */
  myPhoto: string | null;
  onMyPhoto: (p: string) => void;
  tryCfg: TryOnConfig;
  onOpenSettings: () => void;
}

interface DraftPiece { image: string; name: string; category: ClothCategory; keep: boolean }

const KIND_TO_CAT: Record<GarmentKind, ClothCategory> = { top: 'top', bottom: 'bottom', dress: 'dress' };
const CAT_TO_TRYON: Partial<Record<ClothCategory, TryOnCategory>> = { top: 'tops', outer: 'tops', bottom: 'bottoms', dress: 'one-pieces' };
const uid = () => crypto.randomUUID?.() ?? String(Date.now() + Math.random());

export default function Closet({ items, onChange, looks, onLooksChange, myPhoto, onMyPhoto, tryCfg, onOpenSettings }: Props) {
  const [view, setView] = useState<'clothes' | 'looks'>('clothes');
  const [filter, setFilter] = useState<ClothCategory | 'all'>('all');
  const [busy, setBusy] = useState<string | null>(null);
  const [draft, setDraft] = useState<{ source: string; pieces: DraftPiece[]; message: string } | null>(null);
  const [capturing, setCapturing] = useState(false);
  const [fitting, setFitting] = useState<{ status: string; result?: string; itemIds: string[]; error?: string } | null>(null);
  const [chainPick, setChainPick] = useState(false);
  const shopRef = useRef<HTMLInputElement>(null);
  const meRef = useRef<HTMLInputElement>(null);

  // ---- 쇼핑몰 사진 → 옷만 자동 추출 ----
  const addFromPhoto = async (src: string) => {
    setBusy('옷을 찾는 중…');
    try {
      const r = await analyzeGarment(src);
      setDraft({
        source: src,
        message: r.message,
        pieces: r.pieces.map((p) => ({
          image: p.image,
          keep: true,
          category: KIND_TO_CAT[p.kind],
          name: p.kind === 'top' ? '상의' : p.kind === 'bottom' ? '하의' : '원피스',
        })),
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
      image: p.image, source: draft.source, createdAt: now,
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
    try {
      const result = await tryOn(tryCfg, {
        person, garment: item.source ?? item.image, category,
        onStatus: (status) => setFitting((f) => f && { ...f, status }),
      });
      setFitting({ status: '완료', result, itemIds });
    } catch (e) {
      setFitting({ status: '실패', itemIds, error: (e as Error).message });
    }
  };

  const shown = filter === 'all' ? items : items.filter((i) => i.category === filter);

  return (
    <div className="closet">
      {/* 내 사진 */}
      <div className="me-card">
        <button className="me-thumb" onClick={() => meRef.current?.click()}>
          {myPhoto ? <img src={myPhoto} alt="내 사진" /> : <span>＋</span>}
        </button>
        <div className="me-text">
          <b>내 전신 사진</b>
          <span className="muted small">
            {myPhoto ? '이 사진에 옷을 입혀요' : '머리부터 발끝까지, 정면, 몸에 붙는 옷이면 결과가 가장 좋아요'}
          </span>
          {!tryOnReady(tryCfg) && <button className="link small" onClick={onOpenSettings}>실사 입어보기 설정하기 →</button>}
        </div>
        <input ref={meRef} type="file" accept="image/*" hidden onChange={async (e) => {
          const f = e.target.files?.[0]; if (f) onMyPhoto(await fileToDataUrl(f)); e.target.value = '';
        }} />
      </div>

      <div className="seg view-seg">
        <button className={view === 'clothes' ? 'on' : ''} onClick={() => setView('clothes')}>옷장 {items.length}</button>
        <button className={view === 'looks' ? 'on' : ''} onClick={() => setView('looks')}>내 룩 {looks.length}</button>
      </div>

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
                  <button className="primary small-cta" onClick={() => fit(it)}>👕 입어보기</button>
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

      <div className="fab-row">
        <button className="fab" onClick={() => shopRef.current?.click()}>＋ 쇼핑몰 사진으로 추가</button>
        <button className="fab ghost-fab" onClick={() => setCapturing(true)} aria-label="직접 찍기">📷</button>
      </div>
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
              <div className="fit-wait"><div className="spinner" /><p>{fitting.status}… (10~20초)</p></div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
