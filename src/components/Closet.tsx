import { useState } from 'react';
import CameraCapture from './CameraCapture';
import { removeBackground } from '../lib/image';
import { CLOTH_CATEGORIES, type ClothCategory, type ClothItem } from '../lib/types';

interface Props {
  items: ClothItem[];
  onChange: (items: ClothItem[]) => void;
}

interface Draft {
  original: string;
  processed: string;
  removeBg: boolean;
  tolerance: number;
  name: string;
  category: ClothCategory;
}

export default function Closet({ items, onChange }: Props) {
  const [capturing, setCapturing] = useState(false);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [filter, setFilter] = useState<ClothCategory | 'all'>('all');
  const [busy, setBusy] = useState(false);

  const reprocess = async (d: Draft) => {
    setBusy(true);
    const processed = d.removeBg ? await removeBackground(d.original, d.tolerance) : d.original;
    setDraft({ ...d, processed });
    setBusy(false);
  };

  const save = () => {
    if (!draft) return;
    const item: ClothItem = {
      id: crypto.randomUUID?.() ?? String(Date.now()),
      name: draft.name.trim() || CLOTH_CATEGORIES[draft.category],
      category: draft.category,
      image: draft.processed,
      createdAt: Date.now(),
    };
    onChange([item, ...items]);
    setDraft(null);
  };

  const shown = filter === 'all' ? items : items.filter((i) => i.category === filter);

  return (
    <div className="closet">
      <div className="chips scroll">
        <button className={filter === 'all' ? 'chip on' : 'chip'} onClick={() => setFilter('all')}>전체 {items.length}</button>
        {(Object.keys(CLOTH_CATEGORIES) as ClothCategory[]).map((c) => (
          <button key={c} className={filter === c ? 'chip on' : 'chip'} onClick={() => setFilter(c)}>
            {CLOTH_CATEGORIES[c]}
          </button>
        ))}
      </div>

      {shown.length === 0 ? (
        <div className="empty">
          <p>아직 등록된 옷이 없어요.</p>
          <p className="muted">옷을 바닥이나 벽처럼 단색 배경에 펼쳐 놓고 찍으면 배경이 깔끔하게 지워져요.</p>
        </div>
      ) : (
        <div className="grid">
          {shown.map((it) => (
            <div key={it.id} className="card">
              <div className="card-img"><img src={it.image} alt={it.name} /></div>
              <div className="card-body">
                <div>
                  <div className="card-name">{it.name}</div>
                  <div className="muted small">{CLOTH_CATEGORIES[it.category]}</div>
                </div>
                <button className="ghost small" onClick={() => onChange(items.filter((x) => x.id !== it.id))}>삭제</button>
              </div>
            </div>
          ))}
        </div>
      )}

      <button className="fab" onClick={() => setCapturing(true)}>＋ 옷 등록</button>

      {capturing && (
        <CameraCapture
          mode="cloth"
          title="옷 촬영"
          hint="옷 전체가 화면에 들어오게, 단색 배경 위에서 찍어 주세요."
          onClose={() => setCapturing(false)}
          onCapture={async (img) => {
            setCapturing(false);
            const d: Draft = { original: img, processed: img, removeBg: true, tolerance: 40, name: '', category: 'top' };
            setDraft(d);
            reprocess(d);
          }}
        />
      )}

      {draft && (
        <div className="modal">
          <div className="modal-head">
            <button className="ghost" onClick={() => setDraft(null)}>✕</button>
            <strong>옷 정보</strong>
            <span />
          </div>
          <div className="modal-body">
            <div className="cloth-preview checker">
              <img src={draft.processed} alt="미리보기" style={{ opacity: busy ? 0.4 : 1 }} />
            </div>
            <label className="field row">
              <input type="checkbox" checked={draft.removeBg} onChange={(e) => reprocess({ ...draft, removeBg: e.target.checked })} />
              <span>배경 자동 제거</span>
            </label>
            {draft.removeBg && (
              <label className="field">
                <span>제거 강도 <b>{draft.tolerance}</b></span>
                <input type="range" min={10} max={90} value={draft.tolerance}
                  onChange={(e) => setDraft({ ...draft, tolerance: +e.target.value })}
                  onPointerUp={() => reprocess(draft)} onKeyUp={() => reprocess(draft)} />
              </label>
            )}
            <label className="field">
              <span>이름</span>
              <input type="text" placeholder="예) 흰색 오버핏 셔츠" value={draft.name} onChange={(e) => setDraft({ ...draft, name: e.target.value })} />
            </label>
            <div className="field">
              <span>종류</span>
              <div className="chips">
                {(Object.keys(CLOTH_CATEGORIES) as ClothCategory[]).map((c) => (
                  <button key={c} className={draft.category === c ? 'chip on' : 'chip'} onClick={() => setDraft({ ...draft, category: c })}>
                    {CLOTH_CATEGORIES[c]}
                  </button>
                ))}
              </div>
            </div>
            <button className="primary" onClick={save} disabled={busy}>옷장에 저장</button>
          </div>
        </div>
      )}
    </div>
  );
}
