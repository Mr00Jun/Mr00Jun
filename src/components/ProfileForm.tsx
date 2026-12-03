import { useState } from 'react';
import { bmiOf, estimateMeasurements } from '../avatar/buildAvatar';
import { BODY_TYPES, MEASURES, type BodyType, type MeasureKey, type Profile } from '../lib/types';

interface Props {
  value: Profile;
  onChange: (p: Profile) => void;
  /** 얼굴 실측으로 추정한 머리둘레(cm) — 있으면 자동 추정값으로 표시 */
  headEstimateCm?: number;
}

const RANGE: Record<MeasureKey, [number, number]> = {
  head: [45, 70], shoulder: [25, 65], chest: [50, 160], waist: [40, 160], hip: [50, 160], inseam: [50, 105], arm: [40, 90],
};

function bmiLabel(b: number) {
  if (b < 18.5) return '저체중';
  if (b < 23) return '정상';
  if (b < 25) return '과체중';
  return '비만';
}

/** −/+ 버튼과 큰 숫자. 길게 누르면 빠르게 변함 */
function Stepper({ label, unit, value, min, max, onChange, placeholder }: {
  label: string; unit: string; value: number | undefined; min: number; max: number;
  onChange: (v: number | undefined) => void; placeholder?: number;
}) {
  const shown = value ?? placeholder ?? min;
  const [draft, setDraft] = useState<string | null>(null);
  const set = (v: number) => onChange(Math.min(max, Math.max(min, Math.round(v))));
  const hold = (delta: number) => {
    let cur = shown;
    let speed = 380;
    let t = 0;
    const step = () => {
      cur = Math.min(max, Math.max(min, cur + delta));
      onChange(cur);
      speed = Math.max(50, speed * 0.75);
      t = window.setTimeout(step, speed);
    };
    step();
    const stop = () => { clearTimeout(t); window.removeEventListener('pointerup', stop); window.removeEventListener('pointercancel', stop); };
    window.addEventListener('pointerup', stop);
    window.addEventListener('pointercancel', stop);
  };
  return (
    <div className="stepper">
      <span className="stepper-label">{label}</span>
      <div className="stepper-row">
        <button className="step-btn" onPointerDown={() => hold(-1)} aria-label={`${label} 줄이기`}>−</button>
        <label className={`stepper-value ${value === undefined ? 'auto' : ''}`}>
          <input
            type="number" inputMode="numeric" value={draft ?? value ?? ''} placeholder={String(placeholder ?? '')}
            onFocus={(e) => e.target.select()}
            onChange={(e) => {
              // 입력하는 동안은 그대로 두고(174 를 치는 중에 1 → 130 으로 바뀌지 않게), 범위 안이면 바로 적용
              const t = e.target.value;
              setDraft(t);
              if (t === '') return;
              const n = +t;
              if (n >= min && n <= max) onChange(Math.round(n));
            }}
            onBlur={() => {
              if (draft !== null) {
                if (draft === '') onChange(placeholder === undefined ? value : undefined);
                else set(+draft);
              }
              setDraft(null);
            }}
            onKeyDown={(e) => { if (e.key === 'Enter') (e.target as HTMLInputElement).blur(); }}
          />
          <span>{unit}</span>
        </label>
        <button className="step-btn" onPointerDown={() => hold(1)} aria-label={`${label} 늘리기`}>＋</button>
      </div>
    </div>
  );
}

/** 체형 실루엣 아이콘 (어깨/허리/엉덩이 폭으로 그림) */
const SILHOUETTE: Record<BodyType, [number, number, number]> = {
  slim: [13, 9, 11],
  normal: [15, 11, 13],
  athletic: [18, 11, 13],
  curvy: [14, 9, 16],
  chubby: [16, 15, 16],
};
function BodyIcon({ type }: { type: BodyType }) {
  const [sh, wa, hi] = SILHOUETTE[type];
  const c = 25;
  const path = `M${c - 4} 14 L${c - sh} 18 L${c - wa} 34 L${c - hi} 44 L${c - hi + 3} 70 L${c - 2} 70 L${c} 50 L${c + 2} 70 L${c + hi - 3} 70 L${c + hi} 44 L${c + wa} 34 L${c + sh} 18 L${c + 4} 14 Z`;
  return (
    <svg viewBox="0 0 50 74" className="body-icon" aria-hidden>
      <circle cx={c} cy="8" r="6" />
      <path d={path} strokeLinejoin="round" />
    </svg>
  );
}

export default function ProfileForm({ value, onChange, headEstimateCm }: Props) {
  const set = <K extends keyof Profile>(k: K, v: Profile[K]) => onChange({ ...value, [k]: v });
  const bmi = bmiOf(value);
  const est = estimateMeasurements(value);
  if (headEstimateCm) est.head = Math.round(headEstimateCm * 10) / 10;
  const measured = Object.values(value.measure ?? {}).filter(Boolean).length;
  const [open, setOpen] = useState(measured > 0);

  const setMeasure = (k: MeasureKey, v: number | undefined) => {
    const m = { ...(value.measure ?? {}) };
    if (v === undefined) delete m[k]; else m[k] = v;
    set('measure', m);
  };

  return (
    <div className="form">
      <div className="seg big">
        {(['female', 'male'] as const).map((g) => (
          <button key={g} className={value.gender === g ? 'on' : ''} onClick={() => set('gender', g)}>
            {g === 'female' ? '여성' : '남성'}
          </button>
        ))}
      </div>

      <div className="stepper-pair">
        <Stepper label="키" unit="cm" value={value.heightCm} min={130} max={210} onChange={(v) => set('heightCm', v ?? 165)} />
        <Stepper label="몸무게" unit="kg" value={value.weightKg} min={30} max={150} onChange={(v) => set('weightKg', v ?? 55)} />
      </div>
      <p className="muted small center">BMI {bmi.toFixed(1)} · {bmiLabel(bmi)}</p>

      <div className="field">
        <span>나와 가장 비슷한 체형</span>
        <div className="body-cards">
          {(Object.keys(BODY_TYPES) as BodyType[]).map((t) => (
            <button key={t} className={value.bodyType === t ? 'body-card on' : 'body-card'} onClick={() => set('bodyType', t)}>
              <BodyIcon type={t} />
              <span>{BODY_TYPES[t]}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="more">
        <button className="more-head" onClick={() => setOpen(!open)} aria-expanded={open}>
          <span>
            <b>더 정확하게 만들기</b> <em className="opt">선택</em>
            <br />
            <span className="muted small">
              {measured ? `치수 ${measured}개 입력됨` : '줄자로 잰 치수를 넣으면 몸이 더 똑같아져요'}
            </span>
          </span>
          <span className="chev">{open ? '▲' : '▼'}</span>
        </button>
        {open && (
          <div className="more-body">
            {(Object.keys(MEASURES) as MeasureKey[]).map((k) => (
              <div key={k} className="measure-row">
                <Stepper
                  label={MEASURES[k].label} unit="cm" value={value.measure?.[k]}
                  min={RANGE[k][0]} max={RANGE[k][1]}
                  placeholder={est[k]}
                  onChange={(v) => setMeasure(k, v)}
                />
                <div className="measure-foot">
                  <span className="muted small">{MEASURES[k].help}</span>
                  {value.measure?.[k] !== undefined
                    ? <button className="link small" onClick={() => setMeasure(k, undefined)}>자동으로</button>
                    : <span className="muted small">{k === 'head' && headEstimateCm ? '얼굴 실측 추정' : '자동 추정'} {est[k]}cm</span>}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
