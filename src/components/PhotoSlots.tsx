import { useState } from 'react';
import CameraCapture from './CameraCapture';
import { flipHorizontal } from '../lib/image';

export interface Slot {
  key: string;
  label: string;
  hint: string;
  required?: boolean;
}

interface Props {
  mode: 'face' | 'body';
  slots: Slot[];
  values: Record<string, string | undefined>;
  onChange: (key: string, value: string | undefined) => void;
  /** 빈 칸이 있으면 크게 보여줄 시작 버튼 문구 */
  cta?: string;
}

/** 정면/옆/뒤 같은 사진 슬롯 묶음 */
export default function PhotoSlots({ mode, slots, values, onChange, cta }: Props) {
  const [active, setActive] = useState<Slot | null>(null);
  const firstEmpty = slots.find((x) => !values[x.key]);

  return (
    <>
      {cta && firstEmpty && (
        <button className="primary cta" onClick={() => setActive(firstEmpty)}>
          📷 {firstEmpty === slots[0] ? cta : `${firstEmpty.label} 찍기`}
        </button>
      )}
      <div className="slots">
        {slots.map((s) => {
          const v = values[s.key];
          return (
            <div key={s.key} className="slot">
              <button className={`slot-img ${mode}`} onClick={() => setActive(s)}>
                {v ? <img src={v} alt={s.label} /> : <span className="plus">＋</span>}
              </button>
              <div className="slot-label">
                {v ? '✓ ' : ''}{s.label} {!v && <em className={s.required ? 'req' : 'opt'}>{s.required ? '필수' : '선택'}</em>}
              </div>
              {v && (
                <div className="slot-actions">
                  <button className="ghost small" onClick={() => setActive(s)}>다시 찍기</button>
                  {mode === 'body' && (
                    <button className="ghost small" onClick={async () => onChange(s.key, await flipHorizontal(v))}>반전</button>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
      {active && (
        <CameraCapture
          key={active.key}
          mode={mode}
          pose={mode === 'face' ? (active.key as 'front' | 'side' | 'back') : undefined}
          title={active.label}
          hint={active.hint}
          onClose={() => setActive(null)}
          onCapture={(d) => {
            onChange(active.key, d);
            // 다음 빈 슬롯으로 자동 이동
            const idx = slots.findIndex((x) => x.key === active.key);
            const next = slots.slice(idx + 1).find((x) => !values[x.key]);
            setActive(next ?? null);
          }}
        />
      )}
    </>
  );
}

export const FACE_SLOTS: Slot[] = [
  { key: 'front', label: '정면', required: true, hint: '화면 안내를 따라 하면 자동으로 찍혀요.' },
  { key: 'side', label: '옆모습', hint: '어느 쪽으로 돌려도 괜찮아요. 자세가 맞으면 자동으로 찍혀요.' },
  { key: 'back', label: '뒷모습', hint: '셔터를 누르고 5초 안에 뒤돌아 주세요. 다른 사람이 찍어 줘도 좋아요.' },
];

export const BODY_SLOTS: Slot[] = [
  { key: 'front', label: '전신 정면', hint: '(선택) 몸에 붙는 옷을 입고, 머리부터 발끝까지 실루엣 안에 들어오게 서 주세요.' },
  { key: 'side', label: '전신 옆면', hint: '(선택) 옆으로 서서 전신이 보이게 찍어 주세요.' },
];
