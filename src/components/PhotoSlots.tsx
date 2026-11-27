import { useState } from 'react';
import CameraCapture from './CameraCapture';
import { flipHorizontal } from '../lib/image';

export interface Slot {
  key: string;
  label: string;
  hint: string;
}

interface Props {
  mode: 'face' | 'body';
  slots: Slot[];
  values: Record<string, string | undefined>;
  onChange: (key: string, value: string | undefined) => void;
}

/** 정면/옆/뒤 같은 사진 슬롯 묶음 */
export default function PhotoSlots({ mode, slots, values, onChange }: Props) {
  const [active, setActive] = useState<Slot | null>(null);

  return (
    <>
      <div className="slots">
        {slots.map((s) => {
          const v = values[s.key];
          return (
            <div key={s.key} className="slot">
              <button className={`slot-img ${mode}`} onClick={() => setActive(s)}>
                {v ? <img src={v} alt={s.label} /> : <span className="plus">＋</span>}
              </button>
              <div className="slot-label">{s.label}</div>
              {v && (
                <div className="slot-actions">
                  <button className="ghost small" onClick={async () => onChange(s.key, await flipHorizontal(v))}>반전</button>
                  <button className="ghost small" onClick={() => onChange(s.key, undefined)}>삭제</button>
                </div>
              )}
            </div>
          );
        })}
      </div>
      {active && (
        <CameraCapture
          mode={mode}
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
  { key: 'front', label: '정면', hint: '얼굴을 타원 안에 맞추고 정면을 봐 주세요. 밝은 곳에서 찍으면 피부톤이 정확해요.' },
  { key: 'side', label: '옆모습', hint: '왼쪽 옆모습: 코가 화면 왼쪽을 향하도록 고개를 돌려 주세요. 반대면 촬영 후 "반전"을 누르세요.' },
  { key: 'back', label: '뒷모습', hint: '뒷머리가 타원 안에 들어오게. 다른 사람이 찍어 주거나 타이머를 사용하세요.' },
];

export const BODY_SLOTS: Slot[] = [
  { key: 'front', label: '전신 정면', hint: '(선택) 몸에 붙는 옷을 입고, 머리부터 발끝까지 실루엣 안에 들어오게 서 주세요.' },
  { key: 'side', label: '전신 옆면', hint: '(선택) 옆으로 서서 전신이 보이게 찍어 주세요.' },
];
