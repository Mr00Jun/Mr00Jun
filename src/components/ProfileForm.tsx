import { bmiOf } from '../avatar/buildAvatar';
import { BODY_TYPES, type BodyType, type Profile } from '../lib/types';

interface Props {
  value: Profile;
  onChange: (p: Profile) => void;
}

function bmiLabel(b: number) {
  if (b < 18.5) return '저체중';
  if (b < 23) return '정상';
  if (b < 25) return '과체중';
  return '비만';
}

export default function ProfileForm({ value, onChange }: Props) {
  const set = <K extends keyof Profile>(k: K, v: Profile[K]) => onChange({ ...value, [k]: v });
  const bmi = bmiOf(value);

  return (
    <div className="form">
      <label className="field">
        <span>성별 (체형 기본값)</span>
        <div className="seg">
          {(['female', 'male'] as const).map((g) => (
            <button key={g} className={value.gender === g ? 'on' : ''} onClick={() => set('gender', g)}>
              {g === 'female' ? '여성' : '남성'}
            </button>
          ))}
        </div>
      </label>

      <label className="field">
        <span>키 <b>{value.heightCm} cm</b></span>
        <input type="range" min={130} max={210} value={value.heightCm} onChange={(e) => set('heightCm', +e.target.value)} />
      </label>

      <label className="field">
        <span>몸무게 <b>{value.weightKg} kg</b></span>
        <input type="range" min={30} max={150} value={value.weightKg} onChange={(e) => set('weightKg', +e.target.value)} />
      </label>

      <p className="muted">BMI {bmi.toFixed(1)} · {bmiLabel(bmi)}</p>

      <div className="field">
        <span>체형</span>
        <div className="chips">
          {(Object.keys(BODY_TYPES) as BodyType[]).map((t) => (
            <button key={t} className={value.bodyType === t ? 'chip on' : 'chip'} onClick={() => set('bodyType', t)}>
              {BODY_TYPES[t]}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
