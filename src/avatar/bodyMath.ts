import type { Profile } from '../lib/types';

export function bmiOf(p: Profile) {
  const m = p.heightCm / 100;
  return p.weightKg / (m * m);
}
