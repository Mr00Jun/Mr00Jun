/**
 * 거리장(값 < 0 = 옷 안쪽) → 표면 그물 (surface nets)
 * 성긴 격자로 먼저 훑고, 표면이 지날 수 있는 칸만 촘촘히 계산 (휴대폰에서도 빠르게)
 */
export interface SurfaceMesh { verts: Float32Array; quads: Uint32Array }

export function extractSurface(
  field: (x: number, y: number, z: number) => number,
  lo: [number, number, number], hi: [number, number, number],
  h: number, C = 3, lip = 1.6,
): SurfaceMesh {
  const cn = (a: number, b: number) => Math.max(2, Math.ceil((b - a) / (h * C))) * C + 1;
  const NX = cn(lo[0], hi[0]), NY = cn(lo[1], hi[1]), NZ = cn(lo[2], hi[2]);
  const val = new Float32Array(NX * NY * NZ).fill(NaN);
  const id = (i: number, j: number, k: number) => (k * NY + j) * NX + i;
  const at = (i: number, j: number, k: number) => {
    const p = id(i, j, k);
    let v = val[p];
    if (v !== v) { v = field(lo[0] + i * h, lo[1] + j * h, lo[2] + k * h); val[p] = v; }
    return v;
  };
  // 성긴 격자
  const CX = (NX - 1) / C, CY = (NY - 1) / C, CZ = (NZ - 1) / C;
  for (let k = 0; k <= CZ; k++) for (let j = 0; j <= CY; j++) for (let i = 0; i <= CX; i++) at(i * C, j * C, k * C);
  // 표면이 지날 수 있는 칸: 모든 꼭짓점이 (기울기 한도 × 대각선) 안
  const lim = lip * h * C * Math.sqrt(3);
  for (let k = 0; k < CZ; k++) for (let j = 0; j < CY; j++) for (let i = 0; i < CX; i++) {
    let ok = true, neg = false, pos = false;
    for (let b = 0; b < 8 && ok; b++) {
      const v = val[id((i + (b & 1)) * C, (j + ((b >> 1) & 1)) * C, (k + ((b >> 2) & 1)) * C)];
      if (v < 0) neg = true; else pos = true;
      if (Math.abs(v) > lim) ok = false;
    }
    if (!ok && !(neg && pos)) continue;
    for (let kk = 0; kk <= C; kk++) for (let jj = 0; jj <= C; jj++) for (let ii = 0; ii <= C; ii++) at(i * C + ii, j * C + jj, k * C + kk);
  }
  // 칸마다 꼭짓점 하나 (모서리 교차점 평균)
  const cid = (i: number, j: number, k: number) => (k * (NY - 1) + j) * (NX - 1) + i;
  const cell = new Int32Array((NX - 1) * (NY - 1) * (NZ - 1)).fill(-1);
  const verts: number[] = [];
  const cv = new Float64Array(8);
  for (let k = 0; k < NZ - 1; k++) for (let j = 0; j < NY - 1; j++) for (let i = 0; i < NX - 1; i++) {
    let neg = 0, nan = false;
    for (let b = 0; b < 8; b++) {
      const v = val[id(i + (b & 1), j + ((b >> 1) & 1), k + ((b >> 2) & 1))];
      if (v !== v) { nan = true; break; }
      cv[b] = v;
      if (v < 0) neg++;
    }
    if (nan || neg === 0 || neg === 8) continue;
    let sx = 0, sy = 0, sz = 0, c = 0;
    for (let b = 0; b < 8; b++) for (const bit of [1, 2, 4]) {
      if (b & bit) continue;
      const a0 = cv[b], a1 = cv[b | bit];
      if ((a0 < 0) === (a1 < 0)) continue;
      const t = a0 / (a0 - a1);
      sx += (b & 1) + (bit === 1 ? t : 0);
      sy += ((b >> 1) & 1) + (bit === 2 ? t : 0);
      sz += ((b >> 2) & 1) + (bit === 4 ? t : 0);
      c++;
    }
    cell[cid(i, j, k)] = verts.length / 3;
    verts.push(lo[0] + (i + sx / c) * h, lo[1] + (j + sy / c) * h, lo[2] + (k + sz / c) * h);
  }
  // 부호가 바뀌는 격자 모서리마다 주변 4칸의 꼭짓점으로 사각형
  const quads: number[] = [];
  const sgn = (p: number) => { const v = val[p]; return v !== v ? 2 : v < 0 ? 1 : 0; };
  for (let k = 0; k < NZ; k++) for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    const s0 = sgn(id(i, j, k));
    if (s0 === 2) continue;
    if (i < NX - 1 && j > 0 && k > 0 && j < NY - 1 && k < NZ - 1) {
      const s1 = sgn(id(i + 1, j, k));
      if (s1 !== 2 && s1 !== s0) {
        const q = [cell[cid(i, j - 1, k - 1)], cell[cid(i, j, k - 1)], cell[cid(i, j, k)], cell[cid(i, j - 1, k)]];
        if (q.every((x) => x >= 0)) quads.push(...q);
      }
    }
    if (j < NY - 1 && i > 0 && k > 0 && i < NX - 1 && k < NZ - 1) {
      const s1 = sgn(id(i, j + 1, k));
      if (s1 !== 2 && s1 !== s0) {
        const q = [cell[cid(i - 1, j, k - 1)], cell[cid(i, j, k - 1)], cell[cid(i, j, k)], cell[cid(i - 1, j, k)]];
        if (q.every((x) => x >= 0)) quads.push(...q);
      }
    }
    if (k < NZ - 1 && i > 0 && j > 0 && i < NX - 1 && j < NY - 1) {
      const s1 = sgn(id(i, j, k + 1));
      if (s1 !== 2 && s1 !== s0) {
        const q = [cell[cid(i - 1, j - 1, k)], cell[cid(i, j - 1, k)], cell[cid(i, j, k)], cell[cid(i - 1, j, k)]];
        if (q.every((x) => x >= 0)) quads.push(...q);
      }
    }
  }
  return { verts: new Float32Array(verts), quads: new Uint32Array(quads) };
}
