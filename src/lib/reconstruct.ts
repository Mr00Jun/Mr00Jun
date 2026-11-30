/**
 * 여러 각도의 얼굴 프레임 → 실제 3D 얼굴 점 복원 (다시점 삼각측량)
 *
 * 각 프레임에서 MediaPipe 가 찾은 같은 번호의 랜드마크 2D 위치를 모아,
 * "약원근(weak-perspective) 카메라 + 강체 얼굴" 모델로 번갈아 최소제곱을 푼다.
 *   1) 점들이 고정일 때 각 프레임의 카메라(회전·크기·이동)를 구하고
 *   2) 카메라가 고정일 때 각 점의 3D 위치를 구한다.
 * 한 장으로 '추정'한 깊이 대신, 여러 각도에서 '측정'한 깊이를 얻는다.
 * 옆으로 돌렸을 때 가려지는 점은 법선 방향으로 가중치를 낮춘다.
 */

type V3 = [number, number, number];

export interface ReconFrame {
  /** 2D 관측: N개 점의 [x, y] (단위: 프레임 가로폭) */
  pts: Float64Array;
  /** 점별 신뢰도(0~1). 있으면 가림 판정 대신 이 값을 가중치로 사용 (예: 몸 관절 visibility) */
  conf?: Float64Array;
}

export interface ReconResult {
  /** N*3, 기준(정면) 프레임 좌표계. x,y 는 기준 프레임 가로폭 단위, z 는 같은 단위(카메라 반대쪽이 +) */
  X: Float64Array;
  /** 프레임별 투영: p = A·X + t (A 2x3 행우선, t 2) — 결과 X 좌표계 기준 */
  A: Float64Array[];
  t: Float64Array[];
  /** 프레임별 재투영 오차(가로폭 대비 RMS) */
  error: number[];
}

const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a: V3): V3 => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

function inv3(m: number[]): number[] | null {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-18) return null;
  const r = 1 / det;
  return [A * r, -(b * i - c * h) * r, (b * f - c * e) * r, B * r, (a * i - c * g) * r, -(a * f - c * d) * r, C * r, -(a * h - b * g) * r, (a * e - b * d) * r];
}

/** 2x3 A 를 가장 가까운 s·[직교 두 행] 으로 보정 (약원근 카메라 조건) */
function orthogonalize(A: Float64Array) {
  // M = A Aᵀ (2x2)
  const m00 = A[0] * A[0] + A[1] * A[1] + A[2] * A[2];
  const m01 = A[0] * A[3] + A[1] * A[4] + A[2] * A[5];
  const m11 = A[3] * A[3] + A[4] * A[4] + A[5] * A[5];
  const tr = m00 + m11, det = m00 * m11 - m01 * m01;
  const disc = Math.sqrt(Math.max(0, tr * tr / 4 - det));
  const l1 = tr / 2 + disc, l2 = Math.max(1e-12, tr / 2 - disc);
  // 고유벡터
  let v1: [number, number] = Math.abs(m01) > 1e-12 ? [l1 - m11, m01] : (m00 >= m11 ? [1, 0] : [0, 1]);
  const n1 = Math.hypot(v1[0], v1[1]); v1 = [v1[0] / n1, v1[1] / n1];
  const v2: [number, number] = [-v1[1], v1[0]];
  // M^(-1/2)
  const a = 1 / Math.sqrt(l1), b = 1 / Math.sqrt(l2);
  const s00 = a * v1[0] * v1[0] + b * v2[0] * v2[0];
  const s01 = a * v1[0] * v1[1] + b * v2[0] * v2[1];
  const s11 = a * v1[1] * v1[1] + b * v2[1] * v2[1];
  const s = (Math.sqrt(l1) + Math.sqrt(l2)) / 2;
  const r0 = [0, 1, 2].map((j) => s * (s00 * A[j] + s01 * A[3 + j]));
  const r1 = [0, 1, 2].map((j) => s * (s01 * A[j] + s11 * A[3 + j]));
  A.set([...r0, ...r1]);
  return s;
}

/** 카메라 시선 방향(물체 좌표계): 두 행의 외적 */
function viewDir(A: Float64Array): V3 {
  return norm(cross([A[0], A[1], A[2]], [A[3], A[4], A[5]]));
}

function vertexNormals(X: Float64Array, tris: Uint16Array, N: number, flip: number): V3[] {
  const n: V3[] = Array.from({ length: N }, () => [0, 0, 0] as V3);
  for (let k = 0; k < tris.length; k += 3) {
    const [i, j, l] = [tris[k], tris[k + 1], tris[k + 2]];
    const a: V3 = [X[i * 3], X[i * 3 + 1], X[i * 3 + 2]];
    const e1: V3 = [X[j * 3] - a[0], X[j * 3 + 1] - a[1], X[j * 3 + 2] - a[2]];
    const e2: V3 = [X[l * 3] - a[0], X[l * 3 + 1] - a[1], X[l * 3 + 2] - a[2]];
    const c = cross(e1, e2);
    for (const v of [i, j, l]) { n[v][0] += c[0]; n[v][1] += c[1]; n[v][2] += c[2]; }
  }
  return n.map((v) => norm([v[0] * flip, v[1] * flip, v[2] * flip]));
}

const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/**
 * @param frames 프레임별 2D 관측
 * @param init 초기 3D 점 (기준 프레임의 MediaPipe x,y,z — 가로폭 단위)
 * @param ref 기준(정면) 프레임 번호 — 결과 좌표계를 이 프레임 카메라에 맞춤
 * @param tris 삼각형 (가림 판정용 법선 계산)
 */
export function reconstruct(frames: ReconFrame[], init: Float64Array, ref: number, tris: Uint16Array | null, iters = 25): ReconResult {
  const K = frames.length;
  const N = init.length / 3;
  let X = Float64Array.from(init);
  const A = frames.map(() => new Float64Array(6));
  const t = frames.map(() => new Float64Array(2));

  // 정면에서 얼굴 쪽을 향하는 법선이 카메라 쪽(-z)이 되도록 부호 결정
  const flip = tris ? (vertexNormals(X, tris, N, 1).reduce((s, v) => s + v[2], 0) > 0 ? -1 : 1) : 1;

  const W = frames.map((f) => (f.conf ? Float64Array.from(f.conf, (c) => 0.02 + c) : new Float64Array(N).fill(1)));

  const solveCameras = () => {
    for (let k = 0; k < K; k++) {
      const p = frames[k].pts, w = W[k];
      let sw = 0;
      const mx = [0, 0, 0], mp = [0, 0];
      for (let i = 0; i < N; i++) {
        sw += w[i];
        for (let d = 0; d < 3; d++) mx[d] += w[i] * X[i * 3 + d];
        mp[0] += w[i] * p[i * 2]; mp[1] += w[i] * p[i * 2 + 1];
      }
      for (let d = 0; d < 3; d++) mx[d] /= sw;
      mp[0] /= sw; mp[1] /= sw;
      const Cxx = new Array(9).fill(0), Cpx = new Array(6).fill(0);
      for (let i = 0; i < N; i++) {
        const xc = [X[i * 3] - mx[0], X[i * 3 + 1] - mx[1], X[i * 3 + 2] - mx[2]];
        const pc = [p[i * 2] - mp[0], p[i * 2 + 1] - mp[1]];
        for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) Cxx[r * 3 + c] += w[i] * xc[r] * xc[c];
        for (let r = 0; r < 2; r++) for (let c = 0; c < 3; c++) Cpx[r * 3 + c] += w[i] * pc[r] * xc[c];
      }
      const Ci = inv3(Cxx);
      if (!Ci) continue;
      for (let r = 0; r < 2; r++) for (let c = 0; c < 3; c++) {
        A[k][r * 3 + c] = Cpx[r * 3] * Ci[c] + Cpx[r * 3 + 1] * Ci[3 + c] + Cpx[r * 3 + 2] * Ci[6 + c];
      }
      orthogonalize(A[k]);
      t[k][0] = mp[0] - (A[k][0] * mx[0] + A[k][1] * mx[1] + A[k][2] * mx[2]);
      t[k][1] = mp[1] - (A[k][3] * mx[0] + A[k][4] * mx[1] + A[k][5] * mx[2]);
    }
  };

  const updateWeights = () => {
    if (!tris) return; // 신뢰도 가중치를 그대로 사용
    const n = vertexNormals(X, tris, N, flip);
    for (let k = 0; k < K; k++) {
      const d = viewDir(A[k]);
      for (let i = 0; i < N; i++) W[k][i] = 0.03 + smooth(-0.05, 0.35, -dot(n[i], d));
    }
  };

  const solvePoints = () => {
    const next = new Float64Array(X.length);
    const lam = 1e-4;
    for (let i = 0; i < N; i++) {
      const M = new Array(9).fill(0), b = [0, 0, 0];
      for (let k = 0; k < K; k++) {
        const w = W[k][i], a = A[k];
        const r0 = frames[k].pts[i * 2] - t[k][0], r1 = frames[k].pts[i * 2 + 1] - t[k][1];
        for (let r = 0; r < 3; r++) {
          for (let c = 0; c < 3; c++) M[r * 3 + c] += w * (a[r] * a[c] + a[3 + r] * a[3 + c]);
          b[r] += w * (a[r] * r0 + a[3 + r] * r1);
        }
      }
      // 관측이 부족한 방향은 이전 값을 유지하도록 약한 정규화
      const scale = (M[0] + M[4] + M[8]) / 3 || 1;
      for (let d = 0; d < 3; d++) { M[d * 4] += lam * scale; b[d] += lam * scale * X[i * 3 + d]; }
      const Mi = inv3(M);
      for (let d = 0; d < 3; d++) next[i * 3 + d] = Mi ? Mi[d * 3] * b[0] + Mi[d * 3 + 1] * b[1] + Mi[d * 3 + 2] * b[2] : X[i * 3 + d];
    }
    X = next;
  };

  solveCameras();
  for (let it = 0; it < iters; it++) {
    updateWeights();
    solvePoints();
    solveCameras();
  }

  // ---- 좌표계 고정: 기준 프레임 카메라 = 단위 회전, x,y 가 기준 프레임 좌표와 일치 ----
  const Af = A[ref];
  const sF = Math.hypot(Af[0], Af[1], Af[2]);
  const q1: V3 = norm([Af[0], Af[1], Af[2]]);
  const q2: V3 = norm([Af[3], Af[4], Af[5]]);
  const q3 = cross(q1, q2);
  const R = [q1, q2, q3];
  const out = new Float64Array(X.length);
  let zMean = 0;
  for (let i = 0; i < N; i++) {
    const x: V3 = [X[i * 3], X[i * 3 + 1], X[i * 3 + 2]];
    out[i * 3] = sF * dot(R[0], x) + t[ref][0];
    out[i * 3 + 1] = sF * dot(R[1], x) + t[ref][1];
    out[i * 3 + 2] = sF * dot(R[2], x);
    zMean += out[i * 3 + 2];
  }
  zMean /= N;
  for (let i = 0; i < N; i++) out[i * 3 + 2] -= zMean;

  // 새 좌표계 기준 프레임별 투영: X_old = Rᵀ (X_new - o) / sF,  o = [t_ref, -zMean 보정]
  const o: V3 = [t[ref][0], t[ref][1], -zMean];
  const A2: Float64Array[] = [], t2: Float64Array[] = [], error: number[] = [];
  for (let k = 0; k < K; k++) {
    const a = A[k];
    const na = new Float64Array(6);
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 3; c++) {
        // (A Rᵀ)[r][c] = Σ_j A[r][j] R[c][j]
        na[r * 3 + c] = (a[r * 3] * R[c][0] + a[r * 3 + 1] * R[c][1] + a[r * 3 + 2] * R[c][2]) / sF;
      }
    }
    const nt = new Float64Array([
      t[k][0] - (na[0] * o[0] + na[1] * o[1] + na[2] * o[2]),
      t[k][1] - (na[3] * o[0] + na[4] * o[1] + na[5] * o[2]),
    ]);
    A2.push(na); t2.push(nt);
    let e = 0, ws = 0;
    for (let i = 0; i < N; i++) {
      const px = na[0] * out[i * 3] + na[1] * out[i * 3 + 1] + na[2] * out[i * 3 + 2] + nt[0];
      const py = na[3] * out[i * 3] + na[4] * out[i * 3 + 1] + na[5] * out[i * 3 + 2] + nt[1];
      const w = W[k][i];
      e += w * ((px - frames[k].pts[i * 2]) ** 2 + (py - frames[k].pts[i * 2 + 1]) ** 2);
      ws += w;
    }
    error.push(Math.sqrt(e / ws));
  }
  return { X: out, A: A2, t: t2, error };
}
