/**
 * 원근 번들 조정 (실사 3D 학습용 카메라 위치를 정확하게)
 *
 * 셀카는 얼굴과 카메라가 30~40cm 로 가까워 원근 효과가 크다. 약원근(멀리서 본 근사) 카메라 위치로
 * 3D 가우시안을 학습하면 프레임끼리 어긋나 결과가 흐릿/겹쳐 보인다.
 * 여기서는 각 프레임의 얼굴 점 468개 위치(사진)와 3D 얼굴 점이 '원근 투영'으로 정확히 맞도록
 *  (1) 프레임별 카메라 회전·위치 (가우스-뉴턴)  (2) 3D 점 (선형 삼각측량)  (3) 초점거리 (전체 탐색)
 * 를 번갈아 다듬는다. 결과 좌표계는 입력 3D 점 좌표계에 다시 맞춰 돌려준다.
 */
type V3 = [number, number, number];
type M3 = [V3, V3, V3]; // 행 = 카메라 x,y,z 축

export interface BAFrame {
  w: number; h: number;
  obs: Float64Array; // 468*2 픽셀
  R: M3; T: V3; // 월드 → 카메라 (OpenCV: x 오른쪽, y 아래, z 앞)
}
export interface BAResult { frames: BAFrame[]; X: Float64Array; f: number[]; rms: number }

const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: V3): V3 => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

function rodrigues(w: V3): M3 {
  const th = Math.hypot(...w);
  if (th < 1e-12) return [[1, -w[2], w[1]], [w[2], 1, -w[0]], [-w[1], w[0], 1]];
  const [x, y, z] = [w[0] / th, w[1] / th, w[2] / th], c = Math.cos(th), s = Math.sin(th), C = 1 - c;
  return [[c + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, c + y * y * C, y * z * C - x * s], [z * x * C - y * s, z * y * C + x * s, c + z * z * C]];
}
const mul = (A: M3, B: M3): M3 => A.map((r) => [0, 1, 2].map((j) => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j])) as M3;

function solve(A: number[][], b: number[]): number[] | null {
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-14) return null;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  return M.map((r, i) => r[n] / r[i]);
}

function weightsFor(X: Float64Array, normals: V3[], fr: BAFrame): Float64Array {
  const w = new Float64Array(normals.length);
  // 카메라 중심(월드) = -Rᵀ T
  const C: V3 = [0, 1, 2].map((j) => -(fr.R[0][j] * fr.T[0] + fr.R[1][j] * fr.T[1] + fr.R[2][j] * fr.T[2])) as V3;
  for (let i = 0; i < normals.length; i++) {
    const v = norm([C[0] - X[i * 3], C[1] - X[i * 3 + 1], C[2] - X[i * 3 + 2]]);
    const facing = dot(normals[i], v);
    const t = Math.min(1, Math.max(0, (facing - 0.05) / 0.3));
    w[i] = 0.02 + t * t * (3 - 2 * t);
  }
  return w;
}

function project(fr: BAFrame, f: number, X: Float64Array, i: number, R = fr.R, T = fr.T): [number, number] {
  const p: V3 = [X[i * 3], X[i * 3 + 1], X[i * 3 + 2]];
  const x = dot(R[0], p) + T[0], y = dot(R[1], p) + T[1], z = Math.max(1e-6, dot(R[2], p) + T[2]);
  return [f * x / z + fr.w / 2, f * y / z + fr.h / 2];
}

function frameError(fr: BAFrame, f: number, X: Float64Array, w: Float64Array, R = fr.R, T = fr.T) {
  let e = 0;
  for (let i = 0; i < w.length; i++) {
    const [u, v] = project(fr, f, X, i, R, T);
    e += w[i] * ((u - fr.obs[i * 2]) ** 2 + (v - fr.obs[i * 2 + 1]) ** 2);
  }
  return e;
}

/** 한 프레임의 카메라 6자유도 가우스-뉴턴 (수치 미분, 감쇠 포함) */
function refineCamera(fr: BAFrame, f: number, X: Float64Array, w: Float64Array, iters = 6) {
  let lam = 1e-3;
  for (let it = 0; it < iters; it++) {
    const N = w.length;
    const res = new Float64Array(N * 2);
    for (let i = 0; i < N; i++) { const [u, v] = project(fr, f, X, i); res[i * 2] = u - fr.obs[i * 2]; res[i * 2 + 1] = v - fr.obs[i * 2 + 1]; }
    const eps = [1e-4, 1e-4, 1e-4, 1e-4 * (Math.abs(fr.T[2]) + 1), 1e-4 * (Math.abs(fr.T[2]) + 1), 1e-4 * (Math.abs(fr.T[2]) + 1)];
    const Jcols: Float64Array[] = [];
    for (let k = 0; k < 6; k++) {
      const d = [0, 0, 0, 0, 0, 0]; d[k] = eps[k];
      const R = mul(rodrigues([d[0], d[1], d[2]]), fr.R), T: V3 = [fr.T[0] + d[3], fr.T[1] + d[4], fr.T[2] + d[5]];
      const col = new Float64Array(N * 2);
      for (let i = 0; i < N; i++) { const [u, v] = project(fr, f, X, i, R, T); col[i * 2] = (u - fr.obs[i * 2] - res[i * 2]) / eps[k]; col[i * 2 + 1] = (v - fr.obs[i * 2 + 1] - res[i * 2 + 1]) / eps[k]; }
      Jcols.push(col);
    }
    const H = Array.from({ length: 6 }, () => new Array(6).fill(0)), g = new Array(6).fill(0);
    for (let i = 0; i < N * 2; i++) {
      const wi = w[i >> 1];
      for (let a = 0; a < 6; a++) { g[a] -= wi * Jcols[a][i] * res[i]; for (let b = a; b < 6; b++) H[a][b] += wi * Jcols[a][i] * Jcols[b][i]; }
    }
    for (let a = 0; a < 6; a++) { for (let b = 0; b < a; b++) H[a][b] = H[b][a]; H[a][a] *= 1 + lam; }
    const dx = solve(H, g);
    if (!dx) break;
    const R = mul(rodrigues([dx[0], dx[1], dx[2]]), fr.R), T: V3 = [fr.T[0] + dx[3], fr.T[1] + dx[4], fr.T[2] + dx[5]];
    if (frameError(fr, f, X, w, R, T) < frameError(fr, f, X, w)) { fr.R = R; fr.T = T; lam *= 0.3; } else lam *= 10;
  }
}

/** 카메라 고정, 3D 점 선형 삼각측량 (이전 값으로 약하게 묶음) */
function refinePoints(frames: BAFrame[], f: number, X: Float64Array, W: Float64Array[]) {
  const N = X.length / 3, out = new Float64Array(X);
  for (let i = 0; i < N; i++) {
    const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], b = [0, 0, 0];
    frames.forEach((fr, k) => {
      const w = W[k][i];
      const xn = (fr.obs[i * 2] - fr.w / 2) / f, yn = (fr.obs[i * 2 + 1] - fr.h / 2) / f;
      for (const [row, val, tr, tv] of [[fr.R[0], xn, fr.T[0], 0], [fr.R[1], yn, fr.T[1], 1]] as [V3, number, number, number][]) {
        void tv;
        const a: V3 = [val * fr.R[2][0] - row[0], val * fr.R[2][1] - row[1], val * fr.R[2][2] - row[2]];
        const rhs = tr - val * fr.T[2];
        for (let r = 0; r < 3; r++) { b[r] += w * a[r] * rhs; for (let c = 0; c < 3; c++) A[r][c] += w * a[r] * a[c]; }
      }
    });
    const sc = (A[0][0] + A[1][1] + A[2][2]) / 3 * 1e-3;
    for (let d = 0; d < 3; d++) { A[d][d] += sc; b[d] += sc * X[i * 3 + d]; }
    const x = solve(A, b);
    if (x) for (let d = 0; d < 3; d++) out[i * 3 + d] = x[d];
  }
  X.set(out);
}

function faceNormals(X: Float64Array, tris: ArrayLike<number>, flip: number): V3[] {
  const N = X.length / 3, n: V3[] = Array.from({ length: N }, () => [0, 0, 0] as V3);
  for (let t = 0; t < tris.length; t += 3) {
    const [i, j, k] = [tris[t], tris[t + 1], tris[t + 2]];
    const a: V3 = [X[i * 3], X[i * 3 + 1], X[i * 3 + 2]];
    const c = cross([X[j * 3] - a[0], X[j * 3 + 1] - a[1], X[j * 3 + 2] - a[2]], [X[k * 3] - a[0], X[k * 3 + 1] - a[1], X[k * 3 + 2] - a[2]]);
    for (const v of [i, j, k]) { n[v][0] += c[0]; n[v][1] += c[1]; n[v][2] += c[2]; }
  }
  return n.map((v) => norm([v[0] * flip, v[1] * flip, v[2] * flip]));
}

/**
 * @param frames 초기 카메라(약원근에서 변환) + 관측
 * @param X0 초기 3D 점 (얼굴 중심 원점 좌표)
 * @param f0 초기 초점거리(픽셀, 모든 프레임 같은 카메라)
 */
export function bundleAdjust(frames: BAFrame[], X0: Float64Array, f0: number, tris: ArrayLike<number>): BAResult {
  const flip = faceNormals(X0, tris, 1).reduce((s, v) => s + v[2], 0) > 0 ? -1 : 1; // 정면 카메라 쪽(-z)이 바깥
  const run = (f: number, rounds: number, X: Float64Array, frs: BAFrame[]) => {
    let W: Float64Array[] = [];
    for (let r = 0; r < rounds; r++) {
      const nrm = faceNormals(X, tris, flip);
      W = frs.map((fr) => weightsFor(X, nrm, fr));
      frs.forEach((fr, k) => refineCamera(fr, f, X, W[k]));
      refinePoints(frs, f, X, W);
    }
    let e = 0, ws = 0;
    frs.forEach((fr, k) => { e += frameError(fr, f, X, W[k]); ws += W[k].reduce((a, b) => a + b, 0); });
    return Math.sqrt(e / Math.max(ws, 1e-9));
  };
  const clone = () => ({ X: Float64Array.from(X0), frs: frames.map((fr) => ({ ...fr, R: fr.R.map((r) => [...r]) as M3, T: [...fr.T] as V3 })) });
  // 초점거리: 0.6~1.8배 구간을 황금분할 탐색 (짧은 반복으로 비교)
  let lo = 0.6, hi = 1.8;
  const g = (Math.sqrt(5) - 1) / 2;
  const score = (m: number) => { const c = clone(); return run(f0 * m, 3, c.X, c.frs); };
  let a = hi - g * (hi - lo), b = lo + g * (hi - lo), fa = score(a), fb = score(b);
  for (let it = 0; it < 8; it++) {
    if (fa < fb) { hi = b; b = a; fb = fa; a = hi - g * (hi - lo); fa = score(a); }
    else { lo = a; a = b; fa = fb; b = lo + g * (hi - lo); fb = score(b); }
  }
  const fBest = f0 * (fa < fb ? a : b);
  const c = clone();
  const rms = run(fBest, 8, c.X, c.frs);
  return { frames: c.frs, X: c.X, f: c.frs.map(() => fBest), rms };
}

/** 약원근 카메라(크롭좌표→픽셀 A,t)를 원근 카메라 초기값으로 (월드 = X - origin) */
export function weakToPerspective(A: number[], t: number[], w: number, h: number, f: number, origin: V3): { R: M3; T: V3 } {
  const tx = t[0] + A[0] * origin[0] + A[1] * origin[1] + A[2] * origin[2];
  const ty = t[1] + A[3] * origin[0] + A[4] * origin[1] + A[5] * origin[2];
  const r1: V3 = [A[0], A[1], A[2]], r2: V3 = [A[3], A[4], A[5]];
  const s = (Math.hypot(...r1) + Math.hypot(...r2)) / 2;
  const q1 = norm(r1), q2 = norm(r2), q3 = norm(cross(q1, q2));
  const D = f / s;
  return { R: [q1, q2, q3], T: [(tx - w / 2) / s, (ty - h / 2) / s, D] };
}

/**
 * 유사변환 맞춤(Horn 쿼터니언): dst ≈ s·R·src + t
 * 번들 조정 후 좌표계가 조금 흘러도, 원래 좌표계(앱의 얼굴 좌표)로 되돌리기 위해 사용
 */
export function similarity(src: Float64Array, dst: Float64Array): { s: number; R: M3; t: V3 } {
  const n = src.length / 3;
  const cs: V3 = [0, 0, 0], cd: V3 = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let d = 0; d < 3; d++) { cs[d] += src[i * 3 + d] / n; cd[d] += dst[i * 3 + d] / n; }
  const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  let vs = 0, vd = 0;
  for (let i = 0; i < n; i++) {
    const a = [0, 1, 2].map((d) => src[i * 3 + d] - cs[d]), b = [0, 1, 2].map((d) => dst[i * 3 + d] - cd[d]);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) S[r][c] += a[r] * b[c];
    vs += a[0] ** 2 + a[1] ** 2 + a[2] ** 2; vd += b[0] ** 2 + b[1] ** 2 + b[2] ** 2;
  }
  const [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = S;
  const Nm = [
    [xx + yy + zz, yz - zy, zx - xz, xy - yx],
    [yz - zy, xx - yy - zz, xy + yx, zx + xz],
    [zx - xz, xy + yx, -xx + yy - zz, yz + zy],
    [xy - yx, zx + xz, yz + zy, -xx - yy + zz],
  ];
  // 가장 큰 고유값의 고유벡터 (양수가 되도록 이동 후 거듭제곱법)
  const shift = Math.abs(xx) + Math.abs(yy) + Math.abs(zz) + Math.abs(xy) + Math.abs(xz) + Math.abs(yx) + Math.abs(yz) + Math.abs(zx) + Math.abs(zy);
  let q = [1, 0, 0, 0];
  for (let it = 0; it < 200; it++) {
    const nq = Nm.map((r, i) => r[0] * q[0] + r[1] * q[1] + r[2] * q[2] + r[3] * q[3] + shift * q[i]);
    const l = Math.hypot(...nq); q = nq.map((v) => v / l);
  }
  const [w, x, y, z] = q;
  const R: M3 = [
    [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
  ];
  const s = Math.sqrt(vd / Math.max(vs, 1e-12));
  const Rc = [0, 1, 2].map((r) => dot(R[r], cs));
  return { s, R, t: [cd[0] - s * Rc[0], cd[1] - s * Rc[1], cd[2] - s * Rc[2]] };
}
