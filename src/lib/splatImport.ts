/**
 * 다른 학습기(예: Brush — 안드로이드/PC 에서 돌아가는 오픈소스 3DGS 학습기)로 만든
 * 3D 가우시안 .ply 를 불러와 머리 부분만 남긴다. (서버 postprocess.py 와 같은 규칙)
 * 앱에서 내보낸 학습 데이터(카메라 자세 포함)로 학습했다면 좌표가 그대로 맞는다.
 */
const SIZES: Record<string, number> = { char: 1, uchar: 1, int8: 1, uint8: 1, short: 2, ushort: 2, int16: 2, uint16: 2, int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8 };

export function cropSplatPly(buf: ArrayBuffer, meta: { center: number[]; radius: number; chinY: number; neckMargin: number }) {
  const bytes = new Uint8Array(buf);
  const headEnd = (() => {
    const s = new TextDecoder().decode(bytes.subarray(0, Math.min(bytes.length, 64 * 1024)));
    const i = s.indexOf('end_header\n');
    if (i < 0) throw new Error('PLY 파일이 아니에요');
    return { text: s.slice(0, i), len: new TextEncoder().encode(s.slice(0, i + 'end_header\n'.length)).length };
  })();
  const lines = headEnd.text.split('\n').map((l) => l.trim());
  if (!lines.some((l) => l === 'format binary_little_endian 1.0')) throw new Error('binary PLY 만 지원해요');
  let count = 0;
  const props: { name: string; type: string; off: number }[] = [];
  let stride = 0, inVertex = false;
  for (const l of lines) {
    const p = l.split(/\s+/);
    if (p[0] === 'element') { inVertex = p[1] === 'vertex'; if (inVertex) count = +p[2]; }
    else if (p[0] === 'property' && inVertex) {
      if (p[1] === 'list') throw new Error('지원하지 않는 PLY 형식');
      props.push({ name: p[2], type: p[1], off: stride });
      stride += SIZES[p[1]] ?? 4;
    }
  }
  const off = (n: string) => props.find((p) => p.name === n)?.off;
  const ox = off('x'), oy = off('y'), oz = off('z'), oo = off('opacity');
  if (ox === undefined || oy === undefined || oz === undefined) throw new Error('좌표가 없는 PLY');
  const dv = new DataView(buf, headEnd.len);
  const keep: number[] = [];
  const [cx, cy, cz] = meta.center;
  for (let i = 0; i < count; i++) {
    const b = i * stride;
    const x = dv.getFloat32(b + ox, true), y = dv.getFloat32(b + oy, true), z = dv.getFloat32(b + oz, true);
    const d = Math.hypot(x - cx, (y - cy) / 1.15, z - cz);
    if (d >= meta.radius || y >= meta.chinY + meta.neckMargin) continue;
    if (oo !== undefined && 1 / (1 + Math.exp(-dv.getFloat32(b + oo, true))) <= 0.03) continue;
    keep.push(i);
  }
  const header = new TextEncoder().encode(headEnd.text.replace(/element vertex \d+/, `element vertex ${keep.length}`) + '\nend_header\n');
  const out = new Uint8Array(header.length + keep.length * stride);
  out.set(header, 0);
  const src = new Uint8Array(buf, headEnd.len);
  keep.forEach((i, j) => out.set(src.subarray(i * stride, (i + 1) * stride), header.length + j * stride));
  return { bytes: out.buffer, total: count, kept: keep.length };
}

/**
 * 전신 실사 .ply: 사람 원통 범위 밖(배경/부유물) 제거. 얼굴 실사 머리를 따로 붙일 땐 목 위를 잘라냄.
 * 좌표: 학습 데이터와 같음 (발밑 몸 중심 원점, y 아래가 +)
 */
export function cropBodyPly(buf: ArrayBuffer, m: { radius: number; minY: number; maxY: number; headCutY: number | null }) {
  return filterPly(buf, (x, y, z) =>
    Math.hypot(x, z) < m.radius && y > m.minY && y < m.maxY && (m.headCutY === null || y > m.headCutY));
}

function filterPly(buf: ArrayBuffer, keepFn: (x: number, y: number, z: number) => boolean) {
  const bytes = new Uint8Array(buf);
  const s = new TextDecoder().decode(bytes.subarray(0, Math.min(bytes.length, 64 * 1024)));
  const hi = s.indexOf('end_header\n');
  if (hi < 0) throw new Error('PLY 파일이 아니에요');
  const text = s.slice(0, hi), hlen = new TextEncoder().encode(s.slice(0, hi + 11)).length;
  if (!text.includes('format binary_little_endian 1.0')) throw new Error('binary PLY 만 지원해요');
  let count = 0, stride = 0, inV = false;
  const props: Record<string, number> = {};
  for (const l of text.split('\n').map((x) => x.trim())) {
    const p = l.split(/\s+/);
    if (p[0] === 'element') { inV = p[1] === 'vertex'; if (inV) count = +p[2]; }
    else if (p[0] === 'property' && inV) { props[p[2]] = stride; stride += SIZES[p[1]] ?? 4; }
  }
  const dv = new DataView(buf, hlen);
  const keep: number[] = [];
  for (let i = 0; i < count; i++) {
    const b = i * stride;
    const x = dv.getFloat32(b + props.x, true), y = dv.getFloat32(b + props.y, true), z = dv.getFloat32(b + props.z, true);
    if (!keepFn(x, y, z)) continue;
    if (props.opacity !== undefined && 1 / (1 + Math.exp(-dv.getFloat32(b + props.opacity, true))) <= 0.03) continue;
    keep.push(i);
  }
  const header = new TextEncoder().encode(text.replace(/element vertex \d+/, `element vertex ${keep.length}`) + '\nend_header\n');
  const out = new Uint8Array(header.length + keep.length * stride);
  out.set(header, 0);
  const src = new Uint8Array(buf, hlen);
  keep.forEach((i, j) => out.set(src.subarray(i * stride, (i + 1) * stride), header.length + j * stride));
  return { bytes: out.buffer, total: count, kept: keep.length };
}

/**
 * 영상에 안 찍힌 뒷머리 채우기 (휴대폰만으로, AI 없이):
 * 이미 있는 머리카락 색으로, 머리 모양 타원체의 비어 있는 뒤·옆·윗부분에 점을 깔아 둥근 뒤통수를 만든다.
 * 좌표: 학습 데이터 (x 오른쪽, y 아래, z 카메라 반대쪽 = 뒤통수 방향)
 */
export function fillBackOfHead(buf: ArrayBuffer, chinY: number): ArrayBuffer {
  const bytes = new Uint8Array(buf);
  const s = new TextDecoder().decode(bytes.subarray(0, Math.min(bytes.length, 64 * 1024)));
  const hi = s.indexOf('end_header\n');
  if (hi < 0) return buf;
  const text = s.slice(0, hi), hlen = new TextEncoder().encode(s.slice(0, hi + 11)).length;
  let count = 0, stride = 0, inV = false;
  const props: Record<string, number> = {};
  for (const l of text.split('\n').map((x) => x.trim())) {
    const p = l.split(/\s+/);
    if (p[0] === 'element') { inV = p[1] === 'vertex'; if (inV) count = +p[2]; }
    else if (p[0] === 'property' && inV) { if (p[1] !== 'float' && p[1] !== 'float32') return buf; props[p[2]] = stride; stride += 4; }
  }
  const need = ['x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'];
  if (count < 500 || need.some((k) => props[k] === undefined)) return buf;
  const dv = new DataView(buf, hlen);
  const f = (i: number, k: string) => dv.getFloat32(i * stride + props[k], true);
  // 불투명한 점만으로 머리 범위 측정
  const X: number[] = [], Y: number[] = [], Z: number[] = [], idx: number[] = [];
  for (let i = 0; i < count; i++) {
    if (1 / (1 + Math.exp(-f(i, 'opacity'))) < 0.5) continue;
    X.push(f(i, 'x')); Y.push(f(i, 'y')); Z.push(f(i, 'z')); idx.push(i);
  }
  if (X.length < 300) return buf;
  const pct = (a: number[], q: number) => { const b = [...a].sort((u, v) => u - v); return b[Math.min(b.length - 1, Math.floor(q * b.length))]; };
  const crown = pct(Y, 0.01), x0 = pct(X, 0.05), x1 = pct(X, 0.95), zf = pct(Z, 0.02);
  const fhh = chinY - crown; // 정수리~턱
  if (!(fhh > 0)) return buf;
  const cx = (x0 + x1) / 2, rx = (x1 - x0) / 2;
  const ry = fhh * 0.47, cy = crown + ry * 1.0; // 뒤통수는 턱 높이 가까이까지 덮음
  const rz = rx * 1.12, cz = zf + rx * 1.12; // 코끝~뒤통수 ≈ 머리 폭 × 1.12
  // 머리카락 색: 위쪽(정수리~이마 위) 점들의 색 중앙값
  const hairDc = [0, 1, 2].map((c) => {
    const v: number[] = [];
    for (let j = 0; j < idx.length; j++) if (Y[j] < crown + fhh * 0.18) v.push(f(idx[j], `f_dc_${c}`));
    return v.length ? pct(v, 0.25) : -1.6;
  });
  // 영상에 안 찍힌 뒤쪽(귀 뒤~뒤통수)에 남은 점은 얼룩이 되므로 버리고 머리카락 껍질로 채움
  const backZ = cz + rz * 0.35;
  // 이미 점이 있는 곳은 건너뜀 (격자)
  const cell = rx / 10, key = (x: number, y: number, z: number) => `${Math.floor(x / cell)},${Math.floor(y / cell)},${Math.floor(z / cell)}`;
  const occ = new Set<string>();
  for (let j = 0; j < X.length; j++) if (Z[j] <= backZ) occ.add(key(X[j], Y[j], Z[j]));
  const near = (x: number, y: number, z: number) => {
    const a = Math.floor(x / cell), b = Math.floor(y / cell), c = Math.floor(z / cell);
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) for (let k = -1; k <= 1; k++) if (occ.has(`${a + i},${b + j},${c + k}`)) return true;
    return false;
  };
  const added: number[][] = [];
  const N = 9000, ga = Math.PI * (3 - Math.sqrt(5));
  const area = 4 * Math.PI * Math.pow((rx * ry + rx * rz + ry * rz) / 3, 1);
  const spacing = Math.sqrt(area / N);
  let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (const layer of [1, 0.94]) {
    for (let i = 0; i < N; i++) {
      const t = 1 - (2 * (i + 0.5)) / N, r = Math.sqrt(1 - t * t), ph = i * ga;
      const ux = Math.cos(ph) * r, uy = t, uz = Math.sin(ph) * r;
      const x = cx + ux * rx * layer, y = cy + uy * ry * layer, z = cz + uz * rz * layer;
      if (z < cz - rz * 0.15) continue; // 얼굴 쪽(앞)은 영상이 담당
      if (y > cy + ry * 0.75 && z < cz + rz * 0.3) continue; // 귀 아래 옆쪽은 비워 둠 (목과 겹치지 않게)
      if (near(x, y, z)) continue;
      const shade = 0.85 + rnd() * 0.3; // 머리카락 결처럼 조금씩 다른 밝기
      added.push([x, y, z, ...hairDc.map((d) => d * (d < 0 ? 2 - shade : shade))]);
    }
  }
  // 옆얼굴에 붙은 떠다니는 조각(영상이 적은 각도의 잔상) 제거: 머리 타원체를 넉넉히 벗어난 점은 버림
  const keepOld: number[] = [];
  for (let i = 0; i < count; i++) {
    const x = f(i, 'x'), y = f(i, 'y'), z = f(i, 'z');
    const e = ((x - cx) / (rx * 1.15)) ** 2 + ((y - cy) / (ry * 1.6)) ** 2 + ((z - cz) / (rz * 1.25)) ** 2;
    if (z > backZ) continue;
    if (e <= 1 || y > cy + ry) keepOld.push(i); // 턱·목 아래쪽은 이미 잘라 둔 상태 그대로
  }
  const sc = Math.log(spacing * 0.95), flat = Math.log(spacing * 0.3);
  const kept = keepOld.length;
  const header = new TextEncoder().encode(text.replace(/element vertex \d+/, `element vertex ${kept + added.length}`) + '\nend_header\n');
  const out = new Uint8Array(header.length + (kept + added.length) * stride);
  out.set(header, 0);
  const src = new Uint8Array(buf, hlen);
  keepOld.forEach((i, j) => out.set(src.subarray(i * stride, (i + 1) * stride), header.length + j * stride));
  // 방향에 따라 바뀌는 색(f_rest)은 영상이 적은 옆·뒤 각도에서 얼룩이 되므로 끔 → 어느 방향에서나 같은 색
  const restKeys = Object.keys(props).filter((k) => k.startsWith('f_rest_'));
  if (restKeys.length) {
    const kv = new DataView(out.buffer, header.length);
    for (let j = 0; j < kept; j++) for (const k of restKeys) kv.setFloat32(j * stride + props[k], 0, true);
  }
  const ov = new DataView(out.buffer, header.length + kept * stride);
  added.forEach((a, j) => {
    const b = j * stride, set = (k: string, v: number) => ov.setFloat32(b + props[k], v, true);
    set('x', a[0]); set('y', a[1]); set('z', a[2]);
    set('f_dc_0', a[3]); set('f_dc_1', a[4]); set('f_dc_2', a[5]);
    set('opacity', 3);
    // 표면을 따라 납작한 원반 (법선 방향은 얇게)
    const nx = (a[0] - cx) / rx, ny = (a[1] - cy) / ry, nz = (a[2] - cz) / rz, nl = Math.hypot(nx, ny, nz) || 1;
    // z 축을 법선으로 돌리는 쿼터니언
    const vx = -ny / nl, vy = nx / nl, w = 1 + nz / nl, ql = Math.hypot(vx, vy, w) || 1;
    set('scale_0', sc); set('scale_1', sc); set('scale_2', flat);
    set('rot_0', w / ql); set('rot_1', vx / ql); set('rot_2', vy / ql); set('rot_3', 0);
  });
  return out.buffer;
}
