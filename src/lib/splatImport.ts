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
