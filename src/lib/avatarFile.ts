/**
 * 내 아바타 파일 (.zip) — 얼굴·전신 스캔, 실사 3D, 신체 정보를 한 파일로 저장/불러오기
 * 다른 기기(또는 PC에서 만든 결과)를 이 휴대폰 앱에 그대로 옮길 때 사용.
 * 토큰·서버 주소 같은 설정은 넣지 않음.
 */
import { strToU8, strFromU8, unzipSync, zipSync } from 'fflate';
import { dbGet, dbSet } from './db';

const KEYS = ['profile', 'photos', 'style', 'bodyScan', 'splatHead', 'bodySplat', 'realVer', 'myPhoto', 'realAvatar', 'fits', 'bodyMeasure'] as const;
const MAGIC = 'fitme-avatar';

type Bin = { __bin: number; t: string };
const TYPED: Record<string, { new (b: ArrayBuffer): ArrayBufferView }> = {
  Float32Array, Float64Array, Uint8Array, Uint16Array, Uint32Array, Int8Array, Int16Array, Int32Array, Uint8ClampedArray,
};

function encode(v: unknown, bins: Uint8Array[]): unknown {
  if (v instanceof ArrayBuffer) { bins.push(new Uint8Array(v.slice(0))); return { __bin: bins.length - 1, t: 'ArrayBuffer' } as Bin; }
  if (ArrayBuffer.isView(v)) {
    const u = new Uint8Array(v.buffer.slice(v.byteOffset, v.byteOffset + v.byteLength) as ArrayBuffer);
    bins.push(u);
    return { __bin: bins.length - 1, t: v.constructor.name } as Bin;
  }
  if (Array.isArray(v)) return v.map((x) => encode(x, bins));
  if (v && typeof v === 'object') {
    const o: Record<string, unknown> = {};
    for (const [k, x] of Object.entries(v)) if (x !== undefined) o[k] = encode(x, bins);
    return o;
  }
  return v;
}

function decode(v: unknown, files: Record<string, Uint8Array>): unknown {
  if (Array.isArray(v)) return v.map((x) => decode(x, files));
  if (v && typeof v === 'object') {
    const b = v as Bin;
    if (typeof b.__bin === 'number' && typeof b.t === 'string') {
      const u = files[`bin/${b.__bin}`];
      if (!u) throw new Error('파일 일부가 빠져 있어요');
      const buf = u.buffer.slice(u.byteOffset, u.byteOffset + u.byteLength) as ArrayBuffer;
      if (b.t === 'ArrayBuffer') return buf;
      const T = TYPED[b.t];
      return T ? new T(buf) : buf;
    }
    const o: Record<string, unknown> = {};
    for (const [k, x] of Object.entries(v)) o[k] = decode(x, files);
    return o;
  }
  return v;
}

/** 지금 앱에 저장된 아바타를 파일로 */
export async function exportAvatarFile(): Promise<Blob> {
  const bins: Uint8Array[] = [];
  const data: Record<string, unknown> = {};
  for (const k of KEYS) {
    const v = await dbGet<unknown>(k);
    if (v !== undefined && v !== null) data[k] = encode(v, bins);
  }
  const files: Record<string, Uint8Array> = { 'avatar.json': strToU8(JSON.stringify({ magic: MAGIC, v: 1, createdAt: Date.now(), data })) };
  bins.forEach((b, i) => { files[`bin/${i}`] = b; });
  const zip = zipSync(files, { level: 1 });
  return new Blob([zip as BlobPart], { type: 'application/zip' });
}

/** 아바타 파일을 이 앱에 적용 (적용 후 새로고침 필요) — 들어 있던 항목 이름을 돌려줌 */
export async function importAvatarFile(file: Blob): Promise<string[]> {
  let files: Record<string, Uint8Array>;
  try {
    files = unzipSync(new Uint8Array(await file.arrayBuffer()));
  } catch {
    throw new Error('FitMe 아바타 파일이 아니에요 (.zip 을 열 수 없어요)');
  }
  const meta = files['avatar.json'];
  if (!meta) throw new Error('FitMe 아바타 파일이 아니에요');
  const j = JSON.parse(strFromU8(meta)) as { magic?: string; data?: Record<string, unknown> };
  if (j.magic !== MAGIC || !j.data) throw new Error('FitMe 아바타 파일이 아니에요');
  const got: string[] = [];
  for (const k of KEYS) {
    if (!(k in j.data)) continue;
    await dbSet(k, decode(j.data[k], files));
    got.push(k);
  }
  await dbSet('onboarded', true);
  return got;
}
