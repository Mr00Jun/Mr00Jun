/**
 * 투명 배경 학습 사진 (RGBA PNG)
 * 학습기(Brush)는 알파를 '여긴 빈 공간'으로 읽음 → 배경이 머리·몸 주변에 빛나는 점으로 남지 않음
 */
import { zlibSync } from 'fflate';

let crcTable: Uint32Array | null = null;
function crc32(buf: Uint8Array) {
  if (!crcTable) {
    crcTable = new Uint32Array(256);
    for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; crcTable[n] = c >>> 0; }
  }
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = crcTable[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

/** RGBA → PNG (캔버스는 투명한 곳의 색을 지워 버려서 직접 만듦) */
export function encodePngRGBA(rgba: Uint8ClampedArray | Uint8Array, w: number, h: number): Uint8Array {
  const raw = new Uint8Array((w * 4 + 1) * h);
  for (let y = 0; y < h; y++) {
    raw[y * (w * 4 + 1)] = 0;
    raw.set(rgba.subarray(y * w * 4, (y + 1) * w * 4), y * (w * 4 + 1) + 1);
  }
  const chunk = (type: string, data: Uint8Array) => {
    const out = new Uint8Array(12 + data.length);
    const dv = new DataView(out.buffer);
    dv.setUint32(0, data.length);
    for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
    out.set(data, 8);
    dv.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)));
    return out;
  };
  const ihdr = new Uint8Array(13);
  const hv = new DataView(ihdr.buffer);
  hv.setUint32(0, w); hv.setUint32(4, h);
  ihdr[8] = 8; ihdr[9] = 6; // 8비트 RGBA
  const parts = [new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', zlibSync(raw, { level: 6 })), chunk('IEND', new Uint8Array(0))];
  const png = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let o = 0;
  for (const p of parts) { png.set(p, o); o += p.length; }
  return png;
}

/**
 * 사진 + 투명도(0~1) → PNG. 투명한 곳의 색은 가장자리 색을 번지게 채움
 * (학습기가 사진을 줄일 때 경계에 흰/검은 테두리가 생기지 않게)
 */
export function rgbaPng(id: ImageData, alpha: Float32Array, blurPx: number): Uint8Array {
  const W = id.width, H = id.height, px = id.data;
  const fg = document.createElement('canvas');
  fg.width = W; fg.height = H;
  const fctx = fg.getContext('2d')!;
  const fd = fctx.createImageData(W, H);
  for (let i = 0; i < alpha.length; i++) {
    fd.data[i * 4] = px[i * 4]; fd.data[i * 4 + 1] = px[i * 4 + 1]; fd.data[i * 4 + 2] = px[i * 4 + 2];
    fd.data[i * 4 + 3] = alpha[i] > 0.5 ? 255 : 0;
  }
  fctx.putImageData(fd, 0, 0);
  const bl = document.createElement('canvas');
  bl.width = W; bl.height = H;
  const bctx = bl.getContext('2d', { willReadFrequently: true })!;
  bctx.filter = `blur(${Math.max(2, blurPx)}px)`;
  bctx.drawImage(fg, 0, 0);
  const bd = bctx.getImageData(0, 0, W, H).data;
  const out = new Uint8ClampedArray(px.length);
  for (let i = 0; i < alpha.length; i++) {
    const a8 = Math.round(Math.min(1, Math.max(0, alpha[i])) * 255);
    if (a8 < 250 && bd[i * 4 + 3] > 0) {
      const t = a8 / 255;
      for (let ch = 0; ch < 3; ch++) out[i * 4 + ch] = Math.round(px[i * 4 + ch] * t + bd[i * 4 + ch] * (1 - t));
    } else if (a8 > 0) {
      out[i * 4] = px[i * 4]; out[i * 4 + 1] = px[i * 4 + 1]; out[i * 4 + 2] = px[i * 4 + 2];
    }
    out[i * 4 + 3] = a8;
  }
  return encodePngRGBA(out, W, H);
}
