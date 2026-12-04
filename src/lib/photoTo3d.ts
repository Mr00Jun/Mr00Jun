/**
 * 옷 입은 실사 사진 한 장 → 돌려 볼 수 있는 실사 3D (무료 공개 모델 IDOL, Hugging Face)
 * GPU 를 약 3분 쓰므로 Hugging Face 무료 계정 토큰이 필요 (토큰 없으면 무료 한도에 걸림)
 */
import { gradioModule } from './tryonHF';
import { getSegmenter } from './garment';

/**
 * 3D 품질을 높이는 사진 손질: 사람만 남기고(배경·벽 그림자 제거) 흰 배경에,
 * 사람이 화면을 꽉 채우게 잘라 3:4 로 맞춤 → 얼굴·몸이 더 많은 픽셀로 들어감
 */
export async function prepFor3d(image: Blob): Promise<Blob> {
  const bmp = await createImageBitmap(image);
  const W = bmp.width, H = bmp.height;
  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(bmp, 0, 0);
  let mask: Float32Array | null = null, mw = 0, mh = 0;
  try {
    const seg = await getSegmenter();
    const res = seg.segment(c);
    const bg = res.confidenceMasks?.[0];
    if (bg) { mw = bg.width; mh = bg.height; mask = bg.getAsFloat32Array().slice(); }
    res.close?.();
  } catch { mask = null; }
  if (!mask) return image;
  // 사람 영역(배경 확률 < 0.5) 상자
  let x0 = mw, y0 = mh, x1 = -1, y1 = -1;
  for (let y = 0; y < mh; y++) for (let x = 0; x < mw; x++) if (mask[y * mw + x] < 0.5) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  if (x1 < 0) return image;
  const px = (v: number) => (v / mw) * W, py = (v: number) => (v / mh) * H;
  const bx0 = px(x0), by0 = py(y0), bw = px(x1 + 1) - bx0, bh = py(y1 + 1) - by0;
  // 배경을 흰색으로 (가장자리는 부드럽게)
  const id = ctx.getImageData(0, 0, W, H), d = id.data;
  for (let y = 0; y < H; y++) {
    const my = Math.min(mh - 1, Math.floor((y / H) * mh));
    for (let x = 0; x < W; x++) {
      const m = mask[my * mw + Math.min(mw - 1, Math.floor((x / W) * mw))];
      const a = Math.max(0, Math.min(1, (0.75 - m) / 0.5)); // 사람일수록 1
      const i = (y * W + x) * 4;
      for (let k = 0; k < 3; k++) d[i + k] = d[i + k] * a + 255 * (1 - a);
    }
  }
  ctx.putImageData(id, 0, 0);
  // 사람이 세로 90% 를 채우는 3:4 화면
  const outH = 1024, outW = 768;
  const sc = Math.min((outH * 0.9) / bh, (outW * 0.9) / bw);
  const o = document.createElement('canvas');
  o.width = outW; o.height = outH;
  const oc = o.getContext('2d')!;
  oc.fillStyle = '#fff';
  oc.fillRect(0, 0, outW, outH);
  oc.imageSmoothingQuality = 'high';
  oc.drawImage(c, bx0, by0, bw, bh, (outW - bw * sc) / 2, (outH - bh * sc) / 2, bw * sc, bh * sc);
  return await new Promise<Blob>((r) => o.toBlob((b) => r(b!), 'image/png'));
}

export interface Model3D { bytes: ArrayBuffer; name: string; kind: 'splat' | 'mesh' }

/** 원본 → 같은 모델을 올린 다른 무료 서버들 (요청 GPU 시간이 짧은 곳은 계정 없이도 될 수 있음) */
export const SPACES_3D = ['AmandaCat/idol-image-to-3d', 'speridlabs/idol', 'BudgetAny/budget3d-idol', 'prithivMLmods/idol-imagine-fast'];

export async function photoTo3d(image: Blob, opts: { token?: string; onStatus?: (s: string) => void; spaces?: string[]; onEvent?: (ev: unknown) => void; overrides?: Record<string, unknown> } = {}): Promise<Model3D> {
  const errs: string[] = [];
  opts.onStatus?.('사진 손질 중');
  image = await prepFor3d(image).catch(() => image);
  for (const space of opts.spaces ?? SPACES_3D) {
    try { return await one(space, image, opts); } catch (e) {
      const m = String((e as Error)?.message ?? e);
      errs.push(`${space.split('/')[1]}: ${m.slice(0, 160)}`);
      opts.onEvent?.({ space, error: m });
    }
  }
  const quota = errs.some((e) => /quota|maximum allowed|GPU 사용 시간/i.test(e));
  throw new Error(`${quota ? '무료 GPU 사용 시간이 부족해요. 설정 → 입어보기 설정에 Hugging Face 무료 계정 토큰을 넣어 주세요.\n\n' : '3D 서버들이 모두 실패했어요.\n\n'}${errs.join('\n')}`);
}

async function one(SPACE: string, image: Blob, opts: { token?: string; onStatus?: (s: string) => void; onEvent?: (ev: unknown) => void; overrides?: Record<string, unknown> }): Promise<Model3D> {
  const onStatus = opts.onStatus ?? (() => {});
  const { Client, handle_file } = await gradioModule();
  onStatus(`3D 서버 연결 중 (${SPACE.split('/')[1]})`);
  const o = opts.token ? { hf_token: opts.token } : {};
  const direct = `https://${SPACE.toLowerCase().replace(/[^a-z0-9]+/g, '-')}.hf.space`;
  const app = await Client.connect(SPACE, o).catch(() => Client.connect(direct, o));
  const api = (await app.view_api()) as { named_endpoints: Record<string, { parameters: { parameter_name: string; component: string; parameter_default?: unknown; parameter_has_default?: boolean; python_type?: { type?: string } }[]; returns: { component: string }[] }> };
  const eps = api.named_endpoints ?? {};
  const ep = Object.keys(eps).find((k) => eps[k].parameters.some((x) => /image/i.test(x.component)) && eps[k].returns.some((x) => /model3d|file/i.test(x.component)));
  if (!ep) throw new Error('3D 기능을 찾지 못함');
  const img = handle_file(image);
  const inputs = eps[ep].parameters.map((x) => {
    if (/image/i.test(x.component)) return img;
    if (opts.overrides && x.parameter_name in opts.overrides) return opts.overrides[x.parameter_name];
    if (/^budget$/i.test(x.parameter_name)) return 1; // 품질 100%
    if (/mode/i.test(x.parameter_name)) { const want = (opts.overrides?.__mode as string) ?? 'real'; /* 사진 손질 후엔 실사 모드가 뒷모습·다리가 더 깨끗 */ const m = (x.python_type?.type ?? '').match(new RegExp(`'(${want}[^']*)'`, 'i')); return m ? m[1] : x.parameter_default; }
    return x.parameter_has_default ? x.parameter_default : null;
  });
  opts.onEvent?.({ space: SPACE, ep, inputs: inputs.map((v) => (v === img ? 'IMG' : v)), names: eps[ep].parameters.map((x) => `${x.parameter_name}:${(x.python_type?.type ?? '').slice(0, 50)}`), returns: eps[ep].returns.map((x) => x.component) });
  const job = app.submit(ep, inputs);
  let data: unknown = null;
  for await (const msg of job) {
    if (msg.type === 'status') {
      if (msg.stage === 'error') {
        const m = msg.message || '3D 만들기 실패';
        throw new Error(/quota|exceeded|maximum allowed/i.test(m) ? `무료 GPU 사용 시간이 부족해요. 설정에 Hugging Face 무료 계정 토큰을 넣어 주세요.\n(${m.slice(0, 120)})` : m);
      }
      if (msg.position != null && msg.position > 0) onStatus(`3D 대기 중 · 앞에 ${msg.position}명`);
      else onStatus(`3D 만드는 중${msg.eta ? ` · 약 ${Math.ceil(msg.eta)}초` : ' · 2~3분'}`);
    }
    if (msg.type === 'data') { data = msg.data; opts.onEvent?.({ space: SPACE, data: JSON.stringify(msg.data).slice(0, 600) }); break; }
  }
  const list = Array.isArray(data) ? data : [data];
  const f = list.find((d) => d && typeof d === 'object' && 'url' in (d as object)) as { url: string; orig_name?: string } | undefined;
  if (!f) throw new Error('3D 결과 파일이 없어요');
  onStatus('3D 받는 중');
  const r = await fetch(f.url, opts.token ? { headers: { Authorization: `Bearer ${opts.token}` } } : undefined);
  if (!r.ok) throw new Error(`3D 받기 실패 (${r.status})`);
  const name = f.orig_name || f.url.split('/').pop() || 'model';
  const kind = /\.(glb|gltf|obj)$/i.test(name) ? 'mesh' : 'splat';
  return { bytes: await r.arrayBuffer(), name, kind };
}
