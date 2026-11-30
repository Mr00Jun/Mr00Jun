/**
 * 실사 가상 피팅: 내 전신 사진 + 쇼핑몰 옷 사진 → 내가 그 옷을 입은 사진
 *
 * 엔진 두 가지
 *  - fashn:  FASHN 공식 API (tryon-v1.6). 키만 있으면 바로 사용. 결과는 base64 로 받아 FASHN 서버에 남기지 않음.
 *  - server: 내 GPU 서버(server/)의 /tryon — 공개 모델 FASHN VTON v1.5 (Apache-2.0) 를 직접 실행
 * API 형식은 FASHN 공식 TypeScript SDK(fashn-AI/fashn-typescript-sdk) 기준.
 */
export type TryOnCategory = 'auto' | 'tops' | 'bottoms' | 'one-pieces';

export interface TryOnConfig {
  provider: 'fashn' | 'server';
  fashnKey: string;
  serverUrl: string;
  serverKey: string;
}

export interface TryOnRequest {
  person: string; // 내 전신 사진 dataURL
  garment: string; // 옷 사진 dataURL (모델 착용 사진 OK)
  category: TryOnCategory;
  onStatus?: (msg: string) => void;
}

const FASHN = 'https://api.fashn.ai';
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** 전송량을 줄이려고 긴 변 1280 으로 줄인 JPEG */
async function compact(src: string): Promise<string> {
  const img = await new Promise<HTMLImageElement>((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });
  const s = Math.min(1, 1280 / Math.max(img.width, img.height));
  const c = document.createElement('canvas');
  c.width = Math.round(img.width * s); c.height = Math.round(img.height * s);
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.drawImage(img, 0, 0, c.width, c.height);
  return c.toDataURL('image/jpeg', 0.92);
}

const STATUS_KO: Record<string, string> = {
  starting: '시작하는 중', in_queue: '대기 중', processing: '입히는 중', queued: '대기 중', running: '입히는 중',
};

async function viaFashn(cfg: TryOnConfig, req: TryOnRequest): Promise<string> {
  const headers = { Authorization: `Bearer ${cfg.fashnKey}`, 'Content-Type': 'application/json' };
  let run: Response;
  try {
    run = await fetch(`${FASHN}/v1/run`, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        model_name: 'tryon-v1.6',
        inputs: {
          model_image: await compact(req.person),
          garment_image: await compact(req.garment),
          category: req.category,
          garment_photo_type: 'auto',
          mode: 'quality',
          output_format: 'jpeg',
          return_base64: true, // 결과를 FASHN 서버에 남기지 않음
        },
      }),
    });
  } catch {
    throw new Error('FASHN 에 연결하지 못했어요. (브라우저에서 직접 호출이 막혀 있다면 내 서버를 거쳐야 해요)');
  }
  const rj = await run.json().catch(() => ({}));
  if (!run.ok || !rj.id) throw new Error(rj?.error?.message || rj?.error || `FASHN 요청 실패 (${run.status})`);
  for (let i = 0; i < 90; i++) {
    await sleep(2000);
    const st = await (await fetch(`${FASHN}/v1/status/${rj.id}`, { headers })).json();
    if (st.status === 'completed' && st.output?.[0]) return st.output[0];
    if (['failed', 'canceled', 'time_out'].includes(st.status)) throw new Error(st.error?.message || '입히기에 실패했어요');
    req.onStatus?.(STATUS_KO[st.status] ?? st.status);
  }
  throw new Error('시간이 너무 오래 걸려요. 잠시 후 다시 시도해 주세요.');
}

async function viaServer(cfg: TryOnConfig, req: TryOnRequest): Promise<string> {
  const base = cfg.serverUrl.replace(/\/+$/, '');
  const headers = { 'X-Access-Key': cfg.serverKey };
  const toBlob = async (d: string) => (await fetch(await compact(d))).blob();
  const fd = new FormData();
  fd.append('person', await toBlob(req.person), 'person.jpg');
  fd.append('garment', await toBlob(req.garment), 'garment.jpg');
  fd.append('category', req.category === 'auto' ? 'one-pieces' : req.category);
  const r = await fetch(`${base}/tryon`, { method: 'POST', headers, body: fd });
  const j = await r.json().catch(() => ({}));
  if (!r.ok || !j.id) throw new Error(j.detail || `서버 요청 실패 (${r.status})`);
  for (let i = 0; i < 120; i++) {
    await sleep(2000);
    const st = await (await fetch(`${base}/tryon/${j.id}`, { headers })).json();
    if (st.status === 'done') {
      const img = await fetch(`${base}/tryon/${j.id}/result.jpg`, { headers });
      const b = await img.blob();
      return await new Promise((res) => { const fr = new FileReader(); fr.onload = () => res(fr.result as string); fr.readAsDataURL(b); });
    }
    if (st.status === 'error') throw new Error(st.message || '입히기에 실패했어요');
    req.onStatus?.(STATUS_KO[st.status] ?? st.message ?? '처리 중');
  }
  throw new Error('시간이 너무 오래 걸려요.');
}

export function tryOnReady(cfg: TryOnConfig) {
  return cfg.provider === 'fashn' ? !!cfg.fashnKey : !!(cfg.serverUrl && cfg.serverKey);
}

export function tryOn(cfg: TryOnConfig, req: TryOnRequest): Promise<string> {
  return cfg.provider === 'fashn' ? viaFashn(cfg, req) : viaServer(cfg, req);
}
