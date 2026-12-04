/**
 * 실사 가상 피팅: 내 전신 사진 + 쇼핑몰 옷 사진 → 내가 그 옷을 입은 사진
 *
 * 엔진 (모두 무료, 유료 API 사용 안 함):
 *  - 기본: Hugging Face 무료 공개 서버 (IDM-VTON / Leffa / Kolors / CatVTON) — 설정 없이 바로
 *  - 선택: 내 GPU 서버(Colab, server/)의 /tryon — FASHN VTON v1.5
 */
export type TryOnCategory = 'auto' | 'tops' | 'bottoms' | 'one-pieces';

export interface TryOnConfig {
  provider: 'server';
  serverUrl: string;
  serverKey: string;
  /** Hugging Face 무료 계정 토큰 (선택: 넣으면 무료 사용량이 늘어남) */
  hfToken?: string;
}

export interface TryOnRequest {
  person: string; // 내 전신 사진 dataURL
  garment: string; // 옷 사진 dataURL (모델 착용 사진 OK)
  /** 배경을 지운 옷 그림 (있으면 Hugging Face 모델엔 이걸 흰 배경에 얹어 보냄) */
  garmentCut?: string;
  category: TryOnCategory;
  onStatus?: (msg: string) => void;
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** 전송량을 줄이려고 긴 변 1024 로 줄인 JPEG (서버들은 어차피 768×1024 로 처리) */
async function compact(src: string): Promise<string> {
  const img = await new Promise<HTMLImageElement>((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });
  const s = Math.min(1, 1024 / Math.max(img.width, img.height));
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

const hasServer = (cfg: TryOnConfig) => !!(cfg.serverUrl && cfg.serverKey);

/** Hugging Face 무료 서버를 기본으로 쓰므로 항상 가능 */
export function tryOnReady(_cfg: TryOnConfig) {
  return true;
}

async function viaHF(cfg: TryOnConfig, req: TryOnRequest): Promise<string> {
  const { tryOnHF } = await import('./tryonHF');
  const toBlob = async (d: string) => (await fetch(await compact(d))).blob();
  req.onStatus?.('사진 준비 중');
  const garment = req.garmentCut ? { cut: await toBlob(req.garmentCut), model: await toBlob(req.garment) } : { cut: await toBlob(req.garment) };
  const out = await tryOnHF(await toBlob(req.person), garment, req.category, { token: cfg.hfToken || undefined, onStatus: req.onStatus });
  // 결과 얼굴이 뭉개졌으면 원래 내 얼굴로 (휴대폰 안에서)
  req.onStatus?.('얼굴 다듬는 중');
  const { keepFace } = await import('./faceFix');
  return keepFace(req.person, out);
}

/** 입어보기 서버 미리 연결 (실패해도 무시) */
export function warmTryOn(cfg: TryOnConfig, category: TryOnCategory) {
  if (hasServer(cfg)) return;
  import('./tryonHF').then((m) => m.warmUp(category, cfg.hfToken || undefined)).catch(() => {});
}

export async function tryOn(cfg: TryOnConfig, req: TryOnRequest): Promise<string> {
  if (hasServer(cfg)) {
    try { return await viaServer(cfg, req); } catch (e) {
      req.onStatus?.('내 서버 실패 → 무료 서버로');
      console.warn('[tryon] server failed', e);
    }
  }
  return viaHF(cfg, req);
}
