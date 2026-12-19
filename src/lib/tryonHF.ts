/**
 * 실사 가상 피팅 — Hugging Face 무료 공개 서버(Space)를 휴대폰 브라우저에서 바로 호출
 *
 * 모델 (모두 무료 공개):
 *  - FASHN 1.5    : 상의 / 하의 / 원피스 (글자·무늬까지 가장 정확)
 *  - IDM-VTON     : 상의 (자연스러운 편)
 *  - Leffa        : 상의 / 하의 / 원피스
 *  - Kolors Try-On: 상의
 *  - CatVTON      : 상의 / 하의 / 전체
 * 한 곳이 바쁘거나 무료 사용량이 끝나면 다음 곳으로 자동으로 넘어감.
 * 각 서버의 입력 이름은 서버가 알려주는 API 목록(view_api)을 읽어 맞춰 채움 → 서버가 조금 바뀌어도 동작.
 */
import type { TryOnCategory } from './tryon';

interface Param {
  label?: string;
  parameter_name?: string;
  parameter_default?: unknown;
  parameter_has_default?: boolean;
  type?: string;
  component?: string;
  python_type?: { type?: string };
}
interface ApiInfo { named_endpoints: Record<string, { parameters: Param[]; returns: Param[] }> }
interface GClient {
  view_api: () => Promise<unknown>;
  submit: (ep: string, data: unknown[]) => AsyncIterable<{ type: string; stage?: string; message?: string; position?: number; eta?: number; data?: unknown }>;
  close?: () => void;
}
type Mod = { Client: { connect: (ref: string, o?: Record<string, unknown>) => Promise<GClient> }; handle_file: (b: Blob) => unknown };

/** 상의/하의/원피스별로 시도할 서버 순서 */
const SPACES: Record<'tops' | 'bottoms' | 'one-pieces', string[]> = {
  // 2026-12 점검: FASHN 1.5 가 글자·무늬까지 가장 정확 (실사 품질 최고) → 먼저, 안 되면 IDM-VTON
  tops: ['fashn-ai/fashn-vton-1.5', 'yisol/IDM-VTON', 'Nymbo/Virtual-Try-On', 'Nymbo/fashn-vton-1.5', 'franciszzj/Leffa', 'levihsu/OOTDiffusion'],
  bottoms: ['fashn-ai/fashn-vton-1.5', 'Nymbo/fashn-vton-1.5', 'merve/fashn-vton-1.5', 'franciszzj/Leffa', 'levihsu/OOTDiffusion', 'multimodalart/CatVTON-zerogpu'],
  'one-pieces': ['fashn-ai/fashn-vton-1.5', 'Nymbo/fashn-vton-1.5', 'merve/fashn-vton-1.5', 'franciszzj/Leffa', 'levihsu/OOTDiffusion', 'multimodalart/CatVTON-zerogpu'],
};
const NICE: Record<string, string> = {
  'fashn-ai/fashn-vton-1.5': 'FASHN', 'Nymbo/fashn-vton-1.5': 'FASHN(2)', 'merve/fashn-vton-1.5': 'FASHN(3)', 'levihsu/OOTDiffusion': 'OOTDiffusion', 'multimodalart/CatVTON-zerogpu': 'CatVTON', 'Nymbo/Virtual-Try-On': 'IDM-VTON(2)', 'yisol/IDM-VTON': 'IDM-VTON', 'franciszzj/Leffa': 'Leffa', 'Kwai-Kolors/Kolors-Virtual-Try-On': 'Kolors', 'zhengchong/CatVTON': 'CatVTON',
};
/** 엔드포인트 이름 우선순위 */
const PREFER = ['/tryon', '/leffa_predict_vt', '/submit_function', '/predict', '/process'];

let mods: Promise<Mod[]> | null = null;
/** 새 클라이언트 → 안 되면 예전 클라이언트 (서버의 Gradio 버전이 제각각이라) */
function loadClients() {
  if (!mods) {
    mods = Promise.all([
      import('@gradio/client').then((m) => m as unknown as Mod).catch(() => null),
    ]).then((l) => l.filter(Boolean) as Mod[]);
  }
  return mods;
}

const literals = (p: Param) => {
  const t = p.python_type?.type ?? p.type ?? '';
  const m = t.match(/Literal\[(.*)\]/);
  return m ? [...m[1].matchAll(/'([^']*)'|"([^"]*)"/g)].map((x) => x[1] ?? x[2]) : [];
};
const nameOf = (p: Param) => `${p.parameter_name ?? ''} ${p.label ?? ''}`.toLowerCase();
const isImage = (p: Param) => /image|editor/i.test(p.component ?? '') || /filepath|imagedata|dict\(background/i.test(p.python_type?.type ?? '');
const isEditor = (p: Param) => /editor/i.test(p.component ?? '') || /background/i.test(p.python_type?.type ?? '');

function pick(choices: string[], wants: string[]) {
  for (const w of wants) { const c = choices.find((x) => x.toLowerCase() === w); if (c) return c; }
  for (const w of wants) { const c = choices.find((x) => x.toLowerCase().includes(w)); if (c) return c; }
  return undefined;
}

/** 서버의 입력 목록에 맞춰 값 채우기 */
export function buildInputs(params: Param[], person: unknown, personEditor: unknown, garment: unknown, cat: 'tops' | 'bottoms' | 'one-pieces', onModel = false, masked = false) {
  const images = params.filter(isImage);
  // 옷 이미지: 이름에 garm/cloth/ref/garment, 아니면 두 번째 이미지
  const gIdx = images.findIndex((p) => /garm|cloth|ref|garment|vt_ref/.test(nameOf(p)));
  const garmentParam = gIdx >= 0 ? images[gIdx] : images[1];
  return params.map((p) => {
    const n = nameOf(p);
    if (isImage(p)) {
      if (p === garmentParam) return garment;
      return isEditor(p) ? personEditor : person;
    }
    const ch = literals(p);
    if (/garment_type|cloth_type|category|garment type|cloth type/.test(n)) {
      const w = cat === 'tops' ? ['upper_body', 'upper', 'tops', 'upper body'] : cat === 'bottoms' ? ['lower_body', 'lower', 'bottoms', 'lower body'] : ['dresses', 'overall', 'one-pieces', 'dress'];
      return pick(ch, w) ?? w[0];
    }
    if (/photo_type|photo type/.test(n)) return onModel ? pick(ch, ['model']) ?? 'model' : pick(ch, ['flat-lay', 'flat_lay', 'flat']) ?? 'flat-lay';
    if (/model_type|model type/.test(n)) return pick(ch, [cat === 'tops' ? 'viton_hd' : 'dress_code']) ?? (cat === 'tops' ? 'viton_hd' : 'dress_code');
    if (/show_type|show type/.test(n)) return pick(ch, ['result only', 'result']) ?? p.parameter_default ?? 'result only';
    if (/garment_des|description|prompt|garment des/.test(n)) return cat === 'tops' ? 'a shirt' : cat === 'bottoms' ? 'pants' : 'an outfit';
    // 참/거짓 값 (서버에 따라 'True'/'False' 글자로 받기도 함)
    const bool = (v: boolean) => (ch.length && !ch.every((c) => /^(true|false)$/i.test(c)) ? pick(ch, [String(v)]) ?? ch[0] : v);
    // 마스크 모드: 원래 옷 자리를 가리고 새로 그림 → 헐렁한 원래 옷 속 몸을 날씬하게 짐작하지 않고 실제 체형대로 옷을 채움
    if (masked && /segmentation/.test(n)) return bool(false);
    if (/is_checked_crop|crop/.test(n)) return bool(true); // 전신 사진 → 3:4 로 맞춰 자르고 다시 붙임
    if (/is_checked|auto.?mask|auto.?generated/.test(n)) return bool(true);
    if (/repaint|acceleration|randomize/.test(n)) return bool(false);
    if (/seed/.test(n)) return p.parameter_has_default ? p.parameter_default : 42;
    if (p.parameter_has_default) return p.parameter_default;
    if (/bool/i.test(p.python_type?.type ?? p.type ?? '')) return false;
    if (/int|float|number/i.test(p.python_type?.type ?? p.type ?? '')) return /step/.test(n) ? 30 : /scale|guidance/.test(n) ? 2.5 : 0;
    return ch[0] ?? null;
  });
}

export function findEndpoint(api: ApiInfo, cat: 'tops' | 'bottoms' | 'one-pieces' = 'tops') {
  const eps = api.named_endpoints ?? {};
  const ok = (name: string) => (eps[name]?.parameters ?? []).filter(isImage).length >= 2;
  // 하의·원피스: 종류를 고를 수 있는 기능 우선 (OOTDiffusion 의 /process_dc 등)
  const withCat = (name: string) => ok(name) && eps[name].parameters.some((p) => /category|garment_type|cloth_type|garment type/.test(nameOf(p)));
  if (cat !== 'tops') { const c = Object.keys(eps).find(withCat); if (c) return c; }
  return PREFER.find(ok) ?? Object.keys(eps).find(ok) ?? null;
}

async function toDataUrl(b: Blob) {
  return new Promise<string>((res) => { const fr = new FileReader(); fr.onload = () => res(fr.result as string); fr.readAsDataURL(b); });
}

function resultUrl(data: unknown): string | null {
  // 이미지 / [이미지, ...] / 갤러리 [[{image:{url}}]] 모두 처리
  let first: unknown = data;
  for (let k = 0; k < 3 && Array.isArray(first); k++) first = first[0];
  if (!first) return null;
  if (typeof first === 'string') return first;
  const o = first as { url?: string; composite?: { url?: string }; image?: { url?: string } };
  return o.url ?? o.composite?.url ?? o.image?.url ?? null;
}

/** API 목록을 숨긴 서버: 알려진 입력 순서 */
const HIDDEN: Record<string, { ep: string; inputs: (p: unknown, g: unknown) => unknown[] }> = {
  'Kwai-Kolors/Kolors-Virtual-Try-On': { ep: '/tryon', inputs: (p, g) => [p, g, 0, true] },
};

const quotaMsg = (m: string) => /quota|exceeded|gpu.*limit|zerogpu|too many|rate/i.test(m);

async function runOne(mod: Mod, space: string, person: Blob, garmentIn: Blob | { cut: Blob; model?: Blob }, cat: 'tops' | 'bottoms' | 'one-pieces', token: string | undefined, onStatus: (s: string) => void, onEvent?: (space: string, ev: unknown) => void, masked = false) {
  const nice = NICE[space] ?? space;
  onStatus(`${nice} 서버 연결 중`);
  const opt = token ? { hf_token: token } : {};
  const direct = `https://${space.toLowerCase().replace(/[^a-z0-9]+/g, '-')}.hf.space`;
  const key = `${space}|${token ?? ''}`;
  let cached = conns.get(key);
  if (!cached) {
    let tries = 0;
    // 서버 정보 조회가 막히면 서버 주소로 바로 연결
    const connect = () => (tries++ === 0 ? mod.Client.connect(space, opt) : mod.Client.connect(direct, opt));
    cached = (async () => {
      // 잠든 서버를 깨우는 중이면 처음 연결이 실패하기도 함 → 잠깐 뒤 한 번 더
      const app = await connect().catch(async (e) => {
        if (!/metadata|config|503|502/i.test(String((e as Error)?.message ?? e))) throw e;
        onStatus(`${nice} 서버 깨우는 중`);
        await new Promise((r) => setTimeout(r, 4000));
        return connect();
      });
      return { app, api: (await app.view_api()) as ApiInfo };
    })();
    conns.set(key, cached);
    cached.catch(() => conns.delete(key));
  }
  const { app, api } = await cached;
  try {
    onEvent?.(space, { api });
    let ep = findEndpoint(api, cat);
    // '모델 착용 사진'을 받는 서버(FASHN)에는 쇼핑몰 원본 사진을 그대로, 나머지는 배경 지운 옷만
    const g = garmentIn instanceof Blob ? { cut: garmentIn } : garmentIn;
    const onModel = !!(g.model && ep && api.named_endpoints[ep].parameters.some((p) => /photo_type|photo type/.test(nameOf(p))));
    const pFile = mod.handle_file(person), gFile = mod.handle_file(onModel ? g.model! : g.cut);
    const editor = { background: pFile, layers: [], composite: null };
    let inputs: unknown[];
    if (ep) inputs = buildInputs(api.named_endpoints[ep].parameters, pFile, editor, gFile, cat, onModel, masked);
    else if (HIDDEN[space]) { ep = HIDDEN[space].ep; inputs = HIDDEN[space].inputs(pFile, gFile); }
    else throw new Error(`${nice}: 입어보기 기능을 찾지 못함`);
    onEvent?.(space, { ep, inputs: inputs.map((x) => (x === pFile ? 'PERSON' : x === gFile ? 'GARMENT' : x === editor ? 'PERSON_EDITOR' : x)) });
    const job = app.submit(ep, inputs);
    for await (const msg of job) {
      onEvent?.(space, msg);
      if (msg.type === 'status') {
        if (msg.stage === 'error') throw new Error(msg.message || `${nice} 처리 실패`);
        if (msg.position != null && msg.position > 0) onStatus(`${nice} 대기 중 · 앞에 ${msg.position}명${msg.eta ? ` · 약 ${Math.ceil(msg.eta)}초` : ''}`);
        else if (msg.stage === 'pending' || msg.stage === 'generating') onStatus(`${nice}로 입히는 중${msg.eta ? ` · 약 ${Math.ceil(msg.eta)}초` : ''}`);
      }
      if (msg.type === 'data') {
        const url = resultUrl(msg.data);
        if (!url) throw new Error(`${nice}: 결과 이미지가 없음`);
        if (url.startsWith('data:')) return url;
        const r = await fetch(url, token ? { headers: { Authorization: `Bearer ${token}` } } : undefined);
        if (!r.ok) throw new Error(`${nice}: 결과 받기 실패 (${r.status})`);
        return await toDataUrl(await r.blob());
      }
    }
    // 진행 소식 없이 끝난 경우: 한 번에 받는 방식으로 다시
    onStatus(`${nice}로 입히는 중`);
    const res = (await (app as unknown as { predict: (e: string, d: unknown[]) => Promise<{ data: unknown }> }).predict(ep, inputs)) as { data: unknown };
    onEvent?.(space, { predict: res });
    const url = resultUrl(res?.data);
    if (!url) throw new Error(`${nice}: 결과 없이 끝남`);
    if (url.startsWith('data:')) return url;
    const r = await fetch(url, token ? { headers: { Authorization: `Bearer ${token}` } } : undefined);
    if (!r.ok) throw new Error(`${nice}: 결과 받기 실패 (${r.status})`);
    return await toDataUrl(await r.blob());
  } catch (e) {
    conns.delete(key); // 다음엔 새로 연결
    throw e;
  }
}

/** 연결 + 기능 목록을 미리 받아 두기 (같은 서버를 다시 쓸 때 몇 초~수십 초 절약) */
const conns = new Map<string, Promise<{ app: GClient; api: ApiInfo }>>();

/** 입어보기 화면을 열 때 미리 서버를 깨우고 연결해 둠 → 실제 입히기가 빨라짐 */
export async function warmUp(category: TryOnCategory, token?: string) {
  const cat = category === 'auto' ? 'one-pieces' : category;
  const [mod] = await loadClients();
  if (!mod) return;
  const space = SPACES[cat][0];
  const key = `${space}|${token ?? ''}`;
  if (conns.has(key)) return;
  const opt = token ? { hf_token: token } : {};
  const direct = `https://${space.toLowerCase().replace(/[^a-z0-9]+/g, '-')}.hf.space`;
  const p = (async () => {
    const app = await mod.Client.connect(space, opt).catch(() => mod.Client.connect(direct, opt));
    return { app, api: (await app.view_api()) as ApiInfo };
  })();
  conns.set(key, p);
  p.catch(() => conns.delete(key));
}

/**
 * person: 내 전신 사진, garment: 옷 (배경 지운 옷 그림이면 흰 배경에 얹어서 보냄)
 * 성공하면 결과 사진(dataURL), 모두 실패하면 이유를 모아 에러
 */
export async function tryOnHF(person: Blob, garment: Blob | { cut: Blob; model?: Blob }, category: TryOnCategory, opts: { token?: string; onStatus?: (s: string) => void; only?: string[]; onEvent?: (space: string, ev: unknown) => void; masked?: boolean } = {}) {
  const cat = category === 'auto' ? 'one-pieces' : category;
  const onStatus = opts.onStatus ?? (() => {});
  const clients = await loadClients();
  if (!clients.length) throw new Error('입어보기 모듈을 불러오지 못했어요. 인터넷 연결을 확인해 주세요.');
  const errors: string[] = [];
  for (const space of opts.only ?? SPACES[cat]) {
    for (const mod of clients) {
      try {
        // '지금 바쁨' 이면 잠깐 기다렸다가 두 번 더
        for (let k = 0; ; k++) {
          try { return await runOne(mod, space, person, garment, cat, opts.token, onStatus, opts.onEvent, opts.masked); } catch (e) {
            const em = String((e as Error)?.message ?? e);
            if (k >= 2 || quotaMsg(em) || !/busy/i.test(em)) throw e;
            onStatus(`${NICE[space] ?? space} 서버가 바빠요 · 잠시 후 다시`);
            await new Promise((r) => setTimeout(r, 12000));
          }
        }
      } catch (e) {
        const m = String((e as Error)?.message ?? e);
        console.warn('[tryonHF]', space, m);
        errors.push(`${NICE[space] ?? space}: ${quotaMsg(m) ? '무료 사용량 초과' : m.slice(0, 80)}`);
        // 연결/버전 문제일 때만 다른 클라이언트로 재시도, 그 외(사용량 초과 등)는 다음 서버로
        if (quotaMsg(m)) break; // 사용량 초과면 다른 클라이언트로 해도 같음
      }
    }
  }
  const quota = errors.some((e) => e.includes('사용량 초과'));
  throw new Error(
    `무료 서버들이 모두 바쁘거나 실패했어요.${quota ? '\n무료 사용량이 끝났다면 몇 시간 뒤 다시 하거나, 설정에서 Hugging Face 무료 계정 토큰을 넣으면 더 많이 쓸 수 있어요.' : ''}\n\n${errors.join('\n')}`,
  );
}

/** Gradio 클라이언트 모듈 (다른 무료 서버 호출용) */
export async function gradioModule() {
  const [m] = await loadClients();
  if (!m) throw new Error('입어보기 모듈을 불러오지 못했어요');
  return m;
}
