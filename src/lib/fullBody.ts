/**
 * 내 얼굴(셀카 영상/사진) + 키·몸무게 → AI 가 만든 '내 얼굴의 전신 사진' (무료 공개 모델, Hugging Face)
 *
 * 1단계: 얼굴을 닮게 전신 사진 생성 — PhotoMaker V2 → (실패 시) InstantID
 * 2단계: 얼굴 바꾸기로 닮음 보정 — GPU 한도 없는 CPU 서버 (실패해도 1단계 결과 사용)
 * 만들기 전에 checkFullBody() 로 '지금 만들 수 있는지'와 못 만드는 이유를 알려줌
 */
import type { Profile } from './types';
import { headBox, cropSquare, pasteSquare } from './faceFix';
import { gradioModule } from './tryonHF';

type P = { parameter_name: string; component: string; parameter_default?: unknown; parameter_has_default?: boolean; python_type?: { type?: string } };
type Api = { named_endpoints: Record<string, { parameters: P[]; returns: { component: string }[] }> };

export const GEN_SPACES = ['InstantX/InstantID', 'TencentARC/PhotoMaker-V2'];
/** 얼굴 보정(복원) 기능이 있는 곳 먼저 — 보정 없는 곳은 얼굴이 흐려짐 */
export const SWAP_SPACES = ['V0pr0S/ComfyUI-Reactor-Fast-Face-Swap-CPU', 'felixrosberg/face-swap', 'tonyassi/face-swap'];

export interface CheckItem { label: string; ok: boolean; why?: string }
export interface FullBodyCheck { ok: boolean; items: CheckItem[] }

/** 서버 상태 (실행 중인지) — Hugging Face 공개 정보 */
async function spaceRunning(id: string): Promise<boolean> {
  // 서버 자체의 설정 주소가 응답하면 작동 중 (브라우저에서 바로 확인 가능)
  const sub = `https://${id.toLowerCase().replace(/[^a-z0-9]+/g, '-')}.hf.space`;
  for (const u of [`${sub}/config`, `${sub}/gradio_api/info`]) {
    try {
      const ctl = new AbortController();
      const t = setTimeout(() => ctl.abort(), 12000);
      const r = await fetch(u, { signal: ctl.signal });
      clearTimeout(t);
      if (r.ok) return true;
    } catch { /* 다음 */ }
  }
  return false;
}

/** 전신 구도 안내 그림: 흰 화면 위쪽 가운데에 얼굴을 작게 → InstantID 가 그 자리에 얼굴을 두고 전신을 그림 */
async function fullBodyLayout(face: Blob): Promise<Blob> {
  const img = await createImageBitmap(face);
  const W = 768, H = 1152;
  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  const x = c.getContext('2d')!;
  x.fillStyle = '#fff';
  x.fillRect(0, 0, W, H);
  const fh = H * 0.13; // 얼굴(+머리) 높이 ≈ 전신의 1/7.5
  const fw = (fh * img.width) / img.height;
  x.drawImage(img, (W - fw) / 2, H * 0.04, fw, fh);
  return await new Promise<Blob>((r) => c.toBlob((b) => r(b!), 'image/jpeg', 0.95));
}

/** 얼굴 사진이 쓸 만한지: 크기·밝기 (얼굴 검출은 영상 스캔 때 이미 함) */
async function faceUsable(face: string): Promise<string | null> {
  try {
    const img = await createImageBitmap(await (await fetch(face)).blob());
    if (Math.min(img.width, img.height) < 256) return '얼굴 사진 해상도가 너무 낮아요 (256픽셀 이상 필요)';
    const c = document.createElement('canvas');
    c.width = 32; c.height = 32;
    const x = c.getContext('2d')!;
    x.drawImage(img, 0, 0, 32, 32);
    const d = x.getImageData(0, 0, 32, 32).data;
    let s = 0;
    for (let i = 0; i < d.length; i += 4) s += (d[i] + d[i + 1] + d[i + 2]) / 3;
    const mean = s / (d.length / 4);
    if (mean < 45) return '얼굴 사진이 너무 어두워요. 밝은 곳에서 다시 찍어 주세요';
    if (mean > 240) return '얼굴 사진이 너무 밝아요 (빛 번짐)';
    return null;
  } catch { return '얼굴 사진을 읽지 못했어요'; }
}

/** 지금 만들 수 있는지 + 못 만들면 이유 */
export async function checkFullBody(face: string | null, profile: Profile): Promise<FullBodyCheck> {
  const items: CheckItem[] = [];
  if (!face) items.push({ label: '내 얼굴 사진', ok: false, why: '아바타 탭에서 얼굴 스캔(셀카 영상)을 먼저 해 주세요' });
  else {
    const bad = await faceUsable(face);
    items.push({ label: '내 얼굴 사진', ok: !bad, why: bad ?? undefined });
  }
  const bodyOk = profile.heightCm >= 120 && profile.heightCm <= 220 && profile.weightKg >= 30 && profile.weightKg <= 250;
  items.push({ label: `키·몸무게 (${profile.heightCm}cm · ${profile.weightKg}kg)`, ok: bodyOk, why: bodyOk ? undefined : '내 정보에서 키와 몸무게를 입력해 주세요' });
  if (!navigator.onLine) items.push({ label: '인터넷', ok: false, why: '인터넷에 연결해 주세요' });
  const gen = await Promise.all(GEN_SPACES.map(spaceRunning));
  const nGen = gen.filter(Boolean).length;
  items.push({ label: `전신 사진 AI 서버 (${nGen}/${GEN_SPACES.length}곳 작동 중)`, ok: nGen > 0, why: nGen ? undefined : '무료 AI 서버가 모두 꺼져 있거나 점검 중이에요. 잠시 후 다시 확인해 주세요' });
  const sw = await Promise.all(SWAP_SPACES.map(spaceRunning));
  const nSw = sw.filter(Boolean).length;
  items.push({ label: `얼굴 닮게 보정 서버 (${nSw}/${SWAP_SPACES.length}곳)`, ok: true, why: nSw ? undefined : '보정 서버가 꺼져 있어 보정 없이 만들어요 (덜 닮을 수 있음)' });
  return { ok: items.every((i) => i.ok), items };
}

function bodyWords(p: Profile) {
  const man = p.gender !== 'female';
  const bmi = p.weightKg / (p.heightCm / 100) ** 2;
  const build = bmi >= 30 ? 'obese, very heavy build, big round belly' : bmi >= 27 ? 'chubby, heavy build, round belly' : bmi >= 24 ? 'slightly chubby, stocky build' : bmi >= 18.5 ? 'average build' : 'slim build';
  const h = p.heightCm >= 182 ? 'tall' : p.heightCm <= 165 ? 'short' : 'average height';
  return { man, text: `${man ? 'korean man' : 'korean woman'}, ${build}, ${h}, ${p.heightCm}cm ${p.weightKg}kg` };
}

const lit = (p: P) => [...((p.python_type?.type ?? '').match(/Literal\[(.*)\]/)?.[1] ?? '').matchAll(/'([^']*)'/g)].map((m) => m[1]);

async function blobToDataUrl(b: Blob) {
  return new Promise<string>((res) => { const fr = new FileReader(); fr.onload = () => res(fr.result as string); fr.readAsDataURL(b); });
}

function firstUrl(data: unknown): string | null {
  let x: unknown = data;
  for (let k = 0; k < 4 && Array.isArray(x); k++) x = x[0];
  if (!x) return null;
  if (typeof x === 'string') return x;
  const o = x as { url?: string; image?: { url?: string } };
  return o.url ?? o.image?.url ?? null;
}

async function run(space: string, build: (eps: Api['named_endpoints'], file: (b: Blob) => unknown) => { ep: string; inputs: unknown[] } | null, token: string | undefined, onStatus: (s: string) => void, nice: string) {
  const { Client, handle_file } = await gradioModule();
  const o = token ? { hf_token: token } : {};
  const direct = `https://${space.toLowerCase().replace(/[^a-z0-9]+/g, '-')}.hf.space`;
  onStatus(`${nice} 연결 중`);
  const app = await Client.connect(space, o).catch(() => Client.connect(direct, o));
  const api = (await app.view_api()) as Api;
  const plan = build(api.named_endpoints ?? {}, handle_file);
  if (!plan) throw new Error(`${nice}: 기능을 찾지 못함`);
  for await (const msg of app.submit(plan.ep, plan.inputs)) {
    if (msg.type === 'status') {
      if (msg.stage === 'error') throw new Error(msg.message || `${nice} 실패`);
      if (msg.position != null && msg.position > 0) onStatus(`${nice} 대기 중 · 앞에 ${msg.position}명`);
      else onStatus(`${nice} 만드는 중${msg.eta ? ` · 약 ${Math.ceil(msg.eta)}초` : ''}`);
    }
    if (msg.type === 'data') {
      const u = firstUrl(msg.data);
      if (!u) throw new Error(`${nice}: 결과 없음`);
      if (u.startsWith('data:')) return u;
      const r = await fetch(u, token ? { headers: { Authorization: `Bearer ${token}` } } : undefined);
      if (!r.ok) throw new Error(`${nice}: 결과 받기 실패 (${r.status})`);
      return blobToDataUrl(await r.blob());
    }
  }
  // 진행 소식 없이 끝나면 한 번에 받는 방식으로
  const res = await (app as unknown as { predict: (e: string, d: unknown[]) => Promise<{ data: unknown }> }).predict(plan.ep, plan.inputs);
  const u = firstUrl(res?.data);
  if (!u) throw new Error(`${nice}: 결과 없이 끝남`);
  if (u.startsWith('data:')) return u;
  const r = await fetch(u, token ? { headers: { Authorization: `Bearer ${token}` } } : undefined);
  if (!r.ok) throw new Error(`${nice}: 결과 받기 실패 (${r.status})`);
  return blobToDataUrl(await r.blob());
}

const NEG = 'cropped, close-up, portrait, half body, missing legs, missing feet, cut off, out of frame, multiple people, nsfw, nude, deformed, cartoon, anime, illustration, blurry, extra limbs';

/** 1단계: 얼굴 닮은 전신 사진 */
async function generate(space: string, face: Blob, p: Profile, token: string | undefined, onStatus: (s: string) => void) {
  const { text } = bodyWords(p);
  const scene = 'full body photo, entire body visible from head to shoes, standing straight facing the camera, arms relaxed at sides, wearing a plain fitted grey t-shirt, dark slim jeans and white sneakers, plain white studio background, soft even lighting, sharp focus, photorealistic, 85mm';
  if (space.includes('PhotoMaker')) {
    return run(space, (eps, file) => {
      const ep = eps['/generate_image'] ? '/generate_image' : null;
      if (!ep) return null;
      const f = file(face);
      return {
        ep,
        inputs: eps[ep].parameters.map((x) => {
          const n = x.parameter_name;
          if (n === 'upload_images') return [f];
          if (n === 'prompt') return `a ${text} img, ${scene}`; // 'img' = PhotoMaker 얼굴 자리 표시
          if (n === 'negative_prompt') return NEG;
          if (n === 'aspect_ratio_name') return lit(x).find((c) => /3:4|portrait/i.test(c) && !/landscape/i.test(c)) ?? lit(x).find((c) => /2:3|9:16/.test(c)) ?? x.parameter_default;
          if (n === 'style_name') return lit(x).find((c) => /photographic/i.test(c)) ?? '(No style)';
          if (n === 'num_outputs') return 1;
          if (n === 'num_steps') return 40;
          if (n === 'style_strength_ratio') return 20;
          if (/doodle|use_doodle/.test(n)) return false;
          if (/sketch|doodle/i.test(x.component)) return null;
          if (n === 'seed') return Math.floor(Math.random() * 100000);
          return x.parameter_has_default ? x.parameter_default : null;
        }),
      };
    }, token, onStatus, '전신 사진(PhotoMaker)');
  }
  const layout = await fullBodyLayout(face);
  return run(space, (eps, file) => {
    const ep = eps['/generate_image'] ? '/generate_image' : null;
    if (!ep) return null;
    const f = file(face), lay = file(layout);
    return {
      ep,
      inputs: eps[ep].parameters.map((x) => {
        const n = x.parameter_name;
        if (n === 'face_image_path') return f;
        if (n === 'pose_image_path') return lay;
        if (n === 'controlnet_selection') return [];
        if (n === 'identitynet_strength_ratio') return 0.8;
        if (n === 'adapter_strength_ratio') return 0.8;
        if (n === 'prompt') return `a ${text}, ${scene}`;
        if (n === 'negative_prompt') return NEG;
        if (n === 'style_name') return '(No style)';
        if (n === 'seed') return Math.floor(Math.random() * 100000);
        return x.parameter_has_default ? x.parameter_default : null;
      }),
    };
  }, token, onStatus, '전신 사진(InstantID)');
}

/** 2단계: 얼굴 바꾸기로 더 닮게 (CPU 서버, GPU 한도 없음) */
async function swap(space: string, face: Blob, target: Blob, onStatus: (s: string) => void) {
  return run(space, (eps, file) => {
    const ep = Object.keys(eps).find((k) => eps[k].parameters.filter((x) => /image/i.test(x.component)).length >= 2 && eps[k].returns.some((r) => /image/i.test(r.component)));
    if (!ep) return null;
    const src = file(face), dst = file(target);
    const imgs = eps[ep].parameters.filter((x) => /image/i.test(x.component));
    // '원본 얼굴' 쪽 이름: src/source/reference, 나머지는 바꿀 사진
    const srcParam = imgs.find((x) => /src|source|reference|ref_face|input_image/i.test(x.parameter_name) && !/target|dest/i.test(x.parameter_name)) ?? imgs[0];
    return {
      ep,
      inputs: eps[ep].parameters.map((x) => {
        if (/image/i.test(x.component)) return x === srcParam ? src : dst;
        if (/enhanc|restore/i.test(x.parameter_name)) return /model/.test(x.parameter_name) ? (lit(x).find((c) => c !== 'none') ?? x.parameter_default) : x.parameter_has_default && typeof x.parameter_default !== 'boolean' ? x.parameter_default : true;
        if (/settings/i.test(x.parameter_name)) return [];
        return x.parameter_has_default ? x.parameter_default : null;
      }),
    };
  }, undefined, onStatus, '얼굴 닮게 보정');
}

/** 내 얼굴 전신 사진 만들기. 결과 dataURL (+ 어떤 단계가 됐는지) */
export async function makeFullBody(face: string, profile: Profile, opts: { token?: string; onStatus?: (s: string) => void; onEvent?: (e: unknown) => void; onStage1?: (img: string) => void } = {}) {
  const onStatus = opts.onStatus ?? (() => {});
  const faceBlob = await (await fetch(face)).blob();
  const errs: string[] = [];
  let body: string | null = null;
  for (const s of GEN_SPACES) {
    try { body = await generate(s, faceBlob, profile, opts.token, onStatus); opts.onEvent?.({ gen: s }); break; } catch (e) {
      const m = String((e as Error)?.message ?? e);
      errs.push(`${s.split('/')[1]}: ${m.slice(0, 140)}`);
      opts.onEvent?.({ gen: s, error: m });
    }
  }
  if (!body) {
    const quota = errs.some((e) => /quota|exceeded|maximum allowed/i.test(e));
    throw new Error(`${quota ? '무료 GPU 사용 시간이 부족해요. 설정 → 입어보기 설정에 Hugging Face 무료 토큰을 넣거나 몇 시간 뒤 다시 해 주세요.' : '전신 사진 AI 서버가 모두 실패했어요.'}\n\n${errs.join('\n')}`);
  }
  opts.onStage1?.(body);
  let swapped = false;
  // 전신 사진에선 얼굴이 작아서 그대로 바꾸면 뭉개짐 → 머리 부분만 크게(512) 잘라 바꾸고 다시 붙임
  const hb = await headBox(body).catch(() => null);
  opts.onEvent?.({ head: hb });
  const target = hb ? await cropSquare(body, hb, 512) : await (await fetch(body)).blob();
  for (const s of SWAP_SPACES) {
    try {
      const out = await swap(s, faceBlob, target, onStatus);
      // 바꾼 얼굴이 원래보다 많이 흐리면(깨짐) 쓰지 않음
      const [a, b] = await Promise.all([sharpOf(target), sharpOf(out)]);
      opts.onEvent?.({ swap: s, sharpBefore: a, sharpAfter: b });
      if (b < a * 0.6) throw new Error(`얼굴이 흐려짐 (${b.toFixed(1)} < ${a.toFixed(1)})`);
      body = hb ? await pasteSquare(body!, out, hb) : out;
      swapped = true; opts.onEvent?.({ swap: s }); break;
    } catch (e) {
      opts.onEvent?.({ swap: s, error: String((e as Error)?.message ?? e) });
    }
  }
  return { image: body!, swapped };
}

/** 선명도: 256 크기로 줄인 그림의 밝기 변화량 */
async function sharpOf(src: Blob | string): Promise<number> {
  const bmp = await createImageBitmap(typeof src === 'string' ? await (await fetch(src)).blob() : src);
  const n = 256;
  const c = document.createElement('canvas');
  c.width = c.height = n;
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  // 얼굴 가운데만 (머리 상자의 가운데 50%)
  ctx.drawImage(bmp, bmp.width * 0.25, bmp.height * 0.25, bmp.width * 0.5, bmp.height * 0.5, 0, 0, n, n);
  const d = ctx.getImageData(0, 0, n, n).data;
  let sum = 0, k = 0;
  for (let y = 1; y < n - 1; y++) for (let x = 1; x < n - 1; x++) {
    const g = (i: number) => d[i] * 0.3 + d[i + 1] * 0.59 + d[i + 2] * 0.11;
    const i = (y * n + x) * 4;
    const lap = 4 * g(i) - g(i - 4) - g(i + 4) - g(i - n * 4) - g(i + n * 4);
    sum += lap * lap; k++;
  }
  return Math.sqrt(sum / k);
}
