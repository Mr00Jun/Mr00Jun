/**
 * 옷 입은 실사 사진 한 장 → 돌려 볼 수 있는 실사 3D (무료 공개 모델 IDOL, Hugging Face)
 * GPU 를 약 3분 쓰므로 Hugging Face 무료 계정 토큰이 필요 (토큰 없으면 무료 한도에 걸림)
 */
import { gradioModule } from './tryonHF';

export interface Model3D { bytes: ArrayBuffer; name: string; kind: 'splat' | 'mesh' }

/** 원본 → 같은 모델을 올린 다른 무료 서버들 (요청 GPU 시간이 짧은 곳은 계정 없이도 될 수 있음) */
export const SPACES_3D = ['AmandaCat/idol-image-to-3d', 'speridlabs/idol', 'BudgetAny/budget3d-idol', 'prithivMLmods/idol-imagine-fast'];

export async function photoTo3d(image: Blob, opts: { token?: string; onStatus?: (s: string) => void; spaces?: string[]; onEvent?: (ev: unknown) => void; overrides?: Record<string, unknown> } = {}): Promise<Model3D> {
  const errs: string[] = [];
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
    if (/mode/i.test(x.parameter_name)) { const m = (x.python_type?.type ?? '').match(/'(real[^']*)'/i); return m ? m[1] : x.parameter_default; }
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
