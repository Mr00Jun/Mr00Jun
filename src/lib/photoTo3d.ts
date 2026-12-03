/**
 * 옷 입은 실사 사진 한 장 → 돌려 볼 수 있는 실사 3D (무료 공개 모델 IDOL, Hugging Face)
 * GPU 를 약 3분 쓰므로 Hugging Face 무료 계정 토큰이 필요 (토큰 없으면 무료 한도에 걸림)
 */
import { gradioModule } from './tryonHF';

export interface Model3D { bytes: ArrayBuffer; name: string; kind: 'splat' | 'mesh' }

const SPACE = 'speridlabs/idol';

export async function photoTo3d(image: Blob, opts: { token?: string; onStatus?: (s: string) => void } = {}): Promise<Model3D> {
  const onStatus = opts.onStatus ?? (() => {});
  const { Client, handle_file } = await gradioModule();
  onStatus('3D 서버 연결 중');
  const o = opts.token ? { hf_token: opts.token } : {};
  const direct = `https://${SPACE.toLowerCase().replace(/[^a-z0-9]+/g, '-')}.hf.space`;
  const app = await Client.connect(SPACE, o).catch(() => Client.connect(direct, o));
  const job = app.submit('/run', [handle_file(image), 'Real photo', 50, 3, 3, 42, false, '262,144']);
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
    if (msg.type === 'data') { data = msg.data; break; }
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
