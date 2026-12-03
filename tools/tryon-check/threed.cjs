// 실사 입은 사진 한 장 → 3D 사람 (무료 Space) 점검
// 1) 공개 예시 남자 사진에 상의 입히기(앱 코드)  2) 그 결과로 3D 만들기  → 결과 파일 저장
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const OUT = process.argv[2] || 'tryon-out';
fs.mkdirSync(OUT, { recursive: true });
const dl = async (space, p) => Buffer.from(await (await fetch(`https://huggingface.co/spaces/${space}/resolve/main/${p}`)).arrayBuffer());

(async () => {
  const TOKEN = process.env.HF_TOKEN || '';
  const rep = { runs: [], hasToken: !!TOKEN };
  const person = await dl('zhengchong/CatVTON', 'resource/demo/example/person/men/model_5.png');
  const top = await dl('fashn-ai/fashn-vton-1.5', 'assets/examples/garment7.jpg');
  const b = await chromium.launch();
  const p = await b.newPage();
  p.on('console', (m) => console.log('[page]', m.text().slice(0, 300)));
  await p.route('**/__person.jpg', (r) => r.fulfill({ body: person, contentType: 'image/png' }));
  await p.route('**/__top.jpg', (r) => r.fulfill({ body: top, contentType: 'image/jpeg' }));
  await p.goto('http://localhost:5199/');
  await p.waitForTimeout(1000);
  const dressed = await p.evaluate(async (token) => {
    const { tryOnHF } = await import('/src/lib/tryonHF.ts');
    const bl = async (n) => (await fetch(`/__${n}.jpg`)).blob();
    try { return await tryOnHF(await bl('person'), await bl('top'), 'tops', { token: token || undefined }); } catch (e) { return 'ERR ' + e.message; }
  }, TOKEN);
  if (dressed.startsWith('data:')) fs.writeFileSync(path.join(OUT, 'dressed.png'), Buffer.from(dressed.split(',')[1], 'base64'));
  rep.dressed = dressed.slice(0, 80);
  const spaces = (process.env.SPACES_3D || 'speridlabs/idol,Lingteng/LHMPP').split(',');
  for (const space of spaces) {
    const t0 = Date.now();
    const r = await p.evaluate(async ({ space, img, token, process_steps }) => {
      const ev = [];
      try {
        const { Client, handle_file } = await (await import('/src/lib/tryonHF.ts')).gradioModule();
        const direct = `https://${space.toLowerCase().replace(/[^a-z0-9]+/g, '-')}.hf.space`;
        const o = token ? { hf_token: token } : {};
        const app = await Client.connect(space, o).catch(() => Client.connect(direct, o));
        const api = await app.view_api();
        const eps = api.named_endpoints;
        ev.push(JSON.stringify(Object.fromEntries(Object.entries(eps).map(([k, v]) => [k, v.parameters.map((x) => `${x.parameter_name}:${x.component}:${(x.python_type?.type || '').slice(0, 80)}:${JSON.stringify(x.parameter_default)}`)]))).slice(0, 8000));
        const blob = await (await fetch(img)).blob();
        // 이미지 1장을 받는 첫 기능
        const ep = Object.keys(eps).find((k) => eps[k].parameters.some((x) => /Image/.test(x.component)) && eps[k].returns.some((x) => /Model3d|File|Video/.test(x.component)));
        if (!ep) return { ev, error: 'no endpoint' };
        const inputs = eps[ep].parameters.map((x) => {
          if (/Image/.test(x.component)) return handle_file(blob);
          if (/mode/.test(x.parameter_name)) return 'Real photo';
          if (x.parameter_name === 'steps') return Number(process_steps);
          if (x.parameter_name === 'gaussians') return '131,072';
          return x.parameter_has_default ? x.parameter_default : null;
        });
        ev.push(JSON.stringify({ ep, inputs: inputs.map((v) => (v && typeof v === 'object' ? 'IMG' : v)) }));
        const res = await app.predict(ep, inputs);
        ev.push(JSON.stringify(res.data).slice(0, 2000));
        const files = [];
        for (const d of res.data) {
          const u = d?.url ?? d?.video?.url;
          if (!u) continue;
          const bl = await (await fetch(u)).blob();
          const buf = await bl.arrayBuffer();
          let s = ''; const a = new Uint8Array(buf);
          for (let i = 0; i < a.length; i += 32768) s += String.fromCharCode(...a.subarray(i, i + 32768));
          files.push({ name: d.orig_name || u.split('/').pop(), b64: btoa(s) });
        }
        return { ev, files };
      } catch (e) { return { ev, error: String(e.message || e) }; }
    }, { space, img: dressed.startsWith('data:') ? dressed : '/__person.jpg', token: TOKEN, process_steps: process.env.STEPS || '20' });
    const rec = { space, sec: Math.round((Date.now() - t0) / 1000), error: r.error, ev: r.ev, files: [] };
    for (const f of r.files || []) {
      const name = `3d_${space.split('/')[1]}_${f.name}`.replace(/[^\w.\-]/g, '_');
      fs.writeFileSync(path.join(OUT, name), Buffer.from(f.b64, 'base64'));
      rec.files.push(name);
    }
    console.log(JSON.stringify(rec).slice(0, 1500));
    rep.runs.push(rec);
  }
  await b.close();
  fs.writeFileSync(path.join(OUT, 'report3d.json'), JSON.stringify(rep, null, 1));
})();
