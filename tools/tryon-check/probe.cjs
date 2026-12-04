// 무료 Space 조사: 검색 → 실행 중인 것들의 API 목록 기록 (사진 한 장 → 3D 사람)
const { chromium } = require('playwright');
const fs = require('fs');
const OUT = process.argv[2] || 'tryon-out';
fs.mkdirSync(OUT, { recursive: true });
(async () => {
  const rep = { found: [], apis: {} };
  const qs = (process.env.PROBE_QUERIES || 'PuLID,InstantID,PhotoMaker,FaceID,InfiniteYou,UNO,consistent character,face to full body,ID customization,identity,face swap,EcomID,OmniGen,Kontext').split(',');
  for (const q of qs) {
    try {
      const r = await fetch(`https://huggingface.co/api/spaces?search=${encodeURIComponent(q)}&sort=likes&direction=-1&limit=15&expand[]=runtime&expand[]=likes`);
      for (const s of await r.json()) rep.found.push({ q, id: s.id, likes: s.likes, stage: s.runtime?.stage, hw: s.runtime?.hardware?.current });
    } catch (e) { rep.found.push({ q, err: String(e) }); }
  }
  const running = [...new Map(rep.found.filter((s) => s.stage === 'RUNNING' && s.likes >= 5).map((s) => [s.id, s])).values()].slice(0, 30);
  const b = await chromium.launch();
  const p = await b.newPage();
  await p.goto('http://localhost:5199/');
  await p.waitForTimeout(1000);
  for (const s of running) {
    rep.apis[s.id] = await p.evaluate(async (id) => {
      try {
        const { Client } = await import('/node_modules/.vite/deps/@gradio_client.js').catch(() => import('@gradio/client'));
        const app = await Client.connect(id);
        const api = await app.view_api();
        const out = {};
        for (const [k, v] of Object.entries(api.named_endpoints || {})) out[k] = { in: v.parameters.map((x) => `${x.parameter_name}:${x.component}:${(x.python_type?.type || '').slice(0, 60)}`), out: v.returns.map((x) => `${x.component}`) };
        return out;
      } catch (e) { return { err: String(e.message || e) }; }
    }, s.id);
  }
  await b.close();
  fs.writeFileSync(`${OUT}/probe.json`, JSON.stringify(rep, null, 1));
})();
