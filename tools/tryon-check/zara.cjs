// 무료 AI 피팅 서버별 품질·동작 점검 (GitHub Actions, 공개 예시 사진만 사용 — 개인 사진 없음)
// 서버마다 따로 한 번씩 입혀 보고 결과 사진·걸린 시간을 저장 → 가장 좋은 서버를 앱의 첫 순서로
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const OUT = process.argv[2] || 'tryon-out';
fs.mkdirSync(OUT, { recursive: true });
const dl = async (space, p) => {
  const r = await fetch(`https://huggingface.co/spaces/${space}/resolve/main/${p}`);
  if (!r.ok) throw new Error(`dl ${space}/${p} ${r.status}`);
  return Buffer.from(await r.arrayBuffer());
};
(async () => {
  const report = { started: new Date().toISOString(), runs: [], discover: [] };
  const imgs = {
    person: await dl('zhengchong/CatVTON', 'resource/demo/example/person/men/model_5.png'),
    top: await dl('fashn-ai/fashn-vton-1.5', 'assets/examples/garment7.jpg'),
  };
  for (const [k, v] of Object.entries(imgs)) fs.writeFileSync(path.join(OUT, `in_${k}.jpg`), v);
  try {
    for (const q of ['try-on', 'tryon', 'vton', 'virtual-try']) {
      const r = await fetch(`https://huggingface.co/api/spaces?search=${q}&sort=likes&direction=-1&limit=40&expand[]=runtime&expand[]=likes`);
      for (const s of await r.json()) if (s.runtime?.stage === 'RUNNING' && !report.discover.find((d) => d.id === s.id)) report.discover.push({ id: s.id, likes: s.likes, hw: s.runtime?.hardware?.current });
    }
  } catch (e) { report.discoverErr = String(e); }
  report.discover.sort((a, b) => b.likes - a.likes);
  const base = ['fashn-ai/fashn-vton-1.5', 'yisol/IDM-VTON', 'Kwai-Kolors/Kolors-Virtual-Try-On', 'franciszzj/Leffa', 'zhengchong/CatVTON', 'Nymbo/Virtual-Try-On', 'Nymbo/fashn-vton-1.5'];
  const extra = report.discover.filter((d) => d.likes >= 40 && !base.includes(d.id)).slice(0, 6).map((d) => d.id);
  const b = await chromium.launch();
  const p = await b.newPage();
  p.on('console', (m) => { if (m.type() !== 'log') console.log('[page]', m.text().slice(0, 300)); });
  for (const [k, v] of Object.entries(imgs)) await p.route(`**/__${k}.jpg`, (r) => r.fulfill({ body: v, contentType: 'image/jpeg' }));
  await p.goto('http://localhost:5199/');
  await p.waitForTimeout(1500);
  for (const space of [...base, ...extra]) {
    const t0 = Date.now();
    const r = await p.evaluate(async ({ space, tok }) => {
      const { tryOnHF } = await import('/src/lib/tryonHF.ts');
      const blob = async (n) => (await fetch(`/__${n}.jpg`)).blob();
      const st = [];
      try {
        const url = await Promise.race([
          tryOnHF(await blob('person'), await blob('top'), 'tops', { only: [space], token: tok || undefined, onStatus: (s) => st.push(s) }),
          new Promise((_, rej) => setTimeout(() => rej(new Error('timeout 240s')), 240000)),
        ]);
        return { url, st };
      } catch (e) { return { error: String(e.message || e), st }; }
    }, { space, tok: process.env.HF_TOKEN || '' });
    const rec = { space, sec: Math.round((Date.now() - t0) / 1000), status: r.st.slice(-4), error: r.error };
    if (r.url) {
      const name = `z_${space.replace(/[^a-z0-9]+/gi, '_')}.${r.url.startsWith('data:image/png') ? 'png' : r.url.startsWith('data:image/webp') ? 'webp' : 'jpg'}`;
      fs.writeFileSync(path.join(OUT, name), Buffer.from(r.url.split(',')[1], 'base64'));
      rec.file = name;
    }
    console.log(JSON.stringify(rec));
    report.runs.push(rec);
    fs.writeFileSync(path.join(OUT, 'report_zara.json'), JSON.stringify(report, null, 2));
  }
  await b.close();
})();
