// 실사 입어보기 자동 점검 (GitHub Actions 에서 실행, 사용자 요청)
// 앱의 실제 코드(src/lib/tryonHF.ts)로 Hugging Face 무료 피팅 서버 각각을 호출해 결과 사진을 저장.
// 테스트 사진: 각 Space 가 공개해 둔 예시 사진(사람/옷)만 사용 — 개인 사진은 쓰지 않음.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const OUT = process.argv[2] || 'tryon-out';
fs.mkdirSync(OUT, { recursive: true });

async function tree(space) {
  const r = await fetch(`https://huggingface.co/api/spaces/${space}/tree/main?recursive=true`);
  if (!r.ok) throw new Error(`tree ${space} ${r.status}`);
  return (await r.json()).filter((f) => f.type === 'file' && /\.(jpe?g|png|webp)$/i.test(f.path)).map((f) => f.path);
}
async function dl(space, p) {
  const r = await fetch(`https://huggingface.co/spaces/${space}/resolve/main/${p.split('/').map(encodeURIComponent).join('/')}`);
  if (!r.ok) throw new Error(`dl ${p} ${r.status}`);
  return Buffer.from(await r.arrayBuffer());
}

(async () => {
  const report = { started: new Date().toISOString(), inputs: {}, runs: [] };
  const idm = await tree('yisol/IDM-VTON').catch((e) => { report.treeErr = String(e); return []; });
  const cat = await tree('zhengchong/CatVTON').catch((e) => { report.treeErr2 = String(e); return []; });
  report.files = { idm: idm.slice(0, 40), cat: cat.slice(0, 80) };
  const human = idm.find((p) => /example\/human\//.test(p));
  const cloth = idm.find((p) => /example\/cloth\//.test(p));
  const fashn = await tree('fashn-ai/fashn-vton-1.5').catch(() => []);
  report.files.fashn = fashn.slice(0, 60);
  const leffa = await tree('franciszzj/Leffa').catch(() => []);
  report.files.leffa = leffa.slice(0, 80);
  const lowerL = leffa.find((p) => /garment|ref|cloth/i.test(p) && /lower|pant|trouser|jean|skirt|short|dress_code.*lower/i.test(p));
  const personFull = leffa.find((p) => /person|src|human/i.test(p) && /dress_code|full|lower/i.test(p)) ?? leffa.find((p) => /person|src|human/i.test(p));
  report.inputs.lowerL = lowerL; report.inputs.personFull = personFull;
  const lowerF = fashn.find((p) => /pant|trouser|jean|bottom|skirt|short/i.test(p));
  const lower = cat.find((p) => /lower/i.test(p) && /condition|cloth/i.test(p));
  report.inputs = { human, cloth, lower };
  // 무료 피팅 Space 찾기: 인기순 + 지금 실행 중인지
  try {
    const r = await fetch('https://huggingface.co/api/spaces?search=try-on&sort=likes&direction=-1&limit=60&expand[]=runtime&expand[]=likes&expand[]=sdk');
    report.discover = (await r.json()).map((s) => ({ id: s.id, likes: s.likes, stage: s.runtime?.stage, hw: s.runtime?.hardware?.current, sdk: s.sdk }));
    const r2 = await fetch('https://huggingface.co/api/spaces?search=vton&sort=likes&direction=-1&limit=40&expand[]=runtime&expand[]=likes&expand[]=sdk');
    report.discover2 = (await r2.json()).map((s) => ({ id: s.id, likes: s.likes, stage: s.runtime?.stage, hw: s.runtime?.hardware?.current, sdk: s.sdk }));
    report.discover3 = [];
    for (const q of ['ootd', 'catvton', 'leffa', 'fashn', 'virtual-tryon', 'tryon', 'outfit']) {
      const r3 = await fetch(`https://huggingface.co/api/spaces?search=${q}&sort=likes&direction=-1&limit=30&expand[]=runtime&expand[]=likes`);
      for (const s of await r3.json()) if (s.runtime?.stage === 'RUNNING') report.discover3.push({ q, id: s.id, likes: s.likes, hw: s.runtime?.hardware?.current });
    }
  } catch (e) { report.discoverErr = String(e); }
  if (!lower) {
    // 하의 예시: 옷 예시 중 파일 이름에 pants/lower 가 있는 것
    const any = cat.concat(idm).find((p) => /pant|trouser|lower|skirt/i.test(p));
    report.inputs.lower2 = any;
  }
  const imgs = {};
  try {
    if (human) imgs.person = await dl('yisol/IDM-VTON', human);
    if (cloth) imgs.top = await dl('yisol/IDM-VTON', cloth);
    imgs.person = await dl('zhengchong/CatVTON', 'resource/demo/example/person/men/model_5.png');
    imgs.top = await dl('fashn-ai/fashn-vton-1.5', 'assets/examples/garment7.jpg');
    imgs.bottom = await dl('fashn-ai/fashn-vton-1.5', 'assets/examples/garment4.webp');
    if (personFull) imgs.person2 = await dl('franciszzj/Leffa', personFull);

    report.inputs.lowerF = lowerF;
  } catch (e) { report.dlErr = String(e); }
  for (const [k, v] of Object.entries(imgs)) fs.writeFileSync(path.join(OUT, `in_${k}.jpg`), v);

  const b = await chromium.launch();
  const p = await b.newPage();
  p.on('console', (m) => console.log('[page]', m.text().slice(0, 300)));
  for (const [k, v] of Object.entries(imgs)) await p.route(`**/__${k}.jpg`, (r) => r.fulfill({ body: v, contentType: 'image/jpeg' }));
  await p.goto('http://localhost:5199/');
  await p.waitForTimeout(1500);
  const extra = (process.env.EXTRA_SPACES || '').split(',').filter(Boolean).map((s) => ['tops', 'top', s]);
  // 앱과 똑같이: 서버 순서대로 자동 시도 (space = 'auto')
  const cases = [...extra, ['tops', 'top', 'auto'], ['bottoms', 'bottom', 'auto']];
  for (const [category, g, space] of cases) {
    if (!imgs.person || !imgs[g]) { report.runs.push({ space, category, error: 'no input' }); continue; }
    const t0 = Date.now();
    const r = await p.evaluate(async ({ category, g, space, hasP2, tok }) => {
      const ev = [];
      const { tryOnHF } = await import('/src/lib/tryonHF.ts');
      const blob = async (n) => (n === 'lastTop' ? (await fetch(window.__lastTop)).blob() : (await fetch(`/__${n}.jpg`)).blob());
      const who = g === 'bottom' && window.__lastTop ? 'lastTop' : 'person';
      const st = [];
      try {
        const url = await tryOnHF(await blob(who), g === 'bottom' ? { cut: await blob(g), model: await blob(g) } : await blob(g), category, { only: space === 'auto' ? undefined : [space], token: tok || undefined, onStatus: (s) => st.push(s), onEvent: (sp, e) => ev.push(JSON.stringify(e).slice(0, 4000)) });
        if (g === 'top') window.__lastTop = url;
        return { url, st, ev };
      } catch (e) { return { error: String(e.message || e), st, ev }; }
    }, { category, g, space, hasP2: !!imgs.person2, tok: process.env.HF_TOKEN || '' });
    const rec = { space, category, sec: Math.round((Date.now() - t0) / 1000), status: r.st.slice(-5), error: r.error, events: r.ev };
    if (r.url) {
      const name = `out_${category}_${space.split('/').pop()}.${r.url.startsWith('data:image/png') ? 'png' : r.url.startsWith('data:image/webp') ? 'webp' : 'jpg'}`;
      fs.writeFileSync(path.join(OUT, name), Buffer.from(r.url.split(',')[1], 'base64'));
      rec.file = name;
    }
    console.log(JSON.stringify(rec));
    report.runs.push(rec);
  }
  await b.close();
  fs.writeFileSync(path.join(OUT, 'report.json'), JSON.stringify(report, null, 2));
})();
