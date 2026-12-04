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
  const person = await dl('zhengchong/CatVTON', process.env.PERSON || 'resource/demo/example/person/men/model_5.png');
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
  // 앱 코드(photoTo3d)로 3D 만들기 — 서버/설정별로 각각
  // 손질한 입력 사진도 저장
  const prepped = await p.evaluate(async (img) => {
    const { prepFor3d } = await import('/src/lib/photoTo3d.ts');
    const b = await prepFor3d(await (await fetch(img)).blob());
    return await new Promise((r) => { const fr = new FileReader(); fr.onload = () => r(fr.result); fr.readAsDataURL(b); });
  }, dressed.startsWith('data:') ? dressed : '/__person.jpg');
  fs.writeFileSync(path.join(OUT, 'prepped.png'), Buffer.from(prepped.split(',')[1], 'base64'));
  const variants = JSON.parse(process.env.VARIANTS || '[]');
  const list = variants.length ? variants : [{ space: 'BudgetAny/budget3d-idol' }];
  for (const v of list) {
    const t0 = Date.now();
    const r = await p.evaluate(async ({ img, token, v }) => {
      const st = [];
      try {
        const { photoTo3d } = await import('/src/lib/photoTo3d.ts');
        const m = await photoTo3d(await (await fetch(img)).blob(), { spaces: [v.space], overrides: v.over, token: token || undefined, onStatus: (s) => st.push(s), onEvent: (e) => st.push(JSON.stringify(e).slice(0, 900)) });
        const a = new Uint8Array(m.bytes);
        let s = '';
        for (let i = 0; i < a.length; i += 32768) s += String.fromCharCode(...a.subarray(i, i + 32768));
        return { name: m.name, kind: m.kind, b64: btoa(s), st };
      } catch (e) { return { error: String(e.message || e), st }; }
    }, { img: dressed.startsWith('data:') ? dressed : '/__person.jpg', token: TOKEN, v });
    const rec = { v, sec: Math.round((Date.now() - t0) / 1000), error: r.error, status: r.st, files: [] };
    if (r.b64) {
      const name = `3d_${v.tag || v.space.split('/')[1]}_` + r.name.replace(/[^\w.\-]/g, '_');
      fs.writeFileSync(path.join(OUT, name), Buffer.from(r.b64, 'base64'));
      rec.files.push(name); rec.kind = r.kind;
    }
    console.log(JSON.stringify(rec).slice(0, 1500));
    rep.runs.push(rec);
  }
  await b.close();
  fs.writeFileSync(path.join(OUT, 'report3d.json'), JSON.stringify(rep, null, 1));
})();
