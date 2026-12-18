// 앱의 AI 실사 피팅 경로 점검 (공개 예시 사진만): 모델 착용 사진(바지까지 보임)에서 상의만 잘라
// 옷장 항목을 만들고 → hfTryOnView(FASHN 먼저)로 입힘. 잘라 보낸 원본 조각·결과를 저장.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const OUT = process.argv[2] || 'tryon-out';
fs.mkdirSync(OUT, { recursive: true });
const get = async (u) => { const r = await fetch(u); if (!r.ok) throw new Error(`${u} ${r.status}`); return r; };
(async () => {
  const report = { started: new Date().toISOString() };
  const tree = await (await get('https://huggingface.co/api/spaces/franciszzj/Leffa/tree/main?recursive=true')).json();
  const files = tree.filter((f) => f.type === 'file' && /\.(jpe?g|png|webp)$/i.test(f.path)).map((f) => f.path);
  report.leffa = files.slice(0, 60);
  const src = files.find((p) => /person/i.test(p) && /upper|tops|1/i.test(p)) ?? files.find((p) => /person/i.test(p));
  report.src = src;
  const imgs = {
    person: Buffer.from(await (await get('https://huggingface.co/spaces/zhengchong/CatVTON/resolve/main/resource/demo/example/person/men/model_5.png')).arrayBuffer()),
    source: Buffer.from(await (await get(`https://huggingface.co/spaces/franciszzj/Leffa/resolve/main/${src}`)).arrayBuffer()),
  };
  for (const [k, v] of Object.entries(imgs)) fs.writeFileSync(path.join(OUT, `in2_${k}.jpg`), v);
  const b = await chromium.launch();
  const p = await b.newPage();
  p.on('console', (m) => { if (m.type() !== 'log') console.log('[page]', m.text().slice(0, 300)); });
  for (const [k, v] of Object.entries(imgs)) await p.route(`**/__${k}.jpg`, (r) => r.fulfill({ body: v, contentType: 'image/jpeg' }));
  await p.goto('http://localhost:5199/');
  await p.waitForTimeout(1500);
  const r = await p.evaluate(async ({ tok }) => {
    const toUrl = async (n) => { const bl = await (await fetch(`/__${n}.jpg`)).blob(); return new Promise((res) => { const fr = new FileReader(); fr.onload = () => res(fr.result); fr.readAsDataURL(bl); }); };
    const { cutGarment } = await import('/src/lib/garmentCut.ts');
    const { hfTryOnView } = await import('/src/lib/aiWear.ts');
    const source = await toUrl('source'), person = await toUrl('person');
    const cut = await cutGarment(source, 'top');
    const item = { id: 't', name: 't', category: 'top', image: cut.image, source, box: cut.box, createdAt: 0 };
    const st = [];
    const t0 = performance.now();
    try {
      const url = await hfTryOnView(person, item, tok || undefined, (s) => st.push(s));
      return { cut: cut.image, msg: cut.message, url, st, sec: Math.round((performance.now() - t0) / 1000) };
    } catch (e) { return { cut: cut.image, msg: cut.message, error: String(e.message || e), st }; }
  }, { tok: process.env.HF_TOKEN || '' });
  if (r.cut) fs.writeFileSync(path.join(OUT, 'z2_cut.png'), Buffer.from(r.cut.split(',')[1], 'base64'));
  if (r.url) fs.writeFileSync(path.join(OUT, 'z2_result.' + (r.url.startsWith('data:image/png') ? 'png' : r.url.startsWith('data:image/webp') ? 'webp' : 'jpg')), Buffer.from(r.url.split(',')[1], 'base64'));
  report.result = { msg: r.msg, error: r.error, st: r.st, sec: r.sec };
  console.log(JSON.stringify(report.result));
  fs.writeFileSync(path.join(OUT, 'report_zara2.json'), JSON.stringify(report, null, 2));
  await b.close();
})();
