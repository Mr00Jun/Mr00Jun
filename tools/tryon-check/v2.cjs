// 점검: (1) 얼굴 전신 사진 — 머리만 크게 잘라 보정  (2) 상하의 세트 입히기 + 얼굴 유지  (3) 걸린 시간. 공개 예시 사진만 사용.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const OUT = process.argv[2] || 'tryon-out';
fs.mkdirSync(OUT, { recursive: true });
const HF = 'https://huggingface.co';
const dl = async (space, p) => Buffer.from(await (await fetch(`${HF}/spaces/${space}/resolve/main/${p}`)).arrayBuffer());
(async () => {
  const rep = { hasToken: !!process.env.HF_TOKEN };
  const person = await dl('zhengchong/CatVTON', 'resource/demo/example/person/men/model_5.png');
  let outfitPath = null;
  for (const dir of ['resource/demo/example/condition/overall', 'resource/demo/example/condition/person']) {
    const l = await (await fetch(`${HF}/api/spaces/zhengchong/CatVTON/tree/main/${dir}`)).json().catch(() => []);
    const f = Array.isArray(l) && l.find((x) => /\.(jpg|png|jpeg|webp)$/i.test(x.path));
    if (f) { outfitPath = f.path; break; }
  }
  rep.outfitPath = outfitPath;
  const outfit = outfitPath ? await dl('zhengchong/CatVTON', outfitPath) : person;
  fs.writeFileSync(path.join(OUT, 'outfit.jpg'), outfit);
  const b = await chromium.launch();
  const p = await b.newPage();
  p.on('console', (m) => console.log('[page]', m.text().slice(0, 300)));
  await p.route('**/__person.png', (r) => r.fulfill({ body: person, contentType: 'image/png' }));
  await p.route('**/__outfit.jpg', (r) => r.fulfill({ body: outfit, contentType: 'image/jpeg' }));
  await p.goto('http://localhost:5199/');
  await p.waitForTimeout(1000);
  const r = await p.evaluate(async ([token, env]) => {
    const out = { log: [] };
    const du = async (u) => { const bl = await (await fetch(u)).blob(); return await new Promise((res) => { const fr = new FileReader(); fr.onload = () => res(fr.result); fr.readAsDataURL(bl); }); };
    const personUrl = await du('/__person.png'), outfitUrl = await du('/__outfit.jpg');
    const { tryOn } = await import('/src/lib/tryon.ts');
    const cfg = { provider: 'server', serverUrl: '', serverKey: '', hfToken: token || undefined };
    // 2) 상하의 세트
    let t = Date.now();
    if (!/fbonly/.test(env)) try {
      out.set = await tryOn(cfg, { person: personUrl, garment: outfitUrl, garmentCut: outfitUrl, category: 'one-pieces', onStatus: (s) => out.log.push('set: ' + s) });
    } catch (e) { out.setErr = String(e.message || e); }
    out.setSec = Math.round((Date.now() - t) / 1000);
    // 1) 얼굴 → 전신 (머리 확대 보정)
    const img = await createImageBitmap(await (await fetch('/__person.png')).blob());
    const c = document.createElement('canvas'); c.width = 512; c.height = 512;
    const s = img.width * 0.5;
    c.getContext('2d').drawImage(img, img.width * 0.25, 0, s, s, 0, 0, 512, 512);
    const face = c.toDataURL('image/jpeg', 0.95);
    const { DEFAULT_PROFILE } = await import('/src/lib/types.ts');
    const { makeFullBody } = await import('/src/lib/fullBody.ts');
    t = Date.now();
    try {
      const fb = await makeFullBody(face, { ...DEFAULT_PROFILE, gender: 'male', heightCm: 174, weightKg: 90 }, { token: token || undefined, onStatus: (x) => out.log.push('fb: ' + x), onEvent: (e) => out.log.push('fbev: ' + JSON.stringify(e).slice(0, 300)), onStage1: (x) => { out.stage1 = x; } });
      out.fb = fb.image; out.swapped = fb.swapped;
    } catch (e) { out.fbErr = String(e.message || e); }
    out.fbSec = Math.round((Date.now() - t) / 1000);
    out.face = face;
    return out;
  }, [process.env.HF_TOKEN || '', process.env.VARIANTS || '']);
  const save = (n, d) => d && d.startsWith('data:') && fs.writeFileSync(path.join(OUT, n), Buffer.from(d.split(',')[1], 'base64'));
  save('set_result.jpg', r.set); save('fb_stage1.png', r.stage1); save('fb_final.jpg', r.fb); save('fb_face.jpg', r.face);
  fs.writeFileSync(path.join(OUT, 'person.png'), person);
  Object.assign(rep, { setErr: r.setErr, setSec: r.setSec, fbErr: r.fbErr, fbSec: r.fbSec, swapped: r.swapped, log: r.log });
  fs.writeFileSync(path.join(OUT, 'report_v2.json'), JSON.stringify(rep, null, 1));
  console.log(JSON.stringify(rep).slice(0, 3000));
  await b.close();
})();
