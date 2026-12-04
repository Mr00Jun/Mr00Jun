// 얼굴 사진 + 키·몸무게 → 내 얼굴 전신 사진 (앱 코드) 점검. 공개 예시 얼굴만 사용.
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const OUT = process.argv[2] || 'tryon-out';
fs.mkdirSync(OUT, { recursive: true });
(async () => {
  const person = Buffer.from(await (await fetch('https://huggingface.co/spaces/zhengchong/CatVTON/resolve/main/resource/demo/example/person/men/model_5.png')).arrayBuffer());
  const b = await chromium.launch();
  const p = await b.newPage();
  p.on('console', (m) => console.log('[page]', m.text().slice(0, 300)));
  await p.route('**/__person.png', (r) => r.fulfill({ body: person, contentType: 'image/png' }));
  await p.goto('http://localhost:5199/');
  await p.waitForTimeout(1000);
  const r = await p.evaluate(async (token) => {
    const log = [];
    // 예시 사진의 얼굴 부분만 (셀카 대신)
    const img = await createImageBitmap(await (await fetch('/__person.png')).blob());
    const c = document.createElement('canvas');
    const s = img.width * 0.5;
    c.width = 512; c.height = 512;
    c.getContext('2d').drawImage(img, img.width * 0.25, img.height * 0.0, s, s, 0, 0, 512, 512);
    const face = c.toDataURL('image/jpeg', 0.95);
    const { checkFullBody, makeFullBody } = await import('/src/lib/fullBody.ts');
    const profile = { gender: 'male', heightCm: 174, weightKg: 90, bodyType: 'average' };
    const chk = await checkFullBody(face, profile);
    let stage1 = null;
    try {
      const out = await makeFullBody(face, profile, { token: token || undefined, onStatus: (x) => log.push(x), onEvent: (e) => log.push(JSON.stringify(e).slice(0, 400)), onStage1: (x) => { stage1 = x; } });
      return { face, chk, stage1, out, log };
    } catch (e) { return { face, chk, stage1, error: String(e.message || e), log }; }
  }, process.env.HF_TOKEN || '');
  const save = (n, d) => d && d.startsWith('data:') && fs.writeFileSync(path.join(OUT, n), Buffer.from(d.split(',')[1], 'base64'));
  save('fb_face.jpg', r.face); save('fb_stage1.png', r.stage1); save('fb_final.png', r.out?.image);
  fs.writeFileSync(path.join(OUT, 'report_fb.json'), JSON.stringify({ chk: r.chk, error: r.error, swapped: r.out?.swapped, log: r.log }, null, 1));
  console.log(JSON.stringify({ chk: r.chk, error: r.error, log: r.log }).slice(0, 3000));
  await b.close();
})();
