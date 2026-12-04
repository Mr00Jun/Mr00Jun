// 앱 화면 그대로: 옷장 → "내 얼굴로 만들기" → 가능 신호 → 만들기 → 결과 (공개 예시 얼굴만 사용)
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const OUT = process.argv[2] || 'tryon-out';
fs.mkdirSync(OUT, { recursive: true });
(async () => {
  const person = Buffer.from(await (await fetch('https://huggingface.co/spaces/zhengchong/CatVTON/resolve/main/resource/demo/example/person/men/model_5.png')).arrayBuffer());
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 });
  p.on('pageerror', (e) => console.log('ERR', e.message));
  await p.route('**/__person.png', (r) => r.fulfill({ body: person, contentType: 'image/png' }));
  await p.goto('http://localhost:5199/'); await p.waitForTimeout(1500);
  await p.evaluate(async (token) => {
    const img = await createImageBitmap(await (await fetch('/__person.png')).blob());
    const c = document.createElement('canvas'); c.width = 512; c.height = 512;
    const s = img.width * 0.5;
    c.getContext('2d').drawImage(img, img.width * 0.25, 0, s, s, 0, 0, 512, 512);
    const { dbSet } = await import('/src/lib/db.ts');
    await dbSet('onboarded', true);
    const { DEFAULT_PROFILE } = await import('/src/lib/types.ts');
    await dbSet('profile', { ...DEFAULT_PROFILE, gender: 'male', heightCm: 174, weightKg: 90 });
    await dbSet('photos', { face: { front: c.toDataURL('image/jpeg', 0.95) }, body: {} });
    if (token) await dbSet('tryCfg', { provider: 'server', serverUrl: '', serverKey: '', hfToken: token });
  }, process.env.HF_TOKEN || '');
  await p.reload(); await p.waitForTimeout(2500);
  await p.locator('nav.tabbar button', { hasText: '옷장' }).click(); await p.waitForTimeout(800);
  await p.getByText(/내 얼굴로 만들기/).click();
  await p.waitForSelector('.fb-signal', { timeout: 60000 }).catch(() => {});
  await p.screenshot({ path: path.join(OUT, 'fbui_1_check.png') });
  const go = p.getByText(/^만들기/);
  if (await go.count()) {
    await go.click(); await p.waitForTimeout(8000);
    await p.screenshot({ path: path.join(OUT, 'fbui_2_making.png') });
    await p.waitForSelector('.modal .fit-result, .modal .status.error', { timeout: 600000 }).catch(() => {});
    await p.waitForTimeout(1500);
    await p.screenshot({ path: path.join(OUT, 'fbui_3_result.png') });
    if (await p.getByText('이 사진을 내 전신 사진으로').count()) {
      await p.getByText('이 사진을 내 전신 사진으로').click(); await p.waitForTimeout(1000);
      await p.screenshot({ path: path.join(OUT, 'fbui_4_used.png') });
    }
  }
  await b.close();
})();
