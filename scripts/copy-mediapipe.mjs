// MediaPipe wasm 런타임을 public/ 으로 복사 (CDN 없이 앱이 직접 서빙하도록)
import { copyFileSync, mkdirSync } from 'node:fs';
const src = 'node_modules/@mediapipe/tasks-vision/wasm';
const dst = 'public/mediapipe/wasm';
mkdirSync(dst, { recursive: true });
for (const f of ['vision_wasm_internal.js', 'vision_wasm_internal.wasm']) copyFileSync(`${src}/${f}`, `${dst}/${f}`);
console.log('mediapipe wasm copied');
