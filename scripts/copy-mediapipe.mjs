// 브라우저에서 돌릴 AI 런타임(wasm)을 public/ 으로 복사 (CDN 없이 앱이 직접 서빙)
import { copyFileSync, mkdirSync } from 'node:fs';
const copies = [
  ['node_modules/@mediapipe/tasks-vision/wasm', 'public/mediapipe/wasm', ['vision_wasm_internal.js', 'vision_wasm_internal.wasm']],
  // 브라우저가 못 여는 영상(HEVC 등)을 앱이 직접 풀기 위한 ffmpeg (필요할 때만 받음)
  ['node_modules/@ffmpeg/core/dist/esm', 'public/ffmpeg', ['ffmpeg-core.js', 'ffmpeg-core.wasm']],
];
for (const [src, dst, files] of copies) {
  mkdirSync(dst, { recursive: true });
  for (const f of files) copyFileSync(`${src}/${f}`, `${dst}/${f}`);
}
console.log('runtime wasm copied');
