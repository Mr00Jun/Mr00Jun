import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  // GitHub Pages 처럼 하위 경로에 배포할 때는 BASE_PATH=/저장소이름/ 으로 빌드
  base: process.env.BASE_PATH || '/',
  plugins: [react()],
  // 화면에 보이는 버전 (휴대폰에 새 버전이 열렸는지 확인용)
  define: { __BUILD__: JSON.stringify(new Date(Date.now() + 9 * 3600e3).toISOString().slice(5, 16).replace('T', ' ')) },
  // ffmpeg.wasm 은 자체 워커를 쓰므로 미리 묶지 않음
  optimizeDeps: { exclude: ['@ffmpeg/ffmpeg', '@ffmpeg/util'] },
});
