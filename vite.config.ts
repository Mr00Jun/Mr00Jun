import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  // GitHub Pages 처럼 하위 경로에 배포할 때는 BASE_PATH=/저장소이름/ 으로 빌드
  base: process.env.BASE_PATH || '/',
  plugins: [react()],
});
