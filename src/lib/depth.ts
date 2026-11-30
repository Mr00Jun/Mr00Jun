/**
 * 휴대폰 브라우저에서 깊이 추정 (Depth Anything V2 Small, Apache-2.0, 8비트 양자화 35MB)
 * WebGPU 가 있으면 GPU 로, 없으면 WASM(CPU) 으로 실행.
 * 출력: 518x518 상대 역깊이(가까울수록 큼). 실제 거리로의 변환은 얼굴 랜드마크로 맞춘다.
 */
import type { InferenceSession, Tensor } from 'onnxruntime-web';

export const DEPTH_SIZE = 518;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

let sessionPromise: Promise<{ session: InferenceSession; ort: typeof import('onnxruntime-web'); backend: string }> | null = null;

export function getDepthSession() {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const ort = await import('onnxruntime-web/webgpu');
      const base = import.meta.env.BASE_URL;
      // wasm 런타임은 Vite 가 번들에 포함해 함께 배포함 (경로 지정 불필요)
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
      const url = `${base}models/depth_anything_v2_small_int8.onnx`;
      const hasGpu = 'gpu' in navigator && !!(await (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu?.requestAdapter().catch(() => null));
      for (const ep of hasGpu ? ['webgpu', 'wasm'] : ['wasm']) {
        try {
          const session = await ort.InferenceSession.create(url, { executionProviders: [ep], graphOptimizationLevel: 'all' });
          return { session, ort: ort as unknown as typeof import('onnxruntime-web'), backend: ep };
        } catch (e) {
          console.warn(`깊이 모델 ${ep} 실패`, e);
        }
      }
      throw new Error('깊이 모델을 실행할 수 없어요');
    })();
    sessionPromise.catch(() => { sessionPromise = null; });
  }
  return sessionPromise;
}

/** 518x518 캔버스 → 상대 역깊이 맵 */
export async function estimateDepth(canvas: HTMLCanvasElement): Promise<Float32Array> {
  const { session, ort } = await getDepthSession();
  const S = DEPTH_SIZE;
  const px = canvas.getContext('2d', { willReadFrequently: true })!.getImageData(0, 0, S, S).data;
  const input = new Float32Array(3 * S * S);
  for (let i = 0; i < S * S; i++) {
    for (let c = 0; c < 3; c++) input[c * S * S + i] = (px[i * 4 + c] / 255 - MEAN[c]) / STD[c];
  }
  const feeds: Record<string, Tensor> = { [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, S, S]) };
  const out = await session.run(feeds);
  const t = out[session.outputNames[0]];
  const data = (await t.getData()) as Float32Array;
  t.dispose?.();
  return Float32Array.from(data);
}
