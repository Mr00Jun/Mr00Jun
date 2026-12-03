/**
 * 앱 안에서 바로 실사 3D 학습 (Brush 웹 = WebAssembly + WebGPU, 휴대폰 GPU 사용)
 * 학습 데이터 zip(메모리) → 학습 → .ply 바이트
 * 빌드 파일은 배포 때 public/brush/ 에 들어감 (.github/workflows/build-brush-web.yml)
 */
interface BrushMsg { readonly kind: number; readonly iter: number | undefined; readonly psnr: number | undefined; free?(): void }
interface BrushTraining { trainSteps(n: number): Promise<BrushMsg[]>; exportPly(): Promise<Uint8Array>; free(): void }
interface BrushModule {
  default: (opts?: unknown) => Promise<unknown>;
  BrushApp: new () => { init(): Promise<void>; startTrainingFromUrl(url: string, cfg: (c: Record<string, unknown>) => Promise<Record<string, unknown> | null>): BrushTraining };
  BrushMessageKind: Record<string, number>;
}

let modPromise: Promise<BrushModule> | null = null;
function loadBrush(): Promise<BrushModule> {
  if (!modPromise) {
    modPromise = (async () => {
      const url = `${import.meta.env.BASE_URL}brush/brush_js.js`;
      const mod = (await import(/* @vite-ignore */ url)) as BrushModule;
      await mod.default();
      return mod;
    })();
    modPromise.catch(() => { modPromise = null; });
  }
  return modPromise;
}

/** 이 휴대폰/브라우저에서 앱 안 학습이 가능한지. 불가능하면 이유를 돌려줌 */
export async function inAppTrainingProblem(): Promise<string | null> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
  if (!gpu) return '이 브라우저는 WebGPU 를 지원하지 않아요. 최신 크롬으로 열어 주세요.';
  const adapter = await gpu.requestAdapter().catch(() => null);
  if (!adapter) return '휴대폰 GPU 를 쓸 수 없어요 (WebGPU 어댑터 없음).';
  const r = await fetch(`${import.meta.env.BASE_URL}brush/brush_js.js`, { method: 'HEAD' }).catch(() => null);
  if (!r || !r.ok) return '앱 안 학습기가 아직 배포되지 않았어요. 잠시 후 다시 시도해 주세요.';
  return null;
}

export interface TrainProgress { step: number; total: number; psnr?: number; elapsedMs: number }

export async function trainInApp(
  zip: Uint8Array,
  opts: {
    iters: number; onProgress: (p: TrainProgress) => void; isCancelled: () => boolean; maxRes?: number;
    /** 학습 중간 결과 (만들어지는 중인 얼굴을 바로 보여주기 위해) */
    onPreview?: (ply: ArrayBuffer) => void; previewEvery?: number;
  },
): Promise<ArrayBuffer> {
  const mod = await loadBrush();
  const app = new mod.BrushApp();
  await app.init();
  const url = URL.createObjectURL(new Blob([zip as BlobPart], { type: 'application/zip' }));
  // 학습 중 화면 꺼짐 방지
  const wake = await (navigator as Navigator & { wakeLock?: { request(t: string): Promise<{ release(): Promise<void> }> } })
    .wakeLock?.request('screen').catch(() => null);
  const t0 = performance.now();
  const training = app.startTrainingFromUrl(url, async (cfg) => ({
    ...cfg,
    // Brush 설정 이름은 kebab-case
    'total-train-iters': opts.iters,
    'max-resolution': opts.maxRes ?? 960, // 휴대폰 메모리를 고려해 학습 해상도 제한
  }));
  try {
    const STEP_KIND = mod.BrushMessageKind.TrainStep;
    let step = 0, nextPreview = 100;
    for (;;) {
      if (opts.isCancelled()) throw new Error('취소했어요');
      const msgs = await training.trainSteps(20);
      if (!msgs.length) break;
      let psnr: number | undefined;
      for (const m of msgs) {
        if (m.kind === STEP_KIND) step = m.iter ?? step;
        psnr = m.psnr ?? psnr;
        m.free?.();
      }
      opts.onProgress({ step, total: opts.iters, psnr, elapsedMs: performance.now() - t0 });
      if (step >= opts.iters) break;
      const every = opts.previewEvery ?? 200;
      if (opts.onPreview && step >= nextPreview) {
        nextPreview = step + every;
        try { opts.onPreview((await training.exportPly()).slice().buffer); } catch { /* 미리보기 실패는 무시 */ }
      }
    }
    const ply = await training.exportPly();
    return ply.slice().buffer;
  } finally {
    training.free();
    URL.revokeObjectURL(url);
    wake?.release().catch(() => {});
  }
}
