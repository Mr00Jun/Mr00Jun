/**
 * 앱 안에서 바로 실사 3D 학습 (Brush 웹 = WebAssembly + WebGPU, 휴대폰 GPU 사용)
 * 학습 데이터 zip(메모리) → 학습 → .ply 바이트
 * 빌드 파일은 배포 때 public/brush/ 에 들어감 (.github/workflows/build-brush-web.yml)
 */
interface BrushMsg { readonly kind: number; readonly iter: number | undefined; readonly psnr: number | undefined; readonly text?: string; readonly trainViews?: number; free?(): void }
interface BrushTraining { trainSteps(n: number): Promise<BrushMsg[]>; exportPly(): Promise<Uint8Array>; free(): void }
interface BrushModule {
  default: (opts?: unknown) => Promise<unknown>;
  BrushApp: new () => { init(): Promise<void>; startTrainingFromUrl(url: string, cfg: (c: Record<string, unknown>) => Promise<Record<string, unknown> | null>): BrushTraining };
  BrushMessageKind: Record<string, number>;
}

let modPromise: Promise<BrushModule> | null = null;
let dlListener: ((msg: string) => void) | undefined;
/** 학습기(약 37MB) 받기 + 준비. 받는 진행률을 알려줌. 미리 불러 두면(prefetch) 나중에 바로 시작 */
export function loadBrush(onStage?: (msg: string) => void): Promise<BrushModule> {
  if (onStage) dlListener = onStage;
  if (!modPromise) {
    modPromise = (async () => {
      const base = `${import.meta.env.BASE_URL}brush/`;
      const mod = (await import(/* @vite-ignore */ `${base}brush_js.js`)) as BrushModule;
      const res = await fetch(`${base}brush_js_bg.wasm`);
      if (!res.ok || !res.body) throw new Error('휴대폰 학습기를 받지 못했어요');
      const total = +(res.headers.get('content-length') ?? 0);
      const reader = res.body.getReader();
      const parts: Uint8Array[] = [];
      let got = 0, lastShown = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        parts.push(value); got += value.length;
        if (got - lastShown > 512 * 1024) {
          lastShown = got;
          dlListener?.(`휴대폰 학습기 받는 중… ${(got / 1e6).toFixed(0)}MB${total && total > got ? ` / ${(total / 1e6).toFixed(0)}MB` : ''} (처음 한 번만)`);
        }
      }
      const bytes = new Uint8Array(got);
      let o = 0; for (const p of parts) { bytes.set(p, o); o += p.length; }
      dlListener?.('휴대폰 학습기 준비 중…');
      await mod.default({ module_or_path: bytes });
      return mod;
    })();
    modPromise.catch(() => { modPromise = null; });
  }
  return modPromise;
}

/** 시간 안에 안 끝나면 어느 단계에서 멈췄는지 알려주는 오류로 */
function within<T>(p: Promise<T>, ms: number, what: string): Promise<T> {
  return Promise.race([p, new Promise<T>((_, rej) => setTimeout(() => rej(new Error(`${what}에서 멈췄어요 (${Math.round(ms / 1000)}초 초과)`)), ms))]);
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
    /** 단계 안내 (받는 중 / GPU 켜는 중 / 시작 중) */
    onStage?: (msg: string) => void;
  },
): Promise<ArrayBuffer> {
  const mod = await within(loadBrush(opts.onStage), 300000, '휴대폰 학습기 받기');
  opts.onStage?.('휴대폰 GPU 켜는 중…');
  const app = new mod.BrushApp();
  await within(app.init(), 60000, '휴대폰 GPU 켜기');
  opts.onStage?.('학습 시작하는 중… (사진 읽기)');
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
    // 사진의 투명한 곳 = 빈 공간 (기본값은 배경까지 배워서 얼굴·몸 주변이 빛나 보였음)
    'alpha-mode': 'transparent',
    // 보는 각도에 따른 색 변화는 약하게 (앞쪽 ±60° 영상뿐이라 높으면 번들거림·얼룩이 생김)
    'sh-degree': 1,
  }));
  try {
    const STEP_KIND = mod.BrushMessageKind.TrainStep;
    let step = 0, nextPreview = 100, stageText = '학습 시작하는 중';
    const K = mod.BrushMessageKind;
    for (;;) {
      if (opts.isCancelled()) throw new Error('취소했어요');
      let msgs: BrushMsg[];
      if (step === 0) {
        // 첫 단계 전: 사진 읽기 + GPU 계산 준비(휴대폰에선 몇 분 걸릴 수 있음) — 살아 있다는 걸 계속 보여줌
        const tStart = performance.now();
        const tick = setInterval(() => opts.onStage?.(`${stageText} · ${Math.round((performance.now() - tStart) / 1000)}초`), 1000);
        try { msgs = await within(training.trainSteps(1), 360000, stageText); } finally { clearInterval(tick); }
      } else {
        msgs = await training.trainSteps(20);
      }
      if (!msgs.length) break;
      let psnr: number | undefined;
      for (const m of msgs) {
        if (m.kind === STEP_KIND) step = m.iter ?? step;
        else if (m.kind === K.StartLoading) stageText = '사진 읽는 중';
        else if (m.kind === K.DatasetLoaded) stageText = `사진 ${m.trainViews ?? ''}장 읽음 · 휴대폰 GPU 계산 준비 중 (처음엔 몇 분 걸려요)`;
        else if (m.kind === K.Warning && m.text) console.warn('[brush]', m.text);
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
