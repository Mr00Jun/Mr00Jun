import { useEffect, useRef, useState } from 'react';
import Avatar3D, { type AvatarView, type RealAvatar } from './components/Avatar3D';
import Closet from './components/Closet';
import PhotoSlots, { BODY_SLOTS, FACE_SLOTS } from './components/PhotoSlots';
import ProfileForm from './components/ProfileForm';
import VideoScan from './components/VideoScan';
import { processScan, type CapturedFrame } from './lib/faceScan';
import {
  buildDataset, checkServer, COLAB_360_URL, COLAB_URL, deleteJob, fetchHead, pollJob, serverFromHash, submitJob, trainOnServer,
  datasetMeta, type ServerConfig, type SplatJobState,
} from './lib/splatJob';
import { cropBodyPly, cropSplatPly } from './lib/splatImport';
import type { TryOnConfig } from './lib/tryon';
import { wearKind } from './lib/garmentWear';
import { exportAvatarFile, importAvatarFile } from './lib/avatarFile';
import { fitPicks, fitSet, fitSummary, isFitZip, mergeFits, parseFitZip, pickLabel, readZip, type BodyMeasure, type FitPick, type FitResult } from './lib/fitFile';
import { inAppTrainingProblem, loadBrush, trainInApp, type TrainProgress } from './lib/brushTrainer';
import BodyScan, { type BodyFrame } from './components/BodyScan';
import { bodyCropMeta, buildBodyDataset, processBodyScan, type BodyScanData } from './lib/bodyScan';

const BRUSH_APK_URL = 'https://github.com/Mr00Jun/Mr00Jun/releases/download/brush-android-d43bd1e/brush-android.apk';

/** zip 등 바이트를 휴대폰에 파일로 저장 */
function saveBytes(bytes: Uint8Array, name: string, type: string) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([bytes as BlobPart], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}
import { dbGet, dbSet } from './lib/db';
import { extractSkinTone } from './lib/image';
import { detectFaceLandmarks, LM } from './lib/faceMesh';
import { computeFaceMetrics } from './lib/faceMetrics';
import {
  DEFAULT_PROFILE, DEFAULT_STYLE,
  type AvatarStyle, type ClothItem, type ClothSize, type Look, type Photos, type Profile,
} from './lib/types';
import { CLOTH_SIZES, fitInfo } from './lib/sizing';

type Tab = 'avatar' | 'closet' | 'looks' | 'me';
const SKIN_PRESETS = ['#f6d7c3', '#eac0a2', '#e0b293', '#c99470', '#a8734f', '#7a4e33', '#4f3222'];
const UNDERWEAR_PRESETS = ['#f2f2f2', '#1d1d20', '#e8c9c0', '#9aa6b8', '#c9a7ff'];

const REAL_VER = 2;

export default function App() {
  const [loaded, setLoaded] = useState(false);
  const [onboarded, setOnboarded] = useState(false);
  const [tab, setTab] = useState<Tab>('avatar');
  const [profile, setProfile] = useState<Profile>(DEFAULT_PROFILE);
  const [photos, setPhotos] = useState<Photos>({ face: {}, body: {} });
  const [style, setStyle] = useState<AvatarStyle>(DEFAULT_STYLE);
  const [closet, setCloset] = useState<ClothItem[]>([]);
  const [faceStatus, setFaceStatus] = useState<'idle' | 'analyzing' | 'ok' | 'fail' | 'error'>('idle');
  const [scanning, setScanning] = useState(false);
  const [server, setServer] = useState<ServerConfig>({ url: '', key: '', consent: false });
  const [serverMsg, setServerMsg] = useState<string | null>(null);
  const [job, setJob] = useState<SplatJobState | null>(null);
  const [splatHead, setSplatHead] = useState<ArrayBuffer | null>(null);
  const [showSplat, setShowSplat] = useState(true);
  const [bodyScanning, setBodyScanning] = useState(false);
  const [bodyScan, setBodyScan] = useState<BodyScanData | null>(null);
  const [bodyFile, setBodyFile] = useState<File | null>(null);
  const bodyFileRef = useRef<HTMLInputElement>(null);
  const [bodySplat, setBodySplat] = useState<ArrayBuffer | null>(null);
  /** 360° 실사 아바타 (영상 전체 → 카메라 위치 계산 → 3D) */
  const [realAvatar, setRealAvatar] = useState<RealAvatar | null>(null);
  /** 얼굴 3D를 만든 방식 (2 = 투명 배경 학습 — 예전 결과는 얼굴 주변이 빛나 보임) */
  const [realVer, setRealVer] = useState(REAL_VER);
  const [bodyMsg, setBodyMsg] = useState<string | null>(null);
  const [looks, setLooks] = useState<Look[]>([]);
  /** 아바타에 입힌 옷 id (상의/원피스 1개 + 하의 1개) */
  const [wearing, setWearing] = useState<string[]>([]);
  const [training, setTraining] = useState<{ title: string; p?: TrainProgress; error?: string; done?: boolean } | null>(null);
  const cancelTrain = useRef(false);
  const [myPhoto, setMyPhoto] = useState<string | null>(null);
  const [tryCfg, setTryCfg] = useState<TryOnConfig>({ provider: 'server', serverUrl: '', serverKey: '' });
  /** AI로 자연스럽게 입힌 결과 (입은 옷·사이즈가 같을 때만 씀) */
  const [aiWear, setAiWear] = useState<{ key: string; ply: ArrayBuffer; front?: string; photos?: { name: string; ai: string }[] } | null>(null);
  /** AI 실사 사진 (만드는 중에도 한 장씩) · 크게 보기 */
  const [aiLive, setAiLive] = useState<{ key: string; photos: { name: string; ai: string }[] } | null>(null);
  const [aiPhoto, setAiPhoto] = useState<number | null>(null);
  /** 정밀 피팅 결과 (내 체형 맞춤 옷본 + 천 시뮬레이션 + 실사 다듬기) · 크게 보기 [결과 id, 사진 번호] */
  const [fits, setFits] = useState<FitResult[]>([]);
  const [fitView, setFitView] = useState<[string, number] | null>(null);
  /** 무대에 실사 사진 보이기 (입은 옷의 정밀 피팅·AI 실사 사진이 있으면 3D 미리보기 대신) */
  const [stagePhoto, setStagePhoto] = useState(true);
  const [stageIdx, setStageIdx] = useState(0);
  const swipeX = useRef<number | null>(null);
  const fitSwipe = useRef<number | null>(null);
  /** 줄자·자·각도기로 구간별로 잰 몸 치수 (정밀 피팅 파일에 같이 들어옴) */
  const [bodyMeasure, setBodyMeasure] = useState<BodyMeasure | null>(null);
  const [measureView, setMeasureView] = useState(false);
  const [aiBusy, setAiBusy] = useState<string | null>(null);
  const [aiOn, setAiOn] = useState(true);
  /** 옷을 입히면 실사 AI를 자동으로 한 번 시작 (즉석 3D는 미리보기일 뿐이라) */
  const [aiErr, setAiErr] = useState<string | null>(null);
  const autoAiRef = useRef<(() => void) | null>(null);
  const autoTried = useRef(new Set<string>());
  const serverReady = !!(server.url && server.key && server.consent);
  const [gpuOnline, setGpuOnline] = useState(false);
  // 앱이 이미 열린 상태에서 Colab 연결 링크를 눌렀을 때
  useEffect(() => {
    const on = () => {
      const c = serverFromHash();
      if (c) { setServer(c); setTryCfg((t) => ({ ...t, provider: 'server', serverUrl: c.url, serverKey: c.key })); }
    };
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);
  useEffect(() => {
    if (!serverReady) { setGpuOnline(false); return; }
    let stop = false;
    const check = () => checkServer(server).then(() => !stop && setGpuOnline(true), () => !stop && setGpuOnline(false));
    check();
    const id = setInterval(check, 30000);
    return () => { stop = true; clearInterval(id); };
  }, [server.url, server.key, serverReady]); // eslint-disable-line react-hooks/exhaustive-deps
  const [processing, setProcessing] = useState<string | null>(null);
  const viewRef = useRef<((v: AvatarView) => void) | null>(null);
  const [view, setView] = useState<AvatarView>('front');

  // 불러오기
  useEffect(() => {
    (async () => {
      const [p, ph, st, cl, ob, sv, jb, sh] = await Promise.all([
        dbGet<Profile>('profile'), dbGet<Photos>('photos'), dbGet<AvatarStyle>('style'),
        dbGet<ClothItem[]>('closet'), dbGet<boolean>('onboarded'),
        dbGet<ServerConfig>('server'), dbGet<SplatJobState>('splatJob'), dbGet<ArrayBuffer>('splatHead'),
      ]);
      const [bs, bsp, rv, ra] = await Promise.all([dbGet<BodyScanData>('bodyScan'), dbGet<ArrayBuffer>('bodySplat'), dbGet<number>('realVer'), dbGet<RealAvatar>('realAvatar')]);
      if (ra?.ply) setRealAvatar(ra);
      setRealVer(rv ?? 1);
      if (bs) setBodyScan(bs);
      if (bsp) setBodySplat(bsp);
      const [lk, mp, tc] = await Promise.all([dbGet<Look[]>('looks'), dbGet<string>('myPhoto'), dbGet<TryOnConfig>('tryCfg')]);
      if (lk) setLooks(lk);
      const wr = await dbGet<string[]>('wearing');
      if (wr) setWearing(wr);
      if (mp) setMyPhoto(mp);
      if (tc) setTryCfg({ provider: 'server', serverUrl: tc.serverUrl ?? '', serverKey: tc.serverKey ?? '', hfToken: tc.hfToken ?? '' }); // 예전 유료(FASHN) 설정은 버림
      const fromColab = serverFromHash();
      if (fromColab) {
        setServer(fromColab);
        setTryCfg((t) => ({ ...t, provider: 'server', serverUrl: fromColab.url, serverKey: fromColab.key }));
      } else if (sv) setServer(sv);
      if (jb) setJob(jb);
      if (sh) setSplatHead(sh);
      if (p) setProfile(p);
      if (ph) setPhotos(ph);
      if (st) setStyle(st);
      if (cl) setCloset(cl);
      setOnboarded(!!ob);
      setLoaded(true);
    })();
  }, []);

  // 저장
  useEffect(() => { if (loaded) dbSet('profile', profile); }, [profile, loaded]);
  useEffect(() => { if (loaded) dbSet('photos', photos); }, [photos, loaded]);
  useEffect(() => { if (loaded) dbSet('style', style); }, [style, loaded]);
  useEffect(() => { if (loaded) dbSet('closet', closet); }, [closet, loaded]);
  useEffect(() => { if (loaded) dbSet('onboarded', onboarded); }, [onboarded, loaded]);
  useEffect(() => { if (loaded) dbSet('server', server); }, [server, loaded]);
  useEffect(() => { if (loaded) dbSet('splatJob', job); }, [job, loaded]);
  useEffect(() => { if (loaded) dbSet('splatHead', splatHead); }, [splatHead, loaded]);
  useEffect(() => { if (loaded) dbSet('bodyScan', bodyScan); }, [bodyScan, loaded]);
  useEffect(() => { if (loaded) dbSet('bodySplat', bodySplat); }, [bodySplat, loaded]);
  useEffect(() => { if (loaded) dbSet('realAvatar', realAvatar); }, [realAvatar, loaded]);
  useEffect(() => { if (loaded) dbSet('looks', looks); }, [looks, loaded]);
  useEffect(() => { if (loaded) dbSet('wearing', wearing); }, [wearing, loaded]);
  useEffect(() => { if (loaded) dbSet('myPhoto', myPhoto); }, [myPhoto, loaded]);
  useEffect(() => { if (loaded) dbSet('tryCfg', tryCfg); }, [tryCfg, loaded]);
  useEffect(() => { dbGet<{ key: string; ply: ArrayBuffer; front?: string; photos?: { name: string; ai: string }[] }>('aiWear').then((v) => { if (v) setAiWear(v); }).catch(() => {}); }, []);
  useEffect(() => { if (loaded) dbSet('aiWear', aiWear); }, [aiWear, loaded]);
  useEffect(() => { dbGet<FitResult[]>('fits').then((v) => { if (v?.length) setFits(v); }).catch(() => {}); }, []);
  useEffect(() => { if (loaded) dbSet('fits', fits); }, [fits, loaded]);
  useEffect(() => { dbGet<BodyMeasure>('bodyMeasure').then((v) => { if (v) setBodyMeasure(v); }).catch(() => {}); }, []);
  useEffect(() => { if (loaded) dbSet('bodyMeasure', bodyMeasure); }, [bodyMeasure, loaded]);
  // 내 전신 사진 기본값: 전신 스캔의 정면 프레임 → 전신 사진
  const defaultMyPhoto = (() => {
    if (bodyScan?.frames.length) {
      const f = bodyScan.frames.reduce((b, x) => (Math.min(x.yaw, 360 - x.yaw) < Math.min(b.yaw, 360 - b.yaw) ? x : b));
      return f.image;
    }
    return photos.body.front ?? null;
  })();

  /**
   * 앱 안에서 바로 실사 3D 학습 → 결과 적용. 이 휴대폰에서 불가능하면 false (→ zip 내보내기로 대체)
   */
  const runInApp = async (title: string, makeZip: () => Promise<Uint8Array>, iters: number, apply: (ply: ArrayBuffer) => string): Promise<boolean> => {
    // 무료 GPU(Colab)가 켜져 있으면 거기서 (고품질·빠름), 아니면 휴대폰에서
    const gpu = serverReady && (await checkServer(server).then(() => true, () => false));
    setGpuOnline(gpu);
    if (!gpu) {
      const problem = await inAppTrainingProblem();
      if (problem) { alert(`${problem}\n\n아바타 화면의 '무료 GPU 켜기'로 구글 Colab 에서 만들 수 있어요.`); return false; }
    }
    cancelTrain.current = false;
    setTraining({ title: `${title} · 학습 데이터 준비 중` });
    try {
      const zip = await makeZip();
      const ply = gpu
        ? await (async () => {
          const t = `${title} (무료 GPU)`, total = Math.round(iters * 2);
          setTraining({ title: `${t} · 보내는 중 ${(zip.length / 1e6).toFixed(0)}MB`, p: { step: 0, total, elapsedMs: 0 } });
          return trainOnServer(server, zip, {
            iters: total, isCancelled: () => cancelTrain.current,
            onProgress: (step, tot, elapsedMs) => setTraining({ title: t, p: { step, total: tot, elapsedMs } }),
          });
        })()
        : await (async () => {
          setTraining({ title: `${title} · 휴대폰 학습기 준비 중` });
          return trainInApp(zip, {
            onStage: (m) => setTraining({ title: `${title} · ${m}` }),
            iters, maxRes: 640, isCancelled: () => cancelTrain.current, onProgress: (p) => setTraining({ title, p }),
            // 만들어지는 중인 얼굴을 바로 보여줌 (몇 분 만에 형태가 나오고 점점 선명해짐)
            onPreview: (ply) => { try { apply(ply); setShowSplat(true); setTab('avatar'); } catch { /* 무시 */ } },
          });
        })();
      const msg = apply(ply);
      setTraining({ title: msg, done: true });
      setShowSplat(true);
      setTimeout(() => { setTraining(null); setTab('avatar'); }, 1500);
    } catch (e) {
      setTraining({ title, error: (e as Error).message });
    }
    return true;
  };

  const trainFaceInApp = (ph: Photos = photos) => ph.scan && ph.frontLandmarks && runInApp('내 얼굴 3D 만들기',
    () => buildDataset(ph.scan!, ph.frontLandmarks!, ph.face.front!), 2500,
    (ply) => {
      const r = cropSplatPly(ply, datasetMeta(ph.frontLandmarks!));
      setSplatHead(r.bytes);
      setRealVer(REAL_VER);
      dbSet('realVer', REAL_VER);
      return `✓ 얼굴 실사 완료 (${r.kept.toLocaleString()}개 점)`;
    });

  const applyBodyPly = (ply: ArrayBuffer, label: string) => {
    const r = cropBodyPly(ply, bodyCropMeta(bodyScan!, !!splatHead));
    setBodySplat(r.bytes);
    return `✓ ${label} 완료 (${r.kept.toLocaleString()}개 점)`;
  };

  const trainBodyInApp = () => bodyScan && runInApp('전신 실사 만들기', () => buildBodyDataset(bodyScan), 4000,
    (ply) => applyBodyPly(ply, '전신 실사'));

  const onBodyScanDone = async (frames: BodyFrame[]) => {
    setBodyScanning(false);
    setProcessing('전신 스캔 처리 중…');
    try {
      const b = await processBodyScan(frames, profile.heightCm, (m) => setProcessing(m));
      setBodyScan(b);
      setBodySplat(null);
      setBodyMsg(`✓ ${b.frames.length}개 방향으로 전신 스캔 완료. 이제 학습 데이터를 내보내 Brush 로 학습하세요.`);
    } catch (e) {
      setBodyMsg('✕ ' + (e as Error).message);
    } finally {
      setProcessing(null);
    }
  };

  // 실사 머리 작업 진행 확인 (앱을 껐다 켜도 이어서 확인)
  useEffect(() => {
    if (!loaded || !job || !serverReady || !['queued', 'running'].includes(job.status)) return;
    let stop = false;
    let busy = false;
    const tick = async () => {
      if (busy) return;
      busy = true;
      try {
        const st = await pollJob(server, job.id);
        if (stop) return;
        if (st.status === 'done') {
          stop = true; // 받는 동안 다른 확인 중단 (중복 다운로드 방지)
          const bytes = await fetchHead(server, job.id);
          setSplatHead(bytes);
          setShowSplat(true);
          setJob((j) => j && { ...j, status: 'done', progress: 1, message: '완료' });
          deleteJob(server, job.id); // 서버에 남기지 않음
        } else {
          setJob((j) => j && { ...j, status: st.status as SplatJobState['status'], progress: st.progress, message: st.message });
        }
      } catch (e) {
        if (!stop) setJob((j) => j && { ...j, message: `서버 확인 실패: ${(e as Error).message} (다시 시도 중)` });
      } finally {
        busy = false;
      }
    };
    tick();
    const id = setInterval(tick, 8000);
    return () => { stop = true; clearInterval(id); };
  }, [loaded, job?.id, job?.status, serverReady]); // eslint-disable-line react-hooks/exhaustive-deps

  /** 현재 스캔으로 실사 머리 만들기 요청 */
  const startSplatJob = async (scanPhotos: Photos) => {
    if (!serverReady || !scanPhotos.scan || !scanPhotos.frontLandmarks || !scanPhotos.face.front) return;
    const scanAt = scanPhotos.scan.createdAt;
    setJob({ id: '', scanCreatedAt: scanAt, status: 'uploading', progress: 0, message: '사진 정리 중' });
    try {
      const zip = await buildDataset(scanPhotos.scan, scanPhotos.frontLandmarks, scanPhotos.face.front);
      setJob((j) => j && { ...j, message: `서버로 보내는 중 (${(zip.length / 1e6).toFixed(1)}MB)` });
      const id = await submitJob(server, zip);
      setJob({ id, scanCreatedAt: scanAt, status: 'queued', progress: 0, message: '대기 중' });
    } catch (e) {
      setJob({ id: '', scanCreatedAt: scanAt, status: 'error', progress: 0, message: (e as Error).message });
    }
  };

  // 정면 사진이 새로 들어오면 얼굴 3D 랜드마크 분석
  useEffect(() => {
    const front = photos.face.front;
    if (!loaded) return;
    if (!front) { setFaceStatus('idle'); return; }
    if (photos.frontLandmarks !== undefined) { setFaceStatus(photos.frontLandmarks ? 'ok' : 'fail'); return; }
    let cancelled = false;
    setFaceStatus('analyzing');
    detectFaceLandmarks(front)
      .then((lm) => {
        if (cancelled) return;
        setPhotos((p) => (p.face.front === front ? { ...p, frontLandmarks: lm } : p));
      })
      .catch((e) => { console.error(e); if (!cancelled) setFaceStatus('error'); });
    return () => { cancelled = true; };
  }, [photos.face.front, photos.frontLandmarks, loaded]);

  // 사진이 바뀌면 피부톤 자동 추출 (사용자가 직접 고른 경우 제외)
  useEffect(() => {
    if (!loaded || !photos.face.front || !style.skinToneAuto) return;
    if (photos.frontLandmarks === undefined) return; // 랜드마크 분석 후 정확한 위치에서 추출
    const extras = Object.values(photos.body).filter(Boolean) as string[];
    const lm = photos.frontLandmarks;
    const points = lm
      ? [LM.rightCheek, LM.leftCheek, LM.forehead].map((i) => [lm[i * 3], lm[i * 3 + 1]] as [number, number])
      : undefined;
    extractSkinTone(photos.face.front, extras, points).then((tone) => {
      if (tone) setStyle((s) => (s.skinToneAuto ? { ...s, skinTone: tone } : s));
    });
  }, [photos, loaded, style.skinToneAuto]);

  const faceStatusText = {
    idle: null,
    analyzing: '얼굴 형태 분석 중… (처음 한 번은 모델을 불러와서 몇 초 걸려요)',
    ok: '얼굴 3D 형태 인식 완료',
    fail: '얼굴을 찾지 못했어요. 밝은 곳에서 정면을 보고 다시 찍어 주세요.',
    error: '얼굴 분석 모델을 불러오지 못했어요. 네트워크를 확인해 주세요.',
  }[faceStatus];

  const setFace = (k: string, v?: string) => {
    setPhotos((p) => ({
      ...p,
      face: { ...p.face, [k]: v },
      // 정면 사진이 바뀌면 랜드마크 다시 분석 (영상 스캔 결과는 더 이상 맞지 않으므로 제거)
      ...(k === 'front' ? { frontLandmarks: undefined, scan: undefined } : {}),
    }));
    if (k === 'front' && v) setStyle((s) => ({ ...s, skinToneAuto: true }));
  };
  const onScanDone = async (frames: CapturedFrame[]) => {
    setScanning(false);
    setProcessing('3D 얼굴 만드는 중…');
    // 사진 정리하는 동안 휴대폰 학습기(37MB)를 미리 받아 둠
    if (!serverReady && 'gpu' in navigator) loadBrush().catch(() => {});
    try {
      const r = await processScan(frames, (m) => setProcessing(m), 1280); // 실사 학습용: 촘촘한 각도 + 원본 해상도
      const next: Photos = {
        ...photos,
        // 옆/뒤는 다각도 데이터가 직접 채우므로, 스캔 프레임(약 30°)을 옆모습 사진으로 쓰지 않음
        face: { ...photos.face, front: r.front },
        frontLandmarks: r.frontLandmarks,
        scan: r.scan,
      };
      setPhotos(next);
      setStyle((s) => ({ ...s, skinToneAuto: true }));
      setSplatHead(null); // 이전 실사 머리는 새 스캔과 위치가 맞지 않음
      setProcessing(null);
      // 영상만 올리면 바로 내 얼굴 3D 를 만들기 시작 (따로 3단계를 누르지 않아도 됨)
      await trainFaceInApp(next);
    } catch (e) {
      console.error(e);
      alert('스캔 처리에 실패했어요. 밝은 곳에서 다시 시도해 주세요.');
    } finally {
      setProcessing(null);
    }
  };

  /** 얼굴 등록: 영상 스캔(추천) + 사진 촬영(대안) */
  const faceSection = (
    <>
      <button className="primary cta" onClick={() => setScanning(true)}>
        🎥 {photos.scan ? '영상으로 다시 스캔' : '영상으로 얼굴 스캔 (추천)'}
      </button>
      <p className="muted small scan-note">
        {photos.scan
          ? `✓ ${photos.scan.frames.length}개 각도로 만든 3D 얼굴이에요`
          : '고개를 천천히 좌우로 돌리기만 하면 돼요. 여러 각도를 써서 실제 얼굴 모양을 측정해요.'}
      </p>
      {gpuOnline && (
        <p className="muted small scan-note">⚡ 무료 GPU 가 연결되어 있어요. '실사로 만들기'가 고품질로 빠르게 돼요.</p>
      )}
      <details className="alt">
        <summary>사진으로 찍기</summary>
        <PhotoSlots mode="face" slots={FACE_SLOTS} values={photos.face} onChange={setFace} />
      </details>
      {faceStatusText && !photos.scan && <p className={`status ${faceStatus}`}>{faceStatusText}</p>}
    </>
  );

  const overlays = (
    <>
      {scanning && <VideoScan dense onDone={onScanDone} onClose={() => setScanning(false)} />}
      {training && (
        <div className={training.p && !training.error && !training.done ? 'train-sheet' : 'modal processing'}>
          {training.error ? (
            <>
              <p className="status error">{training.title} 실패: {training.error}</p>
              <button className="ghost" onClick={() => setTraining(null)}>닫기</button>
            </>
          ) : training.done ? (
            <p className="status ok">{training.title}</p>
          ) : (
            <>
              <div className="spinner" />
              <p><b>{training.title}</b></p>
              {training.p && (
                <>
                  <div className="train-bar"><i style={{ width: `${Math.min(100, (training.p.step / training.p.total) * 100)}%` }} /></div>
                  <p className="muted small">
                    {training.p.step.toLocaleString()} / {training.p.total.toLocaleString()} 단계
                    {training.p.step > 50 && ` · 약 ${Math.max(1, Math.round(((training.p.elapsedMs / training.p.step) * (training.p.total - training.p.step)) / 60000))}분 남음`}
                    {training.p.psnr && ` · 선명도 ${training.p.psnr.toFixed(1)}dB`}
                  </p>
                </>
              )}
              <p className="muted small">{training.title.includes('준비 중') ? '학습 데이터를 만드는 중이에요.' : training.title.includes('무료 GPU') ? '구글 무료 GPU 에서 학습 중이에요. Colab 탭과 이 화면을 켜 두세요.' : '휴대폰 GPU 로 학습 중이에요. 화면을 켜 두고 충전기를 꽂아 주세요.'}</p>
              <p className="muted small">버전 {__BUILD__}</p>
              <button className="ghost" onClick={() => { cancelTrain.current = true; }}>취소</button>
            </>
          )}
        </div>
      )}
      {bodyScanning && <BodyScan file={bodyFile} onDone={onBodyScanDone} onClose={() => { setBodyScanning(false); setBodyFile(null); }} />}
      <input ref={bodyFileRef} type="file" accept="video/*" hidden onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ''; if (f) { setBodyFile(f); setBodyScanning(true); } }} />
      {processing && (
        <div className="modal processing">
          <div className="spinner" />
          <p>{processing}</p>
          <p className="muted small">처음 한 번은 10초 정도 걸려요</p>
        </div>
      )}
    </>
  );

  const setBody = (k: string, v?: string) => setPhotos((p) => ({ ...p, body: { ...p.body, [k]: v } }));

  // 얼굴 실측 (홍채 기준)
  const metrics = photos.frontLandmarks ? computeFaceMetrics(photos.frontLandmarks, profile.gender) : null;
  const headCircCm = profile.measure?.head ?? (metrics ? metrics.headCircEstMm / 10 : undefined);
  const scaleFix = metrics && profile.measure?.head ? (profile.measure.head * 10) / metrics.headCircEstMm : 1;
  // 머리 높이(턱~정수리) ≈ 얼굴 길이(이마 위~턱) × 1.36
  const headHeightCm = metrics ? (metrics.faceLengthMm * 1.36 * scaleFix) / 10 : undefined;
  const metricsCard = metrics && (
    <div className="metrics">
      <div className="metrics-head">
        <b>얼굴 실측</b>
        <span className="muted small">눈동자 크기를 자로 써서 계산 · 신뢰도 {Math.round(metrics.confidence * 100)}%</span>
      </div>
      <div className="metrics-grid">
        <div><span>얼굴 폭</span><b>{((metrics.faceWidthMm * scaleFix) / 10).toFixed(1)}cm</b></div>
        <div><span>얼굴 길이</span><b>{((metrics.faceLengthMm * scaleFix) / 10).toFixed(1)}cm</b></div>
        <div><span>머리둘레</span><b>{headCircCm?.toFixed(1)}cm</b>{!profile.measure?.head && <em>추정</em>}</div>
        <div><span>머리 높이</span><b>{headHeightCm?.toFixed(1)}cm</b></div>
        <div><span>동공 간 거리</span><b>{((metrics.ipdMm * scaleFix)).toFixed(0)}mm</b></div>
        <div><span>등신</span><b>{headHeightCm ? (profile.heightCm / headHeightCm).toFixed(1) : '-'}</b></div>
      </div>
      <p className="muted small">줄자로 잰 머리둘레를 '더 정확하게 만들기'에 넣으면 그 값에 맞춰 크기를 보정해요.</p>
    </div>
  );

  // 입은 옷이 바뀌면(렌더가 끝난 뒤) 자동 실사 검사
  useEffect(() => { autoAiRef.current?.(); }, [wearing, realAvatar, fits, loaded]);

  if (!loaded) return <div className="splash">FitMe</div>;

  // ---------- 내 아바타 파일 (다른 기기/PC에서 만든 결과 옮기기) ----------
  const onAvatarFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    e.target.value = '';
    if (!f) return;
    const zf = await readZip(f);
    if (zf && isFitZip(zf)) {
      try {
        const { fits: got, body } = parseFitZip(zf);
        const m = mergeFits(fits, got, closet);
        setFits(m.fits); setCloset(m.closet);
        if (body) {
          setBodyMeasure(body);
          // 잰 치수를 내 프로필에 넣어 사이즈 추천·기본 아바타가 이 값을 쓰게 (머리둘레 등 직접 넣은 값은 그대로)
          setProfile((p) => ({ ...p, measure: { ...p.measure, ...body.profile } }));
        }
        setTab('avatar');
        if (got[0]) setFitView([got[0].id, 0]);
      } catch (err) {
        window.alert((err as Error).message);
      }
      return;
    }
    setProcessing('아바타 파일 적용 중…');
    try {
      await importAvatarFile(f);
      setProcessing('✓ 적용했어요. 다시 여는 중…');
      setTimeout(() => location.reload(), 600);
    } catch (err) {
      setProcessing(null);
      window.alert((err as Error).message);
    }
  };
  const avatarFileBtn = (
    <label className="ghost file-btn">
      📥 아바타 파일 불러오기
      <input type="file" accept=".zip,application/zip,application/x-zip-compressed" hidden onChange={onAvatarFile} />
    </label>
  );
  const saveAvatarFile = async () => {
    setProcessing('아바타 파일 만드는 중…');
    try {
      const blob = await exportAvatarFile();
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'fitme-avatar.zip';
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 10000);
    } finally { setProcessing(null); }
  };

  // ---------- 온보딩: 기본 정보만 ----------
  if (!onboarded) {
    return (
      <div className="app onboarding">
        <h1>반가워요 👋</h1>
        <p className="muted">키와 몸무게, 비슷한 체형만 알려 주세요. 나머지는 다음 화면에서 차근차근 안내할게요.</p>
        <div className="onb-preview">
          <Avatar3D profile={profile} photos={photos} style={style} autoRotate />
        </div>
        <ProfileForm value={profile} onChange={setProfile} />
        <div className="onb-nav">
          <button className="primary" onClick={() => setOnboarded(true)}>시작하기</button>
        </div>
        <div className="onb-file">
          <p className="muted small">받은 아바타 파일(fitme-avatar.zip)이 있으면 바로 불러올 수 있어요.</p>
          {avatarFileBtn}
          {processing && <p className="muted small">{processing}</p>}
        </div>
      </div>
    );
  }

  // ---------- 메인 ----------
  const faceDone = !!(photos.scan || photos.frontLandmarks);
  const bodyDone = !!bodyScan;
  const realDone = !!realAvatar || (!!splatHead && (!bodyScan || !!bodySplat));
  const stepsDone = [faceDone, bodyDone, realDone].filter(Boolean).length;
  const gpuRow = gpuOnline ? (
    <p className="gpu-row ok">⚡ 무료 GPU 연결됨 · 실사가 고품질로 빠르게 만들어져요</p>
  ) : (
    <div className="gpu-row">
      <div><b>⚡ 무료 GPU 켜기</b><span className="muted small">구글 Colab 을 열고 '모두 실행' → 마지막에 나오는 링크를 누르면 자동 연결. 진짜 실사급은 이쪽이에요.</span></div>
      <a className="ghost small btn" href={COLAB_URL} target="_blank" rel="noreferrer">열기</a>
    </div>
  );
  // 360° 실사: 개인 영상·결과는 공개 앱에 넣을 수 없어서, 기기마다 파일을 한 번 넣어야 적용돼요
  const real360Card = !realAvatar && (
    <section className="real360">
      <div>
        <b>🧍 360° 실사 아바타 넣기</b>
        <span className="muted small">얼굴(앞·옆·뒤통수)·전신 한 바퀴 영상으로 만든 파일(fitme-real360.zip 또는 fitme-avatar-360.zip)을 고르면 바로 적용돼요. 휴대폰·브라우저마다 한 번씩 넣어 주세요.</span>
      </div>
      <div className="row-btns">
        <label className="primary small file-btn">
          📥 파일 넣기
          <input type="file" accept=".zip,application/zip,application/x-zip-compressed" hidden onChange={onAvatarFile} />
        </label>
        <a className="ghost small btn" href={COLAB_360_URL} target="_blank" rel="noreferrer">무료 Colab에서 만들기</a>
      </div>
    </section>
  );
  const makeReal = async () => {
    if (faceDone && photos.scan && !splatHead) await trainFaceInApp();
    if (bodyScan && !bodySplat) await trainBodyInApp();
  };

  const wornItems = wearing.map((id) => closet.find((c) => c.id === id)).filter((c): c is ClothItem => !!c);
  const wornTops = wornItems.filter((c) => ['top', 'outer', 'dress', 'set'].includes(c.category));
  const wearKey = wornTops.map((w) => `${w.id}:${w.size ?? ''}:${w.sub ?? ''}`).join(',');
  const aiPly = realAvatar && aiOn && aiWear && wornTops.length && aiWear.key === wearKey ? aiWear.ply : null;
  const setItemSize = (id: string, size: ClothSize) => {
    setCloset(closet.map((c) => (c.id === id ? { ...c, size } : c)));
    // 이 옷의 정밀 피팅 사진도 그 사이즈로 (사이즈별 결과가 있을 때)
    setFits((fs) => fs.map((f) => (f.itemId === id && f.sizes?.[size] ? { ...f, pick: size } : f)));
  };
  const pickFit = (f: FitResult, p: FitPick) => {
    if (p !== 'custom' && f.itemId) setItemSize(f.itemId, p);
    else setFits((fs) => fs.map((x) => (x.id === f.id ? { ...x, pick: p } : x)));
  };
  const pickMyPhoto = async (f?: File) => {
    if (!f) return;
    const url = await new Promise<string>((res) => { const fr = new FileReader(); fr.onload = () => res(fr.result as string); fr.readAsDataURL(f); });
    const img = await new Promise<HTMLImageElement>((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = url; });
    const k = Math.min(1, 1600 / Math.max(img.width, img.height));
    const c = document.createElement('canvas');
    c.width = Math.round(img.width * k); c.height = Math.round(img.height * k);
    c.getContext('2d')!.drawImage(img, 0, 0, c.width, c.height);
    setBody('front', c.toDataURL('image/jpeg', 0.92));
  };
  const runAiWear = async (auto = false) => {
    if (!realAvatar || wornTops.length !== 1) return;
    const item = wornTops[0];
    setAiErr(null);
    setAiBusy(auto ? '실사 AI 자동 시작 · 준비 중' : '준비 중');
    const live: { name: string; ai: string }[] = [];
    try {
      const { aiDressRealAvatar, hfTryOnView } = await import('./lib/aiWear');
      // 내 아바타(실제 체형 그대로)에 실사로: 앞·비스듬히 (토큰이 있으면 반대쪽·뒤도 — 무료 사용량을 더 씀)
      const views = tryCfg.hfToken
        ? [{ name: '앞', angle: 0 }, { name: '오른쪽 비스듬히', angle: -0.6 }, { name: '왼쪽 비스듬히', angle: 0.6 }, { name: '뒤', angle: Math.PI }]
        : [{ name: '앞', angle: 0 }, { name: '오른쪽 비스듬히', angle: -0.6 }];
      setAiLive({ key: wearKey, photos: [] });
      const r = await aiDressRealAvatar(realAvatar, item, profile, {
        views,
        onStatus: (st) => setAiBusy(st),
        onView: (name, ai) => { live.push({ name, ai }); setAiLive({ key: wearKey, photos: [...live] }); if (live.length === 1) setAiPhoto(0); },
        tryOnFn: (person, view) => hfTryOnView(person, item, tryCfg.hfToken || undefined, (st) => setAiBusy(`AI 입히는 중 (${view}) · ${st}`)),
      });
      // 내 실제 전신 사진을 올렸으면 그 사진에도 한 장 (선택)
      if (photos.body.front) {
        try {
          const ai = await hfTryOnView(photos.body.front, item, tryCfg.hfToken || undefined, (st) => setAiBusy(`AI 입히는 중 (내 사진) · ${st}`));
          live.push({ name: '내 사진', ai });
          setAiLive({ key: wearKey, photos: [...live] });
        } catch { /* 아바타 사진만으로도 충분 */ }
      }
      setAiWear({ key: wearKey, ply: r.ply, front: r.views[0]?.ai, photos: live });
      setAiOn(true);
    } catch (e) {
      const m = live.length ? `AI 실사 사진 ${live.length}장까지 만들었어요. 나머지는 실패했어요. ${(e as Error).message}` : `AI로 입히기에 실패했어요. ${(e as Error).message}`;
      if (auto) setAiErr(m); else alert(m);
    } finally {
      setAiBusy(null);
    }
  };
  const aiPhotos = (aiLive && aiLive.key === wearKey && aiLive.photos.length ? aiLive.photos : aiWear && aiWear.key === wearKey ? aiWear.photos ?? [] : []);
  const aiViewer = aiPhoto !== null && aiPhotos[aiPhoto] && (
    <div className="ai-viewer" onClick={() => setAiPhoto(null)}>
      <div className="ai-viewer-in" onClick={(e) => e.stopPropagation()}>
        <img src={aiPhotos[aiPhoto].ai} alt="" />
        <div className="row-btns">
          {aiPhotos.map((ph, i) => <button key={i} className={`chip ${i === aiPhoto ? 'on' : ''}`} onClick={() => setAiPhoto(i)}>{ph.name}</button>)}
          {aiBusy && <span className="muted small">다음 사진 만드는 중…</span>}
        </div>
        <div className="row-btns">
          <a className="chip" href={aiPhotos[aiPhoto].ai} download={`fitme-ai-${aiPhoto + 1}.jpg`}>사진 저장</a>
          <button className="chip" onClick={() => setAiPhoto(null)}>닫기 (3D로 보기)</button>
        </div>
      </div>
    </div>
  );
  // ---------- 정밀 피팅 (내 체형 맞춤 옷본 → 천 시뮬레이션 → 실사 다듬기, 무거운 계산은 옷마다 한 번만 하고 앱은 보기만) ----------
  const fitCur = fitView ? fits.find((f) => f.id === fitView[0]) : undefined;
  const fitCurSet = fitCur && fitSet(fitCur);
  const fitStep = (d: number) => setFitView((v) => {
    const f = v && fits.find((x) => x.id === v[0]);
    const n = f ? fitSet(f).photos.length : 0;
    return f && v && n ? [v[0], (v[1] + d + n) % n] : v;
  });
  const sizeChips = (f: FitResult, cls = '') => {
    const picks = fitPicks(f, CLOTH_SIZES);
    if (picks.length < 2) return null;
    return (
      <div className={`fit-sizes ${cls}`}>
        {picks.map((p) => (
          <button key={p} className={`chip ${(f.pick ?? 'custom') === p ? 'on' : ''}`} onClick={(e) => { e.stopPropagation(); pickFit(f, p); }}>
            {pickLabel(p)}{p === f.size ? '★' : ''}
          </button>
        ))}
      </div>
    );
  };
  const fitViewer = fitCur && fitCurSet && fitView && fitCurSet.photos[fitView[1] % fitCurSet.photos.length] && (
    <div className="ai-viewer" onClick={() => setFitView(null)}>
      <div
        className="ai-viewer-in"
        onClick={(e) => e.stopPropagation()}
        onTouchStart={(e) => { fitSwipe.current = e.touches[0].clientX; }}
        onTouchEnd={(e) => {
          const x0 = fitSwipe.current; fitSwipe.current = null;
          if (x0 === null) return;
          const dx = e.changedTouches[0].clientX - x0;
          if (Math.abs(dx) > 40) fitStep(dx < 0 ? 1 : -1);
        }}
      >
        <img
          src={fitCurSet.photos[fitView[1] % fitCurSet.photos.length].ai}
          alt={fitCurSet.photos[fitView[1] % fitCurSet.photos.length].name}
          onClick={(e) => { const r = e.currentTarget.getBoundingClientRect(); fitStep(e.clientX - r.left > r.width / 2 ? 1 : -1); }}
        />
        <div className="fit-viewer-title">
          <b>{fitCur.name} · {pickLabel(fitCur.pick ?? 'custom')}</b>
          <span className="muted small">{fitSummary(fitCurSet)}</span>
        </div>
        {sizeChips(fitCur, 'dark')}
        <div className="row-btns">
          {fitCurSet.photos.map((ph, i) => <button key={i} className={`chip ${i === fitView[1] % fitCurSet.photos.length ? 'on' : ''}`} onClick={() => setFitView([fitCur.id, i])}>{ph.name}</button>)}
        </div>
        <div className="row-btns">
          <a className="chip" href={fitCurSet.photos[fitView[1] % fitCurSet.photos.length].ai} download={`fitme-fit-${fitCur.id}-${fitCur.pick ?? 'custom'}-${fitView[1] + 1}.jpg`}>사진 저장</a>
          <button className="chip" onClick={() => setFitView(null)}>닫기</button>
        </div>
        <p className="muted small fit-hint">사진을 좌우로 밀거나 눌러서 돌려 보세요{fitCur.sizes ? ' · 사이즈를 누르면 그 사이즈 옷으로 바뀌어요' : ''}</p>
      </div>
    </div>
  );
  const fitFileInput = <input type="file" accept=".zip,application/zip,application/x-zip-compressed" hidden onChange={onAvatarFile} />;
  const fitCard = fits.length > 0 ? (
    <section className="fit-card">
      <div className="fit-head">
        <b>📐 정밀 피팅 · 내 체형 맞춤</b>
        <span className="muted small">내 몸 둘레에 여유를 더해 옷본을 만들고, 천을 입혀 늘어짐까지 계산한 뒤 실사로 다듬은 사진이에요. 몸은 그대로, 옷만 맞췄어요.</span>
      </div>
      {fits.map((f) => {
        const fs = fitSet(f);
        return (
          <div key={f.id} className="fit-row">
            <div className="fit-row-head">
              <img className="fit-garm" src={f.garment} alt="" />
              <div className="fit-info">
                <b>{f.name}{f.sizes ? ` · ${pickLabel(f.pick ?? 'custom')}` : ''}</b>
                <span className="muted small">{fitSummary(fs)}</span>
                {fs.note && <span className="muted small">{fs.note}</span>}
              </div>
              <div className="fit-row-btns">
                {(() => { const it = closet.find((c) => c.id === f.itemId); const on = !!it && wearing.includes(it.id); return it && (
                  <button className={`chip ${on ? 'on' : ''}`} onClick={() => (on ? setWearing(wearing.filter((x) => x !== it.id)) : wearItem(it))}>{on ? '입는 중 ✓' : '👕 입혀 보기'}</button>
                ); })()}
                <button className="chip" onClick={() => { if (window.confirm(`'${f.name}' 피팅 사진을 지울까요?`)) setFits(fits.filter((x) => x.id !== f.id)); }}>지우기</button>
              </div>
            </div>
            {sizeChips(f)}
            <div className="ai-thumbs">
              {fs.photos.map((ph, i) => (
                <button key={i} className="ai-thumb" onClick={() => setFitView([f.id, i])}><img src={ph.ai} alt={ph.name} /><span>{ph.name}</span></button>
              ))}
            </div>
          </div>
        );
      })}
      <label className="ghost small file-btn">📥 피팅 결과 파일 더 넣기{fitFileInput}</label>
    </section>
  ) : (
    <section className="fit-card fit-empty">
      <span className="muted small">📐 정밀 피팅 결과 파일(fitme-fit.zip)을 받았다면 여기서 넣어 주세요. 이 기기에만 저장돼요.</span>
      <label className="ghost small file-btn">📥 넣기{fitFileInput}</label>
    </section>
  );
  const measureCard = bodyMeasure && (
    <section className="fit-card measure-card">
      <div className="fit-head">
        <b>📏 내 몸 치수 (정밀 측정)</b>
        <span className="muted small">3D 몸 모델을 가상 줄자(둘레 1cm 간격)·자(길이)·각도기(어깨 기울기·팔 각도)로 구간별로 잰 값이에요. 사이즈 추천에 이 값을 써요.</span>
      </div>
      <div className="measure-grid">
        {bodyMeasure.values.map((v) => <div key={v.key}><span>{v.label}</span><b>{v.cm.toFixed(1)}cm</b></div>)}
        {bodyMeasure.angles.map((a) => <div key={a.label}><span>{a.label}</span><b>{Math.round(a.deg)}°</b></div>)}
      </div>
      {bodyMeasure.sheet && <button className="ghost small" onClick={() => setMeasureView(true)}>측정 그림 보기</button>}
    </section>
  );
  const measureViewer = measureView && bodyMeasure?.sheet && (
    <div className="ai-viewer" onClick={() => setMeasureView(false)}>
      <div className="ai-viewer-in" onClick={(e) => e.stopPropagation()}>
        <img src={bodyMeasure.sheet} alt="몸 치수 측정 그림" />
        <div className="row-btns">
          <a className="chip" href={bodyMeasure.sheet} download="fitme-measure.jpg">그림 저장</a>
          <button className="chip" onClick={() => setMeasureView(false)}>닫기</button>
        </div>
      </div>
    </div>
  );
  const wornFit = wornTops.length === 1 ? fits.find((f) => f.itemId === wornTops[0].id) : undefined;
  autoAiRef.current = () => {
    if (!realAvatar || wornTops.length !== 1 || aiBusy || wornFit) return;
    if (aiWear && aiWear.key === wearKey) return;
    const k = wornTops[0].id;
    if (autoTried.current.has(k)) return;
    autoTried.current.add(k);
    void runAiWear(true);
  };
  /** 옷 입히기 (같은 자리 옷은 바꿔 입기, 원피스는 상의·하의 자리를 모두 차지) */
  const wearItem = (it: ClothItem) => {
    const k = wearKind(it.category);
    if (!k) { alert('신발·액세서리는 아직 입힐 수 없어요.'); return; }
    const keep = wearing.filter((id) => {
      const o = closet.find((c) => c.id === id);
      const ok = o && wearKind(o.category);
      if (!ok) return false;
      if (k === 'dress' || ok === 'dress') return false;
      return ok !== k;
    });
    setWearing([...keep, it.id]);
    setStageIdx(0); setStagePhoto(true);
    setTab('avatar');
    setView('front'); setTimeout(() => viewRef.current?.('front'), 50);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };
  // 무대용 실사 사진: 정밀 피팅(사이즈별) > AI 실사
  const stagePhotos: { name: string; ai: string }[] = wornFit ? fitSet(wornFit).photos : aiPhotos;
  const stageOn = stagePhoto && stagePhotos.length > 0 && wornTops.length > 0;
  const stageCur = stagePhotos.length ? stagePhotos[((stageIdx % stagePhotos.length) + stagePhotos.length) % stagePhotos.length] : null;
  /** 정면·옆·뒤 버튼 → 그 방향 사진 */
  const stageFor = (k: AvatarView) => {
    const want = k === 'back' ? /뒤/ : k === 'side' ? /오른쪽|옆/ : /앞|정면/;
    const i = stagePhotos.findIndex((ph) => want.test(ph.name));
    if (i >= 0) setStageIdx(i);
  };
  const wearPanel = realAvatar && showSplat && wornTops.length > 0 && (
    <section className="wear-panel card-like">
      {wornItems.filter((c) => !['shoes', 'acc'].includes(c.category)).map((c) => {
        const fi = fitInfo(c.category, c.size, profile);
        return (
          <div key={c.id} className="wear-row">
            <div className="wear-size">
              <img className="chip-face" src={c.image} alt="" />
              <b>{c.name}</b>
              {CLOTH_SIZES.map((z) => (
                <button key={z} className={(c.size ?? fi.size) === z ? 'chip on' : 'chip'} onClick={() => setItemSize(c.id, z)}>{z}{z === fi.recommended ? '★' : ''}</button>
              ))}
            </div>
            <div className={`fit-note ${fi.tone}`}>{fi.size} · {fi.label}</div>
          </div>
        );
      })}
      {wornFit && (
        <div className="ai-photos">
          <b>📐 정밀 피팅 사진 · {pickLabel(wornFit.pick ?? 'custom')} (내 체형에 입힌 모습)</b>
          <div className="ai-thumbs">
            {fitSet(wornFit).photos.map((ph, i) => (
              <button key={i} className="ai-thumb" onClick={() => setFitView([wornFit.id, i])}><img src={ph.ai} alt={ph.name} /><span>{ph.name}</span></button>
            ))}
          </div>
        </div>
      )}
      {aiPhotos.length > 0 && (
        <div className="ai-photos">
          <b>✨ AI 실사 사진</b>
          <div className="ai-thumbs">
            {aiPhotos.map((ph, i) => (
              <button key={i} className="ai-thumb" onClick={() => setAiPhoto(i)}><img src={ph.ai} alt={ph.name} /><span>{ph.name}</span></button>
            ))}
          </div>
        </div>
      )}
      {aiWear && aiWear.key === wearKey ? (
        <div className="row-btns">
          {aiPhotos.length > 0 && <button className="chip on" onClick={() => setAiPhoto(0)}>✨ 실사 사진 크게 보기</button>}
          <button className="chip" disabled={!!aiBusy} onClick={() => runAiWear()}>{aiBusy ?? '다시 만들기'}</button>
        </div>
      ) : (
        <button className="primary ai-wear-btn" disabled={!!aiBusy || wornTops.length !== 1} onClick={() => runAiWear()}>
          {aiBusy ?? (wornTops.length === 1 ? (aiErr ? '✨ 실사로 다시 입히기 (무료 AI · 1~3분)' : '✨ 내 아바타에 실사로 입히기 (무료 AI · 1~3분)') : 'AI 입히기는 상의 한 벌씩 돼요')}
        </button>
      )}
      {aiErr && <p className="muted small">⚠️ {aiErr} · 무료 AI 서버가 바쁠 때가 많아요. 잠시 뒤 위 버튼으로 다시 해 보세요.</p>}
      <div className="ai-me">
        {photos.body.front ? <img src={photos.body.front} alt="" /> : <span className="ai-me-empty">👤</span>}
        <div>
          <b>{photos.body.front ? '내 사진에도 한 장 더 입혀요' : '내 실제 사진에도 입혀 보기 (선택)'}</b>
          <span className="muted small">머리부터 무릎 아래까지 정면 사진이면 돼요. 사진은 이 기기에만 저장돼요.</span>
          <label className="chip ai-me-btn">{photos.body.front ? '다른 사진으로' : '📷 전신 사진 올리기'}<input type="file" accept="image/*" hidden onChange={(e) => { void pickMyPhoto(e.target.files?.[0]); e.target.value = ''; }} /></label>
        </div>
      </div>
      <p className="muted small">사이즈를 바꾸면 길이·품이 바로 바뀌어요. 실사 입히기는 학습된 AI(FASHN, Hugging Face 무료 서버)가 원래 입던 옷 자리를 가리고 내 체형대로 옷을 실제 사진처럼 새로 그려요. 사이즈가 크면 옷 전체가 고르게 넉넉해지고 밑단이 길어지며, 작으면 밑단이 짧아져요. 3D 돌려 보기는 계산한 옷 모양이에요.</p>
    </section>
  );

  return (
    <div className="app">
      <header className="top">
        <strong>FitMe</strong>
        <span className="muted small">{profile.heightCm}cm · {profile.weightKg}kg · <span className="ver">v{__BUILD__}</span></span>
      </header>

      <main>
        {tab === 'avatar' && (
          <div className="avatar-page">
            <div className="stage">
              <Avatar3D profile={profile} photos={photos} style={style} viewRef={viewRef} splatHead={showSplat && !realAvatar ? splatHead : null}
                bodySplat={showSplat && !realAvatar ? bodySplat : null} bodyScan={bodyScan} realAvatar={showSplat ? realAvatar : null} realOverride={aiPly}
                wearing={wearing.map((id) => closet.find((c) => c.id === id)).filter((c): c is ClothItem => !!c)} />
              {stageOn && stageCur && (
                <div className="stage-photo"
                  onPointerDown={(e) => { swipeX.current = e.clientX; }}
                  onPointerUp={(e) => {
                    const x0 = swipeX.current; swipeX.current = null;
                    if (x0 === null) return;
                    const dx = e.clientX - x0;
                    // 옆으로 밀면 몸을 돌리듯 다음 방향 사진, 그냥 누르면 크게 보기
                    if (Math.abs(dx) > 30) setStageIdx((i) => i + (dx < 0 ? 1 : -1));
                    else if (wornFit) setFitView([wornFit.id, stagePhotos.indexOf(stageCur)]);
                    else setAiPhoto(stagePhotos.indexOf(stageCur));
                  }}>
                  <img src={stageCur.ai} alt={stageCur.name} draggable={false} />
                  <span className="stage-photo-tag">📷 실사 · {stageCur.name}{wornFit?.pick && wornFit.pick !== 'custom' ? ` · ${wornFit.pick}` : ''} · 옆으로 밀면 돌아가요</span>
                </div>
              )}
              <div className="view-btns">
                {([['front', '정면'], ['side', '옆'], ['back', '뒤'], ['face', '얼굴']] as const).filter(([k]) => !(stageOn && k === 'face')).map(([k, l]) => (
                  <button key={k} className={view === k ? 'on' : ''} onClick={() => { setView(k); viewRef.current?.(k); if (stageOn) stageFor(k); }}>{l}</button>
                ))}
              </div>
              <div className="stage-top">
                {!splatHead && !realAvatar && faceDone && !training && (
                  <button className="chip-status toggle" onClick={() => makeReal()}>
                    {photos.face.front && <img className="chip-face" src={photos.face.front} alt="" />}
                    얼굴 3D 아직 없음 · 눌러서 만들기
                  </button>
                )}
                {splatHead && !realAvatar && realVer < REAL_VER && faceDone && photos.scan && !training && (
                  <button className="chip-status toggle" onClick={() => trainFaceInApp()}>
                    {photos.face.front && <img className="chip-face" src={photos.face.front} alt="" />}
                    ✨ 얼굴 3D 선명하게 다시 만들기
                  </button>
                )}
                {wearing.map((id) => closet.find((c) => c.id === id)).filter(Boolean).map((c) => (
                  <button key={c!.id} className="chip-status toggle wear-chip" onClick={() => setWearing(wearing.filter((x) => x !== c!.id))}>
                    <img className="chip-face" src={c!.image} alt="" /> {c!.name} 벗기 ✕
                  </button>
                ))}
                {training && !training.done && !training.error && <span className="chip-status">내 얼굴 3D 만드는 중 · 점점 선명해져요</span>}
                {wornTops.length > 0 && stagePhotos.length > 0 && (
                  <button className={`chip-status toggle ${stageOn ? 'on' : ''}`} onClick={() => setStagePhoto(!stagePhoto)}>
                    {stageOn ? '📷 실사 사진' : '🧊 3D 미리보기'}
                  </button>
                )}
                {realAvatar && showSplat && wornTops.length > 0 && !aiPly && !stageOn && (
                  <span className="chip-status">⚡ 빠른 미리보기 (실사 아님){aiBusy ? ' · 실사 AI 만드는 중' : ''}</span>
                )}
                {(splatHead || bodySplat || realAvatar) && (
                  <button className={`chip-status toggle ${showSplat ? 'on' : ''}`} onClick={() => setShowSplat(!showSplat)}>
                    {showSplat ? (realAvatar ? '360° 실사' : '실사') : '기본'}
                  </button>
                )}
              </div>
            </div>

            {wearPanel}
            {aiViewer}
            {fitCard}
            {fitViewer}
            {measureCard}
            {measureViewer}
            {real360Card}

            {stepsDone < 3 && !realAvatar ? (
              <section className="checklist">
                <div className="checklist-head">
                  <b>내 아바타 만들기</b>
                  <span className="muted small">{stepsDone}/3</span>
                </div>
                <div className={`check ${faceDone ? 'done' : 'now'}`}>
                  <span className="dot">{faceDone ? '✓' : '1'}</span>
                  <div><b>얼굴 스캔</b><span className="muted small">셀카 영상 찍기 또는 찍어 둔 영상 올리기</span></div>
                  <button className={faceDone ? 'ghost small' : 'primary small'} onClick={() => setScanning(true)}>{faceDone ? '다시' : '시작'}</button>
                </div>
                <div className={`check ${bodyDone ? 'done' : faceDone ? 'now' : ''}`}>
                  <span className="dot">{bodyDone ? '✓' : '2'}</span>
                  <div><b>전신 스캔</b><span className="muted small">한 바퀴 찍기 또는 찍어 둔 영상 올리기</span></div>
                  <div className="row-btns tight">
                    <button className={bodyDone ? 'ghost small' : 'primary small'} disabled={!faceDone} onClick={() => setBodyScanning(true)}>{bodyDone ? '다시' : '찍기'}</button>
                    <button className="ghost small" disabled={!faceDone} onClick={() => bodyFileRef.current?.click()}>🎞️ 영상 올리기</button>
                  </div>
                </div>
                <div className={`check ${realDone ? 'done' : faceDone && bodyDone ? 'now' : ''}`}>
                  <span className="dot">{realDone ? '✓' : '3'}</span>
                  <div><b>실사로 만들기</b><span className="muted small">{gpuOnline ? '무료 GPU로 학습 · 약 5~10분' : '휴대폰에서 학습 · 20~40분'}</span></div>
                  <button className="primary small" disabled={!faceDone} onClick={() => makeReal()}>시작</button>
                </div>
                {gpuRow}
              </section>
            ) : (
              <>
                <p className="muted small center">드래그해서 돌려보기 · 두 손가락으로 확대</p>
                {!gpuOnline && <section className="checklist">{gpuRow}</section>}
              </>
            )}

            <details className="fold">
              <summary>내 치수</summary>
              {metricsCard ?? <p className="muted small">얼굴 스캔을 하면 얼굴 크기를 실측해요.</p>}
            </details>
            <details className="fold">
              <summary>꾸미기 (피부톤 · 속옷)</summary>
              <div className="field">
                <span>피부톤 {style.skinToneAuto && <em className="badge">사진에서 추출</em>}</span>
                <div className="swatches">
                  {SKIN_PRESETS.map((c) => (
                    <button key={c} className={style.skinTone === c ? 'sw on' : 'sw'} style={{ background: c }}
                      onClick={() => setStyle({ ...style, skinTone: c, skinToneAuto: false })} />
                  ))}
                  <input type="color" value={style.skinTone} onChange={(e) => setStyle({ ...style, skinTone: e.target.value, skinToneAuto: false })} />
                  {photos.face.front && !style.skinToneAuto && (
                    <button className="ghost small" onClick={() => setStyle({ ...style, skinToneAuto: true })}>자동</button>
                  )}
                </div>
              </div>
              <div className="field">
                <span>속옷 색상</span>
                <div className="swatches">
                  {UNDERWEAR_PRESETS.map((c) => (
                    <button key={c} className={style.underwearColor === c ? 'sw on' : 'sw'} style={{ background: c }} onClick={() => setStyle({ ...style, underwearColor: c })} />
                  ))}
                </div>
              </div>
            </details>
          </div>
        )}

        {(tab === 'closet' || tab === 'looks') && (
          <Closet mode={tab === 'looks' ? 'looks' : 'clothes'} items={closet} onChange={setCloset} looks={looks} onLooksChange={setLooks}
            myPhoto={myPhoto ?? defaultMyPhoto} onMyPhoto={setMyPhoto} tryCfg={tryCfg}
            facePhoto={photos.face.front ?? null} profile={profile}
            bodyScan={bodyScan}
            onDressedDataset={(zip, label) => runInApp(`${label} 입은 실사 3D`, async () => zip, 4000, (ply) => applyBodyPly(ply, `${label} 입은 실사 3D`))}
            onShowLooks={() => setTab('looks')}
            onWear={wearItem}
            onOpenSettings={() => { setTab('me'); setTimeout(() => document.getElementById('tryon-settings')?.scrollIntoView({ behavior: 'smooth' }), 100); }} />
        )}

        {tab === 'me' && (
          <div className="me-page">
            <h2>신체 정보</h2>
            <ProfileForm value={profile} onChange={setProfile} headEstimateCm={metrics ? metrics.headCircEstMm / 10 : undefined} />

            <h2>내 아바타 파일</h2>
            <div className="more more-body server-box">
              <p className="muted small">얼굴·전신 스캔과 실사 3D를 한 파일로 저장하거나, 받은 파일(fitme-avatar.zip · 360° 실사 fitme-real360.zip)을 불러와 그대로 적용해요. 파일은 이 휴대폰에서만 열려요. 휴대폰·브라우저(홈 화면 앱 포함)마다 저장 공간이 따로라 각각 한 번씩 넣어야 해요.</p>
              <div className="row-btns">
                {avatarFileBtn}
                <button className="ghost" onClick={saveAvatarFile}>📤 내 아바타 파일로 저장</button>
              </div>
            </div>

            <h2 id="tryon-settings">입어보기 설정</h2>
            <div className="more more-body server-box">
              <p className="muted small">
                쇼핑몰 옷 사진을 내 전신 사진에 사진처럼 입혀요. 설정 없이 Hugging Face 무료 공개 AI 서버(IDM-VTON · Leffa · Kolors · CatVTON)를 써요.
                내 전신 사진과 옷 사진이 그 서버로 보내져요. 무료라 하루 사용 횟수에 제한이 있어요.
              </p>
              <label className="field"><span>Hugging Face 토큰 <span className="muted small">(선택 · 무료 계정이면 더 많이 쓸 수 있어요)</span></span>
                <input type="password" placeholder="hf_..." value={tryCfg.hfToken ?? ''} onChange={(e) => setTryCfg({ ...tryCfg, hfToken: e.target.value.trim() })} /></label>
              <p className="muted small">huggingface.co 가입 → Settings → Access Tokens → Read 토큰 만들기 → 여기에 붙여넣기. 토큰은 이 휴대폰에만 저장돼요.</p>
              <p className="muted small" style={{ marginTop: 12 }}>내 GPU 서버(Colab)를 켜 두면 그쪽을 먼저 써요 (선택):</p>
                  <p className="muted small">무료 공개 모델(FASHN VTON v1.5)을 내 서버에서 실행해요. 사진은 내 서버로만 가고 처리 후 바로 삭제돼요.</p>
            </div>


            <details className="fold advanced">
              <summary>고급 설정</summary>
              <h2>얼굴</h2>
              {faceSection}
              <h2>전신 사진 <span className="muted small">선택</span></h2>
              <PhotoSlots mode="body" slots={BODY_SLOTS} values={photos.body} onChange={setBody} />
              <p className="muted small">
                앱 안 학습이 안 되는 휴대폰이면: <a href={BRUSH_APK_URL} target="_blank" rel="noreferrer">Brush 앱(APK)</a> 설치 →
                아래에서 학습 데이터 내보내기 → Brush 에서 학습·Export → 실사 파일 불러오기
              </p>
            <h2>전신 <span className="muted small">마네킹 대신 실제 몸</span></h2>
            <div className="more more-body server-box">
              <p className="muted small">
                몸에 붙는 옷을 입고 팔을 살짝 벌린 채 서 있으면, 도와주는 사람이 휴대폰으로 주위를 한 바퀴 돌며 찍어요.
                혼자라면 휴대폰을 세워두고 제자리에서 천천히 돌아도 돼요.
              </p>
              <button className="primary" onClick={() => setBodyScanning(true)}>🧍 {bodyScan ? '전신 다시 스캔' : '전신 스캔'}</button>
              <button className="ghost" onClick={() => bodyFileRef.current?.click()}>🎞️ 찍어 둔 전신 영상 올리기</button>
              {bodyScan && <button className="primary train-btn" onClick={() => trainBodyInApp()}>✨ 앱에서 바로 전신 실사 만들기</button>}
              <div className="row-btns">
                <button className="ghost" disabled={!bodyScan} onClick={async () => {
                  setProcessing('전신 학습 데이터 만드는 중…');
                  try { saveBytes(await buildBodyDataset(bodyScan!), 'fitme-body-dataset.zip', 'application/zip'); } finally { setProcessing(null); }
                }}>전신 학습 데이터 내보내기 (.zip)</button>
                <label className="ghost file-btn">
                  전신 실사 파일 불러오기 (.ply)
                  <input type="file" accept=".ply" hidden disabled={!bodyScan} onChange={async (e) => {
                    const f = e.target.files?.[0];
                    if (!f || !bodyScan) return;
                    try {
                      const r = cropBodyPly(await f.arrayBuffer(), bodyCropMeta(bodyScan, !!splatHead));
                      if (!r.kept) throw new Error('사람 영역에 해당하는 점이 없어요. 이 앱에서 내보낸 전신 데이터로 학습한 파일인지 확인해 주세요.');
                      setBodySplat(r.bytes);
                      setShowSplat(true);
                      setBodyMsg(`✓ 전신 실사 적용 (${r.kept.toLocaleString()} / ${r.total.toLocaleString()} 점)${splatHead ? ' · 얼굴 실사와 합침' : ''}`);
                      setTab('avatar');
                    } catch (err) { setBodyMsg('✕ ' + (err as Error).message); }
                    e.target.value = '';
                  }} />
                </label>
              </div>
              {bodyMsg && <p className="muted small">{bodyMsg}</p>}
            </div>

            <h2>실사 머리 <span className="muted small">내 GPU 서버</span></h2>
            <div className="more more-body server-box">
              <p className="muted small">
                서버를 연결하면 영상 스캔으로 사진처럼 실제와 똑같은 머리(3D 가우시안)를 만들어요.
                서버 설치 방법은 저장소의 <code>server/README.md</code> 를 참고하세요.
              </p>
              <label className="field">
                <span>서버 주소</span>
                <input type="text" inputMode="url" placeholder="https://..." value={server.url}
                  onChange={(e) => setServer({ ...server, url: e.target.value.trim() })} />
              </label>
              <label className="field">
                <span>접근 키</span>
                <input type="text" placeholder="서버의 ACCESS_KEY" value={server.key}
                  onChange={(e) => setServer({ ...server, key: e.target.value.trim() })} />
              </label>
              <label className="field row consent">
                <input type="checkbox" checked={server.consent} onChange={(e) => setServer({ ...server, consent: e.target.checked })} />
                <span>스캔한 얼굴 사진을 위 서버로 보내는 데 동의해요. (학습이 끝나면 서버에서 사진은 삭제돼요)</span>
              </label>
              <div className="row-btns">
                <button className="ghost" disabled={!server.url} onClick={async () => {
                  setServerMsg('확인 중…');
                  try { setServerMsg('✓ ' + (await checkServer(server))); } catch (e) { setServerMsg('✕ ' + (e as Error).message); }
                }}>연결 확인</button>
                {serverReady && photos.scan && (
                  <button className="ghost" onClick={() => { trainFaceInApp(); }}>지금 스캔으로 실사 만들기</button>
                )}
              </div>
              {serverMsg && <p className="muted small">{serverMsg}</p>}
            </div>
            <h2>얼굴 실사 <span className="muted small">앱에서 바로 학습</span></h2>
            <div className="more more-body server-box">
              <button className="primary train-btn" disabled={!photos.scan || !photos.frontLandmarks} onClick={() => trainFaceInApp()}>✨ 앱에서 바로 얼굴 실사 만들기</button>
              <p className="muted small">안 되는 휴대폰이면 아래 '내보내기'로 Brush 앱에서 학습하세요.</p>
              <p className="muted small">
                영상 스캔 데이터를 내보내 <b>Brush</b>(안드로이드·PC 에서 돌아가는 무료 3D 가우시안 학습기)로 학습한 뒤,
                결과 .ply 를 불러오면 실사 머리로 붙여요. 카메라 위치가 들어 있어 위치가 자동으로 맞아요.
              </p>
              <div className="row-btns">
                <button className="ghost" disabled={!photos.scan || !photos.frontLandmarks} onClick={async () => {
                  setProcessing('학습 데이터 만드는 중…');
                  try {
                    const zip = await buildDataset(photos.scan!, photos.frontLandmarks!, photos.face.front!);
                    const a = document.createElement('a');
                    a.href = URL.createObjectURL(new Blob([zip as BlobPart], { type: 'application/zip' }));
                    a.download = 'fitme-head-dataset.zip';
                    a.click();
                    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
                  } finally { setProcessing(null); }
                }}>얼굴 학습 데이터 내보내기 (.zip)</button>
                <label className="ghost file-btn">
                  얼굴 실사 파일 불러오기 (.ply)
                  <input type="file" accept=".ply" hidden disabled={!photos.frontLandmarks} onChange={async (e) => {
                    const f = e.target.files?.[0];
                    if (!f || !photos.frontLandmarks) return;
                    try {
                      const r = cropSplatPly(await f.arrayBuffer(), datasetMeta(photos.frontLandmarks));
                      if (!r.kept) throw new Error('머리 영역에 해당하는 점이 없어요. 이 앱에서 내보낸 데이터로 학습한 파일인지 확인해 주세요.');
                      setSplatHead(r.bytes);
                      setRealVer(REAL_VER);
                      dbSet('realVer', REAL_VER);
                      setShowSplat(true);
                      setServerMsg(`✓ 실사 머리 적용 (${r.kept.toLocaleString()} / ${r.total.toLocaleString()} 점)`);
                      setTab('avatar');
                    } catch (err) {
                      setServerMsg('✕ ' + (err as Error).message);
                    }
                    e.target.value = '';
                  }} />
                </label>
              </div>
              {!photos.scan && <p className="muted small">먼저 위에서 '영상으로 얼굴 스캔'을 해 주세요.</p>}
              {serverReady && photos.scan && photos.scan.frames.length < 15 && (
                <p className="muted small">지금 스캔은 각도가 적어요({photos.scan.frames.length}개). 서버 연결 후 다시 스캔하면 더 많은 각도로 찍혀 더 선명해져요.</p>
              )}
            </div>
            </details>
            <p className="muted small privacy">사진과 정보는 이 기기 안에만 저장돼요. 입어보기·서버를 쓸 때만, 설정한 곳으로 전송돼요.</p>
          </div>
        )}
      </main>

      {overlays}
      <nav className="tabbar four">
        {([['avatar', '아바타', '🧍'], ['closet', '옷장', '👕'], ['looks', '룩', '✨'], ['me', '설정', '⚙︎']] as const).map(([k, l, i]) => (
          <button key={k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>
            <span className="ic">{i}</span>{l}
          </button>
        ))}
      </nav>
    </div>
  );
}
