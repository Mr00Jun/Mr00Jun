import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { buildAvatar, type AvatarParts } from '../avatar/buildAvatar';
import { blendAnny, loadAnny, loadAnnyFaceLandmarks, phenotypeOf, type AnnyData } from '../avatar/annyBody';
import { buildAnnyAvatar } from '../avatar/annyAvatar';
import { personalizeHead, type EyeInfo } from '../avatar/annyHead';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { sampleHairColor } from '../lib/image';
import { buildHead, type HeadResult } from '../avatar/buildHead';
import { composeHeadTexture } from '../lib/image';
import { SPLAT_ORIGIN, datasetMeta } from '../lib/splatJob';
import { fillBackOfHead } from '../lib/splatImport';
import { loadWornGarment } from '../lib/garmentWear';
import { dressRealAvatar, type RealJoints } from '../lib/realWear';
import type { ClothItem } from '../lib/types';
import { computeFaceMetrics } from '../lib/faceMetrics';
import type { BodyScanData } from '../lib/bodyScan';
import type { AvatarStyle, Photos, Profile } from '../lib/types';

interface Props {
  profile: Profile;
  photos: Photos;
  style: AvatarStyle;
  autoRotate?: boolean;
  /** 부모가 viewRef.current('front' | 'side' | 'back' | 'face') 로 시점 전환 */
  viewRef?: React.MutableRefObject<((v: AvatarView) => void) | null>;
  /** 실사 머리 (서버에서 만든 3D 가우시안 .ply) */
  splatHead?: ArrayBuffer | null;
  /** 전신 실사 (.ply, 몸 데이터셋 좌표) + 전신 스캔 정보. 있으면 마네킹 대신 표시 */
  bodySplat?: ArrayBuffer | null;
  bodyScan?: BodyScanData | null;
  /** 입은 옷 (옷장에서 고른 것) */
  wearing?: ClothItem[];
  /** 360° 실사 아바타 (영상 전체로 만든 실제 모습, 미터·y 위·발밑 원점·정면 +z). 있으면 마네킹 대신 그대로 표시 */
  realAvatar?: RealAvatar | null;
  /** AI로 입힌 실사 아바타 (있으면 이걸 그대로 표시) */
  realOverride?: ArrayBuffer | null;
}

export interface RealAvatar {
  ply: ArrayBuffer; heightM: number; headY: number; createdAt: number;
  /** 어깨·팔꿈치·손목·골반 위치 (앱 좌표). 있으면 옷 소매를 팔에 정확히 맞춤 */
  joints?: RealJoints;
  /** 점마다 부위: 0 몸 · 1 오른팔 · 2 왼팔 · 3 머리 · 4/5 오른/왼 소매 */
  labels?: Uint8Array;
}

export type AvatarView = 'front' | 'side' | 'back' | 'face';

interface Ctx {
  renderer: THREE.WebGLRenderer;
  spark?: THREE.Object3D;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  avatar?: AvatarParts;
  realHead?: HeadResult;
  headY: number;
  H: number;
  placed?: boolean;
  anim?: { p0: THREE.Vector3; p1: THREE.Vector3; t0: THREE.Vector3; t1: THREE.Vector3; start: number };
}

/** 카메라를 부드럽게 이동 */
function flyTo(ctx: Ctx, view: AvatarView) {
  const { H, headY } = ctx;
  const d = H * 2.5;
  const target = view === 'face' ? new THREE.Vector3(0, headY, 0) : new THREE.Vector3(0, H * 0.55, 0);
  const pos = {
    front: new THREE.Vector3(0, H * 0.62, d),
    side: new THREE.Vector3(d, H * 0.62, 0.001),
    back: new THREE.Vector3(0, H * 0.62, -d),
    face: new THREE.Vector3(0.1, headY + 0.02, 0.7),
  }[view];
  ctx.anim = { p0: ctx.camera.position.clone(), p1: pos, t0: ctx.controls.target.clone(), t1: target, start: performance.now() };
}

/** three.js 씬: 아바타를 마우스/터치로 돌려볼 수 있음 */
export default function Avatar3D({ profile, photos, style, autoRotate, viewRef, splatHead, bodySplat, bodyScan, wearing, realAvatar, realOverride }: Props) {
  const mountRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<Ctx | null>(null);
  const [avatarVersion, setAvatarVersion] = useState(0);
  const [anny, setAnny] = useState<AnnyData | null>(null);
  // 실제 사람 체형 모델 (약 4MB, 한 번만 받음). 못 받으면 기존 마네킹으로 표시
  useEffect(() => { loadAnny().then(setAnny).catch((e) => console.warn('인체 모델 로드 실패', e)); }, []);

  // 씬 초기화 (1회)
  useEffect(() => {
    const mount = mountRef.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    renderer.localClippingEnabled = true; // 실사 얼굴을 붙일 때 몸 모델의 머리 부분을 잘라내기 위해
    mount.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(30, 1, 0.05, 50);
    camera.position.set(0, 1.1, 4.2);

    // 스튜디오 조명: 부드러운 방 반사광(환경광) + 약한 키 라이트 → 피부가 고르게, 눈에 하이라이트
    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environmentIntensity = 0.55;
    pmrem.dispose();
    scene.add(new THREE.HemisphereLight('#ffffff', '#5a5060', 0.7));
    const key = new THREE.DirectionalLight('#fff4ea', 1.6);
    key.position.set(1.5, 3, 2.5);
    key.castShadow = true;
    key.shadow.bias = -0.0004;
    key.shadow.normalBias = 0.02;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.camera.left = -1.5; key.shadow.camera.right = 1.5;
    key.shadow.camera.top = 2.5; key.shadow.camera.bottom = -0.5;
    scene.add(key);
    const rim = new THREE.DirectionalLight('#c9d8ff', 1.0);
    rim.position.set(-2, 2, -2.5);
    scene.add(rim);

    const floor = new THREE.Mesh(new THREE.CircleGeometry(1.2, 64), new THREE.ShadowMaterial({ opacity: 0.28 }));
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    scene.add(floor);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.enablePan = false;
    controls.minDistance = 0.8;
    controls.maxDistance = 7;
    controls.target.set(0, 0.9, 0);

    const ctx: Ctx = { renderer, scene, camera, controls, H: 1.65, headY: 1.55 };
    sceneRef.current = ctx;
    controls.addEventListener('start', () => { ctx.anim = undefined; }); // 손으로 돌리면 애니메이션 중단

    const resize = () => {
      const w = mount.clientWidth, h = mount.clientHeight;
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    const ro = new ResizeObserver(resize);
    ro.observe(mount);
    resize();

    let raf = 0;
    const loop = () => {
      if (ctx.anim) {
        const a = ctx.anim;
        const t = Math.min(1, (performance.now() - a.start) / 650);
        const e = 1 - Math.pow(1 - t, 3);
        camera.position.lerpVectors(a.p0, a.p1, e);
        controls.target.lerpVectors(a.t0, a.t1, e);
        if (t >= 1) ctx.anim = undefined;
      }
      controls.update();
      renderer.render(scene, camera);
      raf = requestAnimationFrame(loop);
    };
    loop();

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      controls.dispose();
      renderer.dispose();
      mount.removeChild(renderer.domElement);
      sceneRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (sceneRef.current) {
      sceneRef.current.controls.autoRotate = !!autoRotate;
      sceneRef.current.controls.autoRotateSpeed = 1.5;
    }
  }, [autoRotate]);

  // 체형이 바뀌면 메시 재생성
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    if (ctx.avatar) {
      ctx.scene.remove(ctx.avatar.group);
      ctx.avatar.group.traverse((o) => {
        if (o instanceof THREE.Mesh) o.geometry.dispose();
      });
    }
    const avatar = anny
      ? buildAnnyAvatar(profile, style.skinTone, style.underwearColor, blendAnny(anny, phenotypeOf(profile), profile.heightCm / 100))
      : buildAvatar(profile, style.skinTone, style.underwearColor);
    ctx.scene.add(avatar.group);
    ctx.avatar = avatar;
    const H = profile.heightCm / 100;
    if (Math.abs(ctx.H - H) > 0.001 || !ctx.placed) {
      ctx.placed = true;
      ctx.controls.target.set(0, H * 0.55, 0);
      ctx.camera.position.set(0, H * 0.62, H * 2.5);
    }
    ctx.H = H;
    ctx.headY = H * 0.93;
    setAvatarVersion((v) => v + 1);
  }, [profile.heightCm, profile.weightKg, profile.bodyType, profile.gender, JSON.stringify(profile.measure ?? {}), anny]);

  // 옷 입히기 (서버 없이 바로)
  const wearKey = (wearing ?? []).map((w) => w.id).join(',');
  useEffect(() => {
    const a = sceneRef.current?.avatar;
    if (!a?.setGarments) return;
    let cancelled = false;
    const J = a.anny?.joints;
    if (!J) return;
    const body = { joints: J, H: profile.heightCm / 100, bmi: profile.weightKg / (profile.heightCm / 100) ** 2 };
    Promise.all((wearing ?? []).map((w) => loadWornGarment(w, body).catch((e) => { console.warn('옷 입히기 실패', e); return null; }))).then((gs) => {
      if (!cancelled) a.setGarments!(gs.filter((g): g is NonNullable<typeof g> => !!g));
    });
    return () => { cancelled = true; };
  }, [wearKey, avatarVersion]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!viewRef) return;
    viewRef.current = (v) => { if (sceneRef.current) flyTo(sceneRef.current, v); };
    return () => { viewRef.current = null; };
  }, [viewRef]); // eslint-disable-line react-hooks/exhaustive-deps

  // 색상 / 얼굴 갱신
  useEffect(() => {
    const ctx = sceneRef.current;
    const a = ctx?.avatar;
    if (!ctx || !a) return;
    a.skinMaterial.color.set(style.skinTone);
    a.underwearMaterial.color.set(style.underwearColor);
    let cancelled = false;
    const removeRealHead = () => {
      a.skinMaterial.clippingPlanes = [];
      if (ctx.realHead) {
        a.group.remove(ctx.realHead.group);
        ctx.realHead.dispose();
        ctx.realHead = undefined;
      }
    };
    // ---- 사람 체형 모델: 원래 머리를 내 얼굴로 (실사 스플랫 머리가 없을 때) ----
    const removeEyes = () => {
      const old = a.anny?.mesh.getObjectByName('eyes');
      if (old) {
        a.anny!.mesh.remove(old);
        old.traverse((o) => { if (o instanceof THREE.Mesh) { o.geometry.dispose(); (o.material as THREE.Material).dispose(); } });
      }
    };
    const resetAnny = () => {
      if (!a.anny) return;
      removeEyes();
      const attr = a.anny.mesh.geometry.attributes.position as THREE.BufferAttribute;
      (attr.array as Float32Array).set(a.anny.base);
      attr.needsUpdate = true;
      a.anny.mesh.geometry.computeVertexNormals();
      a.skinMaterial.map?.dispose();
      a.skinMaterial.map = null;
      a.skinMaterial.color.set(style.skinTone);
      a.skinMaterial.needsUpdate = true;
    };
    // 사진을 모형에 덧씌운 얼굴은 실제와 닮지 않아 혼란만 줌 → 실사(3단계)가 나오기 전엔 얼굴 없이 기본 머리
    if (a.anny && !splatHead) {
      removeRealHead();
      resetAnny();
      return;
    }
    if (a.anny && photos.frontLandmarks && photos.face.front && !splatHead) {
      removeRealHead();
      const lm = photos.frontLandmarks, front = photos.face.front;
      const metrics = computeFaceMetrics(lm, profile.gender);
      (async () => {
        const hairPoint: [number, number] = [lm[10 * 3], lm[10 * 3 + 1] - (lm[152 * 3 + 1] - lm[10 * 3 + 1]) * 0.2];
        const hairColor = (await sampleHairColor(front, hairPoint)) ?? '#2a211c';
        const faceLm = await loadAnnyFaceLandmarks();
        const r = await personalizeHead({
          faceLm,
          positions: a.anny!.base, index: a.anny!.index, uv: a.anny!.uv, joints: a.anny!.joints,
          landmarks: lm, mmPerUnit: metrics?.mmPerUnit ?? 0.35, frontPhoto: front, scan: photos.scan,
          skinTone: style.skinTone, hairColor,
        });
        if (cancelled) return;
        const attr = a.anny!.mesh.geometry.attributes.position as THREE.BufferAttribute;
        (attr.array as Float32Array).set(r.positions);
        attr.needsUpdate = true;
        a.anny!.mesh.geometry.computeVertexNormals();
        const tex = new THREE.CanvasTexture(r.texture);
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = 4;
        a.skinMaterial.map?.dispose();
        a.skinMaterial.map = tex;
        a.skinMaterial.color.set('#ffffff');
        if ('sheenColor' in a.skinMaterial) (a.skinMaterial as THREE.MeshPhysicalMaterial).sheenColor.set(r.skinTone).multiplyScalar(0.5);
        a.skinMaterial.needsUpdate = true;
        removeEyes();
        const eyes = new THREE.Group();
        eyes.name = 'eyes';
        for (const e of r.eyes) eyes.add(makeEye(e));
        a.anny!.mesh.add(eyes);
        const eyeY = (a.anny!.joints['l-eye'].y + a.anny!.joints['r-eye'].y) / 2;
        ctx.headY = eyeY - 0.03;
      })().catch((e) => console.warn('얼굴 입히기 실패', e));
      return () => { cancelled = true; };
    }
    resetAnny();

    const hasFace = photos.face.front || photos.face.side || photos.face.back;
    if (!hasFace) {
      removeRealHead();
      a.head.visible = true;
      a.headMaterial.map = null;
      a.headMaterial.color.set(style.skinTone);
      a.headMaterial.needsUpdate = true;
      return;
    }
    (async () => {
      const lm = photos.frontLandmarks;
      // 이마 꼭대기(10)에서 얼굴 길이의 20% 위 = 머리카락 위치
      const hairPoint: [number, number] | undefined = lm
        ? [lm[10 * 3], lm[10 * 3 + 1] - (lm[152 * 3 + 1] - lm[10 * 3 + 1]) * 0.2]
        : undefined;
      const base = await composeHeadTexture(photos.face, style.skinTone, hairPoint);
      if (cancelled) return;
      if (lm && photos.face.front) {
        // 실제 얼굴 형상 머리
        // 실사 머리: Spark 렌더러는 용량이 커서 필요할 때만 불러옴
        let splat: THREE.Object3D | undefined;
        if (splatHead) {
          try {
            const { SparkRenderer, SplatMesh, SplatFileType } = await import('@sparkjsdev/spark');
            if (!ctx.spark) { ctx.spark = new SparkRenderer({ renderer: ctx.renderer }); ctx.scene.add(ctx.spark); }
            // 영상에 안 찍힌 뒤통수를 머리카락 색으로 채움
            const m = new SplatMesh({ fileBytes: fillBackOfHead(splatHead.slice(0), datasetMeta(lm).chinY), fileType: SplatFileType.PLY });
            await m.initialized;
            splat = m;
          } catch (e) {
            console.warn('실사 머리 불러오기 실패', e);
          }
          if (cancelled) return;
        }
        // 실측 크기: 홍채 기준 mm 스케일, 줄자로 잰 머리둘레가 있으면 그 값에 맞춤
        const metrics = computeFaceMetrics(lm, profile.gender);
        const headCm = profile.measure?.head;
        const head = await buildHead({
          landmarks: lm, frontPhoto: photos.face.front, baseTexture: base, headWidth: a.headAnchor.width,
          metersPerUnit: metrics ? metrics.mmPerUnit / 1000 : undefined,
          sizeScale: metrics && headCm ? (headCm * 10) / metrics.headCircEstMm : undefined,
          scan: photos.scan, skinTone: style.skinTone, splat, splatOrigin: SPLAT_ORIGIN,
        });
        if (cancelled) { head.dispose(); return; }
        removeRealHead();
        // 정수리가 정확히 키 높이에 오도록 배치하고, 목 길이를 턱까지 맞춤
        const chinY = Math.max(a.neckBaseY + 0.03, a.height - head.height);
        head.group.position.set(0, chinY, 0.004);
        // 사람 체형 모델은 자체 머리가 있으므로 턱 위를 잘라내고 실사 얼굴 머리를 올림
        if (a.isAnny) a.skinMaterial.clippingPlanes = [new THREE.Plane(new THREE.Vector3(0, -1, 0), chinY + 0.006)];
        const neckLen = chinY - a.neckBaseY + 0.02;
        a.neck.scale.y = neckLen;
        a.neck.position.y = a.neckBaseY + neckLen / 2;
        a.group.add(head.group);
        ctx.realHead = head;
        a.head.visible = false;
        ctx.headY = chinY + head.height * 0.5;
        return;
      }
      removeRealHead();
      a.head.visible = true;
      const tex = new THREE.CanvasTexture(base);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = 4;
      a.headMaterial.map?.dispose();
      a.headMaterial.map = tex;
      a.headMaterial.color.set('#ffffff');
      a.headMaterial.needsUpdate = true;
    })();
    return () => { cancelled = true; };
  }, [photos.face, photos.frontLandmarks, photos.scan, splatHead, profile.measure?.head, style.skinTone, style.underwearColor, avatarVersion]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- 전신 실사: 마네킹을 숨기고 실제 몸(+고해상도 실사 머리)을 표시 ----
  useEffect(() => {
    const ctx = sceneRef.current;
    const a = ctx?.avatar;
    if (!ctx || !a || !bodySplat || !bodyScan) return;
    let cancelled = false;
    const group = new THREE.Group();
    (async () => {
      const { SparkRenderer, SplatMesh, SplatFileType } = await import('@sparkjsdev/spark');
      if (!ctx.spark) { ctx.spark = new SparkRenderer({ renderer: ctx.renderer }); ctx.scene.add(ctx.spark); }
      const mpu = bodyScan.metersPerUnit;
      const body = new SplatMesh({ fileBytes: bodySplat.slice(0), fileType: SplatFileType.PLY });
      await body.initialized;
      if (cancelled) return;
      // 데이터셋 좌표(y 아래, 발밑 원점) → 아바타(미터, y 위)
      body.quaternion.setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI);
      body.scale.setScalar(mpu);
      group.add(body);

      const lm = photos.frontLandmarks;
      const metrics = lm ? computeFaceMetrics(lm, profile.gender) : null;
      if (splatHead && lm && metrics) {
        // 얼굴 스캔(크롭 좌표) → 몸 좌표: 크기는 홍채 실측, 위치는 눈·코·입 대응점 평균으로
        const k = metrics.mmPerUnit / 1000 / mpu;
        const X = bodyScan.X;
        const pairs = (ca: number, cb: number, ba: number, bb: number): [number, number][] => {
          const cl = lm[ca * 3] < lm[cb * 3] ? [ca, cb] : [cb, ca];
          const bl = X[ba * 3] < X[bb * 3] ? [ba, bb] : [bb, ba];
          return [[cl[0], bl[0]], [cl[1], bl[1]]];
        };
        const corr: [number, number][] = [[1, 0], ...pairs(468, 473, 2, 5), ...pairs(61, 291, 9, 10)];
        const T = [0, 0, 0];
        for (const [c, b] of corr) for (let d = 0; d < 3; d++) T[d] += (X[b * 3 + d] - k * lm[c * 3 + d]) / corr.length;
        const O = SPLAT_ORIGIN;
        const origin = [bodyScan.center[0], bodyScan.floorY, bodyScan.center[1]];
        const pb = [0, 1, 2].map((d) => (k * O[d] + T[d] - origin[d]) * mpu);
        const head = new SplatMesh({ fileBytes: fillBackOfHead(splatHead.slice(0), datasetMeta(lm).chinY), fileType: SplatFileType.PLY });
        await head.initialized;
        if (cancelled) return;
        head.quaternion.copy(body.quaternion);
        head.scale.setScalar(metrics.mmPerUnit / 1000);
        head.position.set(pb[0], -pb[1], -pb[2]);
        group.add(head);
      }
      // 촬영 중 카메라가 기울어 있어도 몸이 똑바로 서도록: 발목 중점 → 어깨 중점 방향을 수직으로
      const X = bodyScan.X;
      const mid = (i: number, j: number) => [0, 1, 2].map((d) => (X[i * 3 + d] + X[j * 3 + d]) / 2);
      const sh = mid(11, 12), an = mid(27, 28);
      const upAv = new THREE.Vector3(sh[0] - an[0], -(sh[1] - an[1]), -(sh[2] - an[2])).normalize();
      group.quaternion.setFromUnitVectors(upAv, new THREE.Vector3(0, 1, 0));
      ctx.scene.add(group);
      a.group.visible = false;
      ctx.headY = ((bodyScan.floorY - (bodyScan.X[1])) * mpu) || a.height * 0.92;
    })().catch((e) => console.warn('전신 실사 표시 실패', e));
    return () => {
      cancelled = true;
      ctx.scene.remove(group);
      group.traverse((o) => (o as unknown as { dispose?: () => void }).dispose?.());
      a.group.visible = true;
    };
  }, [bodySplat, bodyScan, splatHead, photos.frontLandmarks, avatarVersion]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- 360° 실사 아바타: 앞·옆·뒤를 모두 찍은 영상으로 만든 실제 모습을 그대로 표시 ----
  const realWearKey = (wearing ?? []).filter((w) => ['top', 'outer', 'dress', 'set'].includes(w.category)).map((w) => `${w.id}:${w.size ?? ''}:${w.sub ?? ''}`).join(',');
  useEffect(() => {
    const ctx = sceneRef.current;
    const a = ctx?.avatar;
    if (!ctx || !a || !realAvatar) return;
    let cancelled = false;
    const group = new THREE.Group();
    (async () => {
      const { SparkRenderer, SplatMesh, SplatFileType } = await import('@sparkjsdev/spark');
      if (!ctx.spark) { ctx.spark = new SparkRenderer({ renderer: ctx.renderer }); ctx.scene.add(ctx.spark); }
      // 입은 옷(상의·아우터·원피스)이 있으면 아바타 표면을 옷 색·사이즈대로 바꿔서 표시
      const worn = (wearing ?? []).filter((w) => ['top', 'outer', 'dress', 'set'].includes(w.category));
      let bytes = realAvatar.ply;
      if (realOverride) bytes = realOverride.slice(0);
      else if (worn.length) {
        try { bytes = (await dressRealAvatar(realAvatar, worn, profile)).ply; } catch (e) { console.warn('실사 아바타 옷 입히기 실패', e); }
        if (cancelled) return;
      }
      const m = new SplatMesh({ fileBytes: bytes === realAvatar.ply ? bytes.slice(0) : bytes, fileType: SplatFileType.PLY });
      await m.initialized;
      if (cancelled) { m.dispose?.(); return; }
      group.add(m);
      ctx.scene.add(group);
      a.group.visible = false;
      ctx.headY = realAvatar.headY;
      ctx.H = realAvatar.heightM || ctx.H;
      // 실사 아바타는 화면 해상도 그대로(최대 3배) 그려 더 선명하게 (고해상도 폰에서 2배로 줄여 그리면 흐려 보임)
      ctx.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 3));
    })().catch((e) => console.warn('실사 아바타 표시 실패', e));
    return () => {
      cancelled = true;
      ctx.scene.remove(group);
      group.traverse((o) => (o as unknown as { dispose?: () => void }).dispose?.());
      a.group.visible = true;
      ctx.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    };
  }, [realAvatar, avatarVersion, realWearKey, profile.gender, realOverride]); // eslint-disable-line react-hooks/exhaustive-deps

  return <div ref={mountRef} className="avatar-canvas" />;
}

/** 실제 안구: 흰자 · 사진에서 가져온 홍채색 · 동공, 젖은 표면(클리어코트)으로 빛 반사 */
function makeEye(e: EyeInfo): THREE.Mesh {
  const geo = new THREE.SphereGeometry(e.radius, 48, 32);
  geo.rotateX(Math.PI / 2); // 극점을 +z(시선)로
  const iris = new THREE.Color(e.irisColor), sclera = new THREE.Color('#ece6df'), pupil = new THREE.Color('#0b0806');
  const limbus = iris.clone().multiplyScalar(0.45);
  const pos = geo.attributes.position, col = new Float32Array(pos.count * 3);
  const c = new THREE.Color();
  for (let i = 0; i < pos.count; i++) {
    const z = pos.getZ(i) / e.radius;
    const ang = Math.acos(Math.min(1, Math.max(-1, z))); // 시선에서 벌어진 각
    const ri = 0.5, rp = 0.19; // 홍채·동공 각 반지름 (rad)
    if (ang < rp) c.copy(pupil);
    else if (ang < ri) {
      const t = (ang - rp) / (ri - rp);
      c.copy(iris).lerp(limbus, Math.pow(t, 3)).multiplyScalar(0.8 + 0.4 * Math.sin(Math.atan2(pos.getY(i), pos.getX(i)) * 23) * 0.15 + 0.2 * (1 - t));
    } else c.copy(limbus).lerp(sclera, Math.min(1, (ang - ri) / 0.12));
    col.set([c.r, c.g, c.b], i * 3);
  }
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  const mat = new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.35, clearcoat: 1, clearcoatRoughness: 0.03 });
  const m = new THREE.Mesh(geo, mat);
  m.position.copy(e.center);
  m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), e.gaze);
  return m;
}
