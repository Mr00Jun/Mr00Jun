import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { buildAvatar, type AvatarParts } from '../avatar/buildAvatar';
import { buildHead, type HeadResult } from '../avatar/buildHead';
import { composeHeadTexture } from '../lib/image';
import { SPLAT_ORIGIN } from '../lib/splatJob';
import { computeFaceMetrics } from '../lib/faceMetrics';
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
export default function Avatar3D({ profile, photos, style, autoRotate, viewRef, splatHead }: Props) {
  const mountRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<Ctx | null>(null);
  const [avatarVersion, setAvatarVersion] = useState(0);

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
    mount.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(30, 1, 0.05, 50);
    camera.position.set(0, 1.1, 4.2);

    scene.add(new THREE.HemisphereLight('#ffffff', '#5a5060', 1.4));
    const key = new THREE.DirectionalLight('#fff4ea', 2.2);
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
    const avatar = buildAvatar(profile, style.skinTone, style.underwearColor);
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
  }, [profile.heightCm, profile.weightKg, profile.bodyType, profile.gender, JSON.stringify(profile.measure ?? {})]);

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
      if (ctx.realHead) {
        a.group.remove(ctx.realHead.group);
        ctx.realHead.dispose();
        ctx.realHead = undefined;
      }
    };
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
            const m = new SplatMesh({ fileBytes: splatHead.slice(0), fileType: SplatFileType.PLY });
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

  return <div ref={mountRef} className="avatar-canvas" />;
}
