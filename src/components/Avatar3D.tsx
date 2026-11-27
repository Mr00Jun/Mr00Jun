import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { buildAvatar, type AvatarParts } from '../avatar/buildAvatar';
import { buildHead, type HeadResult } from '../avatar/buildHead';
import { composeHeadTexture } from '../lib/image';
import type { AvatarStyle, Photos, Profile } from '../lib/types';

interface Props {
  profile: Profile;
  photos: Photos;
  style: AvatarStyle;
  autoRotate?: boolean;
  /** 호출하면 카메라를 얼굴로 확대 */
  onHeadFocus?: React.MutableRefObject<(() => void) | null>;
}

/** three.js 씬: 아바타를 마우스/터치로 돌려볼 수 있음 */
function focusHead(ctx: { camera: THREE.PerspectiveCamera; controls: OrbitControls }, y: number) {
  ctx.controls.target.set(0, y, 0);
  ctx.camera.position.set(0.12, y + 0.02, 0.75);
}

export default function Avatar3D({ profile, photos, style, autoRotate, onHeadFocus }: Props) {
  const mountRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<{
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    avatar?: AvatarParts;
    realHead?: HeadResult;
  } | null>(null);
  const [avatarVersion, setAvatarVersion] = useState(0);

  // 씬 초기화 (1회)
  useEffect(() => {
    const mount = mountRef.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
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

    sceneRef.current = { scene, camera, controls };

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
    ctx.controls.target.set(0, H * 0.55, 0);
    ctx.camera.position.set(0, H * 0.62, H * 2.5);
    setAvatarVersion((v) => v + 1);
  }, [profile.heightCm, profile.weightKg, profile.bodyType, profile.gender]); // eslint-disable-line react-hooks/exhaustive-deps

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
        const head = await buildHead({ landmarks: lm, frontPhoto: photos.face.front, baseTexture: base, headWidth: a.headAnchor.width });
        if (cancelled) { head.dispose(); return; }
        removeRealHead();
        head.group.position.set(0, a.headAnchor.chinY, 0.004);
        a.group.add(head.group);
        ctx.realHead = head;
        a.head.visible = false;
        if (onHeadFocus) onHeadFocus.current = () => focusHead(ctx, a.headAnchor.chinY + head.height * 0.5);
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
  }, [photos.face, photos.frontLandmarks, style.skinTone, style.underwearColor, avatarVersion]); // eslint-disable-line react-hooks/exhaustive-deps

  return <div ref={mountRef} className="avatar-canvas" />;
}
