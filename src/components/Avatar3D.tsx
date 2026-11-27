import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { buildAvatar, type AvatarParts } from '../avatar/buildAvatar';
import { composeHeadTexture } from '../lib/image';
import type { AvatarStyle, Photos, Profile } from '../lib/types';

interface Props {
  profile: Profile;
  photos: Photos;
  style: AvatarStyle;
  autoRotate?: boolean;
}

/** three.js 씬: 아바타를 마우스/터치로 돌려볼 수 있음 */
export default function Avatar3D({ profile, photos, style, autoRotate }: Props) {
  const mountRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<{
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    avatar?: AvatarParts;
  } | null>(null);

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
  }, [profile.heightCm, profile.weightKg, profile.bodyType, profile.gender]); // eslint-disable-line react-hooks/exhaustive-deps

  // 색상 / 얼굴 텍스처 갱신
  useEffect(() => {
    const a = sceneRef.current?.avatar;
    if (!a) return;
    a.skinMaterial.color.set(style.skinTone);
    a.underwearMaterial.color.set(style.underwearColor);
    let cancelled = false;
    const hasFace = photos.face.front || photos.face.side || photos.face.back;
    if (!hasFace) {
      a.headMaterial.map = null;
      a.headMaterial.color.set(style.skinTone);
      a.headMaterial.needsUpdate = true;
      return;
    }
    composeHeadTexture(photos.face, style.skinTone).then((canvas) => {
      if (cancelled) return;
      const tex = new THREE.CanvasTexture(canvas);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = 4;
      a.headMaterial.map?.dispose();
      a.headMaterial.map = tex;
      a.headMaterial.color.set('#ffffff');
      a.headMaterial.needsUpdate = true;
    });
    return () => { cancelled = true; };
  }, [photos.face, style.skinTone, style.underwearColor, profile.heightCm, profile.weightKg, profile.bodyType, profile.gender]);

  return <div ref={mountRef} className="avatar-canvas" />;
}
