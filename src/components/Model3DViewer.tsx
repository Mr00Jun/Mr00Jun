// 실사 3D 보기 (가우시안 .ply/.splat/.spz 또는 .glb) — 손가락으로 돌려 보기
import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { Model3D } from '../lib/photoTo3d';

export default function Model3DViewer({ model, autoRotate = true }: { model: Model3D; autoRotate?: boolean }) {
  const host = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = host.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(2, devicePixelRatio));
    const size = () => { renderer.setSize(el.clientWidth, el.clientHeight); camera.aspect = el.clientWidth / Math.max(1, el.clientHeight); camera.updateProjectionMatrix(); };
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 100);
    el.appendChild(renderer.domElement);
    size();
    scene.add(new THREE.HemisphereLight(0xffffff, 0x444444, 2.2));
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.autoRotate = autoRotate;
    controls.autoRotateSpeed = 2;
    let disposed = false;
    const fit = (box: THREE.Box3) => {
      const c = box.getCenter(new THREE.Vector3()), s = box.getSize(new THREE.Vector3());
      const d = Math.max(s.y, s.x) / (2 * Math.tan((camera.fov * Math.PI) / 360)) * 1.25;
      camera.position.set(c.x, c.y, c.z + d);
      controls.target.copy(c);
      controls.update();
    };
    (async () => {
      const ext = model.name.split('.').pop()?.toLowerCase();
      if (model.kind === 'mesh') {
        const { GLTFLoader } = await import('three/examples/jsm/loaders/GLTFLoader.js');
        const g = await new GLTFLoader().parseAsync(model.bytes.slice(0), '');
        if (disposed) return;
        scene.add(g.scene);
        fit(new THREE.Box3().setFromObject(g.scene));
      } else {
        const { SparkRenderer, SplatMesh, SplatFileType } = await import('@sparkjsdev/spark');
        const spark = new SparkRenderer({ renderer });
        scene.add(spark);
        const type = ext === 'splat' ? SplatFileType.SPLAT : ext === 'spz' ? SplatFileType.SPZ : ext === 'ksplat' ? SplatFileType.KSPLAT : SplatFileType.PLY;
        const m = new SplatMesh({ fileBytes: model.bytes.slice(0), fileType: type });
        scene.add(m);
        await m.initialized;
        if (disposed) return;
        const box = m.getBoundingBox ? m.getBoundingBox() : new THREE.Box3(new THREE.Vector3(-0.5, -1, -0.5), new THREE.Vector3(0.5, 1, 0.5));
        // 사람이 거꾸로 서 있으면(위아래 반대 좌표) 뒤집기
        if (box.max.y - box.min.y < box.max.z - box.min.z) m.rotation.x = -Math.PI / 2;
        m.updateMatrixWorld();
        fit(new THREE.Box3().copy(box).applyMatrix4(m.matrixWorld));
      }
    })().catch((e) => console.warn('[3d]', e));
    let raf = 0;
    const loop = () => { raf = requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); };
    loop();
    const ro = new ResizeObserver(size);
    ro.observe(el);
    return () => { disposed = true; cancelAnimationFrame(raf); ro.disconnect(); controls.dispose(); renderer.dispose(); el.innerHTML = ''; };
  }, [model, autoRotate]);
  return <div ref={host} className="model3d" />;
}
