"""영상 2개(얼굴 한 바퀴 + 전신 한 바퀴) → 360° 실사 아바타 파일.

    python -m fitme360.run --face 얼굴.mp4 --body 전신.mp4 --height 174 --out fitme-real360.zip

단계마다 결과를 work 폴더에 남겨서, 중간에 끊겨도 다시 실행하면 이어서 함.
"""
import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from . import align, dataset, export, frames, landmarks, masks, preview, sfm, splat
from .dsio import read_transforms

PRESETS = {
    # 사진 장수, 따로 학습 횟수/해상도, 합쳐서 다듬기 횟수/해상도
    'gpu': dict(face_n=180, body_n=130, iters=7000, side=1080, ft_iters=3000, ft_side=960, starts=5),
    'cpu': dict(face_n=180, body_n=130, iters=3000, side=640, ft_iters=1200, ft_side=640, starts=5),
    'quick': dict(face_n=70, body_n=60, iters=400, side=400, ft_iters=150, ft_side=400, starts=2),
}

T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:6.0f}s] {msg}', flush=True)


GPU = {'on': False}  # GPU 학습이 한 번 실패하면 이후는 CPU 로


def _train(C, zpath, out, kind, init_ply=None, densify=True, lr_scale=1.0, seed=0):
    """kind: 'solo' (따로 학습) | 'ft' (합쳐서 다듬기)"""
    if os.path.exists(out):
        return out
    tmp = out.replace('.ply', '.tmp.ply')
    key = ('iters', 'side') if kind == 'solo' else ('ft_iters', 'ft_side')
    if GPU['on']:
        try:
            from .gs_gpu import train
            train(zpath, tmp, C[key[0]], C[key[1]], init_ply=init_ply, densify=densify, lr_scale=lr_scale, seed=seed, log=log)
            os.replace(tmp, out)
            return out
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            log(f'  GPU 학습이 안 돼서 CPU 로 이어서 해요 (느려요): {e}')
            GPU['on'] = False
            C = PRESETS['cpu']
    from .gs_cpu import main as cpu_main
    argv = [zpath, tmp, str(C[key[0]]), str(C[key[1]]), '--seed', str(seed), '--lr_scale', str(lr_scale)]
    if init_ply:
        argv += ['--init_ply', init_ply]
    if densify:
        argv += ['--coarse_until', '0.25']
    else:
        argv += ['--densify_until', '0']
    cpu_main(argv, log=lambda m: log(m) if (' densify' not in m) else None)
    os.replace(tmp, out)
    return out


def _frames_sfm(root, video, n, label):
    """1/9 영상 → 사진, 2/9 카메라 위치. 한 바퀴 중 일부(빠르게 돈 뒤통수 쪽 등)가 안 이어지면
    사진을 두 배로 촘촘하게 다시 뽑아서 재시도."""
    ok = root / 'sfm_ok'
    for attempt in range(3):
        log(f'1/9 영상 → 사진 ({label})')
        frames.extract(video, str(root / 'images'), n, str(root.parent / 'tmp_frames'), log=log)
        log(f'2/9 모든 프레임의 카메라 위치 계산 ({label})')
        try:
            m = sfm.run(root, log=log)
        except RuntimeError:
            if attempt == 2:
                raise
            log('  카메라 위치를 못 맞춤 → 사진을 두 배로 촘촘하게 다시')
            shutil.rmtree(root)
            n *= 2
            continue
        cov = sfm.coverage(root)
        if ok.exists() or cov is None or cov[0] >= 0.9 * cov[1] or attempt == 2:
            if cov and cov[0] < 0.9 * cov[1] and not ok.exists():
                log(f'  ⚠️ {label} 영상 일부({cov[1] - cov[0]}장)는 위치를 못 맞췄어요. 그 방향은 덜 선명할 수 있어요 '
                    '(다음엔 그 부분을 더 천천히 찍어 주세요)')
            ok.write_text('1')
            return m
        log(f'  {cov[1] - cov[0]}장이 안 이어짐 → 사진을 두 배로 촘촘하게 다시')
        shutil.rmtree(root)
        n *= 2


def _eyes_visible(body_zip, eyes):
    """전신 영상에서 눈이 화면 안에 들어온 프레임 번호 (고개를 돌리고 있을 수 있어 합칠 때 제외)"""
    tj = read_transforms(body_zip)
    out = set()
    for i, fr in enumerate(tj['frames']):
        m = np.array(fr['transform_matrix']); m[:3, 1:3] *= -1
        w2c = np.linalg.inv(m)
        pc = w2c[:3, :3] @ eyes + w2c[:3, 3]
        if pc[2] <= 0:
            continue
        u = fr['fl_x'] * pc[0] / pc[2] + fr['cx']; v = fr['fl_y'] * pc[1] / pc[2] + fr['cy']
        if 0 <= u < fr['w'] and 0 <= v < fr['h']:
            out.add(i)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--face', required=True, help='얼굴(머리) 주위를 한 바퀴 돌며 찍은 영상')
    ap.add_argument('--body', required=True, help='전신 주위를 한 바퀴 돌며 찍은 영상')
    ap.add_argument('--height', type=float, required=True, help='키 (cm)')
    ap.add_argument('--work', default='work360')
    ap.add_argument('--out', default='fitme-real360.zip')
    ap.add_argument('--mode', default='auto', choices=['auto', 'gpu', 'cpu', 'quick'])
    a = ap.parse_args(argv)
    gpu = False
    if a.mode in ('auto', 'gpu'):
        try:
            import torch
            gpu = torch.cuda.is_available()
        except ImportError:
            gpu = False
        if a.mode == 'gpu' and not gpu:
            sys.exit('GPU 가 없어요 (Colab: 런타임 → 런타임 유형 변경 → T4 GPU)')
    mode = 'gpu' if gpu else ('quick' if a.mode == 'quick' else 'cpu')
    C = PRESETS[mode]
    GPU['on'] = gpu
    W = Path(a.work)
    W.mkdir(parents=True, exist_ok=True)
    hm = a.height / 100.0
    log(f'모드: {mode} ({"GPU" if gpu else "CPU"})')

    mf = _frames_sfm(W / 'face', a.face, C['face_n'], '얼굴')
    mb = _frames_sfm(W / 'body', a.body, C['body_n'], '전신')
    log('3/9 사람 영역 분리')
    masks.make(str(W / 'face/images'), str(W / 'face/masks'), log=log)
    masks.make(str(W / 'body/images'), str(W / 'body/masks'), log=log)
    log('4/9 학습 데이터 만들기')
    fz, bz = str(W / 'face_ds.zip'), str(W / 'body_ds.zip')
    if not os.path.exists(fz):
        dataset.build(W / 'face', mf, fz + '.tmp', log=log); os.replace(fz + '.tmp', fz)
    if not os.path.exists(bz):
        dataset.build(W / 'body', mb, bz + '.tmp', prefix='b_', log=log); os.replace(bz + '.tmp', bz)
    lmf = landmarks.triangulate(W / 'face', mf, str(W / 'lm_face.json'), log=log)
    lmb = landmarks.triangulate(W / 'body', mb, str(W / 'lm_body.json'), log=log)

    log('5/9 3D 학습 (얼굴)')
    fp = _train(C, fz, str(W / 'face.ply'), 'solo', seed=0)
    log('5/9 3D 학습 (전신)')
    bp = _train(C, bz, str(W / 'body.ply'), 'solo', seed=1)
    fh, bh = str(W / 'face_h.ply'), str(W / 'body_h.ply')
    if not os.path.exists(fh):
        splat.hull_prune(fp, fz, fh, log=log)
    if not os.path.exists(bh):
        splat.hull_prune(bp, bz, bh, log=log)

    log('6/9 얼굴과 몸 맞추기')
    xfp = W / 'xf.json'
    if xfp.exists():
        xf = json.loads(xfp.read_text())
    else:
        init = align.init_xf(fz, bz, lmf, lmb, hm)
        xf = align.refine(fh, bh, fz, bz, init, lmb, starts=C['starts'], log=log)
        xfp.write_text(json.dumps(xf))

    log('7/9 합치기 + 두 영상으로 함께 다듬기')
    M, geo = splat.merge(fh, bh, xf, bz, lmf)
    merged = str(W / 'merged.ply')
    if not os.path.exists(merged):
        splat.write_ply(M, merged)
    jz = str(W / 'joint.zip')
    if not os.path.exists(jz):
        fiz = str(W / 'face_in_body.zip')
        dataset.build(W / 'face', mf, fiz, xf=xf, prefix='f_', log=log)
        skip = _eyes_visible(bz, geo['eyes'])
        log(f'  전신 영상에서 얼굴이 보이는 {len(skip)}장은 제외 (고개 방향이 다를 수 있음)')
        dataset.join(jz, [(bz, skip), (fiz, set())])
    jp = _train(C, jz, str(W / 'joint.ply'), 'ft', init_ply=merged, densify=False, lr_scale=0.3, seed=3)
    jh = str(W / 'joint_h.ply')
    if not os.path.exists(jh):
        splat.hull_prune(jp, jz, jh, max_out=0.12, log=log)

    log('8/9 앱 좌표로 변환 (미터·정면)')
    out, meta = splat.to_real(splat.load_ply(jh), geo, hm)
    real = str(W / 'real.ply')
    splat.write_ply(out, real)
    (W / 'real.json').write_text(json.dumps(meta))
    log(f'  점 {meta["n"]:,}개, 눈높이 {meta["headY"]}m')

    log('9/9 아바타 파일 + 미리보기')
    export.avatar_zip(real, meta, a.out)
    pv = str(Path(a.out).with_suffix('.jpg'))
    try:
        preview.render(real, pv, meta['headY'], GPU['on'])
    except Exception as e:  # noqa: BLE001
        if not GPU['on']:
            raise
        log(f'  GPU 미리보기 실패 → CPU 로 ({e})')
        preview.render(real, pv, meta['headY'], False)
    log(f'완료: {a.out} ({os.path.getsize(a.out) / 1e6:.1f}MB), 미리보기 {pv}')
    return a.out, pv


if __name__ == '__main__':
    main()
