"""영상 → 사진 프레임 (흔들린 프레임은 버리고 구간마다 가장 선명한 한 장)."""
import glob
import os
import shutil
import subprocess

import numpy as np
from PIL import Image


def _sharpness(path):
    a = np.asarray(Image.open(path).convert('L').resize((270, 480)), np.float32)
    lap = a[1:-1, 1:-1] * 4 - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
    return float(lap.var())


def extract(video, out_dir, target, tmp_dir, max_side=1920, log=print):
    """영상의 모든 실제 프레임을 뽑은 뒤 target 장 정도로 고름. 이미 있으면 건너뜀."""
    if os.path.isdir(out_dir) and len(glob.glob(out_dir + '/*.jpg')) > 0:
        return sorted(glob.glob(out_dir + '/*.jpg'))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir)
    # -fps_mode passthrough: 휴대폰 영상의 가변 프레임레이트를 그대로 (복제 프레임 없음). 회전 정보는 자동 적용.
    vf = f"scale=w='min({max_side},iw)':h='min({max_side},ih)':force_original_aspect_ratio=decrease"
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', video, '-fps_mode', 'passthrough', '-vf', vf, '-q:v', '2',
                    os.path.join(tmp_dir, '%05d.jpg')], check=True)
    fs = sorted(glob.glob(tmp_dir + '/*.jpg'))
    if len(fs) < 20:
        raise RuntimeError(f'{video}: 프레임이 너무 적어요 ({len(fs)}장). 10초 이상 천천히 한 바퀴 돌며 찍어 주세요.')
    win = max(1, round(len(fs) / target))
    sc = [_sharpness(f) for f in fs]
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    for i in range(0, len(fs), win):
        j = max(range(i, min(i + win, len(fs))), key=lambda k: sc[k])
        shutil.copy(fs[j], os.path.join(out_dir, f'{n:04d}.jpg'))
        n += 1
    shutil.rmtree(tmp_dir, ignore_errors=True)
    log(f'  {os.path.basename(video)}: {len(fs)} 프레임 → {n}장 사용')
    return sorted(glob.glob(out_dir + '/*.jpg'))
