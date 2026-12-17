"""데이터셋 zip 읽기 (transforms.json + RGBA 사진 + points.ply) — numpy/PIL 만 사용."""
import io
import json
import zipfile

import numpy as np
from PIL import Image


def read_transforms(zpath):
    return json.loads(zipfile.ZipFile(zpath).read('transforms.json'))


def cam_up(zpath):
    """영상 한 바퀴 동안의 카메라 '위' 방향 평균 = 세상의 위쪽 (한 바퀴를 돌면 기울어짐이 상쇄됨)"""
    tj = read_transforms(zpath)
    u = np.mean([np.array(f['transform_matrix'])[:3, 1] for f in tj['frames']], 0)
    return u / np.linalg.norm(u)


def load_points(z, tj):
    txt = z.read(tj.get('ply_file_path', 'points.ply')).decode()
    body = txt[txt.index('end_header') + len('end_header'):].strip().split('\n')
    rows = [l.split()[:6] for l in body if l.strip()]
    if not rows:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    arr = np.array([[float(v) for v in r] for r in rows], np.float32)
    return arr[:, :3], arr[:, 3:6] / 255.0


def load_dataset(zpath, max_side):
    """→ (cams, points, colors). cam: rgb, a(알파=사람), W, H, fx, fy, cx, cy, R, t(world→cam, OpenCV), pos(카메라 위치)"""
    z = zipfile.ZipFile(zpath)
    tj = json.loads(z.read('transforms.json'))
    cams = []
    for fr in tj['frames']:
        im = Image.open(io.BytesIO(z.read(fr['file_path']))).convert('RGBA')
        W0, H0 = im.size
        s = min(1.0, max_side / max(W0, H0))
        W, H = max(1, round(W0 * s)), max(1, round(H0 * s))
        if s < 1:
            im = im.resize((W, H), Image.LANCZOS)
        a = np.asarray(im, np.float32) / 255.0
        sx, sy = W / fr.get('w', W0), H / fr.get('h', H0)
        m = np.array(fr['transform_matrix'], np.float64)
        m[:3, 1:3] *= -1  # OpenGL -> OpenCV
        w2c = np.linalg.inv(m)
        cams.append(dict(rgb=a[..., :3].copy(), a=a[..., 3].copy(), W=W, H=H, name=fr['file_path'],
                         fx=fr['fl_x'] * sx, fy=fr['fl_y'] * sy, cx=fr['cx'] * sx, cy=fr['cy'] * sy,
                         R=w2c[:3, :3].astype(np.float32), t=w2c[:3, 3].astype(np.float32), pos=m[:3, 3]))
    pts, rgb = load_points(z, tj)
    return cams, pts, rgb
