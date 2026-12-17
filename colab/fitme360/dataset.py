"""COLMAP 결과 + 마스크 → 학습용 zip (transforms.json + 사람만 남긴 RGBA PNG + 초기 점)."""
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _undistort_maps(cam):
    p = cam.params
    W0, H0 = cam.width, cam.height
    name = cam.model.name
    if name == 'SIMPLE_RADIAL':
        f, cx, cy, k1 = p; K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]]); D = np.array([k1, 0, 0, 0])
    elif name == 'RADIAL':
        f, cx, cy, k1, k2 = p; K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]]); D = np.array([k1, k2, 0, 0])
    elif name == 'OPENCV':
        fx, fy, cx, cy, k1, k2, p1, p2 = p; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]); D = np.array([k1, k2, p1, p2])
    elif name == 'SIMPLE_PINHOLE':
        f, cx, cy = p; K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]]); D = np.zeros(4)
    else:
        fx, fy, cx, cy = p[:4]; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]); D = np.zeros(4)
    m1, m2 = cv2.initUndistortRectifyMap(K, D, None, K, (W0, H0), cv2.CV_32FC1)
    return K, m1, m2


def build(root, model_dir, out_zip, max_side=1280, pad=0.04, xf=None, prefix='', log=print):
    """xf = {'s','R','t'} 가 있으면 좌표를 X' = s R X + t 로 옮겨서 저장 (얼굴 영상을 전신 좌표계로)."""
    import pycolmap
    root = Path(root)
    rec = pycolmap.Reconstruction(str(model_dir))
    cam = next(iter(rec.cameras.values()))
    K, m1, m2 = _undistort_maps(cam)
    W0, H0 = cam.width, cam.height
    XS, XR, XT = 1.0, np.eye(3), np.zeros(3)
    if xf:
        XS, XR, XT = xf['s'], np.array(xf['R']), np.array(xf['t'])
    masks = {}

    def mask_of(name):
        if name not in masks:
            masks[name] = np.asarray(Image.open(root / 'masks' / (name[:-4] + '.png')), np.float32) / 255
        return masks[name]

    frames = []
    z = zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_STORED)
    for iid in sorted(rec.reg_image_ids(), key=lambda i: rec.images[i].name):
        im = rec.images[iid]
        rgb = cv2.imread(str(root / 'images' / im.name))[:, :, ::-1]
        m = mask_of(im.name)
        rgb_u = cv2.remap(rgb, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        m_u = cv2.remap(m, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ys, xs = np.where(m_u > 0.3)
        if len(xs) < 500:
            continue
        pp = pad * max(xs.max() - xs.min(), ys.max() - ys.min())
        x0 = int(max(0, xs.min() - pp)); x1 = int(min(W0, xs.max() + pp))
        y0 = int(max(0, ys.min() - pp)); y1 = int(min(H0, ys.max() + pp))
        crop = rgb_u[y0:y1, x0:x1]
        a = m_u[y0:y1, x0:x1]
        s = min(1.0, max_side / max(crop.shape[:2]))
        w, h = max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))
        # 사람 가장자리 색을 투명 영역으로 번지게 (축소할 때 검은 테두리 방지)
        blur = cv2.GaussianBlur(crop.astype(np.float32) * a[..., None], (0, 0), 6)
        wb = cv2.GaussianBlur(a, (0, 0), 6)[..., None]
        crop = np.where(a[..., None] > 0.05, crop, blur / np.maximum(wb, 1e-3)).clip(0, 255)
        pil = Image.fromarray(np.dstack([crop, a * 255]).astype(np.uint8), 'RGBA')
        if s < 1:
            pil = pil.resize((w, h), Image.LANCZOS)
        buf = io.BytesIO()
        pil.save(buf, 'PNG', compress_level=3)
        fn = 'images/' + prefix + im.name[:-4] + '.png'
        z.writestr(fn, buf.getvalue())
        Rcw = im.cam_from_world().rotation.matrix()
        tcw = im.cam_from_world().translation
        c2w = np.eye(4)
        c2w[:3, :3] = XR @ Rcw.T
        c2w[:3, 3] = XS * (XR @ (-Rcw.T @ tcw)) + XT
        c2w[:3, 1:3] *= -1  # OpenCV -> OpenGL
        frames.append(dict(file_path=fn, transform_matrix=c2w.tolist(), w=w, h=h, src=im.name,
                           fl_x=K[0, 0] * s, fl_y=K[1, 1] * s, cx=(K[0, 2] - x0) * s, cy=(K[1, 2] - y0) * s))
    # 초기 점: 대부분의 사진에서 사람 마스크 안에 들어오는 3D 점만
    pts = []
    for pid, pt in rec.points3D.items():
        tot = inside = 0
        for el in pt.track.elements:
            im = rec.images[el.image_id]
            xy = im.points2D[el.point2D_idx].xy
            m = mask_of(im.name)
            xi, yi = int(round(xy[0])), int(round(xy[1]))
            if 0 <= xi < m.shape[1] and 0 <= yi < m.shape[0]:
                tot += 1
                inside += m[yi, xi] > 0.5
        if tot >= 2 and inside / tot >= 0.6:
            pts.append((XS * (XR @ pt.xyz) + XT, pt.color))
    lines = ['%f %f %f %d %d %d' % (*x, *c) for x, c in pts]
    ply = ('ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n'
           'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n' % len(lines)) + '\n'.join(lines) + '\n'
    z.writestr('points.ply', ply)
    z.writestr('transforms.json', json.dumps(dict(frames=frames, ply_file_path='points.ply')))
    z.close()
    log(f'  학습 데이터: 사진 {len(frames)}장, 시작 점 {len(pts)}개')
    return out_zip


def join(out_zip, specs):
    """specs = [(zip경로, 빼고싶은_프레임_번호_집합), ...] → 하나의 zip"""
    out = zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_STORED)
    frames, pts = [], []
    for path, skip in specs:
        z = zipfile.ZipFile(path)
        tj = json.loads(z.read('transforms.json'))
        for i, fr in enumerate(tj['frames']):
            if i in skip:
                continue
            out.writestr(fr['file_path'], z.read(fr['file_path']))
            frames.append(fr)
        txt = z.read(tj.get('ply_file_path', 'points.ply')).decode()
        pts += [l for l in txt[txt.index('end_header') + 10:].strip().split('\n') if l.strip()]
    ply = ('ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n'
           'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n' % len(pts)) + '\n'.join(pts) + '\n'
    out.writestr('points.ply', ply)
    out.writestr('transforms.json', json.dumps(dict(frames=frames, ply_file_path='points.ply')))
    out.close()
    return out_zip
