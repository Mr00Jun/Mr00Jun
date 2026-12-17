"""MediaPipe 얼굴·몸 랜드마크를 여러 장에서 찾아 3D 위치로 (삼각측량, 틀린 장은 RANSAC 으로 제외)."""
import json
from pathlib import Path

import numpy as np

MP_DIR = Path(__file__).resolve().parents[2] / 'public' / 'mediapipe'
# 얼굴 메시 번호: 코끝, 턱끝, 눈꼬리(바깥/안쪽), 입꼬리, 이마, 볼
FACE_IDS = {'f_nose': 1, 'f_chin': 152, 'f_leo': 263, 'f_lei': 362, 'f_reo': 33, 'f_rei': 133, 'f_ml': 291, 'f_mr': 61,
            'f_fore': 10, 'f_lc': 454, 'f_rc': 234}


def _tri(views):
    A = []
    for P, (x, y) in views:
        A.append(x * P[2] - P[0])
        A.append(y * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.array(A))
    X = Vt[-1]
    return X[:3] / X[3]


def triangulate(root, model_dir, out_json, log=print):
    """→ {이름: {'X': [x,y,z], 'n': 맞은 장수, 'of': 찾은 장수}, '_obs': {이름: [사진이름...]}}"""
    if Path(out_json).exists():
        return json.load(open(out_json))
    import pycolmap
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    root = Path(root)
    rec = pycolmap.Reconstruction(str(model_dir))
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(MP_DIR / 'pose_landmarker_full.task')), min_pose_detection_confidence=0.3))
    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(MP_DIR / 'face_landmarker.task')), min_face_detection_confidence=0.3))
    obs = {}
    for iid in sorted(rec.reg_image_ids()):
        im = rec.images[iid]
        img = mp.Image.create_from_file(str(root / 'images' / im.name))
        W, H = img.width, img.height
        r = pose.detect(img)
        if r.pose_landmarks:
            for k, l in enumerate(r.pose_landmarks[0]):
                if l.visibility > 0.8 and 0.01 < l.x < 0.99 and 0.01 < l.y < 0.99:
                    obs.setdefault(f'p{k}', []).append((iid, (l.x * W, l.y * H)))
        r = face.detect(img)
        if r.face_landmarks:
            L = r.face_landmarks[0]
            for nm, k in FACE_IDS.items():
                obs.setdefault(nm, []).append((iid, (L[k].x * W, L[k].y * H)))
    rng = np.random.default_rng(0)
    out = {}
    for nm, lst in obs.items():
        if len(lst) < 3:
            continue
        V = []
        for iid, xy in lst:
            im = rec.images[iid]
            cam = rec.cameras[im.camera_id]
            V.append((im.cam_from_world().matrix(), cam.cam_from_img(np.array(xy, np.float64)), xy, cam))
        thr = 0.012 * max(V[0][3].width, V[0][3].height)
        best = (0, None)
        for _ in range(300):
            i, j = rng.choice(len(V), 2, replace=False)
            X = _tri([(V[i][0], V[i][1]), (V[j][0], V[j][1])])
            inl = []
            for k, (M, n, xy, cam) in enumerate(V):
                pc = M @ np.append(X, 1)
                if pc[2] <= 0:
                    continue
                if np.linalg.norm(np.asarray(cam.img_from_cam(pc)) - np.asarray(xy)) < thr:
                    inl.append(k)
            if len(inl) > best[0]:
                best = (len(inl), inl)
        if best[0] < 3:
            continue
        X = _tri([(V[k][0], V[k][1]) for k in best[1]])
        out[nm] = dict(X=X.tolist(), n=best[0], of=len(V))
    json.dump(out, open(out_json, 'w'))
    log('  랜드마크: ' + ', '.join(f'{k} {v["n"]}/{v["of"]}' for k, v in out.items() if k in ('f_chin', 'f_leo', 'p11', 'p12', 'p27', 'p28')))
    return out
