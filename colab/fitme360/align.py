"""얼굴 영상 3D 와 전신 영상 3D 를 같은 좌표로 맞추기 (닮음 변환: 크기·회전·위치).

두 영상은 배경 특징으로는 이어지지 않음(얼굴 영상은 사람만 가까이 찍힘) → 사람 자체로 맞춤:
 1) 출발점: 키·몸 비율(눈꼬리 사이 ≈ 9.3cm, 어깨~발목 ≈ 키의 78%)로 크기, 두 영상의 '위' 방향과 얼굴/몸 정면으로 회전
 2) 미세 조정: 실루엣 일치 — 얼굴 3D 의 점은 전신 영상 사진의 사람 마스크 안에 들어가야 하고,
    전신 사진의 목·머리 부분은 얼굴 3D 가 채워야 하며, 몸의 몸통 점은 얼굴 영상 사진의 마스크 안에 있어야 함
 '위' 방향은 두 영상 모두 한 바퀴를 돌아 1~2° 이내로 정확하므로 고정 → 크기, 좌우 회전, 위치(5개)만 찾음
"""
import math

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

from .dsio import load_dataset, cam_up
from .splat import opaque_pts

EYE_CORNERS_M = 0.093  # 눈꼬리(바깥) 사이 평균 거리
SHOULDER_TO_ANKLE = 0.78  # 어깨 관절 ~ 발목 높이 / 키


def _flat(v, up):
    v = v - (v @ up) * up
    return v / np.linalg.norm(v)


def init_xf(face_zip, body_zip, lmf, lmb, height_m):
    upF, upB = cam_up(face_zip), cam_up(body_zip)
    lf = {k: np.array(v['X']) for k, v in lmf.items()}
    lb = {k: np.array(v['X']) for k, v in lmb.items()}
    need_f = ['f_leo', 'f_reo', 'f_chin']
    need_b = ['p11', 'p12', 'p23', 'p24', 'p27', 'p28']
    miss = [k for k in need_f if k not in lf] + [k for k in need_b if k not in lb]
    if miss:
        raise RuntimeError('랜드마크를 못 찾았어요: ' + ', '.join(miss) + ' — 얼굴 영상은 정면이, 전신 영상은 머리~발끝이 보이게 찍어 주세요.')
    eye = np.linalg.norm(lf['f_leo'] - lf['f_reo'])
    mF = EYE_CORNERS_M / eye
    sh = (lb['p11'] + lb['p12']) / 2
    an = (lb['p27'] + lb['p28']) / 2
    mB = SHOULDER_TO_ANKLE * height_m / abs((sh - an) @ upB)
    s = mF / mB
    fF = _flat(np.cross(lf['f_leo'] - lf['f_reo'], upF), upF)
    fB = _flat(np.cross((lb['p11'] - lb['p12']) + (lb['p23'] - lb['p24']), upB), upB)
    AF = np.stack([fF, upF, np.cross(fF, upF)], 1)
    AB = np.stack([fB, upB, np.cross(fB, upB)], 1)
    R = AB @ AF.T
    neckF = lf['f_chin'] - 0.6 * eye * upF
    sw = np.linalg.norm(lb['p11'] - lb['p12'])
    neckB = sh + 0.18 * sw * upB
    t = neckB - s * R @ neckF
    return dict(s=float(s), R=R.tolist(), t=t.tolist(), mF=float(mF), mB=float(mB))


def _cams_dt(zpath, max_side, step):
    cams = load_dataset(zpath, max_side)[0][::step]
    for c in cams:
        c['dt'] = distance_transform_edt(c['a'] < 0.5).astype(np.float32)
        c.pop('rgb')
    return cams


def _inside_cost(P, cams, clip):
    tot, cnt = 0.0, 0
    for c in cams:
        pc = P @ c['R'].T + c['t']
        z = pc[:, 2]; ok = z > 1e-3
        u = c['fx'] * pc[ok, 0] / z[ok] + c['cx']; v = c['fy'] * pc[ok, 1] / z[ok] + c['cy']
        inb = (u >= 0) & (u <= c['W'] - 1) & (v >= 0) & (v <= c['H'] - 1)
        if inb.sum() == 0:
            continue
        d = map_coordinates(c['dt'], [v[inb], u[inb]], order=1)
        tot += np.minimum(d, clip).sum() / max(c['W'], c['H'])
        cnt += inb.sum()
    return tot / max(cnt, 1)


def _coverage(P, cams, clip, res):
    tot, cnt = 0.0, 0
    for c in cams:
        if len(c['reg']) == 0:
            continue
        pc = P @ c['R'].T + c['t']
        z = pc[:, 2]; ok = z > 1e-3
        u = c['fx'] * pc[ok, 0] / z[ok] + c['cx']; v = c['fy'] * pc[ok, 1] / z[ok] + c['cy']
        inb = (u >= -5) & (u <= c['W'] + 4) & (v >= -5) & (v <= c['H'] + 4)
        if inb.sum() < 3:
            tot += clip * len(c['reg']); cnt += len(c['reg'])
            continue
        d, _ = cKDTree(np.stack([u[inb], v[inb]], 1)).query(c['reg'])
        tot += np.minimum(d, clip).sum(); cnt += len(c['reg'])
    return tot / max(cnt, 1) / res


def refine(face_ply, body_ply, face_zip, body_zip, init, lmb, starts=5, log=print):
    upF, upB = cam_up(face_zip), cam_up(body_zip)
    lb = {k: np.array(v['X']) for k, v in lmb.items()}
    sw = np.linalg.norm(lb['p11'] - lb['p12'])
    neckB = (lb['p11'] + lb['p12']) / 2 + 0.18 * sw * upB
    PF = opaque_pts(face_ply, k=5000)
    PB = opaque_pts(body_ply, seed=1, up=upB, hmax=neckB @ upB)
    res = 160
    CF = _cams_dt(face_zip, res, 3)
    CB = _cams_dt(body_zip, res, 2)
    rng = np.random.default_rng(0)
    for c in CB:  # 전신 사진에서 목 아래선 위쪽의 사람 픽셀 (얼굴 3D 가 채워야 할 곳)
        pc = c['R'] @ neckB + c['t']
        vline = c['fy'] * pc[1] / pc[2] + c['cy']
        ys, xs = np.where(c['a'] > 0.5)
        m = ys < vline
        reg = np.stack([xs[m], ys[m]], 1).astype(np.float64)
        c['reg'] = reg[rng.choice(len(reg), 400, replace=False)] if len(reg) > 400 else reg
    s0, R0, t0 = init['s'], np.array(init['R']), np.array(init['t'])
    ls0 = math.log(s0)

    def unpack(x):
        return math.exp(x[0]), Rot.from_rotvec(x[1] * upB).as_matrix() @ R0, np.asarray(x[2:5])

    def f(x, clip=30.0):
        s, R, t = unpack(x)
        Pf = (s * PF @ R.T) + t
        # 머리 윤곽은 앞뒤가 비슷해서 실루엣만으로는 180° 뒤집힌 답도 나옴 → 처음 추정한 정면(눈·어깨) 근처로 제한
        return (_inside_cost(Pf, CB, clip) + _coverage(Pf, CB, clip, res)
                + _inside_cost(((PB - t) @ R) / s, CF, clip) + 0.002 * ((x[0] - ls0) / 0.08) ** 2
                + 0.002 * (x[1] / 0.5) ** 2)

    YAW = 0.8  # ±46°
    lo = np.concatenate([[ls0 - 0.4], [-YAW], t0 - 1.5 * sw])
    hi = np.concatenate([[ls0 + 0.4], [YAW], t0 + 1.5 * sw])
    bounds = list(zip(lo, hi))
    x0 = np.concatenate([[ls0], [0.0], t0])
    xs = [x0] + [np.clip(x0 + np.concatenate([[rng.normal(0, 0.08)], [rng.normal(0, 0.3)], rng.normal(0, 0.1 * sw, 3)]),
                         lo + 1e-6, hi - 1e-6) for _ in range(starts - 1)]
    best = None
    for k, x in enumerate(xs):
        r = minimize(f, x, method='Powell', bounds=bounds, options=dict(maxiter=3000, xtol=1e-4, ftol=1e-6))
        r2 = minimize(lambda y: f(y, 10.0), r.x, method='Powell', bounds=bounds, options=dict(maxiter=3000, xtol=1e-5, ftol=1e-7))
        log(f'  맞추기 {k + 1}/{len(xs)}: 오차 {r2.fun:.4f}, 크기비 {math.exp(r2.x[0]):.3f}, 좌우회전 {math.degrees(r2.x[1]):.1f}°')
        if best is None or r2.fun < best.fun:
            best = r2
    s, R, t = unpack(best.x)
    return dict(s=float(s), R=R.tolist(), t=list(map(float, t)), cost=float(best.fun))
