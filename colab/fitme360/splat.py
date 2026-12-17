"""가우시안 .ply 다루기: 읽기/쓰기, 좌표 옮기기, 사람 바깥 정리, 얼굴+몸 합치기, 앱 좌표(미터·y 위·정면 +z)로 변환."""
import math

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation as Rot

from .dsio import load_dataset, cam_up

NAMES = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']


def sig(x):
    return 1 / (1 + np.exp(-x))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load_ply(path):
    data = open(path, 'rb').read()
    hdr = data[:data.index(b'end_header\n') + 11].decode()
    names = [l.split()[-1] for l in hdr.split('\n') if l.startswith('property')]
    n = int([l for l in hdr.split('\n') if l.startswith('element vertex')][0].split()[-1])
    A = np.frombuffer(data[len(hdr):], '<f4', count=n * len(names)).reshape(n, len(names)).astype(np.float64)
    c = {k: i for i, k in enumerate(names)}
    g = lambda ks: A[:, [c[k] for k in ks]].copy()  # noqa: E731
    return dict(P=g(['x', 'y', 'z']), dc=g(['f_dc_0', 'f_dc_1', 'f_dc_2']), op=g(['opacity'])[:, 0].copy(),
                ls=g(['scale_0', 'scale_1', 'scale_2']), q=g(['rot_0', 'rot_1', 'rot_2', 'rot_3']))


def write_ply(S, path):
    n = len(S['P'])
    data = np.concatenate([S['P'], np.zeros((n, 3)), S['dc'], S['op'][:, None], S['ls'], S['q']], 1).astype('<f4')
    head = 'ply\nformat binary_little_endian 1.0\nelement vertex %d\n' % n + ''.join('property float %s\n' % k for k in NAMES) + 'end_header\n'
    with open(path, 'wb') as f:
        f.write(head.encode())
        f.write(data.tobytes())


def xform(S, s, R, t):
    """X' = s R X + t (위치·크기·회전 모두). 쿼터니언은 (w,x,y,z)."""
    q = S['q'] / np.linalg.norm(S['q'], axis=1, keepdims=True)
    r = Rot.from_matrix(R) * Rot.from_quat(np.c_[q[:, 1:], q[:, :1]])
    qx = r.as_quat()
    return dict(P=(s * S['P'] @ np.asarray(R).T) + t, dc=S['dc'], op=S['op'], ls=S['ls'] + math.log(s), q=np.c_[qx[:, 3:], qx[:, :3]])


def sel(S, m):
    return {k: v[m] for k, v in S.items()}


def cat(A, B):
    return {k: np.concatenate([A[k], B[k]]) for k in A}


def opaque_pts(path, k=4000, seed=0, up=None, hmax=None):
    S = load_ply(path)
    P = S['P'][sig(S['op']) > 0.6]
    if up is not None:
        P = P[P @ up < hmax]
    rng = np.random.default_rng(seed)
    return P[rng.choice(len(P), min(k, len(P)), replace=False)]


def hull_prune(inp, zpath, outp, max_out=0.15, log=print):
    """사람이면 모든 사진에서 마스크 안에 보여야 함 → 바깥으로 자주 나가는 점(허공의 얼룩·소품) 삭제,
    실루엣 밖으로 삐죽 튀어나온 바늘 같은 점은 길이를 줄임."""
    S = load_ply(inp)
    cams = load_dataset(zpath, 320)[0]
    P = S['P']

    def out_frac(X):
        n_in = np.zeros(len(X)); n_out = np.zeros(len(X))
        for c in cams:
            pc = X @ c['R'].T.astype(np.float64) + c['t']
            z = pc[:, 2]; ok = z > 1e-4
            u = np.full(len(X), -1.0); v = np.full(len(X), -1.0)
            u[ok] = c['fx'] * pc[ok, 0] / z[ok] + c['cx']; v[ok] = c['fy'] * pc[ok, 1] / z[ok] + c['cy']
            inb = ok & (u >= 1) & (u <= c['W'] - 2) & (v >= 1) & (v <= c['H'] - 2)
            a = map_coordinates(c['a'], [v[inb], u[inb]], order=1)
            n_in[inb] += 1
            n_out[np.where(inb)[0][a < 0.25]] += 1
        return n_out / np.maximum(n_in, 1), n_in

    f, n = out_frac(P)
    keep = (f <= max_out) & (n >= 3)
    q = S['q'] / np.linalg.norm(S['q'], axis=1, keepdims=True)
    Rm = Rot.from_quat(np.c_[q[:, 1:], q[:, :1]]).as_matrix()
    for _ in range(3):
        Sc = np.exp(S['ls'])
        k = Sc.argmax(1)
        axis = Rm[np.arange(len(P)), :, k]
        tip = 1.5 * Sc[np.arange(len(P)), k]
        bad = np.zeros(len(P), bool)
        for sgn in (1, -1):
            bad |= out_frac(P + sgn * axis * tip[:, None])[0] > 0.3
        bad &= keep
        if not bad.any():
            break
        idx = np.where(bad)[0]
        S['ls'][idx, k[idx]] -= math.log(2)
    write_ply(sel(S, keep), outp)
    log(f'  정리: {len(P)} → {int(keep.sum())} 점')


def _horiz(P, c, up):
    d = P - c
    return np.linalg.norm(d - np.outer(d @ up, up), axis=1)


def merge(face_ply, body_ply, xf, body_zip, lm_face):
    """얼굴 영상의 머리(목 중간 위)를 전신 영상의 몸에 붙임. 반환: (합친 점들, 기하 정보)"""
    F = load_ply(face_ply)
    B = load_ply(body_ply)
    s, R, t = xf['s'], np.array(xf['R']), np.array(xf['t'])
    F = xform(F, s, R, t)
    L = {k: s * R @ np.array(v['X']) + t for k, v in lm_face.items() if isinstance(v, dict) and 'X' in v}
    up = cam_up(body_zip)
    hB = B['P'] @ up
    opB = sig(B['op']) > 0.3
    floor = np.percentile(hB[opB], 0.15)
    hF = F['P'] @ up
    chin = L['f_chin'] @ up
    eyes = (L['f_leo'] + L['f_reo']) / 2
    top = np.percentile(hF[sig(F['op']) > 0.3], 99.9)
    Hu = top - floor
    head_c = np.median(F['P'][(hF > chin) & (sig(F['op']) > 0.3)], 0)
    cut = chin - 0.03 * Hu  # 턱 아래 목 중간
    r_zone = 0.09 * Hu
    band = 0.012 * Hu
    # 몸: 이음선 위는 전부 버림 (전신 영상은 머리를 거의 못 찍었고, 찍힌 몇 장은 고개를 돌린 상태일 수 있음)
    zoneB = hB > cut - band
    wB = np.ones(len(hB))
    bandB = zoneB & (hB < cut + band) & (hB <= chin)
    wB[bandB] = np.clip((cut + band - hB[bandB]) / (2 * band), 0, 1)
    keepB = (~zoneB | bandB) & (_horiz(B['P'], np.median(B['P'][opB], 0), up) < 0.4 * Hu) & (hB > floor - 0.02 * Hu)
    # 얼굴: 이음선 위 머리 부분만
    zoneF = (hF > cut - band) & (_horiz(F['P'], head_c, up) < r_zone * (1 + 0.6 * np.clip((hF - cut) / (0.05 * Hu), 0, 1)))
    wF = np.clip((hF - (cut - band)) / (2 * band), 0, 1)
    keepF = zoneF & (hF < top + 0.02 * Hu)
    B['op'] = logit(sig(B['op']) * wB)
    F['op'] = logit(sig(F['op']) * wF)
    M = cat(sel(B, keepB), sel(F, keepF))
    fwd = np.cross(L['f_leo'] - L['f_reo'], up)  # 두 눈을 잇는 선에 수직 = 얼굴 정면
    fwd -= (fwd @ up) * up
    fwd /= np.linalg.norm(fwd)
    geo = dict(up=up, floor=floor, top=top, Hu=Hu, chin=chin, eyes=eyes, head_c=head_c, fwd=fwd)
    return M, geo


def to_real(M, geo, height_m):
    """앱 좌표: 미터, y 위, 발밑 바닥이 원점, 얼굴 정면이 +z"""
    up, fwd, floor, Hu = geo['up'], geo['fwd'], geo['floor'], geo['Hu']
    ex = np.cross(up, fwd)
    Bm = np.stack([ex, up, fwd])
    hM = M['P'] @ up
    feet = M['P'][(hM < floor + 0.08 * Hu) & (sig(M['op']) > 0.3)]
    origin = np.median(feet, 0)
    origin = origin - (origin @ up - floor) * up
    m = height_m / Hu
    out = xform(dict(P=M['P'] - origin, dc=M['dc'], op=M['op'], ls=M['ls'], q=M['q']), m, Bm, np.zeros(3))
    eyeY = float(m * ((geo['eyes'] - origin) @ up))
    return out, dict(heightM=height_m, headY=round(eyeY - 0.02, 3), n=len(out['P']))
