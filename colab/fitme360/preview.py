"""완성된 360° 아바타를 8방향 + 얼굴 4방향으로 돌려 찍은 미리보기 이미지."""
import math

import numpy as np
from PIL import Image

from .splat import load_ply


def _look_at(eye, target, W, H, fov):
    z = target - eye; z /= np.linalg.norm(z)  # OpenCV: +z 앞, +y 아래
    x = np.cross(z, np.array([0, 1.0, 0])); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z]).astype(np.float32)
    f = 0.5 * H / math.tan(math.radians(fov) / 2)
    return dict(R=R, t=(-R @ eye).astype(np.float32), fx=f, fy=f, cx=W / 2, cy=H / 2, W=W, H=H)


def _views(head_y, hc=(0.0, 0.0)):
    W, H = 360, 640
    out = []
    for a in [0, 45, 90, 135, 180, 225, 270, 315]:
        r = math.radians(a)
        out.append(_look_at(np.array([4.2 * math.sin(r), 1.0, 4.2 * math.cos(r)]), np.array([0, 0.88, 0]), W, H, 27))
    for a in [0, 50, 180, 310]:
        r = math.radians(a)
        out.append(_look_at(np.array([hc[0] + 0.75 * math.sin(r), head_y + 0.02, hc[1] + 0.75 * math.cos(r)]),
                            np.array([hc[0], head_y - 0.03, hc[1]]), W, H, 30))
    return out


def render(ply, out_jpg, head_y, gpu):
    S = load_ply(ply)
    bg = np.array([0.93, 0.93, 0.95])
    # 얼굴 미리보기는 머리 가운데를 보도록 (머리가 몸 중심보다 앞에 있을 수 있음)
    hm = (S['P'][:, 1] > head_y - 0.12) & (S['P'][:, 1] < head_y + 0.12) & (S['op'] > 0)
    hc = tuple(np.median(S['P'][hm][:, [0, 2]], 0)) if hm.sum() > 50 else (0.0, 0.0)
    tiles = []
    if gpu:
        import torch
        import torch.nn.functional as F
        from gsplat import rasterization
        dev = torch.device('cuda')
        T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
        means, quats, scales = T(S['P']), F.normalize(T(S['q']), dim=-1), torch.exp(T(S['ls']))
        ops, cols = torch.sigmoid(T(S['op'])), T(S['dc'])[:, None, :]
        for c in _views(head_y, hc):
            v = np.eye(4, dtype=np.float32); v[:3, :3] = c['R']; v[:3, 3] = c['t']
            K = [[c['fx'], 0, c['cx']], [0, c['fy'], c['cy']], [0, 0, 1]]
            with torch.no_grad():
                img, _, _ = rasterization(means, quats, scales, ops, cols, T(v)[None], T(K)[None], c['W'], c['H'],
                                          sh_degree=0, backgrounds=T(bg)[None], packed=False)
            tiles.append(img[0].clamp(0, 1).cpu().numpy())
    else:
        from .gs_cpu import render as cpu_render
        P = dict(means=S['P'].astype(np.float32), log_scales=S['ls'].astype(np.float32), quats=S['q'].astype(np.float32),
                 op_logit=S['op'].astype(np.float32), sh0=S['dc'].astype(np.float32))
        for c in _views(head_y, hc):
            tiles.append(np.clip(cpu_render(P, c, bg)[0], 0, 1))
    w, h = 360, 640
    sheet = Image.new('RGB', (w * 6, h * 2), (255, 255, 255))
    for k, tl in enumerate(tiles):
        sheet.paste(Image.fromarray((tl * 255).astype(np.uint8)), ((k % 6) * w, (k // 6) * h))
    sheet.save(out_jpg, quality=88)
    return out_jpg
