"""GPU(Colab) 용 3D 가우시안 학습기 — gsplat 사용. gs_cpu.py 와 같은 방식/입출력:
- 투명 배경(RGBA) 사진: 매 단계 배경색을 무작위로 바꾸고 알파(사람 영역)도 맞춤
- 결과: 표준 3DGS .ply (SH 0차, 17개 속성) — 앱(Spark)이 바로 읽음
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .dsio import load_dataset

C0 = 0.28209479177387814


def _ssim(a, b):
    """a, b: [1,3,H,W]"""
    g = torch.exp(-((torch.arange(11, device=a.device) - 5) ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(3, 1, 11, 11).contiguous()
    f = lambda x: F.conv2d(x, w, padding=5, groups=3)  # noqa: E731
    ma, mb = f(a), f(b)
    sa, sb, sab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * ma * mb + c1) * (2 * sab + c2)) / ((ma ** 2 + mb ** 2 + c1) * (sa + sb + c2))).mean()


def _knn_dist(x, k=3):
    out = []
    for i in range(0, len(x), 4096):
        d = torch.cdist(x[i:i + 4096], x)
        out.append(d.topk(min(k + 1, len(x)), largest=False).values[:, 1:].mean(1))
    return torch.cat(out)


def read_ply_params(path):
    data = open(path, 'rb').read()
    hdr = data[:data.index(b'end_header\n') + 11].decode()
    names = [l.split()[-1] for l in hdr.split('\n') if l.startswith('property')]
    n = int([l for l in hdr.split('\n') if l.startswith('element vertex')][0].split()[-1])
    A = np.frombuffer(data[len(hdr):], '<f4', count=n * len(names)).reshape(n, len(names))
    c = {k: i for i, k in enumerate(names)}
    g = lambda ks: A[:, [c[k] for k in ks]].astype(np.float32).copy()  # noqa: E731
    return dict(means=g(['x', 'y', 'z']), scales=g(['scale_0', 'scale_1', 'scale_2']), quats=g(['rot_0', 'rot_1', 'rot_2', 'rot_3']),
                opacities=g(['opacity'])[:, 0].copy(), sh0=g(['f_dc_0', 'f_dc_1', 'f_dc_2']))


@torch.no_grad()
def save_ply(p, path):
    means = p['means'].detach().cpu().numpy()
    n = len(means)
    q = F.normalize(p['quats'].detach(), dim=-1).cpu().numpy()
    data = np.concatenate([means, np.zeros((n, 3), np.float32), p['sh0'].detach().reshape(n, 3).cpu().numpy(),
                           p['opacities'].detach().cpu().numpy()[:, None], p['scales'].detach().cpu().numpy(), q], 1).astype('<f4')
    names = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    head = 'ply\nformat binary_little_endian 1.0\nelement vertex %d\n' % n + ''.join('property float %s\n' % k for k in names) + 'end_header\n'
    with open(path, 'wb') as f:
        f.write(head.encode())
        f.write(data.tobytes())


def train(zpath, out_ply, iters, max_side, init_ply=None, densify=True, lr_scale=1.0, seed=0, log=print, ckpt=()):
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy

    dev = torch.device('cuda')
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cams, pts, rgb = load_dataset(zpath, max_side)
    imgs = []
    for c in cams:  # GPU 메모리 절약: 8비트로 보관
        imgs.append(torch.from_numpy((np.dstack([c['rgb'], c['a']]) * 255 + 0.5).astype(np.uint8)).to(dev))
        c.pop('rgb'); c.pop('a')
    Ks = torch.tensor([[[c['fx'], 0, c['cx']], [0, c['fy'], c['cy']], [0, 0, 1]] for c in cams], dtype=torch.float32, device=dev)
    viewmats = []
    for c in cams:
        v = np.eye(4, dtype=np.float32); v[:3, :3] = c['R']; v[:3, 3] = c['t']
        viewmats.append(v)
    viewmats = torch.from_numpy(np.stack(viewmats)).to(dev)
    centers = np.array([c['pos'] for c in cams])
    extent = float(np.linalg.norm(centers - centers.mean(0), axis=1).max() * 1.1)

    if init_ply:
        P0 = read_ply_params(init_ply)
        params = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.from_numpy(v).to(dev)) for k, v in P0.items()})
        params['sh0'] = torch.nn.Parameter(params['sh0'].data.reshape(-1, 1, 3))
    else:
        means = torch.from_numpy(pts).to(dev)
        dist = _knn_dist(means).clamp(1e-4, extent * 0.05)
        n = len(means)
        params = torch.nn.ParameterDict({
            'means': torch.nn.Parameter(means),
            'scales': torch.nn.Parameter(torch.log(dist)[:, None].repeat(1, 3)),
            'quats': torch.nn.Parameter(torch.tensor([1.0, 0, 0, 0], device=dev).repeat(n, 1)),
            'opacities': torch.nn.Parameter(torch.logit(torch.full((n,), 0.1, device=dev))),
            'sh0': torch.nn.Parameter(((torch.from_numpy(rgb).to(dev) - 0.5) / C0)[:, None, :]),
        })
    log(f'{len(cams)} views, {len(params["means"])} splats, extent {extent:.3f}')
    lrs = {'means': 1.6e-4 * extent * lr_scale, 'scales': 5e-3 * lr_scale, 'quats': 1e-3 * lr_scale, 'opacities': 2.5e-2 * lr_scale, 'sh0': 2.5e-3}
    opts = {k: torch.optim.Adam([{'params': params[k], 'lr': lr, 'name': k}], eps=1e-15) for k, lr in lrs.items()}
    sched = torch.optim.lr_scheduler.ExponentialLR(opts['means'], gamma=0.01 ** (1.0 / iters))
    strategy = None
    if densify:
        strategy = DefaultStrategy(refine_start_iter=min(500, iters // 10), refine_stop_iter=int(iters * 0.6), refine_every=100,
                                   reset_every=10 ** 9, verbose=False)
        strategy.check_sanity(params, opts)
        state = strategy.initialize_state(scene_scale=extent)
    t0 = time.time()
    order = []
    ckpt = set(ckpt)
    for step in range(iters):
        if not order:
            order = list(rng.permutation(len(cams)))
        ci = order.pop()
        gt4 = imgs[ci].float() / 255.0
        H, W = gt4.shape[:2]
        bg = torch.from_numpy(rng.random(3).astype(np.float32)).to(dev)
        render, alpha, info = rasterization(
            params['means'], F.normalize(params['quats'], dim=-1), torch.exp(params['scales']), torch.sigmoid(params['opacities']),
            params['sh0'], viewmats[ci:ci + 1], Ks[ci:ci + 1], W, H, sh_degree=0, backgrounds=bg[None], packed=False)
        if strategy:
            strategy.step_pre_backward(params, opts, state, step, info)
        a = gt4[..., 3:4]
        gt = gt4[..., :3] * a + bg * (1 - a)
        img = render[0]
        l1 = (img - gt).abs().mean()
        ssim = _ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        la = (alpha[0] - a).abs().mean()
        loss = 0.8 * l1 + 0.2 * (1 - ssim) + 0.3 * la
        loss.backward()
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        sched.step()
        if strategy:
            strategy.step_post_backward(params, opts, state, step, info, packed=False)
        if step % 200 == 0 or step == iters - 1:
            psnr = -10 * math.log10(max(1e-10, float(((img.detach() - gt) ** 2).mean())))
            log(f'it {step + 1}/{iters} psnr {psnr:.2f} n {len(params["means"])} {time.time() - t0:.0f}s')
        if step + 1 in ckpt:
            save_ply(params, str(out_ply).replace('.ply', f'_{step + 1}.ply'))
    # 거의 투명한 점 정리
    keep = torch.sigmoid(params['opacities']) > 0.02
    params = {k: v[keep] for k, v in params.items()}
    save_ply(params, out_ply)
    log(f'DONE {int(keep.sum())} {time.time() - t0:.0f}s')
