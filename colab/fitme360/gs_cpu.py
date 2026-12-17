"""CPU 용 3D 가우시안 학습기 (GPU 가 없을 때). numba 래스터라이저 + JAX 미분.
투명 배경(RGBA) 사진으로 학습: 매 단계 배경색을 무작위로 바꾸고 알파도 맞춤 → 사람 바깥이 빛나지 않음."""
import sys, json, zipfile, io, math, time, argparse
import numpy as np
from PIL import Image
from numba import njit, prange
import jax, jax.numpy as jnp
from scipy.spatial import cKDTree

from .dsio import load_dataset

jax.config.update('jax_platform_name', 'cpu')
C0 = 0.28209479177387814
TILE = 16


def quat_to_rot(q):
    q = q / jnp.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return jnp.stack([
        jnp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        jnp.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        jnp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], 1)


def project(means, log_scales, quats, op_logit, sh0, R, t, intr):
    fx, fy, cx, cy, W, H = intr[0], intr[1], intr[2], intr[3], intr[4], intr[5]
    pc = means @ R.T + t
    x, y, z = pc[:, 0], pc[:, 1], jnp.maximum(pc[:, 2], 1e-3)
    tx = jnp.clip(x / z, -(cx + 0.3 * W) / fx, (W - cx + 0.3 * W) / fx) * z
    ty = jnp.clip(y / z, -(cy + 0.3 * H) / fy, (H - cy + 0.3 * H) / fy) * z
    u = fx * x / z + cx
    v = fy * y / z + cy
    zi = 1.0 / z
    zero = jnp.zeros_like(z)
    J = jnp.stack([jnp.stack([fx * zi, zero, -fx * tx * zi * zi], -1),
                   jnp.stack([zero, fy * zi, -fy * ty * zi * zi], -1)], 1)  # N,2,3
    Rq = quat_to_rot(quats)
    S = jnp.exp(log_scales)
    M = Rq * S[:, None, :]
    Sig = M @ jnp.swapaxes(M, 1, 2)
    T = J @ R  # N,2,3
    cov = T @ Sig @ jnp.swapaxes(T, 1, 2)
    a = cov[:, 0, 0] + 0.3
    b = cov[:, 0, 1]
    c = cov[:, 1, 1] + 0.3
    det = jnp.maximum(a * c - b * b, 1e-12)
    conic = jnp.stack([c / det, -b / det, a / det], -1)
    color = jnp.maximum(sh0 * C0 + 0.5, 0.0)
    op = jax.nn.sigmoid(op_logit)
    return (jnp.stack([u, v], -1), conic, color, op), (pc[:, 2], a, b, c)


proj_fwd = jax.jit(project)


@jax.jit
def proj_bwd(means, log_scales, quats, op_logit, sh0, R, t, intr, g_uv, g_conic, g_col, g_op):
    f = lambda m, s, q, o, sh: project(m, s, q, o, sh, R, t, intr)[0]
    _, vjp = jax.vjp(f, means, log_scales, quats, op_logit, sh0)
    return vjp((g_uv, g_conic, g_col, g_op))


def _gauss_win():
    g = np.exp(-((np.arange(11) - 5) ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    return jnp.asarray(np.outer(g, g), jnp.float32)


WIN = _gauss_win()


def _blur(x):  # x: H,W
    return jax.lax.conv_general_dilated(x[None, None], WIN[None, None], (1, 1), 'SAME')[0, 0]


def loss_fn(img, alpha, gt, gta, lam=0.2, beta=0.3):
    l1 = jnp.mean(jnp.abs(img - gt))
    ss = 0.0
    for ch in range(3):
        x, y = img[..., ch], gt[..., ch]
        mx, my = _blur(x), _blur(y)
        sx = _blur(x * x) - mx * mx
        sy = _blur(y * y) - my * my
        sxy = _blur(x * y) - mx * my
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ss = ss + jnp.mean(((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sx + sy + c2)))
    ss = ss / 3
    la = jnp.mean(jnp.abs(alpha - gta))
    return (1 - lam) * l1 + lam * (1 - ss) + beta * la


loss_grad = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1)))


@njit(cache=True)
def fill_pairs(order, tx0, tx1, ty0, ty1, offs, TX, tile_of, gid):
    for k in range(order.shape[0]):
        g = order[k]
        o = offs[k]
        for ty in range(ty0[g], ty1[g]):
            for tx in range(tx0[g], tx1[g]):
                tile_of[o] = ty * TX + tx
                gid[o] = g
                o += 1


@njit(parallel=True, cache=True)
def raster_fwd(ranges, gid, uv, conic, col, op, W, H, TX, TY, bg, img, Tfin, last):
    for tile in prange(TX * TY):
        ty = tile // TX
        tx = tile - ty * TX
        s, e = ranges[tile, 0], ranges[tile, 1]
        for py in range(ty * TILE, min(H, ty * TILE + TILE)):
            for px in range(tx * TILE, min(W, tx * TILE + TILE)):
                fxp = px + 0.5
                fyp = py + 0.5
                T = 1.0
                cr = 0.0
                cg = 0.0
                cb = 0.0
                lj = s
                for j in range(s, e):
                    g = gid[j]
                    dx = uv[g, 0] - fxp
                    dy = uv[g, 1] - fyp
                    pw = -0.5 * (conic[g, 0] * dx * dx + conic[g, 2] * dy * dy) - conic[g, 1] * dx * dy
                    if pw > 0.0:
                        continue
                    al = min(0.99, op[g] * math.exp(pw))
                    if al < 1.0 / 255.0:
                        continue
                    tt = T * (1.0 - al)
                    if tt < 1e-4:
                        break
                    cr += col[g, 0] * al * T
                    cg += col[g, 1] * al * T
                    cb += col[g, 2] * al * T
                    T = tt
                    lj = j + 1
                img[py, px, 0] = cr + T * bg[0]
                img[py, px, 1] = cg + T * bg[1]
                img[py, px, 2] = cb + T * bg[2]
                Tfin[py, px] = T
                last[py, px] = lj


@njit(parallel=True, cache=True)
def raster_bwd(ranges, gid, uv, conic, col, op, W, H, TX, TY, bg, Tfin, last, dimg, dalpha,
               g_uv, g_conic, g_col, g_op, g_abs):
    for tile in prange(TX * TY):
        ty = tile // TX
        tx = tile - ty * TX
        s = ranges[tile, 0]
        for py in range(ty * TILE, min(H, ty * TILE + TILE)):
            for px in range(tx * TILE, min(W, tx * TILE + TILE)):
                fxp = px + 0.5
                fyp = py + 0.5
                Tf = Tfin[py, px]
                T = Tf
                Sr = Tf * bg[0]
                Sg = Tf * bg[1]
                Sb = Tf * bg[2]
                dr = dimg[py, px, 0]
                dg = dimg[py, px, 1]
                db = dimg[py, px, 2]
                da = dalpha[py, px]
                for j in range(last[py, px] - 1, s - 1, -1):
                    g = gid[j]
                    dx = uv[g, 0] - fxp
                    dy = uv[g, 1] - fyp
                    pw = -0.5 * (conic[g, 0] * dx * dx + conic[g, 2] * dy * dy) - conic[g, 1] * dx * dy
                    if pw > 0.0:
                        continue
                    G = math.exp(pw)
                    al = min(0.99, op[g] * G)
                    if al < 1.0 / 255.0:
                        continue
                    T = T / (1.0 - al)
                    w = al * T
                    g_col[j, 0] += w * dr
                    g_col[j, 1] += w * dg
                    g_col[j, 2] += w * db
                    inv = 1.0 / (1.0 - al)
                    dL_dal = dr * (T * col[g, 0] - Sr * inv) + dg * (T * col[g, 1] - Sg * inv) + db * (T * col[g, 2] - Sb * inv)
                    dL_dal += da * Tf * inv
                    Sr += col[g, 0] * w
                    Sg += col[g, 1] * w
                    Sb += col[g, 2] * w
                    if op[g] * G > 0.99:
                        continue
                    g_op[j] += dL_dal * G
                    dpw = dL_dal * al
                    gx = dpw * (-(conic[g, 0] * dx + conic[g, 1] * dy))
                    gy = dpw * (-(conic[g, 1] * dx + conic[g, 2] * dy))
                    g_uv[j, 0] += gx
                    g_uv[j, 1] += gy
                    g_abs[j] += abs(gx) + abs(gy)
                    g_conic[j, 0] += dpw * (-0.5 * dx * dx)
                    g_conic[j, 1] += dpw * (-dx * dy)
                    g_conic[j, 2] += dpw * (-0.5 * dy * dy)


class Adam:
    def __init__(self, shape, lr):
        self.m = np.zeros(shape, np.float32)
        self.v = np.zeros(shape, np.float32)
        self.lr = lr

    def step(self, p, g, t, lr=None):
        lr = self.lr if lr is None else lr
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g * g
        mh = self.m / (1 - 0.9 ** t)
        vh = self.v / (1 - 0.999 ** t)
        return p - lr * mh / (np.sqrt(vh) + 1e-15)

    def keep(self, mask):
        self.m = self.m[mask]
        self.v = self.v[mask]

    def add(self, n):
        self.m = np.concatenate([self.m, np.zeros((n,) + self.m.shape[1:], np.float32)])
        self.v = np.concatenate([self.v, np.zeros((n,) + self.v.shape[1:], np.float32)])


def render(P, cam, bg, need_bwd=False):
    W, H = cam['W'], cam['H']
    intr = jnp.asarray([cam['fx'], cam['fy'], cam['cx'], cam['cy'], W, H], jnp.float32)
    (uv, conic, col, op), (z, a, b, c) = proj_fwd(*[jnp.asarray(P[k]) for k in KEYS], jnp.asarray(cam['R']), jnp.asarray(cam['t']), intr)
    uv, conic, col, op, z, a, b, c = [np.asarray(x) for x in (uv, conic, col, op, z, a, b, c)]
    mid = 0.5 * (a + c)
    lam = mid + np.sqrt(np.maximum(0.1, mid * mid - (a * c - b * b)))
    r = np.ceil(3.0 * np.sqrt(lam))
    TX, TY = (W + TILE - 1) // TILE, (H + TILE - 1) // TILE
    vis = (z > 0.05) & np.isfinite(uv).all(1) & (uv[:, 0] + r > 0) & (uv[:, 0] - r < W) & (uv[:, 1] + r > 0) & (uv[:, 1] - r < H)
    tx0 = np.clip(np.floor((uv[:, 0] - r) / TILE), 0, TX).astype(np.int64)
    tx1 = np.clip(np.floor((uv[:, 0] + r) / TILE) + 1, 0, TX).astype(np.int64)
    ty0 = np.clip(np.floor((uv[:, 1] - r) / TILE), 0, TY).astype(np.int64)
    ty1 = np.clip(np.floor((uv[:, 1] + r) / TILE) + 1, 0, TY).astype(np.int64)
    cnt = np.where(vis, (tx1 - tx0) * (ty1 - ty0), 0)
    order = np.argsort(z, kind='stable')
    order = order[cnt[order] > 0]
    offs = np.concatenate([[0], np.cumsum(cnt[order])[:-1]]).astype(np.int64)
    total = int(cnt.sum())
    tile_of = np.empty(total, np.int64)
    gid = np.empty(total, np.int64)
    fill_pairs(order, tx0, tx1, ty0, ty1, offs, TX, tile_of, gid)
    srt = np.argsort(tile_of, kind='stable')
    tile_of, gid = tile_of[srt], gid[srt]
    ranges = np.zeros((TX * TY, 2), np.int64)
    ranges[:, 0] = np.searchsorted(tile_of, np.arange(TX * TY), 'left')
    ranges[:, 1] = np.searchsorted(tile_of, np.arange(TX * TY), 'right')
    img = np.zeros((H, W, 3), np.float32)
    Tfin = np.zeros((H, W), np.float32)
    last = np.zeros((H, W), np.int64)
    uv32, conic32, col32, op32 = uv.astype(np.float64), conic.astype(np.float64), col.astype(np.float64), op.astype(np.float64)
    raster_fwd(ranges, gid, uv32, conic32, col32, op32, W, H, TX, TY, bg, img, Tfin, last)
    ctx = dict(ranges=ranges, gid=gid, uv=uv32, conic=conic32, col=col32, op=op32, TX=TX, TY=TY, Tfin=Tfin, last=last, intr=intr, vis=vis)
    return img, 1.0 - Tfin, ctx


KEYS = ['means', 'log_scales', 'quats', 'op_logit', 'sh0']


def _regularize(P, args, frac):
    """학습 한 단계 뒤 조금씩 당기기 (proximal): 바늘 모양 줄이기, 너무 큰 점 줄이기, 불투명도 0/1 로"""
    ls = P['log_scales']
    if args.aniso_max > 0:
        n = len(ls)
        imx, imn = ls.argmax(1), ls.argmin(1)
        r = np.arange(n)
        over = (ls[r, imx] - ls[r, imn]) > math.log(args.aniso_max)
        ls[r[over], imx[over]] -= args.aniso_rate
        ls[r[over], imn[over]] += 0.5 * args.aniso_rate
    if args.scale_max > 0:
        np.minimum(ls, math.log(args.scale_max), out=ls)
    if args.op_sharpen > 0 and frac > 0.5:
        x = P['op_logit']
        x += args.op_sharpen * np.sign(x) * (np.abs(x) < 6)


def save_ply(P, path):
    q = P['quats'] / np.linalg.norm(P['quats'], axis=1, keepdims=True)
    n = len(P['means'])
    names = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    data = np.concatenate([P['means'], np.zeros((n, 3), np.float32), P['sh0'], P['op_logit'][:, None], P['log_scales'], q], 1).astype('<f4')
    head = 'ply\nformat binary_little_endian 1.0\nelement vertex %d\n' % n + ''.join('property float %s\n' % k for k in names) + 'end_header\n'
    with open(path, 'wb') as f:
        f.write(head.encode())
        f.write(data.tobytes())


def main(argv=None, log=print):
    ap = argparse.ArgumentParser()
    ap.add_argument('zip'); ap.add_argument('out'); ap.add_argument('iters', type=int); ap.add_argument('max_side', type=int)
    ap.add_argument('--ckpt', default=''); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--densify_until', type=float, default=0.6)
    ap.add_argument('--coarse_until', type=float, default=0.0)
    ap.add_argument('--grad_thr', type=float, default=0.0002)
    ap.add_argument('--init_ply', default='')
    ap.add_argument('--lr_scale', type=float, default=1.0)
    # 깔끔하게 다듬기 (polish): 바늘 모양 점·반투명 안개·가장자리 배경색 번짐 줄이기
    ap.add_argument('--aniso_max', type=float, default=0.0, help='점의 가로세로 비 상한 (0=끔)')
    ap.add_argument('--aniso_rate', type=float, default=0.002)
    ap.add_argument('--needle_split', type=float, default=0.0, help='이 비율보다 길쭉한 점은 길이 방향으로 둘로 나눔 (0=끔)')
    ap.add_argument('--scale_max', type=float, default=0.0, help='점 크기 상한 (장면 단위, 0=끔)')
    ap.add_argument('--op_sharpen', type=float, default=0.0, help='후반부 불투명도를 0/1 쪽으로 미는 세기 (0=끔)')
    ap.add_argument('--prune_op', type=float, default=0.005)
    ap.add_argument('--edge_ring', type=int, default=0, help='사람 경계 반투명 띠(px)에서는 색을 학습하지 않음 (배경색 번짐 방지)')
    ap.add_argument('--max_n', type=int, default=0, help='점 개수 상한 (0=없음)')
    ap.add_argument('--dens_start', type=int, default=300)
    ap.add_argument('--sh_lr', type=float, default=0.0025)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    cams, pts, rgb = load_dataset(args.zip, args.max_side)
    coarse_it = int(args.iters * args.coarse_until)
    cams_lo = load_dataset(args.zip, args.max_side // 2)[0] if coarse_it > 0 else cams
    centers = np.array([c['pos'] for c in cams])
    extent = float(np.linalg.norm(centers - centers.mean(0), axis=1).max() * 1.1)
    log(f'{len(cams)} views, {len(pts)} points, extent {extent:.3f}, sizes {cams[0]["W"]}x{cams[0]["H"]}')
    if args.edge_ring > 0:
        from scipy import ndimage
        for cl in ([cams] if cams_lo is cams else [cams, cams_lo]):
            for c in cl:
                soft = (c['a'] > 0.03) & (c['a'] < 0.97)
                c['ring'] = ndimage.binary_dilation(soft, iterations=args.edge_ring)
    d, _ = cKDTree(pts).query(pts, k=4)
    dist = np.clip(d[:, 1:].mean(1), 1e-4, extent * 0.05)
    n = len(pts)
    P = dict(means=pts.astype(np.float32), log_scales=np.log(np.repeat(dist[:, None], 3, 1)).astype(np.float32),
             quats=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
             op_logit=np.full(n, math.log(0.1 / 0.9), np.float32), sh0=((rgb - 0.5) / C0).astype(np.float32))
    if args.init_ply:
        data = open(args.init_ply, 'rb').read()
        hdr = data[:data.index(b'end_header\n') + 11].decode()
        names = [l.split()[-1] for l in hdr.split('\n') if l.startswith('property')]
        nv = int([l for l in hdr.split('\n') if l.startswith('element vertex')][0].split()[-1])
        A = np.frombuffer(data[len(hdr):], '<f4', count=nv * len(names)).reshape(nv, len(names))
        c = {k: i for i, k in enumerate(names)}
        g = lambda ks: A[:, [c[k] for k in ks]].astype(np.float32).copy()
        P = dict(means=g(['x', 'y', 'z']), log_scales=g(['scale_0', 'scale_1', 'scale_2']), quats=g(['rot_0', 'rot_1', 'rot_2', 'rot_3']),
                 op_logit=g(['opacity'])[:, 0].copy(), sh0=g(['f_dc_0', 'f_dc_1', 'f_dc_2']))
        n = nv
        log(f'init from {args.init_ply} {n}')
    lrs = dict(means=1.6e-4 * extent * args.lr_scale, log_scales=0.005 * args.lr_scale, quats=0.001 * args.lr_scale, op_logit=0.025 * args.lr_scale, sh0=args.sh_lr)
    opt = {k: Adam(P[k].shape, lrs[k]) for k in KEYS}
    grad_acc = np.zeros(n, np.float32)
    vis_cnt = np.zeros(n, np.float32)
    ckpts = set(int(x) for x in args.ckpt.split(',') if x)
    dens_until = int(args.iters * args.densify_until)
    t0 = time.time()
    order = []
    for it in range(1, args.iters + 1):
        if not order:
            order = list(rng.permutation(len(cams)))
        cam = (cams_lo if it <= coarse_it else cams)[order.pop()]
        bg = rng.random(3).astype(np.float64)
        img, alpha, ctx = render(P, cam, bg)
        gt = cam['rgb'] * cam['a'][..., None] + bg[None, None, :].astype(np.float32) * (1 - cam['a'][..., None])
        if 'ring' in cam:  # 경계 띠: 색은 지금 그림 그대로 (원래 사진의 배경색이 섞여 있어서), 알파만 맞춤
            gt = np.where(cam['ring'][..., None], img.astype(np.float32), gt)
        L, (dimg, dal) = loss_grad(jnp.asarray(img), jnp.asarray(alpha), jnp.asarray(gt), jnp.asarray(cam['a']))
        dimg, dal = np.asarray(dimg, np.float64), np.asarray(dal, np.float64)
        npair = len(ctx['gid'])
        g_uv = np.zeros((npair, 2)); g_conic = np.zeros((npair, 3)); g_col = np.zeros((npair, 3)); g_op = np.zeros(npair); g_abs = np.zeros(npair)
        # dalpha = -dT  -> raster uses dL/dA where A = 1 - T
        raster_bwd(ctx['ranges'], ctx['gid'], ctx['uv'], ctx['conic'], ctx['col'], ctx['op'], cam['W'], cam['H'], ctx['TX'], ctx['TY'], bg,
                   ctx['Tfin'], ctx['last'], dimg, dal, g_uv, g_conic, g_col, g_op, g_abs)
        N = len(P['means'])
        gid = ctx['gid']
        red = lambda v: np.bincount(gid, weights=v, minlength=N)
        G_uv = np.stack([red(g_uv[:, 0]), red(g_uv[:, 1])], 1).astype(np.float32)
        G_conic = np.stack([red(g_conic[:, k]) for k in range(3)], 1).astype(np.float32)
        G_col = np.stack([red(g_col[:, k]) for k in range(3)], 1).astype(np.float32)
        G_op = red(g_op).astype(np.float32)
        grads = proj_bwd(*[jnp.asarray(P[k]) for k in KEYS], jnp.asarray(cam['R']), jnp.asarray(cam['t']), ctx['intr'],
                         jnp.asarray(G_uv), jnp.asarray(G_conic), jnp.asarray(G_col), jnp.asarray(G_op))
        frac = it / args.iters
        lr_mean = lrs['means'] * (0.01 ** frac)
        for k, g in zip(KEYS, grads):
            g = np.nan_to_num(np.asarray(g, np.float32))
            P[k] = opt[k].step(P[k], g, it, lr_mean if k == 'means' else None).astype(np.float32)
        _regularize(P, args, frac)
        # densify stats (NDC-scaled screen grad)
        vis = np.bincount(gid, minlength=N) > 0
        gn = np.sqrt(G_uv[:, 0] ** 2 + G_uv[:, 1] ** 2) * (0.5 * max(cam['W'], cam['H']))
        grad_acc[vis] += gn[vis]
        vis_cnt[vis] += 1
        if it % 100 == 0 and args.dens_start <= it <= dens_until:
            avg = grad_acc / np.maximum(vis_cnt, 1)
            sc = np.exp(P['log_scales']).max(1)
            big = sc > 0.01 * extent
            sel = avg > args.grad_thr
            if args.max_n and N + sel.sum() > args.max_n:  # 점이 너무 많아지지 않게 변화가 큰 곳부터
                room = max(0, args.max_n - N)
                thr = np.sort(avg)[::-1][min(room, N - 1)] if room > 0 else np.inf
                sel = avg > max(thr, args.grad_thr)
            clone = sel & ~big
            split = sel & big
            op = 1 / (1 + np.exp(-P['op_logit']))
            keep = (op > args.prune_op) & (sc < 0.25 * extent) & ~split
            new = {k: [] for k in KEYS}
            if args.needle_split > 0:  # 바늘 모양 점 → 길이 방향으로 둘로
                ls = P['log_scales']
                ratio = np.exp(ls.max(1) - ls.min(1))
                ndl = keep & (ratio > args.needle_split) & ~clone
                if args.max_n:
                    ndl &= np.cumsum(ndl) <= max(0, args.max_n - N)
                if ndl.any():
                    idx = np.where(ndl)[0]
                    q = P['quats'][idx] / np.linalg.norm(P['quats'][idx], axis=1, keepdims=True)
                    Rm = np.asarray(quat_to_rot(jnp.asarray(q)))
                    am = ls[idx].argmax(1)
                    axis = Rm[np.arange(len(idx)), :, am]  # 가장 긴 축 방향
                    smax = np.exp(ls[idx, am])
                    for sgn in (-1.0, 1.0):
                        lsn = ls[idx].copy()
                        lsn[np.arange(len(idx)), am] -= math.log(2.0)
                        new['means'].append(P['means'][idx] + sgn * 0.6 * smax[:, None] * axis)
                        new['log_scales'].append(lsn)
                        new['quats'].append(P['quats'][idx])
                        new['op_logit'].append(P['op_logit'][idx])
                        new['sh0'].append(P['sh0'][idx])
                    keep = keep & ~ndl
            if clone.any():
                for k in KEYS:
                    new[k].append(P[k][clone])
            if split.any():
                idx = np.where(split)[0]
                for rep in range(2):
                    s = np.exp(P['log_scales'][idx])
                    q = P['quats'][idx] / np.linalg.norm(P['quats'][idx], axis=1, keepdims=True)
                    Rm = np.asarray(quat_to_rot(jnp.asarray(q)))
                    off = np.einsum('nij,nj->ni', Rm, rng.standard_normal((len(idx), 3)).astype(np.float32) * s)
                    new['means'].append(P['means'][idx] + off)
                    new['log_scales'].append(P['log_scales'][idx] - math.log(1.6))
                    new['quats'].append(P['quats'][idx])
                    new['op_logit'].append(P['op_logit'][idx])
                    new['sh0'].append(P['sh0'][idx])
            for k in KEYS:
                P[k] = P[k][keep]
                opt[k].keep(keep)
                if new[k]:
                    add = np.concatenate(new[k]).astype(np.float32)
                    P[k] = np.concatenate([P[k], add])
                    opt[k].add(len(add))
            grad_acc = np.zeros(len(P['means']), np.float32)
            vis_cnt = np.zeros(len(P['means']), np.float32)
            log(f'  densify @{it}: clone {clone.sum()} split {split.sum()} -> {len(P["means"])}')
        elif args.op_sharpen > 0 and it % 100 == 0 and it > dens_until:  # 다듬기 후반: 거의 투명한 점 정리
            op = 1 / (1 + np.exp(-P['op_logit']))
            keep = op > max(args.prune_op, 0.02)
            if not keep.all():
                for k in KEYS:
                    P[k] = P[k][keep]
                    opt[k].keep(keep)
                grad_acc = grad_acc[keep]
                vis_cnt = vis_cnt[keep]
        if it % 50 == 0 or it == 1:
            mse = float(np.mean((img - gt) ** 2))
            log(f'it {it} loss {float(L):.4f} psnr {-10 * math.log10(max(mse, 1e-10)):.2f} n {len(P["means"])} pairs {npair} {time.time() - t0:.0f}s')
        if it in ckpts:
            save_ply(P, args.out.replace('.ply', f'_{it}.ply'))
    # final prune of nearly transparent splats
    op = 1 / (1 + np.exp(-P['op_logit']))
    keep = op > 0.02
    for k in KEYS:
        P[k] = P[k][keep]
    save_ply(P, args.out)
    log(f"DONE {len(P['means'])} {time.time() - t0:.0f}s")


if __name__ == '__main__':
    main()
