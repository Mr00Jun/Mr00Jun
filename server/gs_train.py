"""
가벼운 3D 가우시안 학습기 (gsplat 만 사용, nerfstudio 불필요) — 구글 Colab 무료 GPU 에서 몇 분이면 끝남.

입력: 앱이 만든 데이터셋 폴더 (transforms.json · images/ · [masks/] · points.ply)
출력: 같은 좌표계 그대로의 표준 3DGS .ply (앱이 머리/몸 부분만 잘라 씀)

- 카메라 자세는 앱이 계산한 값에서 시작해 학습 중 조금씩 바로잡음(자세 보정)
- 배경은 흰색(앱이 사람 바깥을 흰색으로 지워서 보냄) → 사람 밖은 투명하게 학습됨
"""
import json
import math
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from plyfile import PlyData, PlyElement

SH_C0 = 0.28209479177387814


def _load_dataset(root: Path, device, max_side: int = 1280):
    tj = json.loads((root / "transforms.json").read_text())
    imgs, Ks, c2ws, valid, weights, syn = [], [], [], [], [], []
    for fr in tj["frames"]:
        p = root / fr["file_path"]
        im0 = Image.open(p)
        im = im0.convert("RGB")
        W0, H0 = im.size
        mp = root / "masks" / (Path(fr["file_path"]).stem + ".png")
        mask = Image.open(mp).convert("L").resize((W0, H0)) if mp.exists() else None
        if mask is None and im0.mode == "RGBA":  # 투명 배경 사진: 알파 = 사람
            mask = im0.getchannel("A")
        s = min(1.0, max_side / max(W0, H0))
        W, H = max(1, round(W0 * s)), max(1, round(H0 * s))
        if s < 1:
            im = im.resize((W, H), Image.LANCZOS)
            if mask is not None:
                mask = mask.resize((W, H), Image.BILINEAR)
        a = np.asarray(im, dtype=np.float32) / 255.0
        if mask is not None:  # 사람 바깥 = 흰 배경
            m = np.asarray(mask, dtype=np.float32)[..., None] / 255.0
            a = a * m + (1 - m)
        fx = fr.get("fl_x", tj.get("fl_x")) * (W / fr.get("w", tj.get("w", W0)))
        fy = fr.get("fl_y", tj.get("fl_y")) * (H / fr.get("h", tj.get("h", H0)))
        cx = fr.get("cx", tj.get("cx")) * (W / fr.get("w", tj.get("w", W0)))
        cy = fr.get("cy", tj.get("cy")) * (H / fr.get("h", tj.get("h", H0)))
        Ks.append([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        m = np.array(fr["transform_matrix"], dtype=np.float32)
        m[:3, 1:3] *= -1  # OpenGL(y 위, z 뒤) → OpenCV(y 아래, z 앞)
        c2ws.append(m)
        imgs.append(torch.from_numpy((a * 255).astype(np.uint8)).to(device))
        # 사진이 실제로 있는 영역만 학습 (크롭이 화면 밖으로 나간 부분 제외)
        vm = torch.ones(H, W, 1, dtype=torch.bool)
        cv = fr.get("crop_valid")
        if cv:
            sx, sy = W / fr.get("w", W0), H / fr.get("h", H0)
            vm[:] = False
            vm[max(0, int(math.ceil(cv[1] * sy))):int(cv[3] * sy), max(0, int(math.ceil(cv[0] * sx))):int(cv[2] * sx)] = True
        valid.append(vm.to(device))
        weights.append(float(fr.get("weight", 1.0)))
        syn.append(bool(fr.get("synthetic")))
    Ks = torch.tensor(Ks, dtype=torch.float32, device=device)
    c2ws = torch.from_numpy(np.stack(c2ws)).to(device)
    return imgs, Ks, c2ws, valid, weights, syn


def _load_points(path: Path):
    v = PlyData.read(str(path))["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    names = v.data.dtype.names
    if "red" in names:
        rgb = np.stack([v["red"], v["green"], v["blue"]], axis=1).astype(np.float32) / 255.0
    else:
        rgb = np.full_like(xyz, 0.5)
    return xyz, rgb


def _knn_dist(x: torch.Tensor, k: int = 3) -> torch.Tensor:
    out = []
    for i in range(0, len(x), 4096):
        d = torch.cdist(x[i:i + 4096], x)
        out.append(d.topk(k + 1, largest=False).values[:, 1:].mean(1))
    return torch.cat(out)


def _ssim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a, b: [1,3,H,W] 0~1"""
    g = torch.exp(-((torch.arange(11, device=a.device) - 5) ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum())
    w = (g[:, None] * g[None, :]).expand(3, 1, 11, 11).contiguous()
    f = lambda x: F.conv2d(x, w, padding=5, groups=3)  # noqa: E731
    mu_a, mu_b = f(a), f(b)
    s_a, s_b, s_ab = f(a * a) - mu_a ** 2, f(b * b) - mu_b ** 2, f(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_a + s_b + c2))).mean()


def _rodrigues(r: torch.Tensor) -> torch.Tensor:
    """[C,3] 축-각 → [C,3,3]"""
    th = r.norm(dim=1, keepdim=True).clamp_min(1e-8)
    k = r / th
    K = torch.zeros(len(r), 3, 3, device=r.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    th = th[..., None]
    return torch.eye(3, device=r.device)[None] + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


def train(data: Path, out_ply: Path, iters: int = 5000,
          report: Optional[Callable[[int, int, str], None]] = None) -> dict:
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy

    import os
    dev = torch.device(os.environ.get("GS_DEVICE", "cuda"))
    torch.manual_seed(0)
    imgs, Ks, c2ws, valid, weights, syn = _load_dataset(data, dev, int(os.environ.get("GS_MAX_SIDE", "1280")))
    C = len(imgs)
    tj = json.loads((data / "transforms.json").read_text())
    xyz, rgb = _load_points(data / tj.get("ply_file_path", "points.ply"))

    centers = c2ws[:, :3, 3]
    scene_scale = float((centers - centers.mean(0)).norm(dim=1).max()) * 1.1

    means = torch.from_numpy(xyz).to(dev)
    dist = _knn_dist(means).clamp_min(1e-7)
    N = len(means)
    sh_deg = 3
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(means),
        "scales": torch.nn.Parameter(torch.log(dist)[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.tensor([1.0, 0, 0, 0], device=dev).repeat(N, 1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((N,), 0.1, device=dev))),
        "sh0": torch.nn.Parameter(((torch.from_numpy(rgb).to(dev) - 0.5) / SH_C0)[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(N, (sh_deg + 1) ** 2 - 1, 3, device=dev)),
    })
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    mean_sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / iters))

    strategy = DefaultStrategy(
        refine_start_iter=min(300, iters // 5), refine_stop_iter=int(iters * 0.75), refine_every=100,
        reset_every=max(1500, iters // 2 + 1), verbose=False,
    )
    strategy.check_sanity(params, opts)
    state = strategy.initialize_state(scene_scale=scene_scale)

    # 카메라 자세 보정 (앱의 추정 자세를 조금씩 바로잡음)
    pose = torch.nn.Parameter(torch.zeros(C, 6, device=dev))
    pose_opt = torch.optim.Adam([pose], lr=1e-4, weight_decay=1e-6)
    pose_start = min(500, iters // 10)

    bg = torch.ones(1, 3, device=dev)
    t0 = time.time()
    save_every = int(os.environ.get("GS_SAVE_EVERY", "0"))
    order = torch.randperm(C).tolist()
    for step in range(iters):
        if not order:
            order = torch.randperm(C).tolist()
        ci = order.pop()
        gt = imgs[ci].float()[None] / 255.0
        H, W = gt.shape[1:3]
        c2w = c2ws[ci:ci + 1]
        if step >= pose_start and not syn[ci]:  # AI 보조 사진은 자세 고정
            dR = _rodrigues(pose[ci:ci + 1, :3])
            adj = torch.eye(4, device=dev)[None].clone()
            adj[:, :3, :3] = dR
            adj[:, :3, 3] = pose[ci:ci + 1, 3:] * scene_scale * 0.1
            c2w = c2w @ adj
        viewmat = torch.linalg.inv(c2w)
        deg = min(sh_deg, step // 1000)
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        render, alpha, info = rasterization(
            params["means"], F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]), colors, viewmat, Ks[ci:ci + 1], W, H,
            sh_degree=deg, backgrounds=bg, packed=False, absgrad=False,
        )
        strategy.step_pre_backward(params, opts, state, step, info)
        pred = torch.where(valid[ci][None], render[..., :3], gt)  # 사진 밖은 비교하지 않음
        l1 = (pred - gt).abs().mean()
        ssim = _ssim(pred.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2))
        loss = weights[ci] * (0.8 * l1 + 0.2 * (1 - ssim))
        loss = loss + 0.01 * torch.sigmoid(params["opacities"]).mean() + 0.01 * torch.exp(params["scales"]).mean() / scene_scale
        loss.backward()
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        if step >= pose_start:
            pose_opt.step()
        pose_opt.zero_grad(set_to_none=True)
        mean_sched.step()
        strategy.step_post_backward(params, opts, state, step, info, packed=False)
        if report and (step % 50 == 0 or step == iters - 1):
            psnr = -10 * math.log10(max(1e-10, float(((pred.detach() - gt) ** 2).mean())))
            report(step + 1, iters, f"{step + 1}/{iters} · 선명도 {psnr:.1f}dB · 점 {len(params['means']):,}개 · {time.time() - t0:.0f}초")
        if save_every and (step + 1) % save_every == 0 and step + 1 < iters:  # 중간 저장 (끊겨도 결과가 남게)
            _save_ply(params, out_ply)

    _save_ply(params, out_ply)
    return {"gaussians": len(params["means"]), "seconds": round(time.time() - t0, 1), "frames": C}


@torch.no_grad()
def _save_ply(p, path: Path):
    means = p["means"].detach().cpu().numpy()
    N = len(means)
    sh0 = p["sh0"].detach().transpose(1, 2).reshape(N, -1).cpu().numpy()
    shN = p["shN"].detach().transpose(1, 2).reshape(N, -1).cpu().numpy()  # 채널별로 묶음 (표준 순서)
    cols = [("x", means[:, 0]), ("y", means[:, 1]), ("z", means[:, 2])]
    cols += [(n, np.zeros(N, np.float32)) for n in ("nx", "ny", "nz")]
    cols += [(f"f_dc_{i}", sh0[:, i]) for i in range(3)]
    cols += [(f"f_rest_{i}", shN[:, i]) for i in range(shN.shape[1])]
    cols += [("opacity", p["opacities"].detach().cpu().numpy())]
    sc = p["scales"].detach().cpu().numpy()
    cols += [(f"scale_{i}", sc[:, i]) for i in range(3)]
    q = F.normalize(p["quats"].detach(), dim=-1).cpu().numpy()
    cols += [(f"rot_{i}", q[:, i]) for i in range(4)]
    arr = np.zeros(N, dtype=[(n, "f4") for n, _ in cols])
    for n, v in cols:
        arr[n] = v
    PlyData([PlyElement.describe(arr, "vertex")], text=False).write(str(path))


if __name__ == "__main__":
    import sys
    r = train(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 5000,
              lambda s, t, m: print(m, flush=True) if s % 500 == 0 or s == t else None)
    print(r)
