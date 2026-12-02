"""
영상에 안 찍힌 옆머리·뒤통수를 AI 로 채우기

1) 가장 정면인 사진 한 장 → TRELLIS(Microsoft, MIT)로 360° 3D 머리 생성
2) 생성된 머리의 정면을 렌더해서 얼굴 점(MediaPipe) 468개를 찾고,
   앱이 잰 '내 얼굴 점'에 크기·회전·위치를 맞춤 (실제 얼굴 기준으로 정렬)
3) 실제 영상이 없는 각도(옆·뒤)에서만 그 머리를 렌더해 '보조 사진'으로 데이터셋에 추가
   → 학습에서는 실제 사진을 우선하고(가중치 높음), 빈 곳만 AI 사진이 채움

GPU(Colab)에서 실행. TRELLIS 가 없으면 아무것도 하지 않음(실제 사진만으로 학습).
"""
import json
import math
import os
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from plyfile import PlyData, PlyElement

SH_C0 = 0.28209479177387814
TRELLIS_DIR = os.environ.get("TRELLIS_DIR", "/content/TRELLIS")
FACE_MODEL = os.environ.get("FACE_MODEL", str(Path(__file__).resolve().parent.parent / "public/mediapipe/face_landmarker.task"))
SYN_WEIGHT = 0.35  # AI 보조 사진의 학습 비중 (실제 사진 = 1)


def available() -> bool:
    return Path(TRELLIS_DIR, "trellis").exists()


# ---------------------------------------------------------------- 가우시안 입출력
def load_gaussians(path: Path, device):
    v = PlyData.read(str(path))["vertex"].data
    g = lambda *n: torch.tensor(np.stack([v[k] for k in n], 1), dtype=torch.float32, device=device)  # noqa: E731
    return {
        "means": g("x", "y", "z"),
        "scales": g("scale_0", "scale_1", "scale_2"),  # log
        "quats": F.normalize(g("rot_0", "rot_1", "rot_2", "rot_3"), dim=-1),
        "opacities": g("opacity")[:, 0],  # logit
        "sh0": g("f_dc_0", "f_dc_1", "f_dc_2"),
    }


def render(gs, viewmat, K, W, H, raster, bg=1.0):
    """RGB, 불투명도, 깊이 (깊이는 카메라 z 를 색으로 렌더해서 구함 — 어떤 래스터라이저든 동작)"""
    means = gs["means"]
    sc, q, op = torch.exp(gs["scales"]), gs["quats"], torch.sigmoid(gs["opacities"])
    col = (gs["sh0"] * SH_C0 + 0.5).clamp(0, 1)
    dev = means.device
    vm, Kb = viewmat[None].to(dev), K[None].to(dev)
    rgb, alpha, _ = raster(means, q, sc, op, col, vm, Kb, W, H, sh_degree=None,
                           backgrounds=torch.full((1, 3), bg, device=dev))
    z = (means @ viewmat[:3, :3].T.to(dev) + viewmat[:3, 3].to(dev))[:, 2:3].repeat(1, 3)
    dz, a2, _ = raster(means, q, sc, op, z, vm, Kb, W, H, sh_degree=None, backgrounds=torch.zeros(1, 3, device=dev))
    depth = dz[0, ..., 0] / alpha[0, ..., 0].clamp_min(1e-6)
    return rgb[0].clamp(0, 1), alpha[0, ..., 0], depth


def look_at(campos, target, up):
    fwd = F.normalize(target - campos, dim=0)
    right = F.normalize(torch.cross(fwd, up, dim=0), dim=0)  # OpenCV: x 오른쪽, y 아래, z 앞
    down = torch.cross(fwd, right, dim=0)
    R = torch.stack([right, down, fwd])
    vm = torch.eye(4)
    vm[:3, :3] = R
    vm[:3, 3] = -R @ campos
    return vm


# ---------------------------------------------------------------- 얼굴 점
_lm = None


def detect(img: np.ndarray):
    """img: HxWx3 uint8 → (468,3) 정규화 좌표 또는 None"""
    global _lm
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
    if _lm is None:
        _lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=FACE_MODEL), num_faces=1))
    r = _lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
    if not r.face_landmarks:
        return None
    return np.array([[p.x, p.y, p.z] for p in r.face_landmarks[0][:468]], dtype=np.float64)


def umeyama(src: np.ndarray, dst: np.ndarray):
    """dst ≈ s R src + t (최소제곱)"""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


def robust_similarity(src, dst, iters=4, keep=0.8):
    idx = np.arange(len(src))
    for _ in range(iters):
        s, R, t = umeyama(src[idx], dst[idx])
        res = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
        idx = np.argsort(res)[: int(len(src) * keep)]
    return s, R, t, float(np.median(res))


def quat_from_mat(R):
    """회전행렬 → (w,x,y,z)"""
    t = np.trace(R)
    if t > 0:
        k = math.sqrt(t + 1.0) * 2
        q = [0.25 * k, (R[2, 1] - R[1, 2]) / k, (R[0, 2] - R[2, 0]) / k, (R[1, 0] - R[0, 1]) / k]
    else:
        i = int(np.argmax(np.diag(R)))
        j, l = (i + 1) % 3, (i + 2) % 3
        k = math.sqrt(1.0 + R[i, i] - R[j, j] - R[l, l]) * 2
        q = [0.0, 0.0, 0.0, 0.0]
        q[0] = (R[l, j] - R[j, l]) / k
        q[1 + i] = 0.25 * k
        q[1 + j] = (R[j, i] + R[i, j]) / k
        q[1 + l] = (R[l, i] + R[i, l]) / k
    return np.array(q) / np.linalg.norm(q)


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _landmarks3d(gs, vm, K, size, raster):
    """렌더 → 얼굴 점 → 깊이로 3D 위치 (월드). 얼굴이 없으면 None"""
    with torch.no_grad():
        rgb, alpha, depth = render(gs, vm, K, size, size, raster)
    lm = detect((rgb.cpu().numpy() * 255).astype(np.uint8))
    if lm is None:
        return None
    depth, alpha = depth.cpu(), alpha.cpu()
    # 똑바로 선 얼굴만 (거꾸로/누운 얼굴은 점 순서가 틀어져 정렬이 뒤집힘)
    if lm[152, 1] <= lm[10, 1] or lm[263, 0] <= lm[33, 0]:
        return None
    yaw = abs(math.degrees(math.atan2(lm[454, 2] - lm[234, 2], lm[454, 0] - lm[234, 0])))
    ev = (lm[263, :2] - lm[33, :2]) * size
    roll = abs(math.degrees(math.atan2(ev[1], ev[0])))
    c2w = torch.linalg.inv(vm).numpy()
    Kn = K.numpy()
    pts, ok = [], []
    for i in range(468):
        u, v = lm[i, 0] * size, lm[i, 1] * size
        ui, vi = int(min(size - 1, max(0, u))), int(min(size - 1, max(0, v)))
        z = float(depth[vi, ui])
        ok.append(bool(alpha[vi, ui] > 0.5 and z > 0))
        pc = np.array([(u - Kn[0, 2]) / Kn[0, 0] * z, (v - Kn[1, 2]) / Kn[1, 1] * z, z, 1.0])
        pts.append((c2w @ pc)[:3])
    return np.array(pts), np.array(ok), yaw + roll


def _apply(gs, s, R, t):
    means = gs["means"]
    Rt = torch.tensor(R, dtype=torch.float32, device=means.device)
    out = dict(gs)
    out["means"] = (means @ Rt.T) * s + torch.tensor(t, dtype=torch.float32, device=means.device)
    out["scales"] = gs["scales"] + math.log(s)
    qR = torch.tensor(quat_from_mat(R), dtype=torch.float32, device=means.device)
    out["quats"] = F.normalize(quat_mul(qR.expand_as(gs["quats"]), gs["quats"]), dim=-1)
    return out


def align_to_face(gs, target_lm: np.ndarray, raster, front_vm=None, front_K=None, size=256):
    """
    생성된 머리를 내 얼굴 점에 맞춤
    1) 대략: 여러 방향에서 렌더해 얼굴이 가장 정면으로 잡히는 방향에서 맞춤
    2) 정밀: 맞춘 머리를 '실제 정면 카메라'로 다시 렌더 → 정면 얼굴 점으로 다시 맞춤 (2번 반복)
    """
    means = gs["means"]
    op = torch.sigmoid(gs["opacities"])
    c = means[op > 0.3].median(0).values.cpu()
    ext = float((means[op > 0.3].cpu() - c).norm(dim=1).quantile(0.95))
    f = size * 1.2
    K = torch.tensor([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]], dtype=torch.float32)
    axes = [torch.tensor(a, dtype=torch.float32) for a in
            ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1])]
    dirs = [F.normalize(torch.tensor([x, y, z], dtype=torch.float32), dim=0)
            for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)]
    best = None
    for d in dirs:
        for up in axes:
            if abs(float(d @ up)) > 0.75:
                continue
            r = _landmarks3d(gs, look_at(c + d * ext * 2.6, c, up), K, size, raster)
            if r is not None and r[1].sum() >= 200 and (best is None or r[2] < best[2]):
                best = r
    if best is None:
        raise RuntimeError("생성된 머리에서 얼굴을 찾지 못했어요")
    pts, ok, score = best
    s, R, t, err = robust_similarity(pts[ok], target_lm[ok])
    gs = _apply(gs, s, R, t)
    total_s = s
    if front_vm is not None:
        for _ in range(3):
            r = _landmarks3d(gs, front_vm, front_K, size * 2, raster)
            if r is None or r[1].sum() < 200:
                break
            pts, ok, score = r
            s, R, t, err = robust_similarity(pts[ok], target_lm[ok])
            gs = _apply(gs, s, R, t)
            total_s *= s
    return gs, {"scale": total_s, "median_err": err, "front_score": score}


# ---------------------------------------------------------------- 데이터셋에 보조 사진 추가
def run_trellis(img: Image.Image, out_ply: Path):
    os.environ.setdefault("ATTN_BACKEND", "xformers")
    os.environ.setdefault("SPCONV_ALGO", "native")
    if TRELLIS_DIR not in sys.path:
        sys.path.insert(0, TRELLIS_DIR)
    from trellis.pipelines import TrellisImageTo3DPipeline
    pipe = TrellisImageTo3DPipeline.from_pretrained("JeffreyXiang/TRELLIS-image-large")
    pipe.cuda()
    out = pipe.run(img, seed=1, formats=["gaussian"])
    out["gaussian"][0].save_ply(str(out_ply))
    del pipe
    torch.cuda.empty_cache()


def fill(data: Path, raster=None, generated_ply: Optional[Path] = None,
         report: Optional[Callable[[str], None]] = None) -> int:
    """데이터셋 폴더에 AI 보조 사진을 추가. 추가한 장 수를 돌려줌"""
    say = report or (lambda m: None)
    if raster is None:
        from gsplat import rasterization as raster
    lm_path = data / "landmarks.json"
    if not lm_path.exists():
        return 0
    target = np.array(json.loads(lm_path.read_text()), dtype=np.float64)
    tj = json.loads((data / "transforms.json").read_text())
    frames = [f for f in tj["frames"] if not f.get("synthetic")]

    def c2w_cv(fr):
        m = np.array(fr["transform_matrix"], dtype=np.float64)
        m[:3, 1:3] *= -1
        return m

    def yaw_of(m):  # 카메라가 머리를 바라보는 방향의 좌우 각도 (월드 y 축 기준)
        p = m[:3, 3]
        return math.degrees(math.atan2(p[0], -p[2]))

    yaws = [yaw_of(c2w_cv(f)) for f in frames]
    fi = int(np.argmin(np.abs(yaws)))
    front = frames[fi]

    # 1) 정면 사진 → 배경(흰색) 제거한 RGBA
    if generated_ply is None:
        im = np.asarray(Image.open(data / front["file_path"]).convert("RGB")).astype(np.float32)
        a = ((255 * 3 - im.sum(-1)) > 30).astype(np.uint8) * 255
        rgba = Image.fromarray(np.concatenate([im.astype(np.uint8), a[..., None]], -1), "RGBA")
        generated_ply = data / "ai_head.ply"
        say("AI 가 옆·뒷머리를 만드는 중…")
        run_trellis(rgba, generated_ply)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gs = load_gaussians(generated_ply, dev)
    say("만든 머리를 내 얼굴 위치에 맞추는 중…")
    m0 = c2w_cv(front)
    sz = 512
    sc = sz / float(front["w"])
    fK = torch.tensor([[front["fl_x"] * sc, 0, front["cx"] * sc], [0, front["fl_y"] * sc, front["cy"] * sc], [0, 0, 1]], dtype=torch.float32)
    gs, info = align_to_face(gs, target, raster, torch.tensor(np.linalg.inv(m0), dtype=torch.float32), fK, sz // 2)
    (data / "ai_fill.json").write_text(json.dumps(info))

    # 2) 실제 영상이 없는 각도에서만 렌더
    W, H = int(front["w"]), int(front["h"])
    K = torch.tensor([[front["fl_x"], 0, front["cx"]], [0, front["fl_y"], front["cy"]], [0, 0, 1]], dtype=torch.float32)
    (data / "images").mkdir(exist_ok=True)
    added = 0
    for yaw in range(0, 360, 15):
        y = ((yaw + 180) % 360) - 180
        if min(abs(((y - r + 180) % 360) - 180) for r in yaws) < 20:
            continue  # 실제 사진이 있는 각도
        a = math.radians(yaws[fi] - y)  # 정면 카메라를 머리 중심으로 돌려 해당 각도로
        Ry = np.array([[math.cos(a), 0, math.sin(a), 0], [0, 1, 0, 0], [-math.sin(a), 0, math.cos(a), 0], [0, 0, 0, 1]])
        c2w = Ry @ m0
        vm = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32)
        with torch.no_grad():
            rgb, _, _ = render(gs, vm, K, W, H, raster)
        name = f"images/ai_{yaw:03d}.jpg"
        Image.fromarray((rgb.cpu().numpy() * 255).astype(np.uint8)).save(data / name, quality=93)
        gl = c2w.copy()
        gl[:3, 1:3] *= -1
        tj["frames"].append({**{k: front[k] for k in ("fl_x", "fl_y", "cx", "cy", "w", "h")},
                             "file_path": name, "transform_matrix": gl.tolist(),
                             "synthetic": True, "weight": SYN_WEIGHT})
        added += 1

    # 3) 초기 점구름에 생성 머리의 점 추가 (뒤통수 쪽 학습 시작점)
    op = torch.sigmoid(gs["opacities"])
    sel = (op > 0.5).nonzero().squeeze(1)
    sel = sel[torch.randperm(len(sel))[:15000]]
    pts = gs["means"][sel].cpu().numpy()
    col = ((gs["sh0"][sel] * SH_C0 + 0.5).clamp(0, 1) * 255).cpu().numpy().astype(np.uint8)
    pp = data / tj.get("ply_file_path", "points.ply")
    v = PlyData.read(str(pp))["vertex"].data
    arr = np.zeros(len(v) + len(pts), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for k in ("x", "y", "z"):
        arr[k][: len(v)] = v[k]
    for k in ("red", "green", "blue"):
        arr[k][: len(v)] = v[k] if k in v.dtype.names else 128
    arr["x"][len(v):], arr["y"][len(v):], arr["z"][len(v):] = pts[:, 0], pts[:, 1], pts[:, 2]
    arr["red"][len(v):], arr["green"][len(v):], arr["blue"][len(v):] = col[:, 0], col[:, 1], col[:, 2]
    PlyData([PlyElement.describe(arr, "vertex")], text=False).write(str(pp))

    (data / "transforms.json").write_text(json.dumps(tj))
    return added
