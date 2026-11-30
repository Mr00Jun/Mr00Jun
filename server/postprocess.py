"""
학습된 3D 가우시안(.ply)을 앱 좌표계로 되돌리고 머리 부분만 남긴다.

- nerfstudio 는 학습 전에 카메라/점을 정규화(회전·이동·스케일)한다(dataparser_transforms.json).
  내보낸 가우시안이 정규화 좌표라면 역변환해서 '정면 크롭 좌표(앱 좌표)'로 돌려놓는다.
  (버전에 따라 이미 원래 좌표일 수도 있어서, 입력 점구름과 더 잘 맞는 쪽을 자동 선택)
- 턱 아래(목/어깨)와 머리에서 멀리 떨어진 부유물(floater)을 제거한다.
"""
import json
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(w,x,y,z) 쿼터니언 곱 a⊗b, a 는 (4,), b 는 (N,4)"""
    aw, ax, ay, az = a
    bw, bx, by, bz = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=1)


def mat_to_quat(m: np.ndarray) -> np.ndarray:
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    i = int(np.argmax(np.diag(m)))
    if i == 0:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        return np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    if i == 1:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        return np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
    return np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])


def load_points(path: Path) -> np.ndarray:
    v = PlyData.read(str(path))["vertex"]
    return np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)


def fit_score(cloud: np.ndarray, ref: np.ndarray) -> float:
    """두 점구름의 중심/크기 차이 (작을수록 잘 맞음)"""
    c1, c2 = np.median(cloud, axis=0), np.median(ref, axis=0)
    s1 = np.median(np.linalg.norm(cloud - c1, axis=1)) + 1e-9
    s2 = np.median(np.linalg.norm(ref - c2, axis=1)) + 1e-9
    return float(np.linalg.norm(c1 - c2) / s2 + abs(np.log(s1 / s2)))


def run(splat_ply: Path, transforms_json: Path, input_points: Path, meta_json: Path, out_ply: Path) -> dict:
    ply = PlyData.read(str(splat_ply))
    v = ply["vertex"].data
    names = v.dtype.names
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    ref = load_points(input_points)

    # ---- 1) 정규화 좌표 → 원래(앱) 좌표 ----
    undo = False
    R = np.eye(3); t = np.zeros(3); scale = 1.0
    if transforms_json.exists():
        tr = json.loads(transforms_json.read_text())
        T = np.array(tr["transform"], dtype=np.float64)  # 3x4
        R, t, scale = T[:, :3], T[:, 3], float(tr["scale"])
        restored = ((xyz / scale) - t) @ R  # Rᵀ(x/s - t) 의 행벡터 표현
        undo = fit_score(restored, ref) < fit_score(xyz, ref)
        if undo:
            xyz = restored

    out = {n: np.array(v[n]) for n in names}
    out["x"], out["y"], out["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if undo:
        qinv = mat_to_quat(R.T)
        if all(f"rot_{i}" in names for i in range(4)):
            q = np.stack([out[f"rot_{i}"] for i in range(4)], axis=1).astype(np.float64)
            q = quat_mul(qinv, q)
            for i in range(4):
                out[f"rot_{i}"] = q[:, i]
        for i in range(3):
            k = f"scale_{i}"
            if k in names:
                out[k] = out[k] - np.log(scale)  # 로그 스케일

    # ---- 2) 머리만 남기기 (앱 좌표: x 오른쪽, y 아래, z 카메라 반대) ----
    meta = json.loads(meta_json.read_text())
    c = np.array(meta["center"], dtype=np.float64)
    chin_y = float(meta["chinY"])
    radius = float(meta["radius"])
    d = np.linalg.norm((xyz - c) / np.array([1.0, 1.15, 1.0]), axis=1)
    keep = (d < radius) & (xyz[:, 1] < chin_y + float(meta.get("neckMargin", 0.03)))
    # 거의 투명한 가우시안 제거
    if "opacity" in names:
        keep &= (1 / (1 + np.exp(-np.asarray(out["opacity"], dtype=np.float64)))) > 0.03

    arr = np.empty(int(keep.sum()), dtype=v.dtype)
    for n in names:
        arr[n] = np.asarray(out[n])[keep]
    PlyData([PlyElement.describe(arr, "vertex")], text=False).write(str(out_ply))
    return {"input": int(len(xyz)), "kept": int(keep.sum()), "undo_dataparser": bool(undo)}


if __name__ == "__main__":
    a = [Path(p) for p in sys.argv[1:6]]
    print(json.dumps(run(*a)))
