"""
스캔 데이터(zip) → 3D 가우시안 학습(nerfstudio splatfacto) → 머리만 잘라낸 head.ply

zip 구성 (앱이 만들어 보냄):
  transforms.json   카메라 내부값/자세(OpenGL c2w), ply_file_path
  images/*.jpg      배경을 흰색으로 지운 머리 크롭
  points.ply        초기 점구름 (얼굴 랜드마크 + 머리 영역)
  meta.json         머리 중심/반지름/턱 높이 (자르기용)
"""
import json
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Callable

import postprocess

MAX_ITERS = int(os.environ.get("MAX_ITERS", "7000"))
FAKE_TRAIN = os.environ.get("FAKE_TRAIN") == "1"  # GPU 없이 API 흐름만 시험할 때
TRAINER = os.environ.get("TRAINER", "nerfstudio")  # "gsplat": 가벼운 자체 학습기 (Colab 용)


def _safe_extract(zf: zipfile.ZipFile, dest: Path):
    for m in zf.infolist():
        p = (dest / m.filename).resolve()
        if not str(p).startswith(str(dest.resolve())):
            raise ValueError("잘못된 zip 경로")
    zf.extractall(dest)


def run_job(job_dir: Path, report: Callable[[str, float, str], None], raw: bool = False, iters: int = 0) -> Path:
    """raw=True: 자르지 않은 전체 결과를 앱 좌표 그대로 돌려줌 (앱이 머리/몸을 직접 잘라 씀)"""
    data = job_dir / "data"
    out = job_dir / "out"
    data.mkdir(exist_ok=True)
    with zipfile.ZipFile(job_dir / "input.zip") as zf:
        _safe_extract(zf, data)
    tj = json.loads((data / "transforms.json").read_text())
    n = len(tj.get("frames", []))
    if n < 8:
        raise ValueError(f"프레임이 너무 적어요 ({n}장)")

    report("running", 0.02, f"{n}장으로 학습 시작")
    export_dir = job_dir / "export"
    export_dir.mkdir(exist_ok=True)
    splat = export_dir / "splat.ply"
    dp_json = None

    if TRAINER == "gsplat" and not FAKE_TRAIN:
        import gs_train
        total = iters or MAX_ITERS
        # 영상에 안 찍힌 옆·뒷머리를 AI 로 채움 (얼굴 데이터셋 + TRELLIS 가 설치돼 있을 때)
        if os.environ.get("AI_FILL", "1") != "0" and (data / "landmarks.json").exists():
            try:
                import ai_fill
                if ai_fill.available():
                    n_ai = ai_fill.fill(data, report=lambda m: report("running", 0.03, m))
                    report("running", 0.03, f"AI 보조 사진 {n_ai}장 추가")
            except Exception as e:  # noqa: BLE001 — 실패해도 실제 사진만으로 계속
                import traceback
                traceback.print_exc()
                report("running", 0.03, f"AI 채우기 건너뜀: {str(e)[:80]}")
        gs_train.train(data, splat, total, lambda s, t, m: report("running", 0.03 + 0.92 * s / t, m))
        result = job_dir / "head.ply"
        shutil.move(str(splat), result)
        _cleanup(job_dir, data, out, export_dir)
        return result

    if FAKE_TRAIN:
        # 시험용: 초기 점구름을 그대로 가우시안 형식으로 저장
        _fake_splat(data / "points.ply", splat)
        report("running", 0.9, "가짜 학습 완료")
    else:
        cmd = [
            "ns-train", "splatfacto",
            "--data", str(data),
            "--output-dir", str(out),
            "--max-num-iterations", str(MAX_ITERS),
            "--viewer.quit-on-train-completion", "True",
            "--vis", "tensorboard",
            "--pipeline.model.background-color", "white",
            "--pipeline.model.camera-optimizer.mode", "SO3xR3",
            "nerfstudio-data",
            "--orientation-method", "none",
            "--center-method", "none",
            "--auto-scale-poses", "True",
            "--eval-mode", "all",
        ]
        step_re = re.compile(r"(\d+)\s+\((\d+(?:\.\d+)?)%\)")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        log = []
        assert proc.stdout
        for line in proc.stdout:
            log.append(line)
            m = step_re.search(line)
            if m:
                report("running", 0.05 + 0.85 * float(m.group(2)) / 100, f"학습 중 {m.group(2)}%")
        if proc.wait() != 0:
            (job_dir / "train.log").write_text("".join(log[-400:]))
            raise RuntimeError("학습 실패 (train.log 참고)")
        configs = sorted(out.rglob("config.yml"))
        if not configs:
            raise RuntimeError("학습 결과(config.yml)를 찾지 못했어요")
        cfg = configs[-1]
        dp = cfg.parent / "dataparser_transforms.json"
        dp_json = dp if dp.exists() else None
        report("running", 0.92, "결과 내보내는 중")
        subprocess.run(["ns-export", "gaussian-splat", "--load-config", str(cfg), "--output-dir", str(export_dir)], check=True)
        found = sorted(export_dir.glob("*.ply"))
        if not found:
            raise RuntimeError("내보낸 .ply 가 없어요")
        splat = found[0]

    if raw:
        result = job_dir / "head.ply"
        shutil.move(str(splat), result)
        _cleanup(job_dir, data, out, export_dir)
        return result

    report("running", 0.96, "머리 부분만 정리하는 중")
    head = job_dir / "head.ply"
    stats = postprocess.run(
        splat, dp_json or job_dir / "_none.json", data / "points.ply", data / "meta.json", head,
    )
    (job_dir / "stats.json").write_text(json.dumps(stats))

    _cleanup(job_dir, data, out, export_dir)
    return head


def _cleanup(job_dir: Path, data: Path, out: Path, export_dir: Path):
    if os.environ.get("KEEP_INPUTS", "0") != "1":
        # 개인정보: 학습이 끝나면 원본 사진/중간 결과 삭제 (결과 .ply 만 남김)
        for p in [data, out, export_dir, job_dir / "input.zip"]:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.exists():
                p.unlink()


def _fake_splat(points_ply: Path, out: Path):
    import numpy as np
    from plyfile import PlyData, PlyElement

    v = PlyData.read(str(points_ply))["vertex"]
    n = len(v)
    dt = [(k, "f4") for k in ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
                              "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]]
    a = np.zeros(n, dtype=dt)
    a["x"], a["y"], a["z"] = v["x"], v["y"], v["z"]
    sh0 = 0.28209479177387814
    for i, c in enumerate(["red", "green", "blue"]):
        a[f"f_dc_{i}"] = (np.asarray(v[c], dtype=np.float32) / 255.0 - 0.5) / sh0
    a["opacity"] = 4.0
    for i in range(3):
        a[f"scale_{i}"] = np.log(0.004)
    a["rot_0"] = 1.0
    PlyData([PlyElement.describe(a, "vertex")], text=False).write(str(out))
