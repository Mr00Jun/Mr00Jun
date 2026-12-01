"""
실사 가상 피팅 (FASHN VTON v1.5, Apache-2.0) — 내 전신 사진 + 옷 사진 → 입은 사진
가중치(~2GB)는 Docker 빌드 때 /weights 로 받아 둠. 파이프라인은 첫 요청 때 한 번만 GPU 에 올림.
"""
import os
import threading
from pathlib import Path

from PIL import Image

WEIGHTS = os.environ.get("VTON_WEIGHTS", "/weights")
_pipe = None
_lock = threading.Lock()


def available() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("fashn_vton") is not None and Path(WEIGHTS).exists()
    except Exception:  # noqa: BLE001
        return False


def _pipeline():
    global _pipe
    with _lock:
        if _pipe is None:
            from fashn_vton import TryOnPipeline  # 무거운 import 는 필요할 때만
            _pipe = TryOnPipeline(weights_dir=WEIGHTS)
    return _pipe


def run_tryon(person: Path, garment: Path, category: str, out: Path) -> None:
    if category not in ("tops", "bottoms", "one-pieces"):
        category = "one-pieces"
    result = _pipeline()(
        person_image=Image.open(person).convert("RGB"),
        garment_image=Image.open(garment).convert("RGB"),
        category=category,
    )
    result.images[0].convert("RGB").save(out, quality=93)
