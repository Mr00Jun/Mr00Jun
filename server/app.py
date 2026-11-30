"""
FitMe 실사 머리 서버 API

  POST   /jobs            스캔 zip 업로드 → {"id"}        (헤더 X-Access-Key 필요)
  GET    /jobs/{id}       진행 상태 {"status","progress","message"}
  GET    /jobs/{id}/head.ply   결과 (3D 가우시안, 머리만)
  DELETE /jobs/{id}       결과 삭제
  GET    /health

환경변수
  ACCESS_KEY      앱에 입력할 접근 키 (필수, 아무 긴 문자열)
  ALLOW_ORIGINS   앱 주소 (쉼표 구분). 예) https://mr00jun.github.io
  DATA_DIR        작업 폴더 (기본 /data)
  MAX_ITERS       학습 반복 수 (기본 7000, 높을수록 선명하지만 오래 걸림)
  KEEP_INPUTS     1 이면 원본 사진 보관 (기본 0 = 학습 후 삭제)
"""
import json
import os
import queue
import secrets
import threading
import time
import traceback
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

import pipeline

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
JOBS = DATA_DIR / "jobs"
JOBS.mkdir(parents=True, exist_ok=True)
ACCESS_KEY = os.environ.get("ACCESS_KEY", "")
MAX_UPLOAD = 200 * 1024 * 1024

app = FastAPI(title="FitMe head server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("ALLOW_ORIGINS", "*").split(",") if o.strip()],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["X-Access-Key", "Content-Type"],
)

work: "queue.Queue[str]" = queue.Queue()


def check_key(x_access_key: str = Header(default="")):
    if not ACCESS_KEY:
        raise HTTPException(500, "서버에 ACCESS_KEY 가 설정되지 않았어요")
    if not secrets.compare_digest(x_access_key, ACCESS_KEY):
        raise HTTPException(401, "접근 키가 올바르지 않아요")


def job_dir(job_id: str) -> Path:
    if not job_id.isalnum() or len(job_id) > 64:
        raise HTTPException(400, "잘못된 작업 ID")
    d = JOBS / job_id
    if not d.exists():
        raise HTTPException(404, "작업이 없어요")
    return d


def write_status(d: Path, status: str, progress: float, message: str):
    (d / "status.json").write_text(json.dumps(
        {"status": status, "progress": round(progress, 3), "message": message, "updated": time.time()},
        ensure_ascii=False,
    ))


def worker():
    while True:
        job_id = work.get()
        d = JOBS / job_id
        try:
            pipeline.run_job(d, lambda s, p, m: write_status(d, s, p, m))
            write_status(d, "done", 1.0, "완료")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            write_status(d, "error", 0.0, str(e)[:300])
        finally:
            work.task_done()


threading.Thread(target=worker, daemon=True).start()


@app.get("/health")
def health():
    return {"ok": True, "queued": work.qsize(), "fake": pipeline.FAKE_TRAIN}


@app.post("/jobs", dependencies=[Depends(check_key)])
async def create_job(file: UploadFile = File(...)):
    job_id = secrets.token_hex(12)
    d = JOBS / job_id
    d.mkdir(parents=True)
    size = 0
    with open(d / "input.zip", "wb") as f:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD:
                raise HTTPException(413, "파일이 너무 커요")
            f.write(chunk)
    write_status(d, "queued", 0.0, f"대기 중 (앞에 {work.qsize()}개)")
    work.put(job_id)
    return {"id": job_id}


@app.get("/jobs/{job_id}", dependencies=[Depends(check_key)])
def get_job(job_id: str):
    d = job_dir(job_id)
    return json.loads((d / "status.json").read_text())


@app.get("/jobs/{job_id}/head.ply", dependencies=[Depends(check_key)])
def get_head(job_id: str):
    d = job_dir(job_id)
    p = d / "head.ply"
    if not p.exists():
        raise HTTPException(404, "아직 결과가 없어요")
    return FileResponse(p, media_type="application/octet-stream", filename="head.ply")


@app.delete("/jobs/{job_id}", dependencies=[Depends(check_key)])
def delete_job(job_id: str):
    import shutil
    shutil.rmtree(job_dir(job_id), ignore_errors=True)
    return {"deleted": True}
