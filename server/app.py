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

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

import pipeline
import tryon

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
            opts = json.loads((d / "opts.json").read_text()) if (d / "opts.json").exists() else {}
            pipeline.run_job(d, lambda s, p, m: write_status(d, s, p, m), raw=bool(opts.get("raw")), iters=int(opts.get("iters", 0)))
            write_status(d, "done", 1.0, "완료")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            write_status(d, "error", 0.0, str(e)[:300])
        finally:
            work.task_done()


threading.Thread(target=worker, daemon=True).start()


@app.get("/health")
def health():
    return {"ok": True, "queued": work.qsize(), "fake": pipeline.FAKE_TRAIN, "trainer": pipeline.TRAINER, "tryon": tryon.available()}


@app.post("/jobs", dependencies=[Depends(check_key)])
async def create_job(file: UploadFile = File(...), raw: str = Form("0"), iters: str = Form("0")):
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
    (d / "opts.json").write_text(json.dumps({"raw": raw == "1", "iters": max(0, min(30000, int(iters) if iters.isdigit() else 0))}))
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


# ---------------- 실사 가상 피팅 ----------------
TRYON = DATA_DIR / "tryon"
TRYON.mkdir(parents=True, exist_ok=True)
tryon_q: "queue.Queue[str]" = queue.Queue()


def tryon_worker():
    while True:
        tid = tryon_q.get()
        d = TRYON / tid
        try:
            write_status(d, "running", 0.3, "입히는 중")
            tryon.run_tryon(d / "person.jpg", d / "garment.jpg", (d / "category.txt").read_text(), d / "result.jpg")
            write_status(d, "done", 1.0, "완료")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            write_status(d, "error", 0.0, str(e)[:300])
        finally:
            # 개인정보: 원본 사진은 바로 삭제
            for n in ("person.jpg", "garment.jpg"):
                (d / n).unlink(missing_ok=True)
            tryon_q.task_done()


threading.Thread(target=tryon_worker, daemon=True).start()


def tryon_dir(tid: str) -> Path:
    if not tid.isalnum() or len(tid) > 64:
        raise HTTPException(400, "잘못된 작업 ID")
    d = TRYON / tid
    if not d.exists():
        raise HTTPException(404, "작업이 없어요")
    return d


@app.post("/tryon", dependencies=[Depends(check_key)])
async def create_tryon(person: UploadFile = File(...), garment: UploadFile = File(...), category: str = Form("one-pieces")):
    tid = secrets.token_hex(12)
    d = TRYON / tid
    d.mkdir(parents=True)
    (d / "person.jpg").write_bytes(await person.read())
    (d / "garment.jpg").write_bytes(await garment.read())
    (d / "category.txt").write_text(category)
    write_status(d, "queued", 0.0, f"대기 중 (앞에 {tryon_q.qsize()}개)")
    tryon_q.put(tid)
    return {"id": tid}


@app.get("/tryon/{tid}", dependencies=[Depends(check_key)])
def get_tryon(tid: str):
    return json.loads((tryon_dir(tid) / "status.json").read_text())


@app.get("/tryon/{tid}/result.jpg", dependencies=[Depends(check_key)])
def get_tryon_result(tid: str):
    p = tryon_dir(tid) / "result.jpg"
    if not p.exists():
        raise HTTPException(404, "아직 결과가 없어요")
    return FileResponse(p, media_type="image/jpeg")
