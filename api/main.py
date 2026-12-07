import os
import json
import uuid
import time
import threading
from datetime import datetime, timedelta
from typing import Optional

from fastapi import FastAPI, UploadFile, File, BackgroundTasks, Form, HTTPException, Depends
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from .schemas import Options, JobStatus
from .auth import require_api_key
from loguru import logger
from fastapi.staticfiles import StaticFiles


# ---------------- Env & Dirs ----------------
INPUT_DIR = os.getenv("INPUT_DIR", "./data/inputs")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./data/outputs")
JOBS_DIR = os.getenv("JOBS_DIR", "./data/jobs")
RESULT_TTL_HOURS = int(os.getenv("RESULT_TTL_HOURS", "48"))
MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "500"))

for d in [INPUT_DIR, OUTPUT_DIR, JOBS_DIR]:
    os.makedirs(d, exist_ok=True)

app = FastAPI(title="PrivacyVision (Batch-only)")
os.makedirs("ui", exist_ok=True)
app.mount("/ui", StaticFiles(directory="ui", html=True), name="ui")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- Job State ----------------
JOBS = {}

def _job_path(job_id: str) -> str:
    return os.path.join(JOBS_DIR, f"{job_id}.json")

def save_job(job: JobStatus):
    JOBS[job.job_id] = job.model_dump()
    with open(_job_path(job.job_id), "w") as f:
        json.dump(JOBS[job.job_id], f, indent=2)

def load_job(job_id: str) -> Optional[JobStatus]:
    if job_id in JOBS:
        return JobStatus(**JOBS[job_id])
    path = _job_path(job_id)
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        JOBS[job_id] = data
        return JobStatus(**data)
    return None

# -------- TTL Cleanup (runs every 30 min) --------
def _cleanup_once():
    try:
        ttl = int(os.getenv("RESULT_TTL_HOURS", "48"))
        cutoff = datetime.utcnow() - timedelta(hours=ttl)
        # uploaded inputs and rendered outputs
        for d in (INPUT_DIR, OUTPUT_DIR):
            for fname in os.listdir(d):
                p = os.path.join(d, fname)
                try:
                    st = os.stat(p)
                    if datetime.utcfromtimestamp(st.st_mtime) < cutoff:
                        os.remove(p)
                except Exception:
                    pass
        # jobs
        for fname in os.listdir(JOBS_DIR):
            if not fname.endswith(".json"):
                continue
            p = os.path.join(JOBS_DIR, fname)
            try:
                with open(p) as f:
                    data = json.load(f)
                status = data.get("status")
                mtime = datetime.utcfromtimestamp(os.stat(p).st_mtime)
                if status in ("done", "failed") and mtime < cutoff:
                    os.remove(p)
            except Exception:
                pass
    except Exception as e:
        logger.error(f"cleanup error: {e}")

def _cleanup_daemon():
    while True:
        _cleanup_once()
        time.sleep(1800)  # 30 minutes

# start cleanup thread (daemon)
threading.Thread(target=_cleanup_daemon, daemon=True).start()

# ------------- Real pipeline (faces/plates) -------------
from worker.pipeline import process_video  # gerçek tespitli

def background_process_job(job_id: str, input_path: str, output_path: str, options: Options):
    logger.info(f"[{job_id}] Starting processing with options={options.model_dump()}")
    job = load_job(job_id)
    if not job:
        logger.error(f"[{job_id}] Job not found in background!")
        return
    try:
        job.status = "processing"
        job.progress = 0.01
        save_job(job)

        metrics = process_video(
            input_path, output_path, options,
            progress_cb=lambda p: _update_progress(job_id, p)
        )

        job = load_job(job_id)
        job.status = "done"
        job.progress = 1.0
        job.metrics = metrics
        job.result_url = f"/v1/jobs/{job_id}/result"
        save_job(job)
        logger.info(f"[{job_id}] Done.")
    except Exception as e:
        logger.exception(f"[{job_id}] Failed: {e}")
        job = load_job(job_id)
        job.status = "failed"
        job.message = str(e)
        save_job(job)

def _update_progress(job_id: str, p: float):
    job = load_job(job_id)
    if job:
        job.progress = max(0.0, min(1.0, float(p)))
        save_job(job)

# ------------------ API --------------------

@app.post("/v1/jobs", dependencies=[Depends(require_api_key)])
async def create_job(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    options: str = Form('{"targets":["face","plate"],"blur":{"type":"mosaic","strength":12},"margin_ratio":0.12,"downscale_to":720,"detect_every":2,"smoothing_alpha":0.6,"min_persistence":3}'),
):
    # Parse options JSON (tek/çift tırnağa toleranslı)
    try:
        opts = Options.model_validate_json(options)
    except Exception:
        try:
            opts = Options(**json.loads(options.replace("'", '"')))
        except Exception as ve:
            raise HTTPException(status_code=400, detail=f"Invalid options: {ve}")

    # Dosyayı diske yaz, sonra boyut kontrol et
    job_id = "j_" + uuid.uuid4().hex[:12]
    input_path = os.path.join(INPUT_DIR, f"{job_id}.mp4")
    output_path = os.path.join(OUTPUT_DIR, f"{job_id}.mp4")

    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > MAX_FILE_MB:
        raise HTTPException(status_code=413, detail=f"File too large ({size_mb:.1f} MB > {MAX_FILE_MB} MB)")
    with open(input_path, "wb") as f:
        f.write(content)

    job = JobStatus(job_id=job_id, status="waiting", progress=0.0, metrics={}, result_url=None)
    save_job(job)

    background_tasks.add_task(background_process_job, job_id, input_path, output_path, opts)

    return JSONResponse(
        {
            "job_id": job_id,
            "status": "waiting",
            "options": opts.model_dump(),
            "input_path": input_path,
            "result_url": None,
        },
        status_code=201,
    )

@app.get("/v1/jobs/{job_id}", response_model=JobStatus, dependencies=[Depends(require_api_key)])
def get_job(job_id: str):
    job = load_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job

@app.get("/v1/jobs/{job_id}/result", dependencies=[Depends(require_api_key)])
def download_result(job_id: str):
    job = load_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != "done":
        raise HTTPException(status_code=409, detail=f"Job status is {job.status}")
    path = os.path.join(OUTPUT_DIR, f"{job_id}.mp4")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Result not found")
    return FileResponse(path, media_type="video/mp4", filename=f"{job_id}.mp4")

# --------- simple root & healthz ---------

@app.get("/")
def root():
    return {"ok": True, "service": "PrivacyVision", "docs": "/docs"}

@app.get("/healthz")
def healthz():
    return {"status": "ok"}
