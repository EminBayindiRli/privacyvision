# PrivacyVision

**Local-first batch video redaction: detects and blurs faces and licence plates, with temporal smoothing for flicker-free output.**

[![CI](https://github.com/EminBayindiRli/privacyvision/actions/workflows/ci.yml/badge.svg)](https://github.com/EminBayindiRli/privacyvision/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-5C3EE8)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![PrivacyVision demo: input on the left, redacted output on the right](docs/demo.gif)

<sub>Real pipeline output. Input is a pan-and-zoom over the public-domain NASA portrait bundled with scikit-image; rebuild it with [`scripts/make_demo.py`](scripts/make_demo.py).</sub>

Footage shared for journalism, research, dashcam evidence or ML datasets often has to be anonymised first. Cloud redaction services mean uploading exactly the footage you are trying to protect. PrivacyVision runs entirely on your machine: upload a video to a local API, get a redacted copy back.

## Features

- **Two detectors.** Faces with MediaPipe, licence plates with a YOLOv8 model you provide. Either can be turned off per job.
- **Flicker-free boxes.** Detections are matched across frames by IoU, smoothed with an exponential moving average, and only shown after they persist for N frames.
- **Three redaction styles.** Mosaic, Gaussian blur or solid black, with configurable strength and margin.
- **Speed controls.** Detection runs on a downscaled copy (default 720p) and every Nth frame; blurring is applied at full resolution.
- **Job API.** Upload, poll progress, download, all behind an API key, with interactive docs at `/docs` and a minimal web UI.
- **Nothing piles up.** Uploaded files, results and job metadata are deleted after a TTL (default 48 h).
- **Graceful degradation.** If the plate weights are missing, plate detection is skipped instead of failing the job.

## How it works

```
                  ┌──────────── every Nth frame ────────────┐
video ─► reader ─►│ downscale ─► MediaPipe faces            │─► expand by margin
                  │            └► YOLOv8 plates             │
                  └─────────────────────────────────────────┘
                                     │
   IoU match with previous boxes ─► EMA smoothing ─► persistence filter (≥ N frames)
                                     │
            map back to full resolution ─► mosaic / Gaussian / black ─► writer ─► MP4
```

The pieces are small and separate: [`worker/detectors/`](worker/detectors), [`worker/tracking/smoothing.py`](worker/tracking/smoothing.py), [`worker/blur/`](worker/blur), orchestrated by [`worker/pipeline.py`](worker/pipeline.py). The API in [`api/main.py`](api/main.py) runs each job as a background task and stores job state as JSON on disk.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn api.main:app --port 8000
```

| URL | What |
|---|---|
| <http://localhost:8000/ui> | Web UI (upload, options, progress, download) |
| <http://localhost:8000/docs> | Interactive API docs |
| <http://localhost:8000/healthz> | Health check |

**Licence-plate detection** needs YOLOv8 weights trained on plates, which are not included in this repository. Put a `.pt` file at `models/plate_yolov8n.pt` or point `PLATE_WEIGHTS` at it. Without it, face redaction works as normal and plates are skipped.

## API

```bash
# create a job
curl -X POST http://localhost:8000/v1/jobs \
  -H "X-API-Key: change-me" \
  -F "file=@sample.mp4" \
  -F 'options={"targets":["face","plate"],"blur":{"type":"mosaic","strength":12}}'
# → 201 {"job_id": "j_abc123def456", "status": "waiting", ...}

# poll
curl -H "X-API-Key: change-me" http://localhost:8000/v1/jobs/j_abc123def456
# → {"status": "processing", "progress": 0.42, ...}

# download when status is "done"
curl -L -H "X-API-Key: change-me" http://localhost:8000/v1/jobs/j_abc123def456/result -o redacted.mp4
```

Finished jobs report metrics such as frame count, input FPS and resolution, and how many frames contained a face or plate.

### Job options

All options are validated; invalid values return `400`.

| Key | Default | Description |
|---|---|---|
| `targets` | `["face","plate"]` | What to redact: `"face"`, `"plate"` or both |
| `blur.type` | `"mosaic"` | `"mosaic"`, `"gaussian"` or `"black"` |
| `blur.strength` | `12` | Mosaic tile size, or Gaussian kernel size (made odd) |
| `margin_ratio` | `0.12` | Padding around each box, as a fraction of the shorter frame side |
| `downscale_to` | `720` | Frame height used for detection; larger videos are scaled down |
| `detect_every` | `2` | Run detectors every N frames and reuse boxes in between |
| `smoothing_alpha` | `0.6` | EMA weight of the new detection (higher follows motion faster) |
| `min_persistence` | `3` | Consecutive frames a box must appear in before it is drawn |

### Configuration

Set these as environment variables (see [`.env.example`](.env.example)):

| Variable | Default | Description |
|---|---|---|
| `API_KEY_SECRET` | `change-me` | Value expected in the `X-API-Key` header. Change it. |
| `INPUT_DIR` / `OUTPUT_DIR` / `JOBS_DIR` | `./data/...` | Where uploads, results and job files go |
| `RESULT_TTL_HOURS` | `48` | Age after which uploads, results and finished jobs are deleted |
| `MAX_FILE_MB` | `500` | Upload size limit |
| `PLATE_WEIGHTS` | `./models/plate_yolov8n.pt` | YOLOv8 plate model |

## Tests

```bash
pip install pytest httpx
pytest -q          # 12 passed
```

The suite covers IoU, smoothing and persistence tracking, box clamping, each blur style, API-key checks, option validation, and a full job lifecycle that uploads a video, runs the real pipeline and downloads the result. CI runs it on every push.

## Limitations

These are known and documented rather than hidden:

- **Persistence trades recall for stability.** With `min_persistence=3`, a face is not redacted in the first two frames it appears in. Use `min_persistence=1` when missing a frame is unacceptable.
- **Audio is dropped.** OpenCV writes video only; re-mux the original audio with `ffmpeg` if you need it.
- **`mp4v` output.** Plays in most desktop players but not in every browser; transcode to H.264 for the web.
- **In-process jobs.** Jobs run as FastAPI background tasks, not a durable queue, so a restart loses running jobs.
- **Detector limits.** MediaPipe's short-range face model is tuned for faces within a few metres; small faces in wide shots can be missed.

## Roadmap

- Real multi-object tracking (ByteTrack) to replace IoU matching, and look-ahead so new faces are blurred from their first frame
- Audio passthrough and H.264 output via ffmpeg
- A durable job queue and a CLI for folder-level batch runs
- Docker image with optional GPU acceleration

## Project structure

```
api/          FastAPI app: endpoints, job state, TTL cleanup, API-key auth
worker/
  pipeline.py      frame loop: detect → smooth → filter → blur → write
  detectors/       MediaPipe faces, YOLOv8 plates (lazy-loaded)
  tracking/        IoU matching, EMA smoothing, persistence
  blur/            mosaic and Gaussian redaction
  io/              OpenCV reader / writer
ui/           single-page web UI
scripts/      dev server helper, demo GIF builder
tests/        unit and end-to-end API tests
```

---

MIT License · Emin Bayındırlı · [codeb.tech](https://codeb.tech)
