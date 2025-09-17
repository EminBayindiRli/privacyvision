# PrivacyVision — Batch Video Redaction (Local-First)

Automatically blur faces and license plates in videos using state-of-the-art computer vision models, with zero cloud dependencies and complete data privacy.

![Demo](./demo.gif)

[![Project Status](https://img.shields.io/badge/status-production--ready-brightgreen)](https://github.com/yourusername/privacyvision)
[![Backend](https://img.shields.io/badge/backend-FastAPI-009688)](https://fastapi.tiangolo.com/)
[![Video Processing](https://img.shields.io/badge/video-OpenCV-5C3EE8)](https://opencv.org/)
[![Models](https://img.shields.io/badge/models-MediaPipe%20%7C%20YOLO-FF6B6B)](https://mediapipe.dev/)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

## Why PrivacyVision?

- **🔒 Complete Privacy**: All processing happens locally on your machine—no data leaves your environment
- **⚡ Production Ready**: Built with FastAPI, includes comprehensive error handling, progress tracking, and automatic cleanup
- **🎯 Developer Friendly**: Simple REST API with interactive docs, web UI, and detailed metrics
- **🛡️ Enterprise Stability**: Robust smoothing algorithms, persistence tracking, and graceful fallbacks for missing models
- **💰 Zero Cost**: No cloud services, no API keys, no usage limits—just local processing power

## Highlights

- **Multi-target Detection**: Face detection (MediaPipe) and license plate detection (YOLOv8)
- **Flexible Blur Styles**: Mosaic, Gaussian blur, or black boxes with configurable strength
- **Smart Tracking**: Temporal smoothing and persistence filtering for stable, flicker-free results
- **Performance Optimized**: Configurable downscaling and frame skipping for faster processing
- **Web UI**: Upload, configure, and download results through a clean interface
- **Automatic Cleanup**: TTL-based file management prevents disk space issues
- **Comprehensive API**: Full job lifecycle management with real-time progress updates

## Quickstart

```bash
# 1. Setup environment
python3 -m venv .venv && source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the service
uvicorn api.main:app --reload --port 8000
```

**Access Points:**
- Health Check: http://localhost:8000/healthz
- API Documentation: http://localhost:8000/docs
- Web Interface: http://localhost:8000/ui

## API in 60 seconds

**Create a job:**
```bash
curl -X POST "http://localhost:8000/v1/jobs" \
  -H "X-API-Key: change-me" \
  -F "file=@sample.mp4" \
  -F 'options={"targets":["face","plate"],"blur":{"type":"mosaic","strength":12},"margin_ratio":0.12,"downscale_to":720,"detect_every":2,"smoothing_alpha":0.6,"min_persistence":3}'
```

**Check status:**
```bash
curl -H "X-API-Key: change-me" "http://localhost:8000/v1/jobs/j_abc123def456"
```

**Download result:**
```bash
curl -L -H "X-API-Key: change-me" "http://localhost:8000/v1/jobs/j_abc123def456/result" -o output.mp4
```

### Options Reference

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `targets` | `string[]` | `["face","plate"]` | Detection targets: "face", "plate", or both |
| `blur.type` | `string` | `"mosaic"` | Blur style: "mosaic", "gaussian", or "black" |
| `blur.strength` | `number` | `12` | Mosaic grid size or Gaussian sigma (9-16 recommended) |
| `margin_ratio` | `number` | `0.12` | Margin around detected objects (0.1-0.2 recommended) |
| `downscale_to` | `number` | `720` | Downscale height for faster detection (null = no downscale) |
| `detect_every` | `number` | `2` | Process every N frames (1 = every frame, 2+ = skip frames) |
| `smoothing_alpha` | `number` | `0.6` | Temporal smoothing strength (0.0-1.0, higher = more stable) |
| `min_persistence` | `number` | `3` | Minimum consecutive detections before showing box |

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `API_KEY_SECRET` | `"change-me"` | API authentication key |
| `INPUT_DIR` | `"./data/inputs"` | Directory for uploaded videos |
| `OUTPUT_DIR` | `"./data/outputs"` | Directory for processed videos |
| `JOBS_DIR` | `"./data/jobs"` | Directory for job metadata |
| `RESULT_TTL_HOURS` | `48` | Hours before automatic cleanup |
| `MAX_FILE_MB` | `500` | Maximum upload size in MB |
| `PLATE_WEIGHTS` | `"./models/plate_yolov8n.pt"` | YOLO model weights path (optional) |

## Using the UI

Upload your video through the web interface at http://localhost:8000/ui. Select detection targets (faces, plates, or both), choose your preferred blur style, and click "Blurla" to start processing. The interface shows real-time progress and provides a direct download link when complete.

## How it works (high-level)

```
Client → FastAPI → Detectors → Smoothing/Blur → Writer
   ↓        ↓         ↓           ↓           ↓
Upload   Queue    MediaPipe    Temporal    MP4 Output
         Jobs     YOLOv8      Smoothing
```

**Detection & Stability:**
- MediaPipe for face detection (optimized for real-time performance)
- YOLOv8 for license plate detection (state-of-the-art accuracy)
- Temporal smoothing prevents flickering between frames
- Persistence filtering eliminates false positives

**Performance & Storage:**
- Configurable downscaling reduces processing time
- Frame skipping balances accuracy vs. speed
- Local file storage with automatic TTL cleanup
- Background processing with progress callbacks

## Tech Stack

- **Backend**: FastAPI, Pydantic, Uvicorn
- **Computer Vision**: OpenCV, MediaPipe, Ultralytics YOLO
- **Video Processing**: OpenCV VideoCapture/VideoWriter
- **Tracking**: Custom temporal smoothing algorithms
- **Frontend**: Vanilla HTML/CSS/JavaScript
- **Logging**: Loguru
- **Dependencies**: NumPy, Pillow

## Privacy & Security

- **Local Processing**: All video data stays on your machine
- **No Cloud Dependencies**: Zero external API calls or data transmission
- **Automatic Cleanup**: TTL-based file deletion prevents data accumulation
- **API Key Protection**: Simple but effective authentication layer
- **Graceful Degradation**: Missing models don't break the system

## Roadmap

- **Object Tracking**: ByteTrack integration for advanced multi-object tracking
- **Adaptive Detection**: Dynamic frame skipping based on scene complexity
- **Docker Support**: Containerized deployment with GPU acceleration
- **CLI Tool**: Command-line interface for batch processing
- **Custom Masks**: User-defined regions for manual privacy protection
- **Performance Metrics**: Detailed timing and resource usage analytics

## Project Structure

```
privacyvision/
├── api/                    # FastAPI application
│   ├── main.py            # API endpoints and job management
│   ├── schemas.py         # Pydantic models
│   └── auth.py            # API key authentication
├── worker/                 # Video processing pipeline
│   ├── pipeline.py        # Main processing logic
│   ├── detectors/         # Detection modules
│   │   ├── face_mediapipe.py
│   │   └── plate_yolo.py
│   ├── blur/              # Blur implementations
│   │   ├── gaussian.py
│   │   └── mosaic.py
│   ├── tracking/          # Temporal smoothing
│   │   └── smoothing.py
│   └── io/                # Video I/O utilities
│       ├── reader.py
│       └── writer.py
├── ui/                    # Web interface
│   └── index.html
├── data/                  # Local storage
│   ├── inputs/           # Uploaded videos
│   ├── outputs/          # Processed videos
│   └── jobs/             # Job metadata
└── models/               # ML model weights (optional)
```

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Recruiter Note

This repository demonstrates production-ready software engineering with a focus on privacy-preserving computer vision. The architecture balances performance optimization (downscaling, frame skipping) with accuracy (temporal smoothing, persistence filtering), while maintaining clean separation of concerns between API, processing pipeline, and detection modules. The codebase showcases integration of multiple ML frameworks, robust error handling, and user experience considerations through both REST API and web interface design.