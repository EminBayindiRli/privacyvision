import os
from typing import List, Tuple

import numpy as np
import cv2

PLATE_WEIGHTS = os.getenv("PLATE_WEIGHTS", "./models/plate_yolov8n.pt")

_model = None
_load_error = None

def _lazy_load():
    global _model, _load_error
    if _model is not None or _load_error is not None:
        return
    try:
        from ultralytics import YOLO
        if not os.path.exists(PLATE_WEIGHTS):
            raise FileNotFoundError(f"Plate weights not found at {PLATE_WEIGHTS}")
        _model = YOLO(PLATE_WEIGHTS)
    except Exception as e:
        _load_error = e

def detect_plates_xywh_bgr(frame_bgr: np.ndarray, conf: float = 0.35) -> List[Tuple[int,int,int,int]]:
    """
    Returns list of plate boxes (x,y,w,h) in pixel coords.
    If model/weights missing, returns [] without raising.
    """
    _lazy_load()
    if _model is None:
        return []

    H, W = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = _model.predict(source=rgb, conf=conf, verbose=False, imgsz=max(320, min(W, H)))
    boxes = []
    if results and len(results) > 0:
        r0 = results[0]
        if r0.boxes is not None:
            for b in r0.boxes.xyxy.cpu().numpy().astype(int):
                x1, y1, x2, y2 = b[:4]
                x1 = max(0, min(W-1, x1)); y1 = max(0, min(H-1, y1))
                x2 = max(0, min(W,   x2)); y2 = max(0, min(H,   y2))
                w = max(1, x2 - x1); h = max(1, y2 - y1)
                boxes.append((x1, y1, w, h))
    return boxes
