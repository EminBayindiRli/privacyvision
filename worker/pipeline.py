from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Optional

import cv2
import numpy as np

from .blur.gaussian import gaussian_blur_region
from .blur.mosaic import mosaic_region
from .io.reader import open_video_reader
from .io.writer import open_video_writer
from .tracking.smoothing import smooth_boxes, update_persistence

# --------- Optional detectors (graceful fallback) ---------
# Face (MediaPipe)
try:
    from .detectors.face_mediapipe import detect_faces_bboxes_xywh_bgr
    HAS_FACE = True
except Exception:
    HAS_FACE = False

# Plate (YOLO tiny)
try:
    from .detectors.plate_yolo import detect_plates_xywh_bgr
    HAS_PLATE = True
except Exception:
    HAS_PLATE = False


@dataclass
class Options:
    targets: list
    blur: dict
    margin_ratio: float
    downscale_to: Optional[int] = None   # e.g., 720
    detect_every: Optional[int] = None   # e.g., 2
    smoothing_alpha: Optional[float] = None  # e.g., 0.6
    min_persistence: Optional[int] = None    # e.g., 3


def _expand_box(x, y, w, h, margin_px, W, H):
    x2 = x + w
    y2 = y + h
    x = max(0, x - margin_px)
    y = max(0, y - margin_px)
    x2 = min(W, x2 + margin_px)
    y2 = min(H, y2 + margin_px)
    return x, y, max(1, x2 - x), max(1, y2 - y)


def _apply_blur(frame, boxes, blur_cfg):
    t = blur_cfg.get("type", "mosaic")
    s = int(blur_cfg.get("strength", 12))
    for (x, y, w, h) in boxes:
        if t == "gaussian":
            frame = gaussian_blur_region(frame, x, y, w, h, ksize=max(3, s | 1))
        elif t == "black":
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 0), thickness=-1)
        else:
            frame = mosaic_region(frame, x, y, w, h, grid=max(2, s))
    return frame


def _resize_letterbox(frame, target_h: Optional[int]):
    if not target_h:
        return frame, 1.0
    H, W = frame.shape[:2]
    if H <= target_h:
        return frame, 1.0
    scale = target_h / float(H)
    new_w = int(W * scale)
    resized = cv2.resize(frame, (new_w, target_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def process_video(input_path: str, output_path: str, options, progress_cb: Callable[[float], None] = None) -> Dict:
    """
    - optional downscale for detection speed (default 720p)
    - detect faces (MediaPipe) and plates (YOLO) every N frames (default 2)
    - smoothing + min_persistence for stable boxes
    - blur on original-resolution frames
    """
    cap, total, fps, W_in, H_in = open_video_reader(input_path)

    downscale_to = int(getattr(options, "downscale_to", 720) or 720)
    detect_every = max(1, int(getattr(options, "detect_every", 2) or 2))
    margin_ratio = float(getattr(options, "margin_ratio", 0.12))
    smoothing_alpha = float(getattr(options, "smoothing_alpha", 0.6) or 0.6)
    min_persistence = int(getattr(options, "min_persistence", 3) or 3)
    blur_cfg = getattr(options, "blur", None) or {"type": "mosaic", "strength": 12}
    if hasattr(blur_cfg, "model_dump"):  # API passes a Pydantic model
        blur_cfg = blur_cfg.model_dump()
    use_face = ("face" in getattr(options, "targets", ["face", "plate"]))
    use_plate = ("plate" in getattr(options, "targets", ["face", "plate"]))

    out = open_video_writer(output_path, fps, W_in, H_in)

    last_boxes_scaled: List[Tuple[int, int, int, int]] = []
    persist_map = {}  # box -> consecutive frame count
    frames = 0
    faces_seen_frames = 0
    plates_seen_frames = 0

    try:
        while True:
            ok, frame_in = cap.read()
            if not ok:
                break

            frame_small, scale = _resize_letterbox(frame_in, downscale_to)
            Hs, Ws = frame_small.shape[:2]

            boxes_scaled: List[Tuple[int, int, int, int]] = []

            need_detect = (frames % detect_every == 0) or (len(last_boxes_scaled) == 0)
            if need_detect:
                dets_face, dets_plate = [], []

                if HAS_FACE and use_face:
                    dets_face = detect_faces_bboxes_xywh_bgr(frame_small, conf=0.5, model_selection=0)
                    if len(dets_face) > 0:
                        faces_seen_frames += 1

                if HAS_PLATE and use_plate:
                    dets_plate = detect_plates_xywh_bgr(frame_small, conf=0.35)
                    if len(dets_plate) > 0:
                        plates_seen_frames += 1

                margin_px_small = int(margin_ratio * min(Ws, Hs))

                def _expand_all(dets):
                    out_boxes = []
                    for (x, y, w, h) in dets:
                        x, y, w, h = _expand_box(x, y, w, h, margin_px_small, Ws, Hs)
                        out_boxes.append((x, y, w, h))
                    return out_boxes

                boxes_scaled = _expand_all(dets_face) + _expand_all(dets_plate)
            else:
                boxes_scaled = last_boxes_scaled[:]

            # Smoothing + persistence
            boxes_scaled = smooth_boxes(last_boxes_scaled, boxes_scaled, alpha=smoothing_alpha, iou_thresh=0.3)
            persist_map = update_persistence(persist_map, boxes_scaled)
            boxes_scaled = [b for b in boxes_scaled if persist_map.get(b, 1) >= min_persistence]
            last_boxes_scaled = boxes_scaled[:]

            # Map back to original size
            inv = 1.0 / scale if scale != 0 else 1.0
            boxes_io: List[Tuple[int, int, int, int]] = []
            for (x, y, w, h) in boxes_scaled:
                X = int(x * inv); Y = int(y * inv); Wb = int(w * inv); Hb = int(h * inv)
                X = max(0, min(W_in - 1, X))
                Y = max(0, min(H_in - 1, Y))
                Wb = max(1, min(W_in - X, Wb))
                Hb = max(1, min(H_in - Y, Hb))
                boxes_io.append((X, Y, Wb, Hb))

            frame_out = _apply_blur(frame_in, boxes_io, blur_cfg)
            out.write(frame_out)

            frames += 1
            if progress_cb and total > 0:
                progress_cb(frames / total)

    finally:
        cap.release()
        out.release()

    duration_sec = frames / (fps or 25.0)
    return {
        "frames": frames,
        "fps_in": fps,
        "width": W_in,
        "height": H_in,
        "duration_sec": duration_sec,
        "faces_detected_frames": faces_seen_frames,
        "plates_detected_frames": plates_seen_frames,
        "detect_every": detect_every,
        "downscale_to": downscale_to,
        "smoothing_alpha": smoothing_alpha,
        "min_persistence": min_persistence,
        "blur": blur_cfg,
        "margin_ratio": margin_ratio,
        "detectors": {
            "face": bool(HAS_FACE and use_face),
            "plate": bool(HAS_PLATE and use_plate),
        },
    }


# ------- Dummy fallback (smoke test) -------
def process_video_dummy(input_path: str, output_path: str, options, progress_cb: Callable[[float], None] = None) -> Dict:
    cap, total, fps, w, h = open_video_reader(input_path)
    out = open_video_writer(output_path, fps, w, h)

    box_w, box_h = max(64, w // 6), max(64, h // 6)
    margin = int(getattr(options, "margin_ratio", 0.12) * min(w, h))
    k = int(getattr(options, "blur", {}).get("strength", 12))

    frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = frames / max(1, total)
            cx = int((w - box_w - 2 * margin) * t) + margin
            cy = int((h - box_h - 2 * margin) * t) + margin
            x = max(0, min(w - box_w, cx - box_w // 2))
            y = max(0, min(h - box_h, cy - box_h // 2))
            ttype = getattr(options, "blur", {}).get("type", "mosaic")
            if ttype == "gaussian":
                frame = gaussian_blur_region(frame, x, y, box_w, box_h, ksize=max(3, k | 1))
            elif ttype == "black":
                cv2.rectangle(frame, (x, y), (x + box_w, y + box_h), (0, 0, 0), thickness=-1)
            else:
                frame = mosaic_region(frame, x, y, box_w, box_h, grid=max(2, k))
            out.write(frame)
            frames += 1
            if progress_cb and total > 0:
                progress_cb(frames / total)
    finally:
        cap.release()
        out.release()

    duration_sec = frames / (fps or 25.0)
    return {
        "frames": frames,
        "fps_in": fps,
        "width": w,
        "height": h,
        "duration_sec": duration_sec,
        "blur": getattr(options, "blur", {}),
        "margin_ratio": getattr(options, "margin_ratio", 0.12),
    }
