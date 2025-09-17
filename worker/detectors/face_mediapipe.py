import cv2
import numpy as np
from typing import List, Tuple

try:
    import mediapipe as mp
except ImportError as e:
    raise RuntimeError("mediapipe is not installed. Run: pip install mediapipe") from e

_mp_fd = mp.solutions.face_detection

def detect_faces_bboxes_xywh_bgr(frame_bgr: np.ndarray, conf: float = 0.5, model_selection: int = 0) -> List[Tuple[int,int,int,int]]:
    """
    Returns list of face boxes (x, y, w, h) in pixel coords for a BGR frame.
    model_selection: 0 = close-range, 1 = full-range
    """
    h, w = frame_bgr.shape[:2]
    with _mp_fd.FaceDetection(model_selection=model_selection, min_detection_confidence=conf) as fd:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = fd.process(rgb)
        boxes = []
        if res.detections:
            for det in res.detections:
                rel = det.location_data.relative_bounding_box
                x = max(0, int(rel.xmin * w))
                y = max(0, int(rel.ymin * h))
                ww = int(rel.width * w)
                hh = int(rel.height * h)
                ww = max(1, min(ww, w - x))
                hh = max(1, min(hh, h - y))
                boxes.append((x, y, ww, hh))
        return boxes
