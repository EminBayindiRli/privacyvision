
import cv2
import numpy as np

def mosaic_region(frame, x, y, w, h, grid=12):
    x = max(0, x); y = max(0, y)
    h_img, w_img = frame.shape[:2]
    w = min(w, w_img - x); h = min(h, h_img - y)
    roi = frame[y:y+h, x:x+w]
    if roi.size == 0:
        return frame
    # Downscale then upscale
    small = cv2.resize(roi, (max(1, w//grid), max(1, h//grid)), interpolation=cv2.INTER_LINEAR)
    mosaic = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    frame[y:y+h, x:x+w] = mosaic
    return frame
