
import cv2
import numpy as np

def gaussian_blur_region(frame, x, y, w, h, ksize=21):
    x = max(0, x); y = max(0, y)
    h_img, w_img = frame.shape[:2]
    w = min(w, w_img - x); h = min(h, h_img - y)
    roi = frame[y:y+h, x:x+w]
    if roi.size == 0:
        return frame
    # Ensure odd kernel size
    if ksize % 2 == 0: ksize += 1
    blurred = cv2.GaussianBlur(roi, (ksize, ksize), 0)
    frame[y:y+h, x:x+w] = blurred
    return frame
