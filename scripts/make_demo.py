"""Rebuild docs/demo.gif: a before/after clip of the real pipeline.

The input is a short synthetic pan-and-zoom over scikit-image's `astronaut`
picture (NASA, public domain), so no third-party footage is needed.

    pip install scikit-image imageio
    python scripts/make_demo.py
"""

import os
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from skimage import data  # noqa: E402

from worker.pipeline import Options, process_video  # noqa: E402

H, W, N_FRAMES, FPS = 360, 480, 60, 20


def make_input(path: str) -> None:
    img = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(N_FRAMES):
        t = i / (N_FRAMES - 1)
        zoom = 1.0 + 0.6 * np.sin(np.pi * t)
        crop = int(512 / zoom)
        x0 = int(np.clip(170 + 60 * t - crop * 0.5, 0, 512 - crop))
        y0 = int(np.clip(150 - crop * 0.45, 0, 512 - crop))
        frame = cv2.resize(img[y0:y0 + crop, x0:x0 + crop], (H, H))
        canvas = np.full((H, W, 3), 30, np.uint8)
        canvas[:, (W - H) // 2:(W - H) // 2 + H] = frame
        writer.write(canvas)
    writer.release()


def main() -> None:
    tmp = tempfile.mkdtemp()
    src, dst = os.path.join(tmp, "in.mp4"), os.path.join(tmp, "out.mp4")
    make_input(src)
    opts = Options(targets=["face"], blur={"type": "mosaic", "strength": 10}, margin_ratio=0.06,
                   downscale_to=360, detect_every=1, smoothing_alpha=0.6, min_persistence=1)
    metrics = process_video(src, dst, opts)
    print(f"faces found in {metrics['faces_detected_frames']}/{metrics['frames']} frames")

    a, b = cv2.VideoCapture(src), cv2.VideoCapture(dst)
    frames, i = [], 0
    while True:
        ok1, f1 = a.read()
        ok2, f2 = b.read()
        if not (ok1 and ok2):
            break
        i += 1
        if i % 2:
            continue
        for f, label in ((f1, "input"), (f2, "PrivacyVision")):
            cv2.putText(f, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        both = np.hstack([f1, np.full((H, 6, 3), 255, np.uint8), f2])
        both = cv2.resize(both, (both.shape[1] * 5 // 8, H * 5 // 8), interpolation=cv2.INTER_AREA)
        img = Image.fromarray(cv2.cvtColor(both, cv2.COLOR_BGR2RGB))
        frames.append(img.quantize(colors=96, method=Image.Quantize.MEDIANCUT))

    out = os.path.join(ROOT, "docs", "demo.gif")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=130, loop=0, optimize=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
