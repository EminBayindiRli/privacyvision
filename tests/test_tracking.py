import numpy as np

from worker.blur.gaussian import gaussian_blur_region
from worker.blur.mosaic import mosaic_region
from worker.pipeline import _expand_box
from worker.tracking.smoothing import ema_box, iou, smooth_boxes, update_persistence


def test_iou_identical_disjoint_and_partial():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) > 0.999
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0
    # 5x10 overlap of two 10x10 boxes: 50 / (100 + 100 - 50)
    assert abs(iou((0, 0, 10, 10), (5, 0, 10, 10)) - 50 / 150) < 1e-6


def test_ema_box_moves_towards_current():
    assert ema_box((0, 0, 10, 10), (10, 10, 10, 10), alpha=0.5) == (5, 5, 10, 10)


def test_smoothing_matches_overlapping_box_and_keeps_new_one():
    prev = [(100, 100, 50, 50)]
    cur = [(104, 104, 50, 50), (400, 400, 30, 30)]
    out = smooth_boxes(prev, cur, alpha=0.5, iou_thresh=0.3)
    assert out[0] == (102, 102, 50, 50)  # smoothed towards the previous position
    assert out[1] == (400, 400, 30, 30)  # unmatched: passed through unchanged


def test_persistence_counts_consecutive_frames():
    persist = {}
    box = (10, 10, 40, 40)
    for expected in (1, 2, 3):
        persist = update_persistence(persist, [box])
        assert persist[box] == expected
    # a box far away starts a new track
    persist = update_persistence(persist, [(300, 300, 40, 40)])
    assert persist[(300, 300, 40, 40)] == 1


def test_expand_box_is_clamped_to_frame():
    assert _expand_box(5, 5, 10, 10, 10, 100, 100) == (0, 0, 25, 25)
    assert _expand_box(90, 90, 10, 10, 10, 100, 100) == (80, 80, 20, 20)


def _noise_frame(seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)


def test_mosaic_changes_only_the_region():
    frame = _noise_frame()
    original = frame.copy()
    out = mosaic_region(frame, 40, 30, 48, 48, grid=12)
    assert not np.array_equal(out[30:78, 40:88], original[30:78, 40:88])
    out[30:78, 40:88] = original[30:78, 40:88]
    assert np.array_equal(out, original)


def test_gaussian_reduces_variance_in_region():
    frame = _noise_frame(1)
    before = frame[30:78, 40:88].astype(float).var()
    out = gaussian_blur_region(frame, 40, 30, 48, 48, ksize=15)
    assert out[30:78, 40:88].astype(float).var() < before / 4


def test_region_partly_outside_frame_does_not_crash():
    frame = _noise_frame(2)
    mosaic_region(frame, 140, 100, 100, 100, grid=8)
    gaussian_blur_region(frame, 140, 100, 100, 100, ksize=9)
