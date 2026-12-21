import numpy as np
import pytest

from signflow.config import AlignmentConfig
from signflow.preprocess import alignment as al


class FakeDetector:
    """Pretends the ears are at fixed pixel positions."""

    def __init__(self, mid_x, mid_y, dist, miss_every=0):
        self.obs = al.EarObservation(mid_x, mid_y, dist)
        self.miss_every = miss_every
        self.calls = 0

    def __call__(self, frame):
        self.calls += 1
        if self.miss_every and self.calls % self.miss_every == 0:
            return None
        return self.obs


def _frames(n=10, w=1920, h=1080):
    return [np.zeros((h, w, 3), np.uint8) for _ in range(n)]


def test_ear_midpoint_lands_on_target_and_scale_uses_ear_distance():
    cfg = AlignmentConfig()
    est = al.estimate_alignment(_frames(), FakeDetector(1000, 300, 150), cfg)
    m = al.alignment_matrix(est, cfg)
    x, y = m @ np.array([1000, 300, 1.0])
    assert x == pytest.approx(cfg.target_x_frac * cfg.canvas_width)
    assert y == pytest.approx(cfg.target_y_frac * cfg.canvas_height)
    assert m[0, 0] == pytest.approx(cfg.target_ear_distance_frac * cfg.canvas_height / 150)
    assert m[0, 1] == 0 and m[1, 0] == 0 and m[0, 0] == m[1, 1]  # shift + uniform scale only
    assert est.status == "ok" and est.detected == est.probed


def test_height_mode_keeps_aspect_ratio():
    cfg = AlignmentConfig(scale_mode="height")
    est = al.estimate_alignment(_frames(h=1080), FakeDetector(960, 300, 150), cfg)
    assert est.scale == pytest.approx(720 / 1080)


def test_fallback_when_no_ears():
    cfg = AlignmentConfig()
    est = al.estimate_alignment(_frames(), lambda f: None, cfg)
    assert est.status == "fallback_center"
    assert est.scale == pytest.approx(cfg.canvas_height / 1080)


def test_median_ignores_missed_detections():
    cfg = AlignmentConfig(probe_frames=10)
    est = al.estimate_alignment(_frames(20), FakeDetector(900, 320, 140, miss_every=3), cfg)
    assert est.status == "ok" and est.detected < est.probed
    assert est.mid_x == pytest.approx(900)


def test_probe_indices():
    assert al.probe_indices(5, 15) == [0, 1, 2, 3, 4]
    idx = al.probe_indices(100, 15)
    assert idx[0] == 0 and idx[-1] == 99 and len(idx) == 15


def test_align_video_output_shape_and_content():
    cfg = AlignmentConfig()
    h, w = 1080, 1920
    frame = np.zeros((h, w, 3), np.uint8)
    frame[250:350, 950:1050] = (0, 0, 255)  # red (BGR) square on the "head"
    out, est = al.align_video([frame] * 3, FakeDetector(1000, 300, 150), cfg)
    assert out.shape == (3, 112, 112, 3) and out.dtype == np.uint8
    # after alignment the square sits at the target point; output is RGB
    ty = int(cfg.target_y_frac * 112)
    assert out[0, ty, 56, 0] > 200 and out[0, ty, 56, 2] < 50


def test_portrait_clip_is_padded_not_stretched():
    cfg = AlignmentConfig()
    frame = np.full((320, 240, 3), 200, np.uint8)
    out, est = al.align_video([frame], FakeDetector(120, 100, 37), cfg)
    assert out[0, 56, 0].max() == cfg.pad_value  # black side bars
    assert out[0, 56, 56].min() > 150
