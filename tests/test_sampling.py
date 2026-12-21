import numpy as np
import pytest

from signflow.preprocess import sampling as S


def test_segments_cover_video_without_gaps():
    for n in (1, 7, 25, 101, 180):
        for k in range(1, n + 1, max(1, n // 7)):
            b = S.segment_bounds(n, k)
            assert b[0][0] == 0 and b[-1][1] == n and len(b) == k
            assert all(b[i][1] == b[i + 1][0] for i in range(k - 1))


def test_num_segments_follows_frame_rates():
    assert S.num_segments(100, 25, 6) == 24  # 4 s at 6 fps
    assert S.num_segments(100, 25, 5) == 20
    assert S.num_segments(3, 25, 6) == 1  # never zero
    assert S.num_segments(10, 5, 8) == 10  # never more than the frames


def test_train_sampler_random_but_reproducible_and_ordered():
    a, ra = S.sample_train_indices(100, 25.0, np.random.default_rng(1))
    b, rb = S.sample_train_indices(100, 25.0, np.random.default_rng(1))
    c, _ = S.sample_train_indices(100, 25.0, np.random.default_rng(2))
    assert np.array_equal(a, b) and ra == rb
    assert not np.array_equal(a, c)
    assert 5 <= ra <= 8
    assert np.all(np.diff(a) > 0) and a.min() >= 0 and a.max() < 100
    assert len(a) == S.num_segments(100, 25.0, ra)


def test_train_rate_range_and_integer_mode():
    rng = np.random.default_rng(0)
    rates = [S.draw_train_fps(rng, (5, 8), integer=True) for _ in range(200)]
    assert set(rates) == {5.0, 6.0, 7.0, 8.0}
    rates = [S.draw_train_fps(rng, (5, 8)) for _ in range(200)]
    assert min(rates) >= 5 and max(rates) <= 8


def test_inference_picks_most_typical_frame_deterministically():
    frames = [np.full((16, 16), 100, np.uint8) for _ in range(25)]
    frames[0] = np.full((16, 16), 255, np.uint8)  # odd one out
    frames[0][:8] = 0
    idx = S.sample_inference_indices(frames, 25.0, 6.0, thumb_size=8)
    assert len(idx) == 6 and idx[0] != 0
    assert np.array_equal(idx, S.sample_inference_indices(frames, 25.0, 6.0, thumb_size=8))


def test_low_fps_rejected():
    with pytest.raises(S.LowFrameRateError):
        S.sample_inference_indices([np.zeros((8, 8), np.uint8)] * 10, 5.0, 6.0)
