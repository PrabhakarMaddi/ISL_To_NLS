import numpy as np
import pytest

from signflow.config import AugmentConfig
from signflow.preprocess.augment import VideoAugmenter


def _clip(t=6):
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (t, 112, 112, 3), dtype=np.uint8)


def test_shape_dtype_preserved_and_reproducible():
    clip = _clip()
    a = VideoAugmenter(AugmentConfig(), seed=3)(clip)
    b = VideoAugmenter(AugmentConfig(), seed=3)(clip)
    assert a.shape == clip.shape and a.dtype == np.uint8
    assert np.array_equal(a, b)


def test_disabled_is_identity():
    clip = _clip()
    assert np.array_equal(VideoAugmenter(AugmentConfig(enabled=False))(clip), clip)


def test_flip_is_whole_clip():
    cfg = AugmentConfig(**{k: 0.0 for k in AugmentConfig.__dataclass_fields__ if k.startswith("p_")})
    cfg.p_horizontal_flip = 1.0
    clip = _clip()
    out = VideoAugmenter(cfg, seed=0)(clip)
    assert np.array_equal(out, clip[:, :, ::-1])


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        VideoAugmenter(AugmentConfig())(np.zeros((4, 112, 112), np.uint8))
