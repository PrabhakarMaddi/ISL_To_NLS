import numpy as np
import pytest

from signflow.config import PoseConfig
from signflow.pose.features import Landmarks, compute_features, feature_dim, feature_names, fill_missing
from signflow.pose.interpolate import interpolate_missing
from signflow.pose.skeleton import HAND_CONNECTIONS, pose_edges, pose_mirror_permutation


def _random_landmarks(T=12, seed=0):
    rng = np.random.default_rng(seed)
    pose = rng.random((T, 33, 4)).astype(np.float32)
    return Landmarks(pose, rng.random((T, 21, 3)).astype(np.float32), rng.random((T, 21, 3)).astype(np.float32))


def test_quadratic_gap_is_recovered_exactly_and_edges_zero():
    t = np.arange(20, dtype=float)
    true = 0.01 * t ** 2 - 0.1 * t + 0.5
    x = true.copy()
    x[[0, 1, 8, 9, 10, 19]] = np.nan
    out = interpolate_missing(x[:, None], order=2)[:, 0]
    np.testing.assert_allclose(out[2:19], true[2:19], atol=1e-5)  # inside gaps filled
    assert out[0] == 0 and out[1] == 0 and out[19] == 0  # before first / after last: 0 (Fig 4)


def test_few_points_fallbacks():
    x = np.full(6, np.nan)
    x[[1, 4]] = [1.0, 4.0]
    np.testing.assert_allclose(interpolate_missing(x[:, None])[:, 0], [0, 1, 2, 3, 4, 0])
    assert (interpolate_missing(np.full((5, 2), np.nan)) == 0).all()


def test_feature_layout():
    cfg = PoseConfig()
    names = feature_names(cfg)
    assert len(names) == feature_dim(cfg) == 455
    assert len(set(names)) == len(names)
    assert len(pose_edges(cfg.pose_joints)) == 22 and len(HAND_CONNECTIONS) == 21
    f = compute_features(_random_landmarks(), cfg)
    assert f.shape == (12, 455) and f.dtype == np.float32 and np.isfinite(f).all()


def test_feature_values_match_geometry():
    cfg = PoseConfig()
    lm = _random_landmarks(T=3)
    f = compute_features(lm, cfg)
    names = feature_names(cfg)
    col = {n: i for i, n in enumerate(names)}
    p = lm.pose[..., :3]
    np.testing.assert_allclose(f[:, col["pose15_y"]], p[:, 15, 1])
    np.testing.assert_allclose(f[:, col["pose_bone11-13"]], np.linalg.norm(p[:, 13] - p[:, 11], axis=1), rtol=1e-5)
    np.testing.assert_allclose(f[:, col["pose_rel13-15_x"]], p[:, 15, 0] - p[:, 13, 0], rtol=1e-5)
    np.testing.assert_allclose(f[:, col["dist16-12"]], np.linalg.norm(p[:, 16] - p[:, 12], axis=1), rtol=1e-5)
    np.testing.assert_allclose(f[:, col["rh_bone0-17"]], np.linalg.norm(lm.right[:, 17] - lm.right[:, 0], axis=1),
                               rtol=1e-5)


def test_missing_hand_is_interpolated_before_features():
    cfg = PoseConfig()
    lm = _random_landmarks(T=10)
    t = np.arange(10, dtype=np.float32)
    lm.left[:] = (0.002 * t ** 2 + 0.01 * t + 0.3)[:, None, None]
    lm.left[4:6] = np.nan
    filled = fill_missing(lm, cfg)
    np.testing.assert_allclose(filled.left[4, 0, 0], 0.002 * 16 + 0.04 + 0.3, atol=1e-5)
    assert np.isfinite(compute_features(lm, cfg)).all()


def test_mirror():
    lm = _random_landmarks()
    m = lm.mirrored()
    np.testing.assert_allclose(m.left[..., 0], 1 - lm.right[..., 0])
    np.testing.assert_allclose(m.left[..., 1:], lm.right[..., 1:])
    np.testing.assert_allclose(m.pose[:, 15, 0], 1 - lm.pose[:, 16, 0])
    np.testing.assert_allclose(m.pose[:, 0, 0], 1 - lm.pose[:, 0, 0])  # nose stays the nose
    back = m.mirrored()
    np.testing.assert_allclose(back.pose, lm.pose, atol=1e-6)
    np.testing.assert_allclose(back.left, lm.left, atol=1e-6)
    perm = pose_mirror_permutation()
    assert sorted(perm) == list(range(33)) and all(perm[perm[i]] == i for i in range(33))


def test_shape_validation_and_detection_mask():
    with pytest.raises(ValueError):
        Landmarks(np.zeros((3, 33, 3)), np.zeros((3, 21, 3)), np.zeros((3, 21, 3)))
    lm = _random_landmarks(T=4)
    lm.right[2] = np.nan
    d = lm.detected()
    assert d.shape == (4, 3) and not d[2, 2] and d[:, :2].all()
