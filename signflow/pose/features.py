"""Per-frame pose and hand feature vector (Sec V.B p.4, Fig 3, Fig 4).

Plain-language summary
----------------------
For every frame we turn the keypoints into one vector the Transformer can
read. For the upper body and for each hand:

1. raw joint coordinates (x, y, z),
2. bone lengths: the distance between two joints MediaPipe connects,
3. relative positions: for each bone, where the second joint is relative to
   the first (dx, dy, dz),

plus four body distances: left wrist to right wrist, left wrist to right
elbow, left wrist to left shoulder, right wrist to right shoulder.

About the size: the paper says 443 per frame but does not list the bones it
used. Taking every MediaPipe connection among the kept joints gives
23*3 + 22 + 22*3 + 4 = 161 pose values and 21*3 + 21 + 21*3 = 147 per hand,
455 in total. We could not find a natural reading of the paper that gives
exactly 443 (see the Phase 3 report), so we keep 455 and let the linear
layer take whatever size ``feature_dim`` returns. UNCLEAR.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from ..config import PoseConfig
from .interpolate import interpolate_missing
from .skeleton import HAND_CONNECTIONS, NUM_HAND, NUM_POSE, pose_edges, pose_mirror_permutation


@dataclass
class Landmarks:
    """Raw MediaPipe output for one video. NaN marks "not detected".

    pose: T x 33 x 4 (x, y, z, visibility); left / right: T x 21 x 3.
    x and y are fractions of the image width / height, as MediaPipe gives them.
    """

    pose: np.ndarray
    left: np.ndarray
    right: np.ndarray

    def __post_init__(self):
        T = self.pose.shape[0]
        if self.pose.shape != (T, NUM_POSE, 4):
            raise ValueError(f"pose must be T x 33 x 4, got {self.pose.shape}")
        for name in ("left", "right"):
            a = getattr(self, name)
            if a.shape != (T, NUM_HAND, 3):
                raise ValueError(f"{name} hand must be T x 21 x 3, got {a.shape}")

    @property
    def num_frames(self) -> int:
        return self.pose.shape[0]

    def detected(self) -> np.ndarray:
        """T x 3 booleans: pose, left hand, right hand found in that frame."""
        return np.stack([~np.isnan(self.pose[:, 0, 0]), ~np.isnan(self.left[:, 0, 0]),
                         ~np.isnan(self.right[:, 0, 0])], axis=1)

    def mirrored(self) -> "Landmarks":
        """The same clip flipped left-right: x -> 1 - x and the signer's
        left and right swap (pose joints and the two hands). Used together
        with the RGB horizontal flip (Sec VII.B.4)."""
        pose = self.pose[:, pose_mirror_permutation()].copy()
        pose[..., 0] = 1.0 - pose[..., 0]
        left, right = self.right.copy(), self.left.copy()
        left[..., 0] = 1.0 - left[..., 0]
        right[..., 0] = 1.0 - right[..., 0]
        return Landmarks(pose, left, right)

    def slice(self, idx) -> "Landmarks":
        return Landmarks(self.pose[idx], self.left[idx], self.right[idx])


def _bones(xyz: np.ndarray, edges: List[Tuple[int, int]], cols: List[int] | None = None):
    """xyz: T x J x 3. Returns (lengths T x E, relative vectors T x E x 3)."""
    pos = {j: k for k, j in enumerate(cols)} if cols is not None else None
    a = np.array([pos[e[0]] if pos else e[0] for e in edges])
    b = np.array([pos[e[1]] if pos else e[1] for e in edges])
    rel = xyz[:, b] - xyz[:, a]
    return np.linalg.norm(rel, axis=-1), rel


def feature_names(cfg: PoseConfig) -> List[str]:
    joints = list(cfg.pose_joints)
    names = [f"pose{j}_{c}" for j in joints for c in "xyz"]
    pe = pose_edges(joints)
    names += [f"pose_bone{a}-{b}" for a, b in pe]
    names += [f"pose_rel{a}-{b}_{c}" for a, b in pe for c in "xyz"]
    names += [f"dist{a}-{b}" for a, b in cfg.distance_pairs]
    for h in ("lh", "rh"):
        names += [f"{h}{j}_{c}" for j in range(NUM_HAND) for c in "xyz"]
        names += [f"{h}_bone{a}-{b}" for a, b in HAND_CONNECTIONS]
        names += [f"{h}_rel{a}-{b}_{c}" for a, b in HAND_CONNECTIONS for c in "xyz"]
    return names


def feature_dim(cfg: PoseConfig) -> int:
    return len(feature_names(cfg))


def fill_missing(lm: Landmarks, cfg: PoseConfig) -> Landmarks:
    """Degree-2 polynomial filling of gaps (Fig 4). Applied to the hands as
    the paper shows, and to the pose too (rarely missing; OURS)."""
    f = lambda a: interpolate_missing(a, cfg.interpolation_order, cfg.fill_value)
    return Landmarks(f(lm.pose), f(lm.left), f(lm.right))


def compute_features(lm: Landmarks, cfg: PoseConfig, interpolate: bool = True) -> np.ndarray:
    """T x feature_dim float32 array, in the order of ``feature_names``."""
    if interpolate:
        lm = fill_missing(lm, cfg)
    joints = list(cfg.pose_joints)
    pose_xyz = np.nan_to_num(lm.pose[:, joints, :3], nan=cfg.fill_value)
    pe = pose_edges(joints)
    plen, prel = _bones(pose_xyz, pe, joints)
    full_pose = np.nan_to_num(lm.pose[..., :3], nan=cfg.fill_value)
    dist = np.stack([np.linalg.norm(full_pose[:, a] - full_pose[:, b], axis=-1) for a, b in cfg.distance_pairs],
                    axis=1)
    T = lm.num_frames
    parts = [pose_xyz.reshape(T, -1), plen, prel.reshape(T, -1), dist]
    for hand in (lm.left, lm.right):
        h = np.nan_to_num(hand, nan=cfg.fill_value)
        hlen, hrel = _bones(h, HAND_CONNECTIONS)
        parts += [h.reshape(T, -1), hlen, hrel.reshape(T, -1)]
    out = np.concatenate(parts, axis=1).astype(np.float32)
    assert out.shape[1] == feature_dim(cfg), (out.shape, feature_dim(cfg))
    if not np.isfinite(out).all():
        raise ValueError("Non-finite values in pose features")
    return out
