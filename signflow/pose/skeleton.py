"""Joint and bone definitions (MediaPipe numbering).

Pose: 33 landmarks; we keep the upper body (Fig 3). Hands: 21 landmarks
each. The bone lists are MediaPipe's own connection lists (POSE_CONNECTIONS
restricted to the kept joints, and HAND_CONNECTIONS), written out here so
the feature layout never changes with a library update.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

# MediaPipe POSE_CONNECTIONS (all 35).
POSE_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
]

# MediaPipe HAND_CONNECTIONS (21).
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

NUM_POSE = 33
NUM_HAND = 21

# Left/right partners in the pose (for mirroring a clip).
POSE_MIRROR_PAIRS: List[Tuple[int, int]] = [
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
    (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
]


def pose_edges(joints: Sequence[int]) -> List[Tuple[int, int]]:
    keep = set(joints)
    return [(a, b) for a, b in POSE_CONNECTIONS if a in keep and b in keep]


def pose_mirror_permutation() -> List[int]:
    perm = list(range(NUM_POSE))
    for a, b in POSE_MIRROR_PAIRS:
        perm[a], perm[b] = b, a
    return perm
