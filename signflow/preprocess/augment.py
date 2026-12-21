"""Training-only augmentations (paper Sec VI.B.1.c p.8, Fig 7 p.9,
Sec VII.B.4 for the horizontal flip).

Plain-language summary
----------------------
To make the model cope with different lighting, small camera tilts, things
blocking part of the picture and left-handed signers, training frames are
randomly altered: brightness / contrast, hue / saturation, rotation of at
most 4 degrees, black rectangles (coarse dropout), a sun flare, single
dropped pixels, fog, and a mirror flip. Validation and test frames are never
altered.

The paper only gives the rotation range. All other strengths and
probabilities are in ``AugmentConfig`` and marked OURS there.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..config import AugmentConfig


class VideoAugmenter:
    """Applies the paper's augmentations to a T x H x W x 3 uint8 RGB clip.

    Pixel transforms are drawn independently for every frame (Fig 7 shows
    the dropout holes moving between consecutive frames). The flip is drawn
    once per clip.
    """

    def __init__(self, cfg: AugmentConfig, seed: Optional[int] = None):
        import albumentations as A

        self.cfg = cfg
        self._compose = A.Compose(
            [
                A.RandomBrightnessContrast(p=cfg.p_brightness_contrast),
                A.HueSaturationValue(hue_shift_limit=cfg.hue_shift_limit, sat_shift_limit=cfg.sat_shift_limit,
                                     val_shift_limit=cfg.val_shift_limit, p=cfg.p_hue_saturation),
                A.Rotate(limit=(-cfg.rotate_limit_deg, cfg.rotate_limit_deg), border_mode=0, fill=0,
                         p=cfg.p_rotate),
                A.CoarseDropout(num_holes_range=tuple(cfg.coarse_dropout_holes),
                                hole_height_range=tuple(cfg.coarse_dropout_size),
                                hole_width_range=tuple(cfg.coarse_dropout_size), fill=0,
                                p=cfg.p_coarse_dropout),
                A.RandomSunFlare(src_radius=cfg.sun_flare_radius,
                                 num_flare_circles_range=tuple(cfg.sun_flare_circles), p=cfg.p_sun_flare),
                A.PixelDropout(dropout_prob=cfg.pixel_dropout_prob, drop_value=0, p=cfg.p_pixel_dropout),
                A.RandomFog(fog_coef_range=tuple(cfg.fog_coef_range), p=cfg.p_fog),
            ],
            seed=seed,
        )
        self._rng = np.random.default_rng(seed)

    def reseed(self, seed: int) -> None:
        """Give each DataLoader worker its own, reproducible stream."""
        self._compose.set_random_seed(seed)
        self._rng = np.random.default_rng(seed)

    def __call__(self, clip: np.ndarray) -> np.ndarray:
        if clip.ndim != 4 or clip.shape[-1] != 3 or clip.dtype != np.uint8:
            raise ValueError(f"Expected T x H x W x 3 uint8, got {clip.shape} {clip.dtype}")
        if not self.cfg.enabled:
            return clip
        out = np.stack([self._compose(image=np.ascontiguousarray(f))["image"] for f in clip])
        if self._rng.random() < self.cfg.p_horizontal_flip:
            out = out[:, :, ::-1, :]
        return np.ascontiguousarray(out)
