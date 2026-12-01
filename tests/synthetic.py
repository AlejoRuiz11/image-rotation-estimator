# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Fabian Alejandro Ruiz Osorio (AlejoRuiz11)
"""Synthetic image-pair generator for the tests; the generator itself lives in the package."""

from __future__ import annotations

import cv2
import numpy as np

from rotest.io import Prepared
from rotest.synthetic import _rigid_reference, make_pair, prepare, texture

__all__ = ["make_pair", "make_warped_pair", "prepare", "texture"]


def make_warped_pair(
    angle_cw_deg: float, twist_deg: float = 1.0, seed: int = 0
) -> tuple[Prepared, Prepared, float]:
    """Return (moving, reference, true rigid angle) with a local twist added to the reference.

    This is a smooth non-rigid deformation in the top-left quadrant (a Gaussian-weighted local
    rotation of up to `twist_deg`); the rigid part of the transform is unchanged. It reproduces
    a systematic error that the bootstrap interval cannot see.
    """
    moving = texture(seed=seed)
    size = moving.shape[0]
    ref, _, _ = _rigid_reference(moving, angle_cw_deg, 1.0)
    cx = cy = 0.25 * size
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    w = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * (0.2 * size) ** 2))
    t = np.radians(twist_deg) * w
    map_x = (cx + np.cos(t) * (x - cx) + np.sin(t) * (y - cy)).astype(np.float32)
    map_y = (cy - np.sin(t) * (x - cx) + np.cos(t) * (y - cy)).astype(np.float32)
    warped = cv2.remap(ref, map_x, map_y, cv2.INTER_LINEAR)
    return prepare(moving), prepare(np.ascontiguousarray(warped)), angle_cw_deg
